"""Лабораторна робота №2. Растрові та векторні цифрові зображення.
Рівень I (група вимог 1): ідентифікація НСК «Олімпійський» на двох знімках.

Етапи:
  1. Корекція кольору (grayscale, негатив, сепія) + нормалізація контрасту.
  2. Векторизація (Gabor, Canny, Contours) та R&D-порівняння варіантів.
  3. Доведення придатності ознак:
     - моменти Ху (форма контуру),
     - ORB у маскованій області стадіону + ratio-тест + RANSAC,
     - негативний контроль (інший об'єкт сцени),
     - стійкість до поворотів, масштабу, яскравості, контрасту, розмиття, шуму.

Запуск:
  python main.py                      # знімки olympiyskiy_1.jpg, olympiyskiy_2.jpg
  python main.py a.jpg b.jpg --no-show
"""

import argparse
import csv
import os

import cv2
import matplotlib.pyplot as plt
import numpy as np

# ----------------------------- Параметри -----------------------------------
ROOF_THRESHOLD = 210      # поріг білого даху ПІСЛЯ нормалізації контрасту
HU_LIMIT = 0.1            # відстань Ху, нижче якої форми вважаємо збіжними
MIN_INLIERS = 15          # мінімум inliers RANSAC для підтвердження збігу
RATIO = 0.8               # ratio-тест Лоу
RANSAC_PX = 4.0           # допуск RANSAC, пікселі
ROI_GROW = 25             # розширення маски ROI навколо контуру, пікселі


# ------------------- 1. Підготовка та корекція кольору ---------------------
def stretch_contrast(gray, low=1.0, high=99.9):
  """Розтягування гістограми яскравості за перцентилями.

  Робить поріг даху стійким до зміни яскравості/контрасту знімка.
  """
  lo, hi = np.percentile(gray, [low, high])
  out = (gray.astype(np.float32) - lo) * 255.0 / max(hi - lo, 1.0)
  return np.clip(out, 0, 255).astype(np.uint8)


def apply_color_corrections(img_bgr):
  """Пункт 3.1: grayscale, негатив, сепія (кольорова та в градаціях сірого)."""
  gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
  negative = cv2.bitwise_not(gray)

  # Ядро для порядку каналів BGR (рядки: B', G', R'; стовпці: B, G, R).
  sepia_kernel = np.array(
      [[0.131, 0.534, 0.272], [0.168, 0.686, 0.349], [0.189, 0.769, 0.393]]
  )
  sepia = np.clip(
      cv2.transform(img_bgr.astype(np.float64), sepia_kernel), 0, 255
  ).astype(np.uint8)
  sepia_gray = cv2.cvtColor(sepia, cv2.COLOR_BGR2GRAY)
  return gray, negative, sepia, sepia_gray


# ----------------------------- 2. Векторизація -----------------------------
def gabor_bank(gray, n_orient=8, ksize=31, sigma=4.0, lambd=8.0):
  """Банк фільтрів Габора: максимум модуля відгуку по n напрямках."""
  g = gray.astype(np.float32) / 255.0
  responses = []
  for theta in np.arange(0, np.pi, np.pi / n_orient):
    k = cv2.getGaborKernel(
        (ksize, ksize), sigma, theta, lambd, 0.5, 0, ktype=cv2.CV_32F
    )
    k -= k.mean()  # нульове середнє: відгук на яскравість фону відсутній
    responses.append(np.abs(cv2.filter2D(g, cv2.CV_32F, k)))
  out = np.max(responses, axis=0)
  return cv2.normalize(out, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def _clean_mask(mask, k=7):
  kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
  mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
  return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)


def largest_contour(mask):
  contours, _ = cv2.findContours(
      mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
  )
  if not contours:
    return None, []
  contours = sorted(contours, key=cv2.contourArea, reverse=True)
  return contours[0], contours


def roof_mask(gray, thr=ROOF_THRESHOLD):
  """Маска білого даху: нормалізація контрасту -> розмиття -> поріг -> морфологія."""
  blurred = cv2.GaussianBlur(stretch_contrast(gray), (5, 5), 0)
  _, th = cv2.threshold(blurred, thr, 255, cv2.THRESH_BINARY)
  return _clean_mask(th)


def extract_stadium_features(gray):
  """Пункт 3.2: Gabor, Canny, Contours. Основний контур - з маски даху."""
  blurred = cv2.GaussianBlur(gray, (5, 5), 0)
  gabor = gabor_bank(blurred)
  canny = cv2.Canny(blurred, 80, 180)
  mask = roof_mask(gray)
  contour, contours = largest_contour(mask)
  return {
      "gabor": gabor, "canny": canny, "mask": mask,
      "contour": contour, "contours": contours,
  }


def filled(contour, shape):
  m = np.zeros(shape, np.uint8)
  if contour is not None:
    cv2.drawContours(m, [contour], -1, 255, -1)
  return m


def iou(c_a, c_b, shape):
  a, b = filled(c_a, shape) > 0, filled(c_b, shape) > 0
  union = np.logical_or(a, b).sum()
  return float(np.logical_and(a, b).sum() / union) if union else 0.0


def variant_contours(img_bgr, feats):
  """R&D: найбільший контур для різних комбінацій корекції та векторизації."""
  gray, negative, _, sepia_gray = apply_color_corrections(img_bgr)
  out = {}
  out["Grayscale + поріг"] = feats["contour"]
  out["Сепія + поріг"] = largest_contour(roof_mask(sepia_gray))[0]
  # негатив: стадіон темний, тому інверсний поріг (еквівалент grayscale)
  neg = cv2.GaussianBlur(stretch_contrast(negative), (5, 5), 0)
  _, th = cv2.threshold(neg, 255 - ROOF_THRESHOLD, 255, cv2.THRESH_BINARY_INV)
  out["Негатив + інв. поріг"] = largest_contour(_clean_mask(th))[0]
  # Canny: з'єднуємо краї та беремо найбільшу область
  k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
  ce = cv2.morphologyEx(feats["canny"], cv2.MORPH_CLOSE, k, iterations=2)
  out["Canny + замикання"] = largest_contour(ce)[0]
  # Gabor: поріг Оцу по відгуку
  _, gt = cv2.threshold(
      feats["gabor"], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
  )
  out["Gabor + Оцу"] = largest_contour(_clean_mask(gt))[0]
  return out


# --------------------- 3. Порівняння (ідентифікація) -----------------------
def roi_mask(shape, contour, grow=ROI_GROW):
  m = filled(contour, shape)
  return cv2.dilate(m, np.ones((grow, grow), np.uint8))


def hu_distance(c_a, c_b):
  if c_a is None or c_b is None:
    return float("nan")
  return cv2.matchShapes(c_a, c_b, cv2.CONTOURS_MATCH_I1, 0.0)


def match_orb_roi(gray1, c1, gray2, c2, nfeatures=2000):
  """ORB лише в області стадіону + ratio-тест Лоу + RANSAC (подібність)."""
  res = {"kp1": [], "kp2": [], "good": [], "inliers": [], "n_good": 0,
         "n_inliers": 0, "scale": float("nan"), "n_kp1": 0, "n_kp2": 0}
  if c1 is None or c2 is None:
    return res
  orb = cv2.ORB_create(nfeatures=nfeatures)
  kp1, des1 = orb.detectAndCompute(gray1, roi_mask(gray1.shape, c1))
  kp2, des2 = orb.detectAndCompute(gray2, roi_mask(gray2.shape, c2))
  res.update(kp1=kp1, kp2=kp2, n_kp1=len(kp1), n_kp2=len(kp2))
  if des1 is None or des2 is None or len(kp1) < 3 or len(kp2) < 3:
    return res

  knn = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(des1, des2, k=2)
  good = [p[0] for p in knn if len(p) == 2 and p[0].distance < RATIO * p[1].distance]
  res["good"], res["n_good"] = good, len(good)
  if len(good) < 3:
    return res

  src = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
  dst = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
  M, inl = cv2.estimateAffinePartial2D(
      src, dst, method=cv2.RANSAC, ransacReprojThreshold=RANSAC_PX
  )
  if M is not None:
    res["inliers"] = [m for m, k in zip(good, inl.ravel()) if k]
    res["n_inliers"] = int(inl.sum())
    res["scale"] = float(np.hypot(M[0, 0], M[1, 0]))  # масштаб 1 -> 2
  return res


def pick_control_contour(contours, stadium):
  """Контрольний об'єкт: найбільший інший контур сцени (не стадіон)."""
  sx, sy, sw, sh = cv2.boundingRect(stadium)
  for c in contours:
    if cv2.contourArea(c) < 800:
      break
    x, y, w, h = cv2.boundingRect(c)
    overlap = not (x > sx + sw or x + w < sx or y > sy + sh or y + h < sy)
    if not overlap:
      return c
  return None


# --------------------------- Перетворення знімка ---------------------------
def rotate_expand(img, angle):
  """Поворот на полотні збільшеного розміру (без обрізання)."""
  h, w = img.shape[:2]
  M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
  cos, sin = abs(M[0, 0]), abs(M[0, 1])
  nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
  M[0, 2] += nw / 2 - w / 2
  M[1, 2] += nh / 2 - h / 2
  return cv2.warpAffine(img, M, (nw, nh))


def build_transforms():
  rng = np.random.default_rng(0)
  return [
      ("без змін", lambda im: im),
      ("поворот 30°", lambda im: rotate_expand(im, 30)),
      ("поворот 90°", lambda im: rotate_expand(im, 90)),
      ("поворот 180°", lambda im: rotate_expand(im, 180)),
      ("масштаб ×0.6", lambda im: cv2.resize(im, None, fx=0.6, fy=0.6)),
      ("яскравість -40", lambda im: cv2.convertScaleAbs(im, alpha=1, beta=-40)),
      ("контраст ×0.7", lambda im: cv2.convertScaleAbs(im, alpha=0.7, beta=0)),
      ("гама 1.6", lambda im: (255 * (im / 255.0) ** 1.6).astype(np.uint8)),
      ("розмиття 7×7", lambda im: cv2.GaussianBlur(im, (7, 7), 0)),
      ("шум σ=10", lambda im: np.clip(
          im + rng.normal(0, 10, im.shape), 0, 255).astype(np.uint8)),
  ]


def evaluate_pair(gray1, c1, img2):
  gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
  feats = extract_stadium_features(gray2)
  c2 = feats["contour"]
  hu = hu_distance(c1, c2)
  m = match_orb_roi(gray1, c1, gray2, c2)
  ok = (not np.isnan(hu)) and hu < HU_LIMIT and m["n_inliers"] >= MIN_INLIERS
  return hu, m, ok


# ------------------------------ Візуалізація -------------------------------
def pad_to_height(img, h):
  if img.shape[0] >= h:
    return img
  pad = np.full((h - img.shape[0], img.shape[1], 3), 255, np.uint8)
  return np.vstack([img, pad])


def save_rnd_figure(img1, img2, f1, f2, c1, c2, path):
  gray, neg, sepia, _ = apply_color_corrections(img1)
  rgb = lambda x: cv2.cvtColor(x, cv2.COLOR_BGR2RGB)

  def annotated(img, c):
    vis = rgb(img)
    if c is not None:
      x, y, w, h = cv2.boundingRect(c)
      cv2.drawContours(vis, [c], -1, (0, 255, 0), 3)
      cv2.rectangle(vis, (x, y), (x + w, y + h), (255, 0, 0), 2)
    return vis

  fig, axes = plt.subplots(2, 4, figsize=(16, 8))
  fig.suptitle("R&D: підготовка та векторизація (НСК «Олімпійський»)", fontsize=14)
  panels = [
      (rgb(img1), None, "1. Оригінал (Bing Maps)"),
      (gray, "gray", "2. Grayscale"),
      (neg, "gray", "3. Негатив"),
      (rgb(sepia), None, "4. Сепія (кольорова)"),
      (f1["gabor"], "gray", "5. Банк фільтрів Габора (8 напрямків)"),
      (f1["canny"], "gray", "6. Детектор Canny"),
      (annotated(img1, c1), None, "7. Векторний контур (знімок 1)"),
      (annotated(img2, c2), None, "8. Векторний контур (знімок 2)"),
  ]
  for ax, (im, cmap, title) in zip(axes.ravel(), panels):
    ax.imshow(im, cmap=cmap)
    ax.set_title(title)
    ax.axis("off")
  plt.tight_layout()
  fig.savefig(path, dpi=200)


def save_identification_figure(img1, img2, c1, c2, m, hu, path, max_lines=60):
  h = max(img1.shape[0], img2.shape[0])
  a = pad_to_height(cv2.cvtColor(img1, cv2.COLOR_BGR2RGB), h)
  b = pad_to_height(cv2.cvtColor(img2, cv2.COLOR_BGR2RGB), h)
  inl = sorted(m["inliers"], key=lambda x: x.distance)[:max_lines]
  vis = cv2.drawMatches(a, m["kp1"], b, m["kp2"], inl, None,
                        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
  plt.figure(figsize=(15, 6))
  plt.imshow(vis)
  plt.title(
      f"Ідентифікація НСК «Олімпійський»: Hu = {hu:.2e} | "
      f"ORB inliers (RANSAC) = {m['n_inliers']} із {m['n_good']}"
  )
  plt.axis("off")
  plt.tight_layout()
  plt.savefig(path, dpi=200)


def save_robustness_figure(rows, path):
  names = [r["transform"] for r in rows]
  hu = [r["hu"] if not np.isnan(r["hu"]) else np.nan for r in rows]
  inl = [r["inliers"] for r in rows]
  colors = ["tab:green" if r["ok"] else "tab:red" for r in rows]
  fig, ax = plt.subplots(1, 2, figsize=(14, 5))
  ax[0].barh(names, inl, color=colors)
  ax[0].axvline(MIN_INLIERS, color="k", ls="--", lw=1)
  ax[0].set_title("ORB inliers (RANSAC), пунктир = мінімум")
  ax[0].invert_yaxis()
  hv = [v if not np.isnan(v) else 0 for v in hu]
  ax[1].barh(names, hv, color=colors)
  ax[1].set_xscale("symlog", linthresh=1e-3)
  ax[1].axvline(HU_LIMIT, color="k", ls="--", lw=1)
  ax[1].set_title("Відстань Ху (log), пунктир = межа")
  ax[1].invert_yaxis()
  plt.tight_layout()
  fig.savefig(path, dpi=200)


def write_csv(path, rows, fields):
  with open(path, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)


# --------------------------------- Основне ---------------------------------
def run_experiment(img1_path, img2_path, output_dir="results_olympiyskiy",
                   show=True):
  os.makedirs(output_dir, exist_ok=True)
  img1, img2 = cv2.imread(img1_path), cv2.imread(img2_path)
  if img1 is None or img2 is None:
    raise FileNotFoundError(f"Не вдалося прочитати {img1_path} або {img2_path}")

  gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
  gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
  f1, f2 = extract_stadium_features(gray1), extract_stadium_features(gray2)
  c1, c2 = f1["contour"], f2["contour"]
  if c1 is None or c2 is None:
    raise RuntimeError("Контур стадіону не знайдено: перевірте ROOF_THRESHOLD")

  area1, area2 = cv2.contourArea(c1), cv2.contourArea(c2)
  hu = hu_distance(c1, c2)
  m = match_orb_roi(gray1, c1, gray2, c2)
  scale_area = float(np.sqrt(area1 / area2))
  scale_orb = 1.0 / m["scale"] if m["scale"] > 0 else float("nan")

  print("=== Етап 1. Контури ===")
  print(f"Площа контуру: знімок 1 = {area1:.0f} px, знімок 2 = {area2:.0f} px")
  print(f"Лінійний масштаб за площею: {scale_area:.3f}")
  print("=== Етап 2. Ідентифікація ===")
  print(f"Відстань Ху (стадіон vs стадіон): {hu:.3e}")
  print(f"ORB у ROI: ключових точок {m['n_kp1']} / {m['n_kp2']}, "
        f"ratio-тест: {m['n_good']}, RANSAC inliers: {m['n_inliers']}")
  print(f"Масштаб за RANSAC: {scale_orb:.3f} (за контуром: {scale_area:.3f})")

  # Негативний контроль: інший об'єкт сцени
  ctrl = pick_control_contour(f1["contours"], c1)
  control_rows = []
  if ctrl is not None:
    hu_c1 = hu_distance(c1, ctrl)
    hu_c2 = hu_distance(c2, ctrl)
    control_rows = [
        {"pair": "стадіон(1) vs стадіон(2)", "hu": hu},
        {"pair": "стадіон(1) vs інший об'єкт", "hu": hu_c1},
        {"pair": "стадіон(2) vs інший об'єкт", "hu": hu_c2},
    ]
    print("=== Негативний контроль (Hu) ===")
    for r in control_rows:
      print(f"  {r['pair']:30s} {r['hu']:.3e}")
    print(f"  Відношення контроль/стадіон: {hu_c1 / max(hu, 1e-12):.0f}×")
  else:
    print("Контрольний об'єкт не знайдено.")

  # R&D: яка комбінація дає стабільний контур стадіону
  v1, v2 = variant_contours(img1, f1), variant_contours(img2, f2)
  ref1, ref2 = c1, c2
  rnd_rows = []
  print("=== R&D: порівняння комбінацій ===")
  print(f"{'Комбінація':24s}{'IoU 1':>8s}{'IoU 2':>8s}{'Hu 1-2':>12s}")
  for name in v1:
    i1 = iou(v1[name], ref1, gray1.shape)
    i2 = iou(v2[name], ref2, gray2.shape)
    h = hu_distance(v1[name], v2[name])
    rnd_rows.append({"variant": name, "iou_1": round(i1, 3),
                     "iou_2": round(i2, 3), "hu_1_2": h})
    print(f"{name:24s}{i1:8.3f}{i2:8.3f}{h:12.3e}")
  print("(IoU рахується відносно контуру Grayscale + поріг, перевіреного візуально)")

  # Стійкість до перетворень другого знімка
  rob_rows = []
  print("=== Стійкість (знімок 2 перетворюється, знімок 1 - еталон) ===")
  print(f"{'Перетворення':18s}{'Hu':>12s}{'ratio':>7s}{'inliers':>9s}  Висновок")
  for name, fn in build_transforms():
    try:
      hu_t, mt, ok = evaluate_pair(gray1, c1, fn(img2))
    except Exception as e:  # контур не знайдено тощо
      hu_t, mt, ok = float("nan"), {"n_good": 0, "n_inliers": 0}, False
    rob_rows.append({"transform": name, "hu": hu_t, "ratio": mt["n_good"],
                     "inliers": mt["n_inliers"], "ok": ok})
    print(f"{name:18s}{hu_t:12.3e}{mt['n_good']:7d}{mt['n_inliers']:9d}  "
          f"{'впізнано' if ok else 'НЕ впізнано'}")

  # Файли
  save_rnd_figure(img1, img2, f1, f2, c1, c2,
                  os.path.join(output_dir, "rnd_olympiyskiy.png"))
  save_identification_figure(img1, img2, c1, c2, m, hu,
                             os.path.join(output_dir, "identification_olympiyskiy.png"))
  save_robustness_figure(rob_rows, os.path.join(output_dir, "robustness_olympiyskiy.png"))
  write_csv(os.path.join(output_dir, "rnd_variants.csv"), rnd_rows,
            ["variant", "iou_1", "iou_2", "hu_1_2"])
  write_csv(os.path.join(output_dir, "robustness.csv"), rob_rows,
            ["transform", "hu", "ratio", "inliers", "ok"])
  if control_rows:
    write_csv(os.path.join(output_dir, "negative_control.csv"), control_rows,
              ["pair", "hu"])
  print(f"Результати збережено в «{output_dir}»")
  if show:
    plt.show()


if __name__ == "__main__":
  ap = argparse.ArgumentParser()
  ap.add_argument("img1", nargs="?", default="olympiyskiy_1.jpg")
  ap.add_argument("img2", nargs="?", default="olympiyskiy_2.jpg")
  ap.add_argument("--out", default="results_olympiyskiy")
  ap.add_argument("--no-show", action="store_true")
  a = ap.parse_args()
  run_experiment(a.img1, a.img2, a.out, show=not a.no_show)