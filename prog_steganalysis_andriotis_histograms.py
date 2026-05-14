import math
import os
import re
from pathlib import Path

import cv2
import jpegio as jio
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ============================================================
# НАСТРОЙКИ
# ============================================================

COVER_IMAGES = [
    "gray_q75_airplane.jpg",
    "gray_q75_baboon.jpg",
    "gray_q75_boat.jpg",
    "gray_q75_house.jpg",
    "gray_q75_lena.jpg",
    "gray_q75_peppers.jpg",
    "gray_q75_sailboat.jpg",
]

STEGO_PATTERN = "stego_*.jpg"

JPEG_QUALITY = 75
THRESHOLD_DIGIT_2 = 3.00

DCT_HIST_MIN = -10
DCT_HIST_MAX = 10

OUT_DIR = "steganalysis_results"


def first_digit(value):
    value = abs(int(value))

    if value == 0:
        return None

    while value >= 10:
        value //= 10

    return value


def get_ac_coefficients(jpeg_path):
    jpeg = jio.read(str(jpeg_path))
    coeffs = jpeg.coef_arrays[0].copy().astype(np.int32)

    values = []
    h, w = coeffs.shape

    for y in range(h):
        for x in range(w):
            if y % 8 == 0 and x % 8 == 0:
                continue

            values.append(int(coeffs[y, x]))

    return np.array(values, dtype=np.int32)


def benford_result(jpeg_path):
    coeffs = get_ac_coefficients(jpeg_path)

    counts = {d: 0 for d in range(1, 10)}
    total = 0

    for c in coeffs:
        d = first_digit(c)

        if d is None:
            continue

        counts[d] += 1
        total += 1

    observed = {}
    expected = {}
    deviation = {}

    for d in range(1, 10):
        expected[d] = math.log10(1 + 1 / d)

        if total == 0:
            observed[d] = 0.0
        else:
            observed[d] = counts[d] / total

        deviation[d] = abs(observed[d] - expected[d]) * 100.0

    return observed, expected, deviation, total


def short_cover_name(path):
    name = Path(path).name
    name = name.replace("gray_q75_", "")
    name = name.replace(".jpg", "")
    return name


def stego_info(path):
    name = Path(path).name
    m = re.match(r"stego_(.+?)_(.+?)_(\d+)_run(\d+)\.jpg$", name)

    if m:
        return m.group(1), m.group(2), int(m.group(3)), int(m.group(4))

    return "unknown", "unknown", -1, -1


def find_cover(stego_path, covers):
    method, image, payload, run_id = stego_info(stego_path)

    if image in covers:
        return covers[image]

    name = Path(stego_path).name

    for key in covers:
        if key in name:
            return covers[key]

    return None


def save_pixel_hist(cover_path, stego_path, out_path):
    cover_img = cv2.imread(str(cover_path), cv2.IMREAD_GRAYSCALE)
    stego_img = cv2.imread(str(stego_path), cv2.IMREAD_GRAYSCALE)

    cover_hist = cv2.calcHist([cover_img], [0], None, [256], [0, 256]).ravel()
    stego_hist = cv2.calcHist([stego_img], [0], None, [256], [0, 256]).ravel()

    plt.figure(figsize=(10, 5))
    plt.plot(np.arange(256), cover_hist, label="cover")
    plt.plot(np.arange(256), stego_hist, label="stego", linestyle="--")
    plt.title("Гистограмма пикселей")
    plt.xlabel("Значение пикселя")
    plt.ylabel("Количество")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def save_dct_hist(cover_path, stego_path, out_path):
    cover_coeffs = get_ac_coefficients(cover_path)
    stego_coeffs = get_ac_coefficients(stego_path)

    bins = np.arange(DCT_HIST_MIN, DCT_HIST_MAX + 2) - 0.5
    x = np.arange(DCT_HIST_MIN, DCT_HIST_MAX + 1)

    cover_hist, _ = np.histogram(cover_coeffs, bins=bins)
    stego_hist, _ = np.histogram(stego_coeffs, bins=bins)

    plt.figure(figsize=(10, 5))
    plt.plot(x, cover_hist, marker="o", label="cover")
    plt.plot(x, stego_hist, marker="o", label="stego", linestyle="--")
    plt.title("Гистограмма квантованных AC DCT-коэффициентов")
    plt.xlabel("Значение коэффициента")
    plt.ylabel("Количество")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def save_benford_plot(cover_observed, stego_observed, expected, out_path):
    digits = list(range(1, 10))

    plt.figure(figsize=(10, 5))
    plt.plot(digits, [expected[d] * 100 for d in digits], marker="o", label="Benford")
    plt.plot(digits, [cover_observed[d] * 100 for d in digits], marker="o", label="cover")
    plt.plot(digits, [stego_observed[d] * 100 for d in digits], marker="o", linestyle="--", label="stego")
    plt.title("Первые значащие цифры DCT-коэффициентов")
    plt.xlabel("Первая значащая цифра")
    plt.ylabel("Доля, %")
    plt.xticks(digits)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    covers = {}

    for path in COVER_IMAGES:
        if Path(path).exists():
            covers[short_cover_name(path)] = Path(path)

    rows = []

    for stego_path in sorted(Path(".").glob(STEGO_PATTERN)):
        cover_path = find_cover(stego_path, covers)

        if cover_path is None:
            print("Cover not found for:", stego_path)
            continue

        method, image, payload, run_id = stego_info(stego_path)

        cover_obs, expected, cover_dev, cover_total = benford_result(cover_path)
        stego_obs, expected, stego_dev, stego_total = benford_result(stego_path)

        suspicious = stego_dev[2] > THRESHOLD_DIGIT_2

        safe_name = Path(stego_path).stem

        pixel_hist_file = os.path.join(OUT_DIR, f"hist_pixels_{safe_name}.png")
        dct_hist_file = os.path.join(OUT_DIR, f"hist_dct_{safe_name}.png")
        benford_file = os.path.join(OUT_DIR, f"benford_{safe_name}.png")

        save_pixel_hist(cover_path, stego_path, pixel_hist_file)
        save_dct_hist(cover_path, stego_path, dct_hist_file)
        save_benford_plot(cover_obs, stego_obs, expected, benford_file)

        rows.append({
            "method": method,
            "image": image,
            "payload_bits": payload,
            "run_id": run_id,
            "cover_dev_digit2": cover_dev[2],
            "stego_dev_digit2": stego_dev[2],
            "delta_dev_digit2": stego_dev[2] - cover_dev[2],
            "threshold_digit2": THRESHOLD_DIGIT_2,
            "suspicious": suspicious,
            "pixel_hist_file": pixel_hist_file,
            "dct_hist_file": dct_hist_file,
            "benford_plot_file": benford_file,
        })

        print(
            method,
            image,
            payload,
            "cover dev2 =", f"{cover_dev[2]:.3f}",
            "stego dev2 =", f"{stego_dev[2]:.3f}",
            "suspicious =", suspicious
        )

    df = pd.DataFrame(rows)
    detailed_csv = os.path.join(OUT_DIR, "andriotis_benford_detailed.csv")
    df.to_csv(detailed_csv, index=False)

    if len(df) > 0:
        mean_df = df.groupby(["method", "image", "payload_bits"], as_index=False).agg(
            mean_cover_dev_digit2=("cover_dev_digit2", "mean"),
            mean_stego_dev_digit2=("stego_dev_digit2", "mean"),
            mean_delta_dev_digit2=("delta_dev_digit2", "mean"),
            suspicious_rate=("suspicious", "mean"),
        )

        mean_csv = os.path.join(OUT_DIR, "andriotis_benford_mean.csv")
        mean_df.to_csv(mean_csv, index=False)

        print()
        print("=== MEAN BENFORD RESULTS ===")
        print(mean_df.to_string(index=False))
        print()
        print("Saved:", mean_csv)

    print("Saved:", detailed_csv)
    print("Plots saved to:", OUT_DIR)


if __name__ == "__main__":
    main()
