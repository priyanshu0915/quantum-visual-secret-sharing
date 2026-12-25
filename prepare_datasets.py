#!/usr/bin/env python3
"""
prepare_datasets.py
===================
Populates 5 unique grayscale image sets (A, B, C, D, E) strictly inside
qvss_sanity_check/datasets/ without modifying any files outside qvss_sanity_check/.
Saves full provenance (source path, SHA-256, dimensions, type) to
qvss_sanity_check/outputs/dataset_manifest.json.

Sets A, B, C use existing real TIFF/TIFF images (cover_3_C.tif is a byte-for-byte
duplicate of cover_2.tif and is replaced with cover_4.tif so all 18 unique real
images are distinct). Because scikit-image is not installed in this offline venv,
Sets D (2 slots) and E (5 slots) use deterministic seeded uint8 grayscale test
patterns generated reproducibly (explicitly flagged in dataset_manifest.json).
No Lena image is used anywhere.
"""

import hashlib
import json
import os
import sys
import cv2
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from qvss_utils import DATASETS_DIR, OUTPUTS_ROOT, PROJECT_ROOT

os.makedirs(DATASETS_DIR, exist_ok=True)
os.makedirs(OUTPUTS_ROOT, exist_ok=True)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _make_synthetic(kind, size=256, seed=2026):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size].astype(np.float64)
    yn = y / float(size - 1)
    xn = x / float(size - 1)

    if kind == "checkerboard_grad":
        cb = (((y // 16).astype(int) + (x // 16).astype(int)) % 2).astype(np.float64)
        img = 30.0 + 140.0 * cb + 65.0 * (0.6 * xn + 0.4 * yn)
    elif kind == "concentric_rings":
        r = np.sqrt((xn - 0.5) ** 2 + (yn - 0.5) ** 2)
        img = 127.5 + 115.0 * np.cos(2.0 * np.pi * 10.0 * r)
    elif kind == "fbm_cloud":
        acc = np.zeros((size, size), dtype=np.float64)
        for sigma, weight in ((2.0, 0.15), (6.0, 0.25), (16.0, 0.35), (36.0, 0.55)):
            n = rng.standard_normal((size, size))
            acc += weight * cv2.GaussianBlur(n, (0, 0), sigma)
        acc = (acc - acc.min()) / max(acc.max() - acc.min(), 1e-9)
        img = 10.0 + 235.0 * acc
    elif kind == "bars_diag":
        u = 0.7 * xn + 0.7 * yn
        wave = 0.5 + 0.5 * np.sin(2.0 * np.pi * 8.0 * u)
        ramp = 0.35 * xn + 0.25 * (1.0 - yn)
        img = 15.0 + 170.0 * wave + 65.0 * ramp
    elif kind == "gaussian_blobs":
        img = 25.0 + 40.0 * yn
        for _ in range(14):
            cx, cy = rng.uniform(0.1, 0.9, 2)
            sx, sy = rng.uniform(0.06, 0.18, 2)
            amp = rng.uniform(70.0, 180.0)
            img += amp * np.exp(-(((xn - cx) / sx) ** 2 + ((yn - cy) / sy) ** 2))
        img = (img - img.min()) / max(img.max() - img.min(), 1e-9) * 240.0 + 8.0
    elif kind == "brick_grid":
        row_h, brick_w, mortar = 24, 48, 3
        row_idx = (y // row_h).astype(int)
        x_off = (x + (row_idx % 2) * (brick_w // 2)) % brick_w
        y_off = y % row_h
        is_mortar = (x_off < mortar) | (y_off < mortar)
        tex = rng.normal(0.0, 18.0, (size, size))
        tex = cv2.GaussianBlur(tex, (5, 5), 1.0)
        brick_tone = 120.0 + 60.0 * np.sin(row_idx * 1.7 + (x // brick_w) * 0.9)
        img = np.where(is_mortar, 45.0, brick_tone) + tex
    elif kind == "zone_plate":
        r2 = (xn - 0.5) ** 2 + (yn - 0.5) ** 2
        img = 127.5 + 115.0 * np.cos(2.0 * np.pi * 24.0 * r2)
    else:
        raise ValueError(f"Unknown synthetic pattern: {kind}")

    # Add deterministic micro-texture so even flat regions have natural LSB variation
    img = img + rng.normal(0.0, 1.5, (size, size))
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


def main():
    try:
        import skimage  # noqa: F401
        skimage_avail = True
    except ImportError:
        skimage_avail = False

    # Map each set slot to ('file', src_path) or ('synth', pattern_name, seed)
    spec = {
        "A": {
            "secret_1": ("file", os.path.join(PROJECT_ROOT, "secret_1.tif")),
            "secret_2": ("file", os.path.join(PROJECT_ROOT, "secret_2.tif")),
            "cover_1":  ("file", os.path.join(PROJECT_ROOT, "cover_1.tif")),
            "cover_2":  ("file", os.path.join(PROJECT_ROOT, "cover_2.tif")),
            "cover_3":  ("file", os.path.join(PROJECT_ROOT, "cover_3.tif")),
        },
        "B": {
            "secret_1": ("file", os.path.join(SCRIPT_DIR, "secret_1_B.tiff")),
            "secret_2": ("file", os.path.join(SCRIPT_DIR, "secret_2_B.tiff")),
            "cover_1":  ("file", os.path.join(SCRIPT_DIR, "cover_1_B.tiff")),
            "cover_2":  ("file", os.path.join(SCRIPT_DIR, "cover_2_B.tiff")),
            "cover_3":  ("file", os.path.join(SCRIPT_DIR, "cover_3_B.tiff")),
        },
        "C": {
            "secret_1": ("file", os.path.join(SCRIPT_DIR, "secret_1_C.tiff")),
            "secret_2": ("file", os.path.join(SCRIPT_DIR, "secret_2_C.tiff")),
            "cover_1":  ("file", os.path.join(SCRIPT_DIR, "cover_1_C.tiff")),
            "cover_2":  ("file", os.path.join(SCRIPT_DIR, "cover_2_C.tiff")),
            # cover_3_C.tif duplicates cover_2.tif (sha256 ff48b11d255d); use cover_4.tif
            "cover_3":  ("file", os.path.join(PROJECT_ROOT, "cover_4.tif")),
        },
        "D": {
            "secret_1": ("file", os.path.join(PROJECT_ROOT, "secret_3.tif")),
            "secret_2": ("file", os.path.join(PROJECT_ROOT, "secret_4.tif")),
            "cover_1":  ("file", os.path.join(PROJECT_ROOT, "cover_5.tif")),
            "cover_2":  ("synth", "checkerboard_grad", 20261),
            "cover_3":  ("synth", "concentric_rings", 20262),
        },
        "E": {
            "secret_1": ("synth", "fbm_cloud", 20263),
            "secret_2": ("synth", "bars_diag", 20264),
            "cover_1":  ("synth", "gaussian_blobs", 20265),
            "cover_2":  ("synth", "brick_grid", 20266),
            "cover_3":  ("synth", "zone_plate", 20267),
        },
    }

    manifest = {
        "skimage_available": skimage_avail,
        "lena_used": False,
        "note": (
            "Sets A, B, C use 15 distinct local grayscale TIFF/TIFF images "
            "(cover_3_C.tif skipped as byte-for-byte duplicate of cover_2.tif). "
            "Set D combines the remaining 3 unique local TIFFs with 2 deterministic "
            "synthetic grayscale patterns; Set E uses 5 deterministic synthetic "
            "grayscale patterns because scikit-image is absent from this offline venv."
        ),
        "sets": {},
    }

    seen_src_hashes = {}
    for label, roles in spec.items():
        sdir = os.path.join(DATASETS_DIR, f"set_{label}")
        os.makedirs(sdir, exist_ok=True)
        manifest["sets"][label] = {}
        print(f"\n[Set {label}] -> {sdir}")
        for role, entry in roles.items():
            dst_path = os.path.join(sdir, f"{role}.png")
            if entry[0] == "file":
                src_path = entry[1]
                if not os.path.exists(src_path):
                    raise FileNotFoundError(f"Missing source image: {src_path}")
                img = cv2.imread(src_path, cv2.IMREAD_GRAYSCALE)
                if img is None:
                    raise RuntimeError(f"Failed to read grayscale image: {src_path}")
                src_sha = sha256_file(src_path)
                if src_sha in seen_src_hashes:
                    raise RuntimeError(
                        f"Duplicate source image detected: {src_path} matches {seen_src_hashes[src_sha]}"
                    )
                seen_src_hashes[src_sha] = f"set_{label}/{role}"
                cv2.imwrite(dst_path, img)
                rec = {
                    "kind": "local_tiff",
                    "source_path": src_path,
                    "source_sha256": src_sha,
                    "saved_png": dst_path,
                    "saved_sha256": sha256_file(dst_path),
                    "shape": list(img.shape),
                    "dtype": str(img.dtype),
                    "mean": round(float(img.mean()), 3),
                    "std": round(float(img.std()), 3),
                }
            else:
                _, pat_name, seed = entry
                img = _make_synthetic(pat_name, size=256, seed=seed)
                cv2.imwrite(dst_path, img)
                rec = {
                    "kind": "synthetic_deterministic",
                    "pattern": pat_name,
                    "seed": seed,
                    "saved_png": dst_path,
                    "saved_sha256": sha256_file(dst_path),
                    "shape": list(img.shape),
                    "dtype": str(img.dtype),
                    "mean": round(float(img.mean()), 3),
                    "std": round(float(img.std()), 3),
                }
            manifest["sets"][label][role] = rec
            print(
                f"  {role:8s}: {rec['kind']:23s} shape={str(rec['shape']):12s} "
                f"sha={rec['saved_sha256'][:12]} mean={rec['mean']:5.1f} std={rec['std']:5.1f}"
            )

    out_path = os.path.join(OUTPUTS_ROOT, "dataset_manifest.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nSaved dataset manifest -> {out_path}")
    print(f"Unique real TIFFs staged: {len(seen_src_hashes)} (0 duplicates across all 25 slots)")


if __name__ == "__main__":
    main()
