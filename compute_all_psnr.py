"""
Complete PSNR analysis — F_16 ramp + MMSE midpoint (0x08) vs zero-fill & random-fill baselines.
Evaluated on set_A through set_E (32x32).
"""
import os
import sys
import cv2
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from qvss_utils import (
    RECOV_DIR as _RECOV_ROOT,
    SHARES_DIR as _SHARES_ROOT,
    calc_metrics as _calc_metrics,
    classical_decode,
)


def fmt_psnr(p):
    return '+inf' if p == float('inf') else f"{p:.4f}"


print("=" * 75)
print("COMPLETE PSNR ANALYSIS — F_16 RAMP + RANDOM PAD K")
print("=" * 75)

for label in ('A', 'B', 'C', 'D', 'E'):
    sdir = os.path.join(_SHARES_ROOT, f'set_{label}')
    if not os.path.exists(os.path.join(sdir, 'S1.npy')):
        print(f"\n[SKIP] set_{label} missing")
        continue

    G1 = cv2.imread(os.path.join(sdir, 'G1_original.png'), cv2.IMREAD_GRAYSCALE)
    G2 = cv2.imread(os.path.join(sdir, 'G2_original.png'), cv2.IMREAD_GRAYSCALE)
    C1 = cv2.imread(os.path.join(sdir, 'C1_original.png'), cv2.IMREAD_GRAYSCALE)
    C2 = cv2.imread(os.path.join(sdir, 'C2_original.png'), cv2.IMREAD_GRAYSCALE)
    C3 = cv2.imread(os.path.join(sdir, 'C3_original.png'), cv2.IMREAD_GRAYSCALE)
    shares = {n: np.load(os.path.join(sdir, f'{n}.npy')) for n in ('S1', 'S2', 'S3')}
    rows, cols = G1.shape

    print(f"\n--- SET {label} ({rows}x{cols}) ---")
    print("  [Share vs Cover Meaningfulness]")
    for sname, cover, cname in (('S1', C1, 'C1'), ('S2', C2, 'C2'), ('S3', C3, 'C3')):
        m = _calc_metrics(cover, shares[sname])
        msb_ok = int(np.sum((shares[sname] >> 4) == (cover >> 4)))
        print(
            f"    {sname} vs {cname}: PSNR={fmt_psnr(m['PSNR'])} dB  "
            f"SSIM={m['SSIM']:.6f}  MSE={m['MSE']:.4f}  MSB4={msb_ok}/{shares[sname].size}"
        )

    R1_mmse, R2_mmse = classical_decode(shares, rows, cols, fill_mode='mmse')
    R1_zero, R2_zero = classical_decode(shares, rows, cols, fill_mode='zero')
    R1_rand, R2_rand = classical_decode(shares, rows, cols, fill_mode='random', seed=2026)

    print("  [Recovered Secret vs Original Secret — 8-bit Comparison]")
    for mode_tag, r1, r2 in (
        ('MMSE (0x08)', R1_mmse, R2_mmse),
        ('Zero-fill (0x00)', R1_zero, R2_zero),
        ('Random-fill (seed=2026)', R1_rand, R2_rand),
    ):
        for gname, orig, rec in (('G1', G1, r1), ('G2', G2, r2)):
            m = _calc_metrics(orig, rec)
            print(f"    {gname} [{mode_tag:<23}]: PSNR={fmt_psnr(m['PSNR'])} dB  SSIM={m['SSIM']:.6f}  MSE={m['MSE']:.4f}")

    print("  [MSB4-only Comparison (lossless upper nibble)]")
    for gname, orig, rec in (('G1', G1, R1_mmse), ('G2', G2, R2_mmse)):
        m = _calc_metrics(((orig >> 4) << 4).astype(np.uint8), ((rec >> 4) << 4).astype(np.uint8))
        print(f"    {gname} MSB4: PSNR={fmt_psnr(m['PSNR'])} dB  MSE={m['MSE']:.4f}")

# Theoretical references
diffs = [(a - b) ** 2 for a in range(16) for b in range(16)]
th_share_mse = float(np.mean(diffs))
th_share_psnr = 10.0 * np.log10(255.0 ** 2 / th_share_mse)
th_mmse_mse = sum((x - 8) ** 2 for x in range(16)) / 16.0
th_mmse_psnr = 10.0 * np.log10(255.0 ** 2 / th_mmse_mse)
mmse_floor = 10.0 * np.log10(255.0 ** 2 / 64.0)

print("\n" + "=" * 75)
print("THEORETICAL REFERENCE BOUNDS")
print("=" * 75)
print(f"  Share vs Cover (uniform LSB4 diff): MSE={th_share_mse:.2f}, PSNR={th_share_psnr:.2f} dB")
print(f"  MMSE 0x08 midpoint (uniform LSB4) : MSE={th_mmse_mse:.2f}, PSNR={th_mmse_psnr:.2f} dB")
print(f"  MMSE 0x08 worst-case floor (err=8): MSE=64.00, PSNR={mmse_floor:.2f} dB")
print("=" * 75)
print("DONE")
