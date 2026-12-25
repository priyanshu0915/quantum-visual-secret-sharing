"""
Compute PSNR/SSIM between FULL 8-bit original secrets and MMSE midpoint (0x08)
recovered images across all 5 image sets (A, B, C, D, E).
"""
import os
import sys
import cv2
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from qvss_utils import (
    SHARES_DIR as _SHARES_ROOT,
    calc_metrics,
    classical_decode,
)

print("=" * 70)
print("PSNR COMPARISON: Full 8-bit Original vs F_16 Ramp MMSE (0x08) Recovered")
print("=" * 70)

g1_psnrs, g2_psnrs = [], []
for label in ('A', 'B', 'C', 'D', 'E'):
    sdir = os.path.join(_SHARES_ROOT, f'set_{label}')
    if not os.path.exists(os.path.join(sdir, 'S1.npy')):
        print(f"  [SKIP] set_{label} missing")
        continue

    G1 = cv2.imread(os.path.join(sdir, 'G1_original.png'), cv2.IMREAD_GRAYSCALE)
    G2 = cv2.imread(os.path.join(sdir, 'G2_original.png'), cv2.IMREAD_GRAYSCALE)
    shares = {n: np.load(os.path.join(sdir, f'{n}.npy')) for n in ('S1', 'S2', 'S3')}
    rows, cols = G1.shape

    R1, R2 = classical_decode(shares, rows, cols, fill_mode='mmse')
    m1_full = calc_metrics(G1, R1)
    m2_full = calc_metrics(G2, R2)
    m1_msb = calc_metrics(((G1 >> 4) << 4).astype(np.uint8), ((R1 >> 4) << 4).astype(np.uint8))
    m2_msb = calc_metrics(((G2 >> 4) << 4).astype(np.uint8), ((R2 >> 4) << 4).astype(np.uint8))

    g1_psnrs.append(m1_full['PSNR'])
    g2_psnrs.append(m2_full['PSNR'])

    print(f"\n── Set {label} ({rows}x{cols}) ──")
    p1_msb = '+inf' if m1_msb['PSNR'] == float('inf') else f"{m1_msb['PSNR']:.4f}"
    p2_msb = '+inf' if m2_msb['PSNR'] == float('inf') else f"{m2_msb['PSNR']:.4f}"
    print(f"  G1 MSB4: PSNR={p1_msb} dB  px_mm={m1_msb['px_mismatch']}")
    print(f"  G2 MSB4: PSNR={p2_msb} dB  px_mm={m2_msb['px_mismatch']}")
    print(f"  G1 8-bit MMSE: PSNR={m1_full['PSNR']:.4f} dB  SSIM={m1_full['SSIM']:.6f}  MSE={m1_full['MSE']:.4f}")
    print(f"  G2 8-bit MMSE: PSNR={m2_full['PSNR']:.4f} dB  SSIM={m2_full['SSIM']:.6f}  MSE={m2_full['MSE']:.4f}")
    assert m1_msb['px_mismatch'] == 0 and m2_msb['px_mismatch'] == 0
    assert m1_full['PSNR'] >= 30.07 and m2_full['PSNR'] >= 30.07

if g1_psnrs:
    print("\n" + "-" * 70)
    print(f"Across {len(g1_psnrs)} sets:")
    print(f"  G1 MMSE PSNR: mean={np.mean(g1_psnrs):.4f} dB, std={np.std(g1_psnrs, ddof=1) if len(g1_psnrs)>1 else 0.0:.4f} dB, min={np.min(g1_psnrs):.4f} dB")
    print(f"  G2 MMSE PSNR: mean={np.mean(g2_psnrs):.4f} dB, std={np.std(g2_psnrs, ddof=1) if len(g2_psnrs)>1 else 0.0:.4f} dB, min={np.min(g2_psnrs):.4f} dB")

th_mse = sum((x - 8) ** 2 for x in range(16)) / 16.0
print(f"  Theoretical uniform MMSE MSE={th_mse:.2f}, PSNR={10*np.log10(255**2/th_mse):.2f} dB")
print(f"  Worst-case MMSE PSNR floor (MSE=64.00)={10*np.log10(255**2/64.0):.2f} dB")
print("=" * 70)
print("DONE")
