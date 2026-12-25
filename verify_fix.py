"""Verify refactored F_16 ramp classical_decode across all 5 image sets (A-E)."""
import os
import sys
import cv2
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from qvss_utils import SHARES_DIR, calc_metrics, classical_decode

print("REFACTORED qvss_utils.py VERIFICATION (F_16 ramp, Sets A-E):")
for label in ('A', 'B', 'C', 'D', 'E'):
    sdir = os.path.join(SHARES_DIR, f'set_{label}')
    if not os.path.exists(os.path.join(sdir, 'S1.npy')):
        raise FileNotFoundError(f"Missing encoded set_{label} at {sdir}")
    G1 = cv2.imread(os.path.join(sdir, 'G1_original.png'), cv2.IMREAD_GRAYSCALE)
    G2 = cv2.imread(os.path.join(sdir, 'G2_original.png'), cv2.IMREAD_GRAYSCALE)
    shares = {n: np.load(os.path.join(sdir, f'{n}.npy')) for n in ('S1', 'S2', 'S3')}
    rows, cols = G1.shape
    R1, R2 = classical_decode(shares, rows, cols, fill_mode='mmse')

    m1, m2 = calc_metrics(G1, R1), calc_metrics(G2, R2)
    g1_mm = int(np.sum((G1 >> 4) != (R1 >> 4)))
    g2_mm = int(np.sum((G2 >> 4) != (R2 >> 4)))
    print(
        f"  set_{label}: G1 PSNR={m1['PSNR']:.4f} dB (MSB_mm={g1_mm})  "
        f"G2 PSNR={m2['PSNR']:.4f} dB (MSB_mm={g2_mm})"
    )
    assert g1_mm == 0 and g2_mm == 0
    assert m1['PSNR'] >= 30.07 and m2['PSNR'] >= 30.07

print("ALL 5 SETS VERIFIED PASS.")
