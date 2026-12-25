"""Compute all metrics needed for the Results section across Sets A-E."""
import json
import os
import sys
import cv2
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from qvss_utils import (
    SHARES_DIR,
    calc_metrics,
    classical_decode,
    correlation_coefficient,
    image_entropy,
    lsb_nibble_entropy,
)

for label in ('A', 'B', 'C', 'D', 'E'):
    path = os.path.join(SHARES_DIR, f'set_{label}')
    if not os.path.exists(os.path.join(path, 'G1_original.png')):
        print(f"\n=== set_{label}: SKIPPED (missing files) ===")
        continue

    print(f"\n{'=' * 60}\nIMAGE SET: set_{label} (32x32)\n{'=' * 60}")
    G1 = cv2.imread(os.path.join(path, 'G1_original.png'), cv2.IMREAD_GRAYSCALE)
    G2 = cv2.imread(os.path.join(path, 'G2_original.png'), cv2.IMREAD_GRAYSCALE)
    C1 = cv2.imread(os.path.join(path, 'C1_original.png'), cv2.IMREAD_GRAYSCALE)
    C2 = cv2.imread(os.path.join(path, 'C2_original.png'), cv2.IMREAD_GRAYSCALE)
    C3 = cv2.imread(os.path.join(path, 'C3_original.png'), cv2.IMREAD_GRAYSCALE)
    shares = {n: np.load(os.path.join(path, f'{n}.npy')) for n in ('S1', 'S2', 'S3')}
    rows, cols = G1.shape

    print("\n--- MEANINGFULNESS (Share vs Cover) ---")
    for sname, cover in (('S1', C1), ('S2', C2), ('S3', C3)):
        m = calc_metrics(cover, shares[sname])
        print(f"  {sname} vs C{sname[1]}: PSNR={m['PSNR']:.2f} dB  SSIM={m['SSIM']:.4f}")

    print("\n--- RECOVERY (F_16 ramp, 8-bit MMSE 0x08) ---")
    R1, R2 = classical_decode(shares, rows, cols, fill_mode='mmse')
    m1, m2 = calc_metrics(G1, R1), calc_metrics(G2, R2)
    print(f"  G1: PSNR={m1['PSNR']:.2f} dB  SSIM={m1['SSIM']:.4f}  MSE={m1['MSE']:.2f}")
    print(f"  G2: PSNR={m2['PSNR']:.2f} dB  SSIM={m2['SSIM']:.4f}  MSE={m2['MSE']:.2f}")

    print("\n--- MSB NIBBLE CHECK ---")
    g1_msb = int(np.sum((G1 >> 4) == (R1 >> 4)))
    g2_msb = int(np.sum((G2 >> 4) == (R2 >> 4)))
    print(f"  G1 MSB4 match: {g1_msb}/{rows*cols} ({100.0*g1_msb/(rows*cols):.1f}%)")
    print(f"  G2 MSB4 match: {g2_msb}/{rows*cols} ({100.0*g2_msb/(rows*cols):.1f}%)")

    print("\n--- ENTROPY ---")
    for name, img in (('G1', G1), ('G2', G2), ('S1', shares['S1']), ('S2', shares['S2']), ('S3', shares['S3']), ('C1', C1), ('C2', C2), ('C3', C3)):
        print(f"  {name}: {image_entropy(img):.4f} bits")

    print("\n--- CORRELATION ---")
    for name, img in (('G1', G1), ('G2', G2), ('S1', shares['S1']), ('S2', shares['S2']), ('S3', shares['S3'])):
        print(f"  {name}: H={correlation_coefficient(img, 'horizontal'):.4f}  V={correlation_coefficient(img, 'vertical'):.4f}  D={correlation_coefficient(img, 'diagonal'):.4f}")

    print("\n--- LSB-ONLY LEAKAGE AUDIT (Single Shares + Pairwise XORs) ---")
    for name, img in (
        ('S1', shares['S1']),
        ('S2', shares['S2']),
        ('S3', shares['S3']),
        ('S1^S2', np.bitwise_xor(shares['S1'], shares['S2'])),
        ('S2^S3', np.bitwise_xor(shares['S2'], shares['S3'])),
        ('S1^S3', np.bitwise_xor(shares['S1'], shares['S3'])),
    ):
        lsb_img = (img & 0x0F).astype(np.uint8)
        print(
            f"  {name:<5}: H_lsb={lsb_nibble_entropy(img):.4f} bits  "
            f"H={correlation_coefficient(lsb_img, 'horizontal'):+.4f}  "
            f"V={correlation_coefficient(lsb_img, 'vertical'):+.4f}  "
            f"D={correlation_coefficient(lsb_img, 'diagonal'):+.4f}"
        )

    meta_path = os.path.join(path, 'encoding_meta.json')
    if os.path.exists(meta_path):
        with open(meta_path, encoding='utf-8') as f:
            meta = json.load(f)
        dr = meta.get('dealer_resources', {})
        print("\n--- CIRCUIT RESOURCES (DEALER) ---")
        print(f"  Qubits: {dr.get('qubits', meta.get('total_qubits', 'N/A'))}")
        print(f"  Logical Depth/Gates: {dr.get('logical_depth', 'N/A')} / {dr.get('logical_gates', 'N/A')}")
        print(f"  Decomposed CX/1q:    {dr.get('decomposed_cx_count', 'N/A')} / {dr.get('decomposed_1q_count', 'N/A')}")
        print(f"  RSS (MB):            {dr.get('rss_before_mb', 'N/A')} -> {dr.get('rss_after_mb', 'N/A')}")
        print(f"  Shots:               {meta.get('shots', 'N/A')}")
