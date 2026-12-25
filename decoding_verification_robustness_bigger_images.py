#!/usr/bin/env python3
"""
ROBUSTNESS STUDY — F_16 Ramp Tamper Sweep, Spatial Occlusion & Security Matrix
===============================================================================
  1. Classical tamper sweep on set_A: 5 levels x 5 modes x 3 targets + 1 baseline = 76 conditions.
  2. Spatial occlusion test: block_25pct & strip_25pct on S1_only, S3_only, all (6 conditions).
  3. Consolidated security_detection_matrix.csv combining classical 30%, 8x8 coherent quantum
     (all 15 attacks incl. pauli_z_pair_0_1, eve_silent_z_pair, eve_silent_7bit_parity, true joint MI),
     wire permutation, BB84 decoy, and 32x32 benchmark results.
"""

import json
import os
import sys
import time
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from qvss_utils import (
    ROBUST_DIR,
    SHARES_DIR,
    SMOKE_DIR,
    apply_occlusion,
    apply_tampering,
    calc_metrics,
    classical_decode,
    classical_parity,
)

SHARE_DIR = SHARES_DIR
OUT_DIR = ROBUST_DIR
ROWS, COLS = 32, 32
IMAGE_SET_LABEL = 'A'

TAMPER_PERCENTAGES = [0, 10, 20, 30, 50, 70]
TAMPER_MODES = ['msb', 'lsb', 'random', 'full', 'even_bits_0_6']
SHARE_TARGETS = ['S1_only', 'S3_only', 'all']
OCCLUSION_MODES = ['block_25pct', 'strip_25pct']

os.makedirs(OUT_DIR, exist_ok=True)
n_conditions = (len(TAMPER_PERCENTAGES) - 1) * len(TAMPER_MODES) * len(SHARE_TARGETS) + 1
print(f"[Config]  ROWS={ROWS}  COLS={COLS}  SHARE_DIR={SHARE_DIR}")
print(f"  Sweep: {len(TAMPER_PERCENTAGES)-1} nonzero levels x {len(TAMPER_MODES)} modes x {len(SHARE_TARGETS)} targets + 1 baseline = {n_conditions} conditions")

set_dir = os.path.join(SHARE_DIR, f'set_{IMAGE_SET_LABEL}')
shares = {n: np.load(os.path.join(set_dir, f'{n}.npy')) for n in ('S1', 'S2', 'S3')}
parity_maps = {n: np.load(os.path.join(set_dir, f'parity_map_{n}.npy')) for n in ('S1', 'S2', 'S3')}
eba_maps = {n: np.load(os.path.join(set_dir, f'eba_map_{n}.npy')).astype(int) for n in ('S1', 'S2', 'S3')}
G1_ref = cv2.imread(os.path.join(set_dir, 'G1_original.png'), cv2.IMREAD_GRAYSCALE)
G2_ref = cv2.imread(os.path.join(set_dir, 'G2_original.png'), cv2.IMREAD_GRAYSCALE)


def qpa_detect(original_parity, tampered_shares):
    results = {}
    for sname in ('S1', 'S2', 'S3'):
        enc_p = np.array(original_parity[sname])
        dec_p = np.vectorize(classical_parity)(tampered_shares[sname]).astype(int)
        valid = enc_p >= 0
        det = valid & (enc_p != dec_p)
        results[sname] = {
            'detected': int(det.sum()),
            'total': int(valid.sum()),
            'det_pct': 100.0 * det.sum() / max(1, valid.sum()),
            'tamper_map': det.astype(np.uint8),
        }
    return results


def msb7_diff_detect(original_eba_maps, tampered_shares):
    """Classical MSB-7 diff map (EBA tag proxy)."""
    results = {}
    for sname in ('S1', 'S2', 'S3'):
        enc_msb = original_eba_maps[sname]
        dec_msb = ((tampered_shares[sname] >> 7) & 1).astype(int)
        changed = (enc_msb != dec_msb).astype(np.uint8)
        results[sname] = {
            'detected': int(changed.sum()),
            'total': ROWS * COLS,
            'det_pct': 100.0 * changed.sum() / (ROWS * COLS),
            'change_map': changed,
        }
    return results


def recall_pct(detected, actual):
    return 100.0 * detected / actual if actual > 0 else np.nan


# ── 1. Tamper Sweep (76 conditions) ──────────────────────────────────
print("\n" + "=" * 70)
print("ROBUSTNESS SWEEP (F_16 RAMP DECODER)")
print("=" * 70)
rows_list = []
t_start = time.time()
baseline_recorded = False

for mode in TAMPER_MODES:
    for target in SHARE_TARGETS:
        for pct in TAMPER_PERCENTAGES:
            if pct == 0:
                if baseline_recorded:
                    continue
                baseline_recorded = True
                t_shares = shares
                t_masks = {k: np.zeros((ROWS, COLS), bool) for k in ('S1', 'S2', 'S3')}
            else:
                t_shares, t_masks = apply_tampering(shares, pct, mode, target, ROWS, COLS, seed=42)

            R1t, R2t = classical_decode(t_shares, ROWS, COLS)
            m1 = calc_metrics(G1_ref, R1t)
            m2 = calc_metrics(G2_ref, R2t)
            qpa_res = qpa_detect(parity_maps, t_shares)
            eba_res = msb7_diff_detect(eba_maps, t_shares)
            actual = {k: int(t_masks[k].sum()) for k in ('S1', 'S2', 'S3')}

            row = {
                'tamper_pct': pct,
                'tamper_mode': mode if pct > 0 else 'none',
                'share_target': target if pct > 0 else 'none',
                'G1_PSNR': m1['PSNR'], 'G1_SSIM': m1['SSIM'], 'G1_MSE': m1['MSE'], 'G1_px_mm': m1['px_mismatch'],
                'G2_PSNR': m2['PSNR'], 'G2_SSIM': m2['SSIM'], 'G2_MSE': m2['MSE'], 'G2_px_mm': m2['px_mismatch'],
                'S1_qpa_det_pct': qpa_res['S1']['det_pct'],
                'S2_qpa_det_pct': qpa_res['S2']['det_pct'],
                'S3_qpa_det_pct': qpa_res['S3']['det_pct'],
                'S1_qpa_recall_pct': recall_pct(qpa_res['S1']['detected'], actual['S1']),
                'S2_qpa_recall_pct': recall_pct(qpa_res['S2']['detected'], actual['S2']),
                'S3_qpa_recall_pct': recall_pct(qpa_res['S3']['detected'], actual['S3']),
                'S1_qpa_detected': qpa_res['S1']['detected'],
                'S2_qpa_detected': qpa_res['S2']['detected'],
                'S3_qpa_detected': qpa_res['S3']['detected'],
                'S1_eba_det_pct': eba_res['S1']['det_pct'],
                'S2_eba_det_pct': eba_res['S2']['det_pct'],
                'S3_eba_det_pct': eba_res['S3']['det_pct'],
                'S1_eba_recall_pct': recall_pct(eba_res['S1']['detected'], actual['S1']),
                'S2_eba_recall_pct': recall_pct(eba_res['S2']['detected'], actual['S2']),
                'S3_eba_recall_pct': recall_pct(eba_res['S3']['detected'], actual['S3']),
                'S1_eba_detected': eba_res['S1']['detected'],
                'S2_eba_detected': eba_res['S2']['detected'],
                'S3_eba_detected': eba_res['S3']['detected'],
                'S1_actual_tampered': actual['S1'],
                'S2_actual_tampered': actual['S2'],
                'S3_actual_tampered': actual['S3'],
            }
            rows_list.append(row)
            if pct > 0:
                print(
                    f"  {mode:<13} {target:<8} {pct:3d}%  G1={m1['PSNR']:5.2f}  G2={m2['PSNR']:5.2f}  "
                    f"QPA_S1={row['S1_qpa_recall_pct'] if not np.isnan(row['S1_qpa_recall_pct']) else -1:5.1f}%  "
                    f"MSB7_S1={row['S1_eba_recall_pct'] if not np.isnan(row['S1_eba_recall_pct']) else -1:5.1f}%"
                )

df = pd.DataFrame(rows_list)
assert len(df) == 76, f"Expected 76 conditions, got {len(df)}"
csv_path = os.path.join(OUT_DIR, 'robustness_results.csv')
df.to_csv(csv_path, index=False)
print(f"\nSweep done in {time.time() - t_start:.1f}s ({len(df)} conditions) -> {csv_path}")

# ── Plots 1–4 ────────────────────────────────────────────────────────
BG, PANEL, TEXT, GRID = '#0d1117', '#161b22', '#e6edf3', '#30363d'
MODE_COLS = {'msb': '#4fc3f7', 'lsb': '#00e676', 'random': '#ffd600', 'full': '#ff1744', 'even_bits_0_6': '#b388ff'}
MODE_LABELS = {'msb': 'MSB-only', 'lsb': 'LSB-only', 'random': 'Random bit', 'full': 'Full byte', 'even_bits_0_6': 'Even bits 0-1 (0x03)'}
LS = {'S1_only': '-', 'S3_only': '--', 'all': ':'}
MARK = {'S1_only': 'o', 'S3_only': 's', 'all': '^'}


def sax(ax, title):
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=TEXT, labelsize=9)
    for sp in ax.spines.values():
        sp.set_color(GRID)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(color=GRID, linestyle='--', alpha=0.5)
    ax.set_title(title, color=TEXT, fontsize=11, fontweight='bold')


# Plot 1: PSNR degradation
fig, axes = plt.subplots(len(TAMPER_MODES), 2, figsize=(16, 4 * len(TAMPER_MODES)))
fig.patch.set_facecolor(BG)
for r_i, mode in enumerate(TAMPER_MODES):
    for c_i, secret in enumerate(('G1', 'G2')):
        ax = axes[r_i, c_i]
        sax(ax, f'{secret} PSNR — {MODE_LABELS[mode]}')
        for target in SHARE_TARGETS:
            sub = df[(df['tamper_mode'] == mode) & (df['share_target'] == target) & (df['tamper_pct'] > 0)].sort_values('tamper_pct')
            ax.plot(sub['tamper_pct'], [min(v, 45) for v in sub[f'{secret}_PSNR']],
                    color=MODE_COLS[mode], linestyle=LS[target], marker=MARK[target], linewidth=2, markersize=7, label=target)
        ax.set_xlabel('Tampering (%)', color=TEXT)
        ax.set_ylabel('PSNR (dB)', color=TEXT)
        ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=8)
fig.suptitle('PSNR Degradation vs Tampering Percentage (F_16 Ramp Decoder)', color=TEXT, fontsize=13, fontweight='bold')
plt.tight_layout(pad=1.5)
plt.savefig(os.path.join(OUT_DIR, 'psnr_degradation.png'), dpi=180, bbox_inches='tight', facecolor=BG)
plt.close()

# Plot 2: QPA recall
fig, axes = plt.subplots(len(TAMPER_MODES), 3, figsize=(18, 4 * len(TAMPER_MODES)))
fig.patch.set_facecolor(BG)
for r_i, mode in enumerate(TAMPER_MODES):
    for c_i, sname in enumerate(('S1', 'S2', 'S3')):
        ax = axes[r_i, c_i]
        sax(ax, f'QPA {sname} — {MODE_LABELS[mode]}')
        for target in SHARE_TARGETS:
            sub = df[(df['tamper_mode'] == mode) & (df['share_target'] == target) & (df['tamper_pct'] > 0)].sort_values('tamper_pct')
            ax.plot(sub['tamper_pct'], sub[f'{sname}_qpa_recall_pct'],
                    color=MODE_COLS[mode], linestyle=LS[target], marker=MARK[target], linewidth=2, markersize=7, label=target)
        ax.axhline(95, color='#ffd600', linestyle=':', linewidth=1.5, label='95% threshold')
        ax.set_ylim(-4, 108)
        ax.set_xlabel('Tampering (%)', color=TEXT)
        ax.set_ylabel('Recall (%)', color=TEXT)
        ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=8)
fig.suptitle('QPA Pixel-Precise Tamper Recall (% of Tampered Pixels)', color=TEXT, fontsize=13, fontweight='bold')
plt.tight_layout(pad=1.5)
plt.savefig(os.path.join(OUT_DIR, 'qpa_detection_rate.png'), dpi=180, bbox_inches='tight', facecolor=BG)
plt.close()

# Plot 3: Classical MSB-7 Diff Map recall
fig, axes = plt.subplots(len(TAMPER_MODES), 3, figsize=(18, 4 * len(TAMPER_MODES)))
fig.patch.set_facecolor(BG)
for r_i, mode in enumerate(TAMPER_MODES):
    for c_i, sname in enumerate(('S1', 'S2', 'S3')):
        ax = axes[r_i, c_i]
        sax(ax, f'MSB-7 Diff {sname} — {MODE_LABELS[mode]}')
        for target in SHARE_TARGETS:
            sub = df[(df['tamper_mode'] == mode) & (df['share_target'] == target) & (df['tamper_pct'] > 0)].sort_values('tamper_pct')
            ax.plot(sub['tamper_pct'], sub[f'{sname}_eba_recall_pct'],
                    color=MODE_COLS[mode], linestyle=LS[target], marker=MARK[target], linewidth=2, markersize=7, label=target)
        ax.set_ylim(-4, 108)
        ax.set_xlabel('Tampering (%)', color=TEXT)
        ax.set_ylabel('Recall (%)', color=TEXT)
        ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=8)
fig.suptitle('Classical MSB-7 Diff Map Recall (EBA Tag Proxy, % of Tampered Pixels)', color=TEXT, fontsize=13, fontweight='bold')
plt.tight_layout(pad=1.5)
plt.savefig(os.path.join(OUT_DIR, 'eba_detection_rate.png'), dpi=180, bbox_inches='tight', facecolor=BG)
plt.close()

# Plot 4: Coupled G1/G2 Sensitivity Under F_16 Ramp (LSB4 vs MSB4 Tampering)
fig, axes = plt.subplots(2, len(TAMPER_MODES), figsize=(5 * len(TAMPER_MODES), 10))
fig.patch.set_facecolor(BG)
for c_i, mode in enumerate(TAMPER_MODES):
    for r_i, secret in enumerate(('G1', 'G2')):
        ax = axes[r_i, c_i]
        sax(ax, f'{secret} — {MODE_LABELS[mode]}')
        for target in SHARE_TARGETS:
            sub = df[(df['tamper_mode'] == mode) & (df['share_target'] == target) & (df['tamper_pct'] > 0)].sort_values('tamper_pct')
            ax.plot(sub['tamper_pct'], [min(v, 45) for v in sub[f'{secret}_PSNR']],
                    color=MODE_COLS[mode], linestyle=LS[target], marker=MARK[target], linewidth=2.2, markersize=8, label=target)
        ax.set_xlabel('Tampering (%)', color=TEXT)
        ax.set_ylabel('PSNR (dB)', color=TEXT)
        ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT, fontsize=8)
fig.suptitle(
    'Coupled G1/G2 Sensitivity Under F_16 Ramp (LSB4 vs MSB4 Tampering)\n'
    'S3_only LSB tampering degrades both G1 and G2; MSB-only leaves both G1 and G2 unchanged',
    color=TEXT, fontsize=13, fontweight='bold',
)
plt.tight_layout(pad=1.5)
plt.savefig(os.path.join(OUT_DIR, 'g1_g2_asymmetry.png'), dpi=180, bbox_inches='tight', facecolor=BG)
plt.close()

# ── 2. Spatial Occlusion Test ────────────────────────────────────────
print("\n" + "=" * 70)
print("SPATIAL OCCLUSION TEST (block_25pct & strip_25pct)")
print("=" * 70)
occ_rows = []
vis_samples = {}
for omode in OCCLUSION_MODES:
    for target in SHARE_TARGETS:
        occ_shares, occ_masks = apply_occlusion(shares, omode, target, ROWS, COLS)
        r1o, r2o = classical_decode(occ_shares, ROWS, COLS)
        m1o = calc_metrics(G1_ref, r1o)
        m2o = calc_metrics(G2_ref, r2o)
        qpa_o = qpa_detect(parity_maps, occ_shares)
        msb_o = msb7_diff_detect(eba_maps, occ_shares)
        rec_row = {
            'occlusion_mode': omode,
            'share_target': target,
            'G1_PSNR': round(m1o['PSNR'], 4),
            'G1_SSIM': round(m1o['SSIM'], 6),
            'G2_PSNR': round(m2o['PSNR'], 4),
            'G2_SSIM': round(m2o['SSIM'], 6),
        }
        for sname in ('S1', 'S2', 'S3'):
            act = int(occ_masks[sname].sum())
            rec_row[f'{sname}_occluded_px'] = act
            rec_row[f'{sname}_qpa_recall_pct'] = round(recall_pct(qpa_o[sname]['detected'], act), 2) if act > 0 else 0.0
            rec_row[f'{sname}_msb7_diff_recall_pct'] = round(recall_pct(msb_o[sname]['detected'], act), 2) if act > 0 else 0.0
            rec_row[f'{sname}_combined_recall_pct'] = round(
                recall_pct(int(np.sum((qpa_o[sname]['tamper_map'] | msb_o[sname]['change_map']) & occ_masks[sname])), act), 2
            ) if act > 0 else 0.0
        occ_rows.append(rec_row)
        print(
            f"  {omode:<12} {target:<8} G1={m1o['PSNR']:5.2f} dB  G2={m2o['PSNR']:5.2f} dB  "
            f"S1_qpa_rec={rec_row['S1_qpa_recall_pct']:5.1f}%  S1_msb7_rec={rec_row['S1_msb7_diff_recall_pct']:5.1f}%"
        )
        if target == 'S1_only':
            vis_samples[omode] = (occ_shares['S1'], r1o, r2o, qpa_o['S1']['tamper_map'], msb_o['S1']['change_map'])

occ_df = pd.DataFrame(occ_rows)
occ_path = os.path.join(OUT_DIR, 'occlusion_results.csv')
occ_df.to_csv(occ_path, index=False)
print(f"Occlusion results saved -> {occ_path}")

# Visual occlusion figure
tc = LinearSegmentedColormap.from_list('tc', ['#0d1117', '#ff1744'])
fig, axes = plt.subplots(2, 5, figsize=(18, 7.5))
fig.patch.set_facecolor(BG)
for r_i, omode in enumerate(OCCLUSION_MODES):
    s1_occ, r1o, r2o, qmap, mmap = vis_samples[omode]
    panels = [
        (s1_occ, f'S1 ({omode})', 'gray'),
        (r1o, f'Recovered G1 ({calc_metrics(G1_ref, r1o)["PSNR"]:.2f} dB)', 'gray'),
        (r2o, f'Recovered G2 ({calc_metrics(G2_ref, r2o)["PSNR"]:.2f} dB)', 'gray'),
        (qmap * 255, f'QPA Map ({int(qmap.sum())} px)', tc),
        (mmap * 255, f'MSB-7 Diff Map ({int(mmap.sum())} px)', tc),
    ]
    for c_i, (arr, title, cmap) in enumerate(panels):
        axes[r_i, c_i].imshow(arr, cmap=cmap, vmin=0, vmax=255, interpolation='nearest')
        axes[r_i, c_i].set_title(title, color=TEXT, fontsize=9.5, fontweight='bold')
        axes[r_i, c_i].axis('off')
fig.suptitle('Spatial Occlusion Test on S1 (25% Zeroed Block & Strip) — Recovery & Localization Maps',
             color=TEXT, fontsize=12.5, fontweight='bold')
plt.tight_layout(pad=1.0)
plt.savefig(os.path.join(OUT_DIR, 'occlusion_localization.png'), dpi=180, bbox_inches='tight', facecolor=BG)
plt.close()

# ── 3. Consolidated Security Detection Matrix ────────────────────────
matrix_rows = []
sub_cl = df[(df['tamper_pct'] == 30) & (df['share_target'] == 'S1_only')]
for mode in TAMPER_MODES:
    m_row = sub_cl[sub_cl['tamper_mode'] == mode]
    if len(m_row) == 0:
        continue
    r = m_row.iloc[0]
    q_rec = float(r['S1_qpa_recall_pct'])
    e_rec = float(r['S1_eba_recall_pct'])
    matrix_rows.append({
        'domain': 'classical_30pct_S1_32x32',
        'mode': mode,
        'QPA_recall_pct': round(q_rec, 2),
        'EBA_anc_pct': np.nan,
        'EBA_tag_pct': np.nan,
        'EBA_recall_pct': round(e_rec, 2),
        'det_pct': np.nan,
        'qber_pct': np.nan,
        'Combined_detectable': bool((q_rec > 0.0) or (e_rec > 0.0)),
        'G1_PSNR': round(float(r['G1_PSNR']), 2),
        'G2_PSNR': round(float(r['G2_PSNR']), 2),
        'Eve_MI_bits': np.nan,
        'Eve_match_pct': np.nan,
        'Eve_xor_or_7bit_match_pct': np.nan,
    })

smoke_json = os.path.join(SMOKE_DIR, 'smoke_test_8x8_report.json')
if os.path.exists(smoke_json):
    with open(smoke_json, encoding='utf-8') as f:
        srep = json.load(f)

    coh = srep.get('coherent_ghz_eba_8x8', {}) or {}
    for atk, rec in coh.items():
        syn = rec['syndrome']
        eve = rec.get('eve_stats')
        extra_match = np.nan
        if eve:
            if 'eve_7bit_exact_match_pct' in eve:
                extra_match = round(float(eve['eve_7bit_exact_match_pct']), 2)
            elif 'eve_xor_match_pct' in eve:
                extra_match = round(float(eve['eve_xor_match_pct']), 2)
        matrix_rows.append({
            'domain': 'coherent_quantum_8x8_S1',
            'mode': atk,
            'QPA_recall_pct': round(float(syn['qpa_flag_pct']), 2),
            'EBA_anc_pct': round(float(syn['eba_anc_flag_pct']), 2),
            'EBA_tag_pct': round(float(syn['eba_tag_flag_pct']), 2),
            'EBA_recall_pct': round(float(syn['eba_any_flag_pct']), 2),
            'det_pct': np.nan,
            'qber_pct': np.nan,
            'Combined_detectable': bool(syn['combined_flag_pct'] > 0.0),
            'G1_PSNR': np.nan,
            'G2_PSNR': np.nan,
            'Eve_MI_bits': round(float(eve['eve_mutual_info_bits']), 6) if eve else np.nan,
            'Eve_match_pct': round(float(eve['eve_match_pct']), 2) if eve else np.nan,
            'Eve_xor_or_7bit_match_pct': extra_match,
        })

    wperm = srep.get('wire_perm_8x8_S1') or {}
    for wname in ('clean_permuted', 'even_bits_0_6_hit', 'even_bits_0_6_miss'):
        if wname in wperm:
            syn = wperm[wname]['syndrome']
            matrix_rows.append({
                'domain': 'wire_perm_8x8_S1',
                'mode': wname,
                'QPA_recall_pct': round(float(syn['qpa_flag_pct']), 2),
                'EBA_anc_pct': round(float(syn['eba_anc_flag_pct']), 2),
                'EBA_tag_pct': round(float(syn['eba_tag_flag_pct']), 2),
                'EBA_recall_pct': round(float(syn['eba_any_flag_pct']), 2),
                'det_pct': np.nan,
                'qber_pct': np.nan,
                'Combined_detectable': bool(syn['combined_flag_pct'] > 0.0),
                'G1_PSNR': np.nan,
                'G2_PSNR': np.nan,
                'Eve_MI_bits': np.nan,
                'Eve_match_pct': np.nan,
                'Eve_xor_or_7bit_match_pct': np.nan,
            })

    bb84 = srep.get('bb84_decoy') or {}
    for L_key in ('L32', 'L64'):
        for atk, rec in (bb84.get(L_key) or {}).items():
            matrix_rows.append({
                'domain': f'bb84_decoy_{L_key}',
                'mode': atk,
                'QPA_recall_pct': np.nan,
                'EBA_anc_pct': np.nan,
                'EBA_tag_pct': np.nan,
                'EBA_recall_pct': np.nan,
                'det_pct': round(float(rec['det_pct']), 2),
                'qber_pct': round(float(rec['qber_pct']), 2),
                'Combined_detectable': bool(rec['det_pct'] > 0.0),
                'G1_PSNR': np.nan,
                'G2_PSNR': np.nan,
                'Eve_MI_bits': np.nan,
                'Eve_match_pct': np.nan,
                'Eve_xor_or_7bit_match_pct': np.nan,
            })

    b32 = srep.get('benchmark_32x32') or {}
    for atk, rec in b32.items():
        syn = rec['syndrome']
        eve = rec.get('eve_stats')
        extra_match = np.nan
        if eve:
            if 'eve_7bit_exact_match_pct' in eve:
                extra_match = round(float(eve['eve_7bit_exact_match_pct']), 2)
            elif 'eve_xor_match_pct' in eve:
                extra_match = round(float(eve['eve_xor_match_pct']), 2)
        matrix_rows.append({
            'domain': 'coherent_quantum_32x32_S1',
            'mode': atk,
            'QPA_recall_pct': round(float(syn['qpa_flag_pct']), 2),
            'EBA_anc_pct': round(float(syn['eba_anc_flag_pct']), 2),
            'EBA_tag_pct': round(float(syn['eba_tag_flag_pct']), 2),
            'EBA_recall_pct': round(float(syn['eba_any_flag_pct']), 2),
            'det_pct': np.nan,
            'qber_pct': np.nan,
            'Combined_detectable': bool(syn['combined_flag_pct'] > 0.0),
            'G1_PSNR': np.nan,
            'G2_PSNR': np.nan,
            'Eve_MI_bits': round(float(eve['eve_mutual_info_bits']), 6) if eve else np.nan,
            'Eve_match_pct': round(float(eve['eve_match_pct']), 2) if eve else np.nan,
            'Eve_xor_or_7bit_match_pct': extra_match,
        })

matrix_df = pd.DataFrame(matrix_rows)
matrix_path = os.path.join(OUT_DIR, 'security_detection_matrix.csv')
matrix_df.to_csv(matrix_path, index=False)
print("\n" + "=" * 70)
print("CONSOLIDATED SECURITY DETECTION MATRIX")
print("=" * 70)
print(matrix_df.to_string(index=False))
print(f"\nAll robustness outputs saved to {OUT_DIR}/")
print("DONE.")
