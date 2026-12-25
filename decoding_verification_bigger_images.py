#!/usr/bin/env python3
"""
DECODING VERIFICATION — Per-Participant Verify + F_16 Quantum Decode + Statistical Analysis
===========================================================================================
Auto-discovers Sets A, B, C, D, E in outputs/neqr_shares_eba/.
Saves:
  - outputs/neqr_recovered_bigimages/metrics_summary.csv (per-set + mean +/- std, plus zero-fill & random-fill baselines)
  - outputs/neqr_recovered_bigimages/lsb_leakage_audit.csv (single shares S1..S3 + pairwise XORs S1^S2, S2^S3, S1^S3)
  - Per-set visual pipeline, histograms, and classical tamper map figures
"""

import json
import os
import sys
import time
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

from mqt.ddsim import DDSIMProvider

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from qvss_utils import (
    RECOV_DIR,
    SHARES_DIR,
    build_decoding_circuit,
    build_participant_encode_verify_circuit,
    calc_metrics,
    classical_decode,
    classical_parity,
    compare_eba_maps,
    compare_parity_maps,
    correlation_coefficient,
    get_circuit_resource_stats,
    get_process_peak_rss_mb,
    get_process_rss_mb,
    image_entropy,
    lsb_nibble_entropy,
    parse_participant_encode_verify_results,
    parse_recovery,
)

SHARE_DIR = SHARES_DIR
OUT_DIR = RECOV_DIR
ROWS, COLS = 32, 32
SHOTS = 32768

IMAGE_SETS = [
    lbl for lbl in ('A', 'B', 'C', 'D', 'E')
    if os.path.exists(os.path.join(SHARE_DIR, f'set_{lbl}', 'S1.npy'))
]
if not IMAGE_SETS:
    raise FileNotFoundError(f"No encoded sets found in {SHARE_DIR}. Run encoding_eba_bigger_images.py first.")

provider = DDSIMProvider()
SIM_BACKEND = provider.get_backend('qasm_simulator')
os.makedirs(OUT_DIR, exist_ok=True)
print(f"[Config]  SHARE_DIR={SHARE_DIR}  ROWS={ROWS}  COLS={COLS}  SHOTS={SHOTS}  SETS={IMAGE_SETS}")


def load_set(label):
    set_dir = os.path.join(SHARE_DIR, f'set_{label}')
    shares, parity_maps, eba_maps = {}, {}, {}
    for name in ('S1', 'S2', 'S3'):
        shares[name] = np.load(os.path.join(set_dir, f'{name}.npy'))
        parity_maps[name] = np.load(os.path.join(set_dir, f'parity_map_{name}.npy'))
        eba_maps[name] = np.load(os.path.join(set_dir, f'eba_map_{name}.npy')).astype(int)
    originals = {}
    for i in range(1, 3):
        originals[f'G{i}'] = cv2.imread(os.path.join(set_dir, f'G{i}_original.png'), cv2.IMREAD_GRAYSCALE)
    for i in range(1, 4):
        originals[f'C{i}'] = cv2.imread(os.path.join(set_dir, f'C{i}_original.png'), cv2.IMREAD_GRAYSCALE)
    meta = {}
    mp = os.path.join(set_dir, 'encoding_meta.json')
    if os.path.exists(mp):
        with open(mp, encoding='utf-8') as f:
            meta = json.load(f)
    return shares, parity_maps, eba_maps, originals, meta


def run_decode_verification(shares, enc_parity, enc_eba_maps, label=''):
    print(f"\n[Per-participant decode-side verification (21q) — {label}]")
    dec_shares, dec_parity, qpa_stats, eba_stats = {}, {}, {}, {}
    for sname in ('S1', 'S2', 'S3'):
        t0 = time.time()
        qc = build_participant_encode_verify_circuit(shares[sname], ROWS, COLS)
        counts = SIM_BACKEND.run(qc, shots=SHOTS).result().get_counts()
        elapsed = time.time() - t0
        s_arr, pmap, _, qs, es = parse_participant_encode_verify_results(counts, ROWS, COLS)
        seen = int(np.sum(pmap >= 0))
        assert seen == ROWS * COLS, f"Decode verify dropped pixels in {sname}: {seen}/{ROWS*COLS}"
        dec_shares[sname] = s_arr
        dec_parity[sname] = pmap
        qpa_stats[sname] = qs
        eba_stats[sname] = es
        qa = 100.0 * qs['correct'] / max(1, qs['correct'] + qs['wrong'])
        ea = 100.0 * es['correct'] / max(1, es['correct'] + es['wrong'])
        print(f"  {sname}: q={qc.num_qubits} sim={elapsed:.2f}s QPA={qa:.2f}% GHZ-EBA={ea:.2f}%")
        assert qa == 100.0 and ea == 100.0

    qpa_cmp = compare_parity_maps(enc_parity, dec_parity, ROWS, COLS, label=label)
    eba_cmp = compare_eba_maps(enc_eba_maps, dec_shares, ROWS, COLS, label=label)
    for sname in ('S1', 'S2', 'S3'):
        assert qpa_cmp[sname]['mismatch'] == 0
        assert eba_cmp[sname]['detected'] == 0
    return dec_shares, dec_parity, qpa_stats, eba_stats, qpa_cmp, eba_cmp


def run_secret_recovery(shares, originals, label=''):
    print(f"\n[Quantum F_16 ramp decoding (50q) — {label}]")
    rss_before_mb = get_process_rss_mb()
    t0 = time.time()
    qc = build_decoding_circuit(shares, ROWS, COLS)
    build_time_s = time.time() - t0
    dec_res = get_circuit_resource_stats(qc, decompose=True)
    t1 = time.time()
    counts = SIM_BACKEND.run(qc, shots=SHOTS).result().get_counts()
    sim_time_s = time.time() - t1
    rss_after_mb = get_process_rss_mb()
    peak_rss_mb = get_process_peak_rss_mb()

    rec = parse_recovery(counts, ROWS, COLS)
    R1, R2 = rec['R1'], rec['R2']
    R1_c, R2_c = classical_decode(shares, ROWS, COLS, fill_mode='mmse')
    assert int(np.sum(R1 != R1_c)) == 0, f"Set {label} R1 quantum vs classical mismatch"
    assert int(np.sum(R2 != R2_c)) == 0, f"Set {label} R2 quantum vs classical mismatch"

    g1_msb = int(np.sum((originals['G1'] >> 4) == (R1 >> 4)))
    g2_msb = int(np.sum((originals['G2'] >> 4) == (R2 >> 4)))
    print(
        f"  q={qc.num_qubits} gates={dec_res['logical_gates']} "
        f"cx={dec_res['decomposed_cx_count']} 1q={dec_res['decomposed_1q_count']} "
        f"build={build_time_s:.2f}s sim={sim_time_s:.2f}s "
        f"RSS={rss_before_mb:.1f}->{rss_after_mb:.1f} MB (peak={peak_rss_mb:.1f} MB) "
        f"MSB4 match: G1={g1_msb}/{ROWS*COLS}, G2={g2_msb}/{ROWS*COLS}"
    )
    assert g1_msb == ROWS * COLS and g2_msb == ROWS * COLS

    dec_meta = {
        'label': label,
        'rows': ROWS,
        'cols': COLS,
        'shots': SHOTS,
        **dec_res,
        'build_time_s': build_time_s,
        'sim_time_s': sim_time_s,
        'rss_before_mb': rss_before_mb,
        'rss_after_mb': rss_after_mb,
        'peak_rss_mb': peak_rss_mb,
        'msb4_match_G1': g1_msb,
        'msb4_match_G2': g2_msb,
    }
    return R1, R2, dec_meta


def statistical_analysis(originals, shares, R1, R2, label=''):
    print(f"\n[Statistical analysis — {label}]")
    G1_orig, G2_orig = originals['G1'], originals['G2']
    metrics_rows = []

    for sname, cname in (('S1', 'C1'), ('S2', 'C2'), ('S3', 'C3')):
        m = calc_metrics(originals[cname], shares[sname])
        m.update({'image': f'{sname}_vs_{cname}', 'label': label})
        metrics_rows.append(m)
        print(f"  {sname} vs {cname}: PSNR={m['PSNR']:.4f} dB  SSIM={m['SSIM']:.6f}  MSE={m['MSE']:.4f}")

    # MMSE midpoint (0x08) recovery + zero-fill (0x00) + random low-nibble fill baselines
    R1_zero, R2_zero = classical_decode(shares, ROWS, COLS, fill_mode='zero')
    R1_rand, R2_rand = classical_decode(shares, ROWS, COLS, fill_mode='random', seed=2026)

    for img_tag, orig, rec in (
        ('G1 (8-bit MMSE)', G1_orig, R1),
        ('G2 (8-bit MMSE)', G2_orig, R2),
        ('G1 (zero-fill 0x00)', G1_orig, R1_zero),
        ('G2 (zero-fill 0x00)', G2_orig, R2_zero),
        ('G1 (random-fill seed=2026)', G1_orig, R1_rand),
        ('G2 (random-fill seed=2026)', G2_orig, R2_rand),
    ):
        m = calc_metrics(orig, rec)
        m.update({'image': img_tag, 'label': label})
        metrics_rows.append(m)
        print(f"  {img_tag:<26}: PSNR={m['PSNR']:.4f} dB  SSIM={m['SSIM']:.6f}  MSE={m['MSE']:.4f}")

    # LSB-only leakage audit: single shares + pairwise XORs
    print("\n  LSB-only leakage audit (img & 0x0F, max entropy = 4.0 bits):")
    lsb_items = [
        ('G1', G1_orig, 'secret'),
        ('G2', G2_orig, 'secret'),
        ('S1', shares['S1'], 'single_share'),
        ('S2', shares['S2'], 'single_share'),
        ('S3', shares['S3'], 'single_share'),
        ('S1^S2', np.bitwise_xor(shares['S1'], shares['S2']), 'pairwise_xor'),
        ('S2^S3', np.bitwise_xor(shares['S2'], shares['S3']), 'pairwise_xor'),
        ('S1^S3', np.bitwise_xor(shares['S1'], shares['S3']), 'pairwise_xor'),
    ]
    lsb_rows = []
    for lname, limg, category in lsb_items:
        lsb_img = (limg & 0x0F).astype(np.uint8)
        lent = lsb_nibble_entropy(limg)
        lh = correlation_coefficient(lsb_img, 'horizontal')
        lv = correlation_coefficient(lsb_img, 'vertical')
        ld = correlation_coefficient(lsb_img, 'diagonal')
        lsb_rows.append({
            'label': label,
            'category': category,
            'image': lname,
            'lsb_entropy': lent,
            'H': lh,
            'V': lv,
            'D': ld,
        })
        print(f"    {lname:<6} ({category:<12}): H_lsb={lent:.4f}  H={lh:+.4f}  V={lv:+.4f}  D={ld:+.4f}")

    return pd.DataFrame(metrics_rows), pd.DataFrame(lsb_rows)


def upscale(img, factor=8):
    from PIL import Image
    return np.array(Image.fromarray(img.astype(np.uint8)).resize(
        (img.shape[1] * factor, img.shape[0] * factor), Image.NEAREST
    ))


def plot_visual_pipeline(originals, shares, R1, R2, label='', out_dir=OUT_DIR):
    DISP = 192
    fig = plt.figure(figsize=(14, 11), facecolor='white')
    gs = gridspec.GridSpec(3, 6, figure=fig, hspace=0.42, wspace=0.06,
                           left=0.02, right=0.98, top=0.96, bottom=0.07)

    def place(row, col, span, img, xlabel, subtitle='', border=False):
        ax = fig.add_subplot(gs[row, col:col + span])
        ax.imshow(upscale(img, max(1, DISP // img.shape[0])), cmap='gray', vmin=0, vmax=255)
        ax.set_xlabel(xlabel, color='black', fontsize=11, fontstyle='italic', labelpad=4)
        ax.xaxis.set_label_position('bottom')
        ax.axis('off')
        if subtitle:
            ax.set_title(subtitle, color='#444', fontsize=8.5, pad=3)
        if border:
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor('black')
                sp.set_linewidth(1)

    C1, G1, G2 = originals['C1'], originals['G1'], originals['G2']
    place(0, 0, 2, C1, '(a) Cover $C_1$', f'Entropy={image_entropy(C1):.3f} bits')
    place(0, 2, 2, G1, '(b) Secret $G_1$', f'Entropy={image_entropy(G1):.3f} bits', border=True)
    place(0, 4, 2, G2, '(c) Secret $G_2$', f'Entropy={image_entropy(G2):.3f} bits', border=True)
    place(1, 0, 2, shares['S1'], '(d) Share $S_1$', f'Entropy={image_entropy(shares["S1"]):.3f} bits')
    place(1, 2, 2, shares['S2'], '(e) Share $S_2$', f'Entropy={image_entropy(shares["S2"]):.3f} bits')
    place(1, 4, 2, shares['S3'], '(f) Share $S_3$', f'Entropy={image_entropy(shares["S3"]):.3f} bits')
    m1, m2 = calc_metrics(G1, R1), calc_metrics(G2, R2)
    place(2, 1, 2, R1, '(g) Recovered $R_1$', f'PSNR={m1["PSNR"]:.2f} dB  SSIM={m1["SSIM"]:.4f}', border=True)
    place(2, 3, 2, R2, '(h) Recovered $R_2$', f'PSNR={m2["PSNR"]:.2f} dB  SSIM={m2["SSIM"]:.4f}', border=True)

    fig.text(
        0.5, 0.025,
        '(a)-(c) Inputs; (d)-(f) Meaningful shares (cover MSB4 + random-pad F_16 ramp LSB4); '
        '(g)-(h) 8-bit MMSE midpoint recovery (exact MSB4, 0x08 LSB4; >=30.07 dB floor).',
        ha='center', fontsize=9, color='black', style='italic',
    )
    out = os.path.join(out_dir, f'visual_pipeline_{label}.png')
    plt.savefig(out, dpi=220, bbox_inches='tight', facecolor='white')
    plt.close()


def plot_histograms(originals, shares, label='', out_dir=OUT_DIR):
    BG, TEXT, BORDER = '#161b22', '#e6edf3', '#30363d'
    GOLD, BLUE = '#ffd600', '#4fc3f7'
    imgs = [originals['G1'], originals['G2'], shares['S1'], shares['S2'], shares['S3']]
    names = ['Secret $G_1$', 'Secret $G_2$', 'Share $S_1$', 'Share $S_2$', 'Share $S_3$']
    hcols = [GOLD, GOLD, BLUE, BLUE, BLUE]

    fig, axes = plt.subplots(2, 5, figsize=(22, 8))
    fig.patch.set_facecolor(BG)
    for col, (img, name, hc) in enumerate(zip(imgs, names, hcols)):
        ai = axes[0, col]
        ai.imshow(upscale(img), cmap='gray', vmin=0, vmax=255)
        for sp in ai.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor(hc)
            sp.set_linewidth(2)
        ai.set_title(name, color=hc, fontsize=10, fontweight='bold')
        ai.axis('off')
        ah = axes[1, col]
        ah.set_facecolor(BG)
        ah.tick_params(colors=TEXT, labelsize=8)
        for sp in ah.spines.values():
            sp.set_color(BORDER)
        hist, bins = np.histogram(img, bins=32, range=(0, 255))
        ah.bar(bins[:-1], hist, width=8, color=hc, alpha=0.85)
        ah.set_title(f'H={image_entropy(img):.3f} bits', color=TEXT, fontsize=10, fontweight='bold')
        ah.set_xlabel('Pixel value', color=TEXT, fontsize=8)
        ah.grid(color=BORDER, linestyle='--', alpha=0.4)
    fig.suptitle(f'Pixel Distribution — Secrets vs Shares [{label}] (F_16 Ramp + Pad K)',
                 color=TEXT, fontsize=12, fontweight='bold')
    plt.tight_layout(pad=1.0)
    plt.savefig(os.path.join(out_dir, f'histograms_{label}.png'), dpi=180, bbox_inches='tight', facecolor=BG)
    plt.close()


def plot_qpa_eba_tamper(shares, enc_parity, enc_eba_maps, label='', out_dir=OUT_DIR):
    tc = LinearSegmentedColormap.from_list('tc', ['#0d1117', '#ff1744'])
    TEXT = '#e6edf3'

    rng = np.random.default_rng(42)
    t_shares = {k: v.copy() for k, v in shares.items()}
    mask = rng.random((ROWS, COLS)) < 0.30
    t_shares['S1'][mask] ^= 0xFF

    tamp_parity = {s: np.vectorize(classical_parity)(t_shares[s]).astype(int) for s in ('S1', 'S2', 'S3')}
    tamp_msb7 = {s: ((t_shares[s] >> 7) & 1).astype(int) for s in ('S1', 'S2', 'S3')}

    fig, axes = plt.subplots(4, 3, figsize=(14, 18))
    fig.patch.set_facecolor('#0d1117')
    row_titles = [
        'Untampered share',
        '30% tampered S1',
        'QPA parity diff map',
        'Classical MSB-7 Diff Map (EBA tag proxy)',
    ]

    for col, sname in enumerate(('S1', 'S2', 'S3')):
        axes[0, col].imshow(upscale(shares[sname]), cmap='gray', vmin=0, vmax=255)
        axes[0, col].set_title(f'{sname} (clean)', color=TEXT, fontsize=10, fontweight='bold')
        axes[0, col].axis('off')

        axes[1, col].imshow(upscale(t_shares[sname]), cmap='gray', vmin=0, vmax=255)
        axes[1, col].set_title(f'{sname} ({"TAMPERED" if sname == "S1" else "clean"})',
                               color='#ff1744' if sname == 'S1' else TEXT, fontsize=10, fontweight='bold')
        axes[1, col].axis('off')

        enc_p = np.array(enc_parity[sname])
        det_qpa = np.where(enc_p >= 0, (enc_p != tamp_parity[sname]).astype(np.uint8), 0)
        n_det = int(det_qpa.sum())
        axes[2, col].imshow(upscale(det_qpa * 255), cmap=tc, vmin=0, vmax=255)
        axes[2, col].set_title(f'QPA: {n_det} px flagged', color='#ff1744' if n_det > 0 else '#00e676', fontsize=9, fontweight='bold')
        axes[2, col].axis('off')

        det_msb = (enc_eba_maps[sname] != tamp_msb7[sname]).astype(np.uint8)
        n_msb = int(det_msb.sum())
        axes[3, col].imshow(upscale(det_msb * 255), cmap=tc, vmin=0, vmax=255)
        axes[3, col].set_title(f'Classical MSB-7 Diff Map (EBA tag proxy): {n_msb} px',
                               color='#ff1744' if n_msb > 0 else '#00e676', fontsize=8.5, fontweight='bold')
        axes[3, col].axis('off')

    for ax in axes.flat:
        ax.set_facecolor('#161b22')
    for row_idx, rtitle in enumerate(row_titles):
        axes[row_idx, 0].set_ylabel(rtitle, color='#ffd600', fontsize=9.5, fontweight='bold', labelpad=8)

    fig.suptitle(
        f'Classical Tamper Map Demonstration [{label}] — 30% Full-Byte (XOR 0xFF) on S1\n'
        f'Even-parity flip evades QPA (0 px); Classical MSB-7 Diff Map (EBA tag proxy) flags 100%',
        color=TEXT, fontsize=12, fontweight='bold', y=0.985,
    )
    plt.tight_layout(pad=0.6, rect=[0, 0, 1, 0.94])
    plt.savefig(os.path.join(out_dir, f'tamper_detection_{label}.png'), dpi=180, bbox_inches='tight', facecolor='#0d1117')
    plt.close()


def main():
    print("=" * 70)
    print("QVSS DECODING VERIFICATION & STATISTICAL ANALYSIS (SETS A-E)")
    print("=" * 70)
    all_metrics, all_lsb, all_dec_meta = [], [], {}
    for label in IMAGE_SETS:
        print(f"\n{'=' * 60}\n  IMAGE SET: {label}\n{'=' * 60}")
        shares, parity_maps, eba_maps, originals, _ = load_set(label)
        run_decode_verification(shares, parity_maps, eba_maps, label=f'{label}_clean')
        R1, R2, dec_meta = run_secret_recovery(shares, originals, label=label)
        mdf, ldf = statistical_analysis(originals, shares, R1, R2, label=label)
        all_metrics.append(mdf)
        all_lsb.append(ldf)
        all_dec_meta[label] = dec_meta

        set_out = os.path.join(OUT_DIR, f'set_{label}')
        os.makedirs(set_out, exist_ok=True)
        with open(os.path.join(set_out, 'decoding_meta.json'), 'w', encoding='utf-8') as f:
            json.dump(dec_meta, f, indent=2)
        plot_visual_pipeline(originals, shares, R1, R2, label=label, out_dir=set_out)
        plot_histograms(originals, shares, label=label, out_dir=set_out)
        plot_qpa_eba_tamper(shares, parity_maps, eba_maps, label=label, out_dir=set_out)
        np.save(os.path.join(set_out, 'R1.npy'), R1)
        np.save(os.path.join(set_out, 'R2.npy'), R2)
        cv2.imwrite(os.path.join(set_out, 'G1_recovered.png'), R1)
        cv2.imwrite(os.path.join(set_out, 'G2_recovered.png'), R2)

    # Save consolidated 50-qubit decoding resources summary
    dec_summary_path = os.path.join(OUT_DIR, 'decoding_resources_summary.json')
    with open(dec_summary_path, 'w', encoding='utf-8') as f:
        json.dump(all_dec_meta, f, indent=2)
    print(f"\nDecoding resources summary saved -> {dec_summary_path}")

    # Save LSB leakage audit
    lsb_all = pd.concat(all_lsb, ignore_index=True)
    lsb_path = os.path.join(OUT_DIR, 'lsb_leakage_audit.csv')
    lsb_all.to_csv(lsb_path, index=False)
    print(f"\nLSB leakage audit saved -> {lsb_path}")
    print(lsb_all.to_string(index=False))

    # Save metrics summary (BOTH per-set rows AND AGG mean +/- std rows!)
    metrics_all = pd.concat(all_metrics, ignore_index=True)
    agg = metrics_all.groupby('image', sort=False).agg(
        PSNR_mean=('PSNR', lambda x: x[x != float('inf')].mean()),
        PSNR_std=('PSNR', lambda x: x[x != float('inf')].std()),
        SSIM_mean=('SSIM', 'mean'),
        SSIM_std=('SSIM', 'std'),
        SSIM_global_mean=('SSIM_global', 'mean'),
        SSIM_global_std=('SSIM_global', 'std'),
        MSE_mean=('MSE', 'mean'),
        MSE_std=('MSE', 'std'),
        px_mismatch_mean=('px_mismatch', 'mean'),
    ).reset_index()
    agg['label'] = 'AGG_MEAN_STD'

    # Unified CSV containing per-set rows + aggregate summary rows
    per_set = metrics_all[['label', 'image', 'PSNR', 'SSIM', 'SSIM_global', 'MSE', 'px_mismatch']].copy()
    per_set = per_set.rename(columns={
        'PSNR': 'PSNR_mean', 'SSIM': 'SSIM_mean',
        'SSIM_global': 'SSIM_global_mean', 'MSE': 'MSE_mean',
        'px_mismatch': 'px_mismatch_mean',
    })
    for sc in ('PSNR_std', 'SSIM_std', 'SSIM_global_std', 'MSE_std'):
        per_set[sc] = np.nan
    cols = ['label', 'image', 'PSNR_mean', 'PSNR_std', 'SSIM_mean', 'SSIM_std',
            'SSIM_global_mean', 'SSIM_global_std', 'MSE_mean', 'MSE_std', 'px_mismatch_mean']
    summary_df = pd.concat([per_set[cols], agg[cols]], ignore_index=True)
    summary_path = os.path.join(OUT_DIR, 'metrics_summary.csv')
    summary_df.to_csv(summary_path, index=False)

    print("\n" + "=" * 70)
    print(f"AGGREGATE METRICS SUMMARY ({len(IMAGE_SETS)} sets: {', '.join(IMAGE_SETS)})")
    print("=" * 70)
    print(agg[['image', 'PSNR_mean', 'PSNR_std', 'SSIM_mean', 'SSIM_std', 'MSE_mean']].to_string(index=False))
    print(f"Metrics summary saved -> {summary_path}")
    print("\nDONE. Run decoding_verification_robustness_bigger_images.py next.")


if __name__ == '__main__':
    main()
