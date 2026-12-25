#!/usr/bin/env python3
"""
ENCODING — NEQR + 4-bit Random Pad K + F_16 Ramp (Dealer) + Per-Participant QPA/GHZ-EBA
======================================================================================
Separated architecture at 32x32 (SHOTS=32768) across 5 image sets (A, B, C, D, E):
  1. Dealer Share Generation (78 qubits): NEQR(G1,G2,C1,C2,C3,K) + F_16 ramp (42 CNOTs).
  2. Per-Participant Encode-Verify (21 qubits each for S1, S2, S3):
     NEQR(Si) + QPA (8 CNOTs) + Full-Byte GHZ-EBA (H + 9 CNOTs) + uncompute_eba.

No monolithic auth registers inside the Dealer circuit.
Outputs saved to outputs/neqr_shares_eba/set_<label>/.
"""

import argparse
import json
import os
import sys
import time
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

from mqt.ddsim import DDSIMProvider

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from qvss_utils import (
    DATASETS_DIR,
    SHARES_DIR,
    build_encoding_circuit,
    build_participant_encode_verify_circuit,
    classical_encode_shares,
    classical_parity,
    generate_random_pad,
    get_circuit_resource_stats,
    get_npos,
    get_process_peak_rss_mb,
    get_process_rss_mb,
    image_entropy,
    parse_encoding_results,
    parse_participant_encode_verify_results,
)

# ═════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═════════════════════════════════════════════════════════════════════
ROWS, COLS = 32, 32
N_SECRETS = 2
SHOTS = 32768
OUT_DIR = SHARES_DIR
SET_LABELS = ['A', 'B', 'C', 'D', 'E']

provider = DDSIMProvider()
SIM_BACKEND = provider.get_backend('qasm_simulator')
os.makedirs(OUT_DIR, exist_ok=True)
print("[Config]")
print(f"  SIZE={ROWS}x{COLS}  SHOTS={SHOTS}  SETS={SET_LABELS}  OUT_DIR={OUT_DIR}")


def load_set_images(label, rows, cols):
    sdir = os.path.join(DATASETS_DIR, f'set_{label}')
    secrets, covers = [], []
    for role in ('secret_1', 'secret_2'):
        p = os.path.join(sdir, f'{role}.png')
        img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Missing dataset image: {p}. Run prepare_datasets.py first.")
        secrets.append(cv2.resize(img, (cols, rows), interpolation=cv2.INTER_AREA))
    for role in ('cover_1', 'cover_2', 'cover_3'):
        p = os.path.join(sdir, f'{role}.png')
        img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Missing dataset image: {p}. Run prepare_datasets.py first.")
        covers.append(cv2.resize(img, (cols, rows), interpolation=cv2.INTER_AREA))
    return secrets, covers


def print_auth_validation(qpa_stats, eba_stats):
    print("\n" + "=" * 60)
    print("PER-PARTICIPANT AUTHENTICATION VALIDATION")
    print("=" * 60)
    print("QPA (Quantum Parity Authentication):")
    for sname in ('S1', 'S2', 'S3'):
        st = qpa_stats[sname]
        total = st['correct'] + st['wrong']
        acc = 100.0 * st['correct'] / total if total else 0.0
        print(f"  {sname}: {st['correct']}/{total}  acc={acc:.2f}%  {'PASS' if acc >= 99.0 else 'FAIL'}")
    print("Full-Byte GHZ-EBA (clean syndrome = (0,0)):")
    for sname in ('S1', 'S2', 'S3'):
        st = eba_stats[sname]
        total = st['correct'] + st['wrong']
        acc = 100.0 * st['correct'] / total if total else 0.0
        print(f"  {sname}: {st['correct']}/{total}  acc={acc:.2f}%  {'PASS' if acc >= 99.0 else 'FAIL'}")
    qpa_ok = all(
        100.0 * qpa_stats[s]['correct'] / max(1, qpa_stats[s]['correct'] + qpa_stats[s]['wrong']) >= 99.0
        for s in ('S1', 'S2', 'S3')
    )
    eba_ok = all(
        100.0 * eba_stats[s]['correct'] / max(1, eba_stats[s]['correct'] + eba_stats[s]['wrong']) >= 99.0
        for s in ('S1', 'S2', 'S3')
    )
    return qpa_ok, eba_ok


def save_eba_plot(eba_stats, qpa_stats, tag='encoding', out_dir=OUT_DIR):
    fig = plt.figure(figsize=(16, 8))
    fig.patch.set_facecolor('#0d1117')
    gs = gridspec.GridSpec(2, 3, hspace=0.45, wspace=0.35)
    BG, TEXT, GRID = '#161b22', '#e6edf3', '#30363d'
    GRN, RED, GOLD, BLUE = '#00e676', '#ff1744', '#ffd600', '#448aff'

    def sax(ax, title):
        ax.set_facecolor(BG)
        ax.tick_params(colors=TEXT, labelsize=9)
        ax.title.set_color(TEXT)
        ax.title.set_fontsize(11)
        ax.title.set_fontweight('bold')
        for sp in ax.spines.values():
            sp.set_edgecolor(GRID)
        ax.set_title(title)
        ax.grid(color=GRID, linestyle='--', alpha=0.5)

    for idx, sname in enumerate(('S1', 'S2', 'S3')):
        ax = fig.add_subplot(gs[0, idx])
        sax(ax, f'{sname} Full-Byte GHZ-EBA Syndrome')
        st = eba_stats[sname]
        total = st['correct'] + st['wrong']
        acc = 100.0 * st['correct'] / total if total else 0.0
        bars = ax.bar(['Clean (0,0)', 'Violated'], [acc, 100.0 - acc], color=[GRN, RED], edgecolor=GRID)
        ax.axhline(99, color=GOLD, linestyle='--', linewidth=1.5, label='99% threshold')
        ax.set_ylim(0, 115)
        ax.set_ylabel('%', color=TEXT)
        ax.legend(fontsize=8, labelcolor=TEXT, facecolor=BG)
        for bar, v in zip(bars, [acc, 100.0 - acc]):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f'{v:.2f}%',
                    ha='center', color=TEXT, fontsize=11, fontweight='bold')

    ax2 = fig.add_subplot(gs[1, :])
    sax(ax2, 'Full-Byte GHZ-EBA vs QPA Per-Shot Accuracy')
    x = np.arange(3)
    w = 0.3
    eba_acc = [100.0 * eba_stats[s]['correct'] / max(1, eba_stats[s]['correct'] + eba_stats[s]['wrong']) for s in ('S1', 'S2', 'S3')]
    qpa_acc = [100.0 * qpa_stats[s]['correct'] / max(1, qpa_stats[s]['correct'] + qpa_stats[s]['wrong']) for s in ('S1', 'S2', 'S3')]
    b1 = ax2.bar(x - w / 2, eba_acc, w, label='Full-Byte GHZ-EBA (clean syndrome = (0,0))', color=BLUE, edgecolor=GRID)
    b2 = ax2.bar(x + w / 2, qpa_acc, w, label='QPA (Parity)', color=GRN, edgecolor=GRID)
    ax2.axhline(99, color=GOLD, linestyle='--', linewidth=1.2, label='99% threshold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(['S1', 'S2', 'S3'])
    ax2.set_ylim(85, 105)
    ax2.set_ylabel('Accuracy %', color=TEXT)
    ax2.legend(fontsize=9, labelcolor=TEXT, facecolor=BG)
    for bar, v in list(zip(b1, eba_acc)) + list(zip(b2, qpa_acc)):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.2, f'{v:.1f}%',
                 ha='center', color=TEXT, fontsize=9, fontweight='bold')

    fig.suptitle(
        f'Full-Byte GHZ-EBA + QPA Authentication ({tag.upper()})\n'
        f'Full-Byte GHZ-EBA (clean syndrome = (0,0))',
        color=TEXT, fontsize=13, fontweight='bold', y=0.99,
    )
    out = os.path.join(out_dir, f'eba_qpa_proof_{tag}.png')
    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor='#0d1117')
    plt.close()
    print(f"  Plot saved -> {out}")
    return out


def run_set(secrets, covers, set_idx, label, rows, cols):
    npy, npx, npos = get_npos(rows, cols)
    pad_seed = 2026 + set_idx
    pad_K = generate_random_pad(rows, cols, seed=pad_seed)
    exp_shares = classical_encode_shares(secrets[0], secrets[1], covers[0], covers[1], covers[2], pad_K)

    print(f"\n{'=' * 66}")
    print(f"  SET {label}  |  size={rows}x{cols}  pad_seed={pad_seed}  dealer_qubits={npos + 68}")
    print(f"{'=' * 66}")

    # 1. Dealer share generation (78 qubits at 32x32)
    rss_dealer_before = get_process_rss_mb()
    t0 = time.time()
    qc_enc = build_encoding_circuit(secrets, covers, pad_K, rows, cols, n_secrets=N_SECRETS)
    dealer_build_t = time.time() - t0
    dealer_res = get_circuit_resource_stats(qc_enc, decompose=True)

    t1 = time.time()
    counts_enc = SIM_BACKEND.run(qc_enc, shots=SHOTS).result().get_counts()
    dealer_sim_t = time.time() - t1
    rss_dealer_after = get_process_rss_mb()
    peak_rss_dealer = get_process_peak_rss_mb()

    shares, seen_mask = parse_encoding_results(counts_enc, rows, cols)
    n_seen = int(seen_mask.sum())
    print(
        f"  [Dealer] q={qc_enc.num_qubits} depth={dealer_res['logical_depth']} "
        f"gates={dealer_res['logical_gates']} cx_decomp={dealer_res['decomposed_cx_count']} "
        f"1q_decomp={dealer_res['decomposed_1q_count']} "
        f"build={dealer_build_t:.2f}s sim={dealer_sim_t:.2f}s "
        f"RSS={rss_dealer_before:.1f}->{rss_dealer_after:.1f} MB (peak={peak_rss_dealer:.1f} MB) seen={n_seen}/{rows*cols}"
    )
    assert n_seen == rows * cols, f"Set {label} dealer missed pixels: {n_seen}/{rows*cols}"
    for sname in ('S1', 'S2', 'S3'):
        mm = int(np.sum(shares[sname] != exp_shares[sname]))
        assert mm == 0, f"Set {label} {sname} dealer mismatch vs classical_encode_shares: {mm}"
    print(f"  [Dealer] 1024/1024 exact match on S1, S2, S3 vs classical_encode_shares!")

    # 2. Per-participant encode-verify (21 qubits each at 32x32)
    parity_maps, eba_maps, qpa_stats, eba_stats, part_resources = {}, {}, {}, {}, {}
    for sname in ('S1', 'S2', 'S3'):
        rss_p_before = get_process_rss_mb()
        tp0 = time.time()
        qc_p = build_participant_encode_verify_circuit(shares[sname], rows, cols)
        p_build_t = time.time() - tp0
        p_res = get_circuit_resource_stats(qc_p, decompose=True)

        tp1 = time.time()
        counts_p = SIM_BACKEND.run(qc_p, shots=SHOTS).result().get_counts()
        p_sim_t = time.time() - tp1
        rss_p_after = get_process_rss_mb()
        peak_rss_p = get_process_peak_rss_mb()

        s_arr, pmap, emap, qs, es = parse_participant_encode_verify_results(counts_p, rows, cols)
        p_seen = int(np.sum(pmap >= 0))
        assert p_seen == rows * cols, f"Set {label} {sname} verify missed pixels: {p_seen}/{rows*cols}"
        assert int(np.sum(s_arr != shares[sname])) == 0, f"Set {label} {sname} verify share mismatch"
        exp_p = np.vectorize(classical_parity)(shares[sname])
        assert int(np.sum(pmap != exp_p)) == 0, f"Set {label} {sname} parity mismatch"
        assert qs['wrong'] == 0 and es['wrong'] == 0, f"Set {label} {sname} clean auth error: QPA={qs} EBA={es}"

        parity_maps[sname] = pmap
        eba_maps[sname] = emap
        qpa_stats[sname] = qs
        eba_stats[sname] = es
        part_resources[sname] = {
            **p_res,
            'build_time_s': p_build_t,
            'sim_time_s': p_sim_t,
            'rss_before_mb': rss_p_before,
            'rss_after_mb': rss_p_after,
            'peak_rss_mb': peak_rss_p,
            'pixels_seen': p_seen,
        }
        print(
            f"  [Verify {sname}] q={qc_p.num_qubits} depth={p_res['logical_depth']} "
            f"cx_decomp={p_res['decomposed_cx_count']} 1q_decomp={p_res['decomposed_1q_count']} "
            f"sim={p_sim_t:.2f}s RSS={rss_p_before:.1f}->{rss_p_after:.1f} MB (peak={peak_rss_p:.1f} MB) OK"
        )

    qpa_ok, eba_ok = print_auth_validation(qpa_stats, eba_stats)
    assert qpa_ok and eba_ok

    # Save artifacts
    set_dir = os.path.join(OUT_DIR, f'set_{label}')
    os.makedirs(set_dir, exist_ok=True)
    np.save(os.path.join(set_dir, 'pad_K.npy'), pad_K)
    for name in ('S1', 'S2', 'S3'):
        cv2.imwrite(os.path.join(set_dir, f'{name}.png'), shares[name])
        np.save(os.path.join(set_dir, f'{name}.npy'), shares[name])
        np.save(os.path.join(set_dir, f'parity_map_{name}.npy'), parity_maps[name])
        np.save(os.path.join(set_dir, f'eba_map_{name}.npy'), eba_maps[name])
    for i, img in enumerate(secrets):
        cv2.imwrite(os.path.join(set_dir, f'G{i+1}_original.png'), img)
    for i, img in enumerate(covers):
        cv2.imwrite(os.path.join(set_dir, f'C{i+1}_original.png'), img)

    meta = {
        'label': label,
        'mode': 'full_separated_gf16_ramp',
        'rows': rows,
        'cols': cols,
        'shots': SHOTS,
        'pad_seed': pad_seed,
        'total_qubits': dealer_res['qubits'],
        'depth': dealer_res['logical_depth'],
        'gates': dealer_res['logical_gates'],
        'dealer_resources': {
            **dealer_res,
            'build_time_s': dealer_build_t,
            'sim_time_s': dealer_sim_t,
            'rss_before_mb': rss_dealer_before,
            'rss_after_mb': rss_dealer_after,
            'peak_rss_mb': peak_rss_dealer,
            'unique_outcomes': len(counts_enc),
            'pixels_seen': n_seen,
        },
        'participant_resources': part_resources,
        'qpa_ok': qpa_ok,
        'eba_ok': eba_ok,
        'qpa_stats': qpa_stats,
        'eba_stats': eba_stats,
        'entropies': {s: image_entropy(shares[s]) for s in ('S1', 'S2', 'S3')},
    }
    with open(os.path.join(set_dir, 'encoding_meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2)

    save_eba_plot(eba_stats, qpa_stats, tag=f'encoding_{label}', out_dir=set_dir)
    print(f"  Saved -> {set_dir}/")


def main():
    parser = argparse.ArgumentParser(description="QVSS Encoding (NEQR + Random Pad K + F_16 Ramp)")
    parser.add_argument(
        '--sets',
        nargs='+',
        default=SET_LABELS,
        choices=SET_LABELS,
        help="Subset of image sets to encode (default: A B C D E)",
    )
    args = parser.parse_args()

    print("=" * 70)
    print("QVSS ENCODING — NEQR + Random Pad K + F_16 Ramp + Separated QPA/GHZ-EBA")
    print("=" * 70)
    for label in args.sets:
        set_idx = SET_LABELS.index(label)
        secrets, covers = load_set_images(label, ROWS, COLS)
        run_set(secrets, covers, set_idx, label, ROWS, COLS)
    print("\nDONE. Run decoding_verification_bigger_images.py next.")


if __name__ == '__main__':
    main()
