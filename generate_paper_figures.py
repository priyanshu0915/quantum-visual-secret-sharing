#!/usr/bin/env python3
"""
Generate reproducible publication figures and metadata for the QVSS manuscript
strictly inside outputs/paper_figures/ without modifying any existing source
files or existing outputs/ subdirectories.

Verified against qvss_sanity_check commit 4637830.
"""

import importlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from PIL import Image

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from qvss_utils import (
    DATASETS_DIR,
    RECOV_DIR,
    SHARES_DIR,
    calc_metrics,
    classical_decode,
    classical_encode_shares,
    generate_random_pad,
)

OUT_DIR = os.path.join(SCRIPT_DIR, 'outputs', 'paper_figures')
NOISY_CSV = os.path.join(SCRIPT_DIR, 'outputs', 'smoke_test_8x8', 'noisy_channel_sweep.csv')
EXPECTED_COMMIT = '4637830'
SEED = 2026


def get_git_short_sha():
    res = subprocess.run(
        ['git', '-C', SCRIPT_DIR, 'rev-parse', '--short', 'HEAD'],
        capture_output=True, text=True, check=True,
    )
    return res.stdout.strip()


def get_pkg_version(import_name, dist_name=None):
    try:
        mod = importlib.import_module(import_name)
        ver = getattr(mod, '__version__', None)
        if ver is not None:
            return str(ver)
    except Exception:
        return None
    if dist_name:
        try:
            return str(importlib.metadata.version(dist_name))
        except Exception:
            pass
    return None


def load_set_a_images(rows, cols):
    """Exact loader matching encoding_eba_bigger_images.load_set_images('A', rows, cols)."""
    sdir = os.path.join(DATASETS_DIR, 'set_A')
    role_to_key = [
        ('secret_1', 'G1'),
        ('secret_2', 'G2'),
        ('cover_1', 'C1'),
        ('cover_2', 'C2'),
        ('cover_3', 'C3'),
    ]
    imgs = {}
    paths = {}
    for role, key in role_to_key:
        p = os.path.join(sdir, f'{role}.png')
        raw = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if raw is None:
            raise FileNotFoundError(f"Missing Set A image: {p}")
        imgs[key] = cv2.resize(raw, (cols, rows), interpolation=cv2.INTER_AREA).astype(np.uint8)
        paths[key] = p
    return imgs, paths


def task1_env_metadata(git_sha, set_a_paths):
    env_info = {
        'git_commit': git_sha,
        'python_version': sys.version,
        'platform': platform.platform(),
        'versions': {
            'qiskit': get_pkg_version('qiskit', 'qiskit'),
            'mqt.ddsim': get_pkg_version('mqt.ddsim', 'mqt.ddsim'),
            'numpy': get_pkg_version('numpy', 'numpy'),
            'scipy': get_pkg_version('scipy', 'scipy'),
            'matplotlib': get_pkg_version('matplotlib', 'matplotlib'),
            'Pillow': get_pkg_version('PIL', 'Pillow'),
            'skimage': get_pkg_version('skimage', 'scikit-image'),
        },
        'set_A_source_paths': {k: os.path.relpath(v, SCRIPT_DIR).replace('\\', '/') for k, v in set_a_paths.items()},
        'set_A_source_paths_abs': set_a_paths,
        'set_A_loader': 'cv2.imread(path, cv2.IMREAD_GRAYSCALE) + cv2.resize(img, (cols, rows), interpolation=cv2.INTER_AREA)',
        'random_pad_seed': SEED,
    }
    out_path = os.path.join(OUT_DIR, 'env_versions.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(env_info, f, indent=2)
    return env_info


def prop2_analytical_fpr(model, p):
    """Exact 8-qubit Proposition 2 combined false-positive rate (%)."""
    if model == 'bit_flip':
        return 100.0 * (0.5 * (1.0 - (1.0 - 2.0 * p) ** 8) + p * 0.5 * (1.0 - (1.0 - 2.0 * p) ** 7))
    if model == 'phase_flip':
        return 100.0 * 0.5 * (1.0 - (1.0 - 2.0 * p) ** 8)
    if model == 'depolarizing':
        # DP over bits 0..6 tracking (pa, pb) = (wt(a) mod 2, wt(b) mod 2)
        dp = {(0, 0): 1.0, (1, 0): 0.0, (0, 1): 0.0, (1, 1): 0.0}
        transitions = [
            (0, 0, 1.0 - p),   # I
            (1, 0, p / 3.0),   # X
            (0, 1, p / 3.0),   # Z
            (1, 1, p / 3.0),   # Y
        ]
        for _ in range(7):
            nxt = {(0, 0): 0.0, (1, 0): 0.0, (0, 1): 0.0, (1, 1): 0.0}
            for (pa, pb), prob in dp.items():
                for da, db, tp in transitions:
                    nxt[(pa ^ da, pb ^ db)] += prob * tp
            dp = nxt
        # Bit 7 must have a_7 == 0 (I or Z only) and total parity (0, 0)
        undet = dp[(0, 0)] * (1.0 - p) + dp[(0, 1)] * (p / 3.0)
        return 100.0 * (1.0 - undet)
    raise ValueError(f"Unknown noise model: {model}")


def task2_fig5_visual_grid():
    assertions = []

    # --- 32x32 cross-check against existing MQT DDSIM Set A .npy files ---
    imgs32, _ = load_set_a_images(32, 32)
    K32 = generate_random_pad(32, 32, seed=SEED)
    shares32 = classical_encode_shares(
        imgs32['G1'], imgs32['G2'], imgs32['C1'], imgs32['C2'], imgs32['C3'], K32
    )
    R1_32, R2_32 = classical_decode(shares32, 32, 32, fill_mode='mmse')

    saved_paths = {
        'pad_K': os.path.join(SHARES_DIR, 'set_A', 'pad_K.npy'),
        'S1': os.path.join(SHARES_DIR, 'set_A', 'S1.npy'),
        'S2': os.path.join(SHARES_DIR, 'set_A', 'S2.npy'),
        'S3': os.path.join(SHARES_DIR, 'set_A', 'S3.npy'),
        'R1': os.path.join(RECOV_DIR, 'set_A', 'R1.npy'),
        'R2': os.path.join(RECOV_DIR, 'set_A', 'R2.npy'),
    }
    for name, p in saved_paths.items():
        if not os.path.isfile(p):
            raise FileNotFoundError(f"Missing saved 32x32 DDSIM artifact: {p}")

    pad_saved = np.load(saved_paths['pad_K'])
    s1_saved = np.load(saved_paths['S1'])
    s2_saved = np.load(saved_paths['S2'])
    s3_saved = np.load(saved_paths['S3'])
    r1_saved = np.load(saved_paths['R1'])
    r2_saved = np.load(saved_paths['R2'])

    for label, arr_c, arr_q, path in [
        ('32x32_pad_K_exact', K32, pad_saved, saved_paths['pad_K']),
        ('32x32_S1_vs_DDSIM', shares32['S1'], s1_saved, saved_paths['S1']),
        ('32x32_S2_vs_DDSIM', shares32['S2'], s2_saved, saved_paths['S2']),
        ('32x32_S3_vs_DDSIM', shares32['S3'], s3_saved, saved_paths['S3']),
        ('32x32_G1rec_vs_DDSIM_R1', R1_32, r1_saved, saved_paths['R1']),
        ('32x32_G2rec_vs_DDSIM_R2', R2_32, r2_saved, saved_paths['R2']),
    ]:
        ok = bool(np.array_equal(arr_c, arr_q))
        assertions.append((label, ok, os.path.relpath(path, SCRIPT_DIR).replace('\\', '/')))
        assert ok, f"ASSERTION FAILED: {label} mismatch against {path}"

    # --- 256x256 exact algebraic visual grid (Set A) ---
    imgs256, paths256 = load_set_a_images(256, 256)
    G1, G2 = imgs256['G1'], imgs256['G2']
    C1, C2, C3 = imgs256['C1'], imgs256['C2'], imgs256['C3']

    K256 = generate_random_pad(256, 256, seed=SEED)
    shares256 = classical_encode_shares(G1, G2, C1, C2, C3, K256)
    S1, S2, S3 = shares256['S1'], shares256['S2'], shares256['S3']
    G1_rec, G2_rec = classical_decode(shares256, 256, 256, fill_mode='mmse')

    g1_exact = int(((G1_rec & 0xF0) == (G1 & 0xF0)).sum())
    g2_exact = int(((G2_rec & 0xF0) == (G2 & 0xF0)).sum())
    assertions.append(('256x256_G1_MSB4_exact_65536', g1_exact == 65536, f'{g1_exact}/65536'))
    assertions.append(('256x256_G2_MSB4_exact_65536', g2_exact == 65536, f'{g2_exact}/65536'))
    assert g1_exact == 65536, f"G1 MSB4 exact match failed: {g1_exact}/65536"
    assert g2_exact == 65536, f"G2 MSB4 exact match failed: {g2_exact}/65536"

    # --- Save raw 8-bit grayscale 256x256 PNGs (zero borders/margins) ---
    raw_exports = {
        'fig5_G1.png': G1,
        'fig5_G2.png': G2,
        'fig5_C1.png': C1,
        'fig5_C2.png': C2,
        'fig5_C3.png': C3,
        'fig5_S1.png': S1,
        'fig5_S2.png': S2,
        'fig5_S3.png': S3,
        'fig5_G1rec.png': G1_rec,
        'fig5_G2rec.png': G2_rec,
    }
    for fname, arr in raw_exports.items():
        assert arr.shape == (256, 256) and arr.dtype == np.uint8
        Image.fromarray(arr, mode='L').save(os.path.join(OUT_DIR, fname))

    # --- Metrics via repo calc_metrics ---
    pairs = [
        ('S1_vs_C1', C1, S1),
        ('S2_vs_C2', C2, S2),
        ('S3_vs_C3', C3, S3),
        ('G1_rec_vs_G1', G1, G1_rec),
        ('G2_rec_vs_G2', G2, G2_rec),
    ]
    metrics = {
        'image_set': 'set_A',
        'resolution': '256x256',
        'pad_seed': SEED,
        'fill_mode': 'mmse (0x08)',
        'metric_helper': 'qvss_utils.calc_metrics',
        'G1_msb4_exact_pixels': g1_exact,
        'G2_msb4_exact_pixels': g2_exact,
        'total_pixels': 65536,
        'metrics': {},
    }
    for key, orig, rec in pairs:
        m = calc_metrics(orig, rec)
        metrics['metrics'][key] = {
            'MSE': round(m['MSE'], 6),
            'PSNR_dB': round(m['PSNR'], 4),
            'SSIM': round(m['SSIM'], 6),
            'SSIM_global': round(m['SSIM_global'], 6),
            'px_mismatch': m['px_mismatch'],
        }

    with open(os.path.join(OUT_DIR, 'fig5_256x256_metrics.json'), 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2)

    # --- Publication composite grid (3 rows: 5, 3 centered, 2 centered) ---
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['CMU Serif', 'Computer Modern Roman', 'DejaVu Serif'],
        'mathtext.fontset': 'cm',
        'axes.edgecolor': 'black',
        'axes.linewidth': 0.5,
    })

    fig_w_in = 6.50
    pad_l, pad_r = 0.02, 0.02
    gap_x = 0.022
    tile_w = (1.0 - pad_l - pad_r - 4 * gap_x) / 5.0  # normalized width

    # Maintain exact square tiles in physical inches
    gap_y_in = 0.30
    pad_t_in = 0.08
    pad_b_in = 0.28
    tile_in = tile_w * fig_w_in
    fig_h_in = pad_t_in + 3 * tile_in + 2 * gap_y_in + pad_b_in
    tile_h = tile_in / fig_h_in
    gap_y = gap_y_in / fig_h_in
    pad_t = pad_t_in / fig_h_in
    pad_b = pad_b_in / fig_h_in

    fig = plt.figure(figsize=(fig_w_in, fig_h_in), facecolor='white')

    rows_spec = [
        # (n_tiles, [(array, label), ...])
        [
            (G1, r'(a) Secret $G_1$'),
            (G2, r'(b) Secret $G_2$'),
            (C1, r'(c) Cover $C_1$'),
            (C2, r'(d) Cover $C_2$'),
            (C3, r'(e) Cover $C_3$'),
        ],
        [
            (S1, r'(f) Share $S_1$'),
            (S2, r'(g) Share $S_2$'),
            (S3, r'(h) Universal $S_3$'),
        ],
        [
            (G1_rec, r"(i) Recovered $G'_1$"),
            (G2_rec, r"(j) Recovered $G'_2$"),
        ],
    ]

    for r_idx, tiles in enumerate(rows_spec):
        n_t = len(tiles)
        row_span = n_t * tile_w + (n_t - 1) * gap_x
        x0 = 0.5 - 0.5 * row_span
        y0 = 1.0 - pad_t - (r_idx + 1) * tile_h - r_idx * gap_y
        for c_idx, (arr, label) in enumerate(tiles):
            ax = fig.add_axes([x0 + c_idx * (tile_w + gap_x), y0, tile_w, tile_h])
            ax.imshow(arr, cmap='gray', vmin=0, vmax=255, interpolation='nearest')
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor('black')
                sp.set_linewidth(0.5)
            ax.set_xlabel(label, fontsize=8.0, labelpad=3.5, color='black')

    fig.savefig(os.path.join(OUT_DIR, 'fig5_visual_grid.pdf'), facecolor='white')
    fig.savefig(os.path.join(OUT_DIR, 'fig5_visual_grid.png'), dpi=600, facecolor='white')
    plt.close(fig)

    return assertions, metrics, paths256


def task3_fig6_noisy_channel():
    df = pd.read_csv(NOISY_CSV)
    ps = sorted(df['error_rate_p'].unique().tolist())

    models = [
        ('bit_flip', '(a) Bit-flip', 'o'),
        ('phase_flip', '(b) Phase-flip', 's'),
        ('depolarizing', '(c) Depolarizing', '^'),
    ]

    emp = {}
    ana = {}
    for mkey, _, _ in models:
        sub = df[df['noise_model'] == mkey].sort_values('error_rate_p')
        sub_ps = sub['error_rate_p'].tolist()
        assert sub_ps == ps, f"Mismatched p grid for {mkey}: {sub_ps} vs {ps}"
        emp[mkey] = sub['combined_fp_pct'].astype(float).tolist()
        ana[mkey] = [prop2_analytical_fpr(mkey, float(p)) for p in ps]

    # --- Matplotlib grayscale 1x3 figure ---
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['CMU Serif', 'Computer Modern Roman', 'DejaVu Serif'],
        'mathtext.fontset': 'cm',
        'axes.edgecolor': 'black',
        'axes.linewidth': 0.7,
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.major.width': 0.65,
        'ytick.major.width': 0.65,
        'xtick.minor.width': 0.5,
        'ytick.minor.width': 0.5,
    })

    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.55), sharey=True, facecolor='white')
    fig.subplots_adjust(left=0.09, right=0.985, top=0.88, bottom=0.33, wspace=0.09)

    for idx, (ax, (mkey, title, marker)) in enumerate(zip(axes, models)):
        ax.set_facecolor('white')
        ax.plot(
            ps, ana[mkey],
            color='#666666', linewidth=1.15, linestyle='--', zorder=2,
            label='Analytical 8-qubit bound (Prop. 2)',
        )
        ax.plot(
            ps, emp[mkey],
            color='#000000', linewidth=1.25, linestyle='-',
            marker=marker, markersize=4.5, markerfacecolor='#000000',
            markeredgecolor='#000000', zorder=3,
            label='MQT DDSIM (empirical, 2,048 shots)',
        )
        ax.set_xscale('log')
        ax.set_xlim(0.00075, 0.07)
        ax.set_ylim(0, 36)
        ax.set_xticks([0.001, 0.01, 0.05])
        ax.set_xticklabels([r'$10^{-3}$', r'$10^{-2}$', r'$0.05$'], fontsize=8.0)
        ax.set_xticks([0.005, 0.02], minor=True)
        ax.set_xticklabels([], minor=True)
        ax.set_yticks([0, 10, 20, 30])
        ax.tick_params(axis='y', labelsize=8.0)
        ax.tick_params(axis='x', which='minor', top=False)
        ax.grid(True, which='major', axis='both', linestyle='--', color='#999999', linewidth=0.45, alpha=0.3)
        ax.set_title(title, fontsize=8.8, pad=5, color='black')
        if idx == 0:
            ax.set_ylabel('Combined FPR (%)', fontsize=8.5, color='black')
        if idx == 1:
            ax.set_xlabel(r'Single-qubit channel error rate $p$', fontsize=8.5, labelpad=4, color='black')
        for sp in ax.spines.values():
            sp.set_edgecolor('black')
            sp.set_linewidth(0.7)

    legend_handles = [
        Line2D([0], [0], color='#000000', lw=1.25, ls='-', marker='o', ms=4.2,
               mfc='#000000', mec='#000000', label='MQT DDSIM (empirical, 2,048 shots)'),
        Line2D([0], [0], color='#666666', lw=1.15, ls='--',
               label='Analytical 8-qubit bound (Prop. 2)'),
    ]
    fig.legend(
        handles=legend_handles,
        loc='lower center',
        bbox_to_anchor=(0.53, 0.02),
        ncol=2,
        frameon=False,
        fontsize=8.0,
        handlelength=2.4,
        columnspacing=1.8,
    )

    fig.savefig(os.path.join(OUT_DIR, 'fig6_noisy_channel.pdf'), facecolor='white')
    fig.savefig(os.path.join(OUT_DIR, 'fig6_noisy_channel.png'), dpi=600, facecolor='white')
    plt.close(fig)

    # --- Standalone PGFPlots groupplot .tex ---
    def fmt_coords(vals):
        return ' '.join(f'({p:g},{v:.4f})' for p, v in zip(ps, vals))

    mark_map = {'bit_flip': '*', 'phase_flip': 'square*', 'depolarizing': 'triangle*'}
    tex = rf"""\documentclass[border=4pt]{{standalone}}
\usepackage{{pgfplots}}
\usepgfplotslibrary{{groupplots}}
\usetikzlibrary{{positioning,calc}}
\pgfplotsset{{compat=1.18}}

\begin{{document}}
\begin{{tikzpicture}}
\begin{{groupplot}}[
    group style={{
        group size=3 by 1,
        horizontal sep=0.45cm,
        yticklabels at=edge left,
    }},
    width=5.4cm,
    height=4.3cm,
    xmode=log,
    xmin=0.00075, xmax=0.07,
    ymin=0, ymax=36,
    xtick={{0.001, 0.01, 0.05}},
    xticklabels={{$10^{{-3}}$, $10^{{-2}}$, $0.05$}},
    minor xtick={{0.005, 0.02}},
    ytick={{0, 10, 20, 30}},
    tick align=inside,
    tick style={{black, line width=0.55pt}},
    axis line style={{black, line width=0.7pt}},
    grid=major,
    grid style={{dashed, gray!60, line width=0.4pt}},
    tick label style={{font=\footnotesize}},
    title style={{font=\small, yshift=-2pt}},
    label style={{font=\small}},
    legend style={{
        draw=none,
        fill=none,
        font=\footnotesize,
        legend columns=2,
        /tikz/every even column/.append style={{column sep=0.45cm}},
    }},
]

\nextgroupplot[
    title={{(a) Bit-flip}},
    ylabel={{Combined FPR (\%)}},
    legend to name=fig6legend,
]
\addplot[color=black, line width=1.15pt, mark={mark_map['bit_flip']}, mark size=1.9pt, mark options={{solid, fill=black}}]
    coordinates {{{fmt_coords(emp['bit_flip'])}}};
\addlegendentry{{MQT DDSIM (empirical, 2,048 shots)}}
\addplot[color=black!60, line width=1.05pt, dashed]
    coordinates {{{fmt_coords(ana['bit_flip'])}}};
\addlegendentry{{Analytical 8-qubit bound (Prop. 2)}}

\nextgroupplot[
    title={{(b) Phase-flip}},
    xlabel={{Single-qubit channel error rate $p$}},
]
\addplot[color=black, line width=1.15pt, mark={mark_map['phase_flip']}, mark size=1.8pt, mark options={{solid, fill=black}}]
    coordinates {{{fmt_coords(emp['phase_flip'])}}};
\addplot[color=black!60, line width=1.05pt, dashed]
    coordinates {{{fmt_coords(ana['phase_flip'])}}};

\nextgroupplot[
    title={{(c) Depolarizing}},
]
\addplot[color=black, line width=1.15pt, mark={mark_map['depolarizing']}, mark size=2.1pt, mark options={{solid, fill=black}}]
    coordinates {{{fmt_coords(emp['depolarizing'])}}};
\addplot[color=black!60, line width=1.05pt, dashed]
    coordinates {{{fmt_coords(ana['depolarizing'])}}};

\end{{groupplot}}

\node[below=0.95cm] at (group c2r1.south) {{\ref{{fig6legend}}}};
\end{{tikzpicture}}
\end{{document}}
"""
    tex_path = os.path.join(OUT_DIR, 'fig6_noisy_channel_standalone.tex')
    with open(tex_path, 'w', encoding='utf-8') as f:
        f.write(tex)

    # Compile with pdflatex if available on PATH
    pdflatex = shutil.which('pdflatex')
    pgf_status = 'skipped (pdflatex not on PATH)'
    if pdflatex:
        proc = None
        for _ in range(2):
            proc = subprocess.run(
                [pdflatex, '-interaction=nonstopmode', '-halt-on-error', '-jobname=fig6_noisy_channel_pgf', tex_path],
                cwd=OUT_DIR, capture_output=True, text=True,
            )
            if proc.returncode != 0:
                break
        if proc and proc.returncode == 0:
            pgf_status = 'compiled -> fig6_noisy_channel_pgf.pdf'
        else:
            pgf_status = f'failed (exit {proc.returncode if proc else "unknown"})'

    return ps, emp, ana, pgf_status


def main():
    git_sha = get_git_short_sha()
    assert git_sha == EXPECTED_COMMIT, f"Expected commit {EXPECTED_COMMIT}, got {git_sha}"
    os.makedirs(OUT_DIR, exist_ok=True)

    assertions, metrics256, paths256 = task2_fig5_visual_grid()
    env_info = task1_env_metadata(git_sha, paths256)
    ps, emp, ana, pgf_status = task3_fig6_noisy_channel()

    print("=== 1. outputs/paper_figures/env_versions.json ===")
    print(json.dumps(env_info, indent=2))

    print("\n=== 2. Assertion Summary ===")
    print(f"  [PASS] git_commit == {EXPECTED_COMMIT}")
    for label, ok, detail in assertions:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}: {detail}")
    print(f"  [INFO] fig6 PGFPlots compile: {pgf_status}")

    print("\n=== 3. outputs/paper_figures/fig5_256x256_metrics.json ===")
    print(json.dumps(metrics256, indent=2))

    print("\n=== 4. Fig. 6 Analytical vs. Empirical Table ===")
    for mkey in ('bit_flip', 'phase_flip', 'depolarizing'):
        print(f"  Model: {mkey}")
        for p, e, a in zip(ps, emp[mkey], ana[mkey]):
            print(f"    p={p:<6g}  emp={e:7.4f}%  ana={a:7.4f}%  diff={e - a:+7.4f}%")

    print("\n=== 5. File Listing: outputs/paper_figures/ ===")
    for fname in sorted(os.listdir(OUT_DIR)):
        fpath = os.path.join(OUT_DIR, fname)
        if os.path.isfile(fpath):
            size = os.path.getsize(fpath)
            assert size > 0, f"Empty output file: {fpath}"
            print(f"  {fname:<38s} {size:>10d} bytes")


if __name__ == '__main__':
    main()
