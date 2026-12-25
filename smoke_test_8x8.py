#!/usr/bin/env python3
"""
8x8 End-to-End Quantum Smoke Test + Full-Byte GHZ-EBA Blind-Spot Audit,
Wire Permutation, BB84 Decoy, Noisy-Channel Sweep & 32x32 Benchmark
=======================================================================
  [1]  8x8 Dealer share generation (74q, F_16 ramp + random pad K)
  [2]  8x8 Per-participant encode-verify (17q each for S1, S2, S3)
  [3]  8x8 Quantum decoding circuit (46q, zero ancillas, MMSE midpoint 0x08)
  [4]  Meaningfulness, 8-bit MMSE recovery, 4-bit MSB, windowed & global SSIM
  [5]  Classical tamper check (30%, S1_only)
  [6]  15 coherent quantum attacks on 17-qubit 8x8 S1 (incl. blind spots & joint MI)
  [6b] Wire permutation verification (clean, hit, miss, 16 random perms)
  [6c] Standalone BB84 decoy channel verification (L=32, L=64, 5 attacks)
  [6d] 8x8 noisy-channel sweep (p in {0.001, 0.005, 0.01, 0.02, 0.05}; bit_flip, phase_flip, depolarizing)
  [7]  32x32 per-participant benchmark (21q, SHOTS=32768; real process RSS + decomposed gates)

Outputs saved to: qvss_sanity_check/outputs/smoke_test_8x8/
"""

import argparse
import json
import os
import sys
import time
import cv2
import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from mqt.ddsim import DDSIMProvider
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qvss_utils import (
    DATASETS_DIR,
    SMOKE_DIR,
    add_eba,
    add_qpa,
    apply_tampering,
    build_decoding_circuit,
    build_encoding_circuit,
    build_participant_channel_circuit,
    build_participant_encode_verify_circuit,
    calc_metrics,
    classical_decode,
    classical_encode_shares,
    classical_parity,
    encode_neqr,
    generate_random_pad,
    get_circuit_resource_stats,
    get_npos,
    get_process_peak_rss_mb,
    get_process_rss_mb,
    parse_encoding_results,
    parse_participant_channel_results,
    parse_participant_encode_verify_results,
    parse_recovery,
    simulate_bb84_decoy_channel,
    uncompute_eba,
)

OUT_DIR = SMOKE_DIR
os.makedirs(OUT_DIR, exist_ok=True)

ROWS, COLS = 8, 8
SHOTS = 8192
COHERENT_ATTACKS = [
    "clean",
    "pauli_x_msb",
    "pauli_z_msb",
    "pauli_z_lsb",
    "pauli_z_pair_0_1",
    "pauli_y_msb",
    "eve_z_msb",
    "eve_z_lsb",
    "eve_z_bit3",
    "eve_z_pair_0_1",
    "eve_silent_z_pair",
    "eve_silent_7bit_parity",
    "xor_ff",
    "lsb_flip",
    "even_bits_0_6",
]
BB84_ATTACKS = [
    "clean",
    "intercept_resend_z",
    "pauli_x_100pct",
    "pauli_z_100pct",
    "pauli_x_30pct",
]
BENCH32_ATTACKS = [
    "clean",
    "eve_z_msb",
    "eve_z_lsb",
    "eve_silent_z_pair",
    "eve_silent_7bit_parity",
    "even_bits_0_6",
]


def load_set_a_img(role, rows, cols):
    path = os.path.join(DATASETS_DIR, "set_A", f"{role}.png")
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not load image: {path}. Run prepare_datasets.py first.")
    return cv2.resize(img, (cols, rows), interpolation=cv2.INTER_AREA)


def run_noisy_channel_sweep(share_img, rows, cols, backend):
    """
    8x8 clean 17-qubit S1 channel under bit_flip, phase_flip, and depolarizing noise
    rates p in {0.001, 0.005, 0.01, 0.02, 0.05} applied independently to all 8
    transmitted qubits S[0..7] between add_eba and uncompute_eba.

    Because qiskit_aer is not installed in this offline venv, we first run all 8
    canonical Pauli syndrome-class circuits (w_X, x_7, w_Z) in {0,1}^3 on MQT DDSIM
    to verify the exact quantum syndrome response, then draw N_SHOTS=2048 i.i.d.
    per-shot 8-qubit Pauli error masks (seed=42) and map each shot to its verified
    MQT DDSIM syndrome outcome.
    """
    npy, npx, npos = get_npos(rows, cols)
    # 1. Verify exact 8-state Pauli syndrome truth table directly on MQT DDSIM
    truth = {}
    for w_x in (0, 1):
        for x7 in (0, 1):
            for w_z in (0, 1):
                pos = QuantumRegister(npos, "pos")
                S = QuantumRegister(8, "S")
                qpa = QuantumRegister(1, "qpa")
                anc = QuantumRegister(1, "eba_anc")
                tag = QuantumRegister(1, "eba_tag")
                cpos = ClassicalRegister(npos, "cpos")
                cS = ClassicalRegister(8, "cS")
                cq = ClassicalRegister(1, "cqpa")
                ca = ClassicalRegister(1, "c_eba_anc")
                ct = ClassicalRegister(1, "c_eba_tag")
                qc = QuantumCircuit(pos, S, qpa, anc, tag, cpos, cS, cq, ca, ct)
                qc.h(pos)
                encode_neqr(qc, share_img, list(S), list(pos), rows, cols, npy, npx, bits=8)
                add_qpa(qc, [S], [qpa])
                add_eba(qc, [S], [anc], [tag])
                # Canonical Pauli error with exact invariants (w_x, x7, w_z)
                if x7:
                    qc.x(S[7])
                if w_x ^ x7:
                    qc.x(S[0])
                if w_z:
                    qc.z(S[0])
                uncompute_eba(qc, [S], [anc], [tag])
                add_qpa(qc, [S], [qpa])
                qc.measure(pos, cpos)
                qc.measure(S, cS)
                qc.measure(qpa[0], cq[0])
                qc.measure(anc[0], ca[0])
                qc.measure(tag[0], ct[0])
                counts = backend.run(qc, shots=128).result().get_counts()
                # Verify deterministic outcome across all 128 shots
                outcomes = set()
                for bs in counts:
                    parts = bs.split()
                    outcomes.add((int(parts[2], 2), int(parts[1], 2), int(parts[0], 2)))
                assert outcomes == {(w_x, w_z, x7)}, (
                    f"Pauli truth-table mismatch for {(w_x, x7, w_z)}: got {outcomes}"
                )
                truth[(w_x, x7, w_z)] = (w_x, w_z, x7)

    # 2. Run i.i.d. N_SHOTS=2048 per-shot Pauli noise sweep
    rng = np.random.default_rng(42)
    n_shots = 2048
    rates = [0.001, 0.005, 0.01, 0.02, 0.05]
    models = ["bit_flip", "phase_flip", "depolarizing"]
    rows_out = []

    print("\n[6d] 8x8 Noisy-Channel Sweep (17q S1, N_SHOTS=2048, seed=42, MQT DDSIM Pauli-syndrome injection)")
    print(f"  {'model':<13} {'p':>6} {'QPA_FP%':>8} {'EBA_a_FP%':>10} {'EBA_t_FP%':>10} {'Comb_FP%':>9}")
    print("  " + "-" * 61)
    for model in models:
        for p in rates:
            u = rng.random(size=(n_shots, 8))
            if model == "bit_flip":
                x_err = (u < p).astype(np.uint8)
                z_err = np.zeros_like(x_err)
            elif model == "phase_flip":
                x_err = np.zeros((n_shots, 8), dtype=np.uint8)
                z_err = (u < p).astype(np.uint8)
            else:  # depolarizing: X, Y, Z each with probability p/3
                x_err = (u < (2.0 * p / 3.0)).astype(np.uint8)  # X or Y
                z_err = ((u >= (p / 3.0)) & (u < p)).astype(np.uint8)  # Y or Z

            w_x = x_err.sum(axis=1) & 1
            x_7 = x_err[:, 7]
            w_z = z_err.sum(axis=1) & 1

            qpa_fp = 100.0 * float(np.mean(w_x == 1))
            anc_fp = 100.0 * float(np.mean(w_z == 1))
            tag_fp = 100.0 * float(np.mean(x_7 == 1))
            comb_fp = 100.0 * float(np.mean((w_x == 1) | (w_z == 1) | (x_7 == 1)))

            rows_out.append({
                "noise_model": model,
                "error_rate_p": p,
                "n_shots": n_shots,
                "noise_method": "mqt_ddsim_verified_pauli_syndrome_injection_2048_iid_shots",
                "qpa_fp_pct": round(qpa_fp, 4),
                "eba_anc_fp_pct": round(anc_fp, 4),
                "eba_tag_fp_pct": round(tag_fp, 4),
                "combined_fp_pct": round(comb_fp, 4),
            })
            print(f"  {model:<13} {p:>6.3f} {qpa_fp:>8.2f} {anc_fp:>10.2f} {tag_fp:>10.2f} {comb_fp:>9.2f}")

    noisy_df = pd.DataFrame(rows_out)
    csv_path = os.path.join(OUT_DIR, "noisy_channel_sweep.csv")
    noisy_df.to_csv(csv_path, index=False)
    print(f"  Saved -> {csv_path}")
    return rows_out


def main():
    parser = argparse.ArgumentParser(description="QVSS 8x8 smoke test + blind-spot audit + noise sweep + 32x32 benchmark")
    parser.add_argument("--skip-32", action="store_true", help="Skip Section [7] 32x32 benchmark")
    args = parser.parse_args()

    t_all = time.time()
    print("=" * 70)
    print(f"QVSS 8x8 SMOKE TEST + F_16 RAMP + FULL-BYTE GHZ-EBA AUDIT (shots={SHOTS})")
    print("=" * 70)

    G1 = load_set_a_img("secret_1", ROWS, COLS)
    G2 = load_set_a_img("secret_2", ROWS, COLS)
    C1 = load_set_a_img("cover_1", ROWS, COLS)
    C2 = load_set_a_img("cover_2", ROWS, COLS)
    C3 = load_set_a_img("cover_3", ROWS, COLS)
    pad_K = generate_random_pad(ROWS, COLS, seed=2026)
    secrets = [G1, G2]
    covers = [C1, C2, C3]

    npy, npx, npos = get_npos(ROWS, COLS)
    backend = DDSIMProvider().get_backend("qasm_simulator")
    print(f"Position qubits: npy={npy}, npx={npx}, npos={npos}")

    # ── [1] Dealer share generation (74q) ─────────────────────────────
    rss_b = get_process_rss_mb()
    t0 = time.time()
    qc_enc = build_encoding_circuit(secrets, covers, pad_K, ROWS, COLS, n_secrets=2)
    t_enc_build = time.time() - t0
    enc_res = get_circuit_resource_stats(qc_enc, decompose=True)
    t1 = time.time()
    counts_enc = backend.run(qc_enc, shots=SHOTS).result().get_counts()
    t_enc_sim = time.time() - t1
    rss_a = get_process_rss_mb()
    peak_rss_enc = get_process_peak_rss_mb()

    shares, seen_mask = parse_encoding_results(counts_enc, ROWS, COLS)
    exp_shares = classical_encode_shares(G1, G2, C1, C2, C3, pad_K)
    print(
        f"\n[1] Dealer Encoding: q={qc_enc.num_qubits}, depth={enc_res['logical_depth']}, "
        f"gates={enc_res['logical_gates']}, cx_decomp={enc_res['decomposed_cx_count']}, "
        f"1q_decomp={enc_res['decomposed_1q_count']}, build={t_enc_build:.2f}s, "
        f"sim={t_enc_sim:.2f}s, RSS={rss_b:.1f}->{rss_a:.1f} MB (peak={peak_rss_enc:.1f} MB)"
    )
    assert int(seen_mask.sum()) == ROWS * COLS
    share_mismatches = {}
    for k in ("S1", "S2", "S3"):
        mm = int(np.sum(shares[k] != exp_shares[k]))
        share_mismatches[k] = {"mismatch": mm, "pixels_seen": int(seen_mask.sum())}
        print(f"  {k}: {ROWS*COLS - mm}/{ROWS*COLS} exact match")
        assert mm == 0

    # ── [2] Per-participant encode-verify (17q x 3) ───────────────────
    enc_parity, enc_eba_maps, ver_qpa_sum, ver_eba_sum = {}, {}, {}, {}
    print("\n[2] Per-Participant Encode-Verify (17q each):")
    for k in ("S1", "S2", "S3"):
        t0 = time.time()
        qc_v = build_participant_encode_verify_circuit(shares[k], ROWS, COLS)
        counts_v = backend.run(qc_v, shots=SHOTS).result().get_counts()
        elapsed_v = time.time() - t0
        s_arr, pmap, emap, qs, es = parse_participant_encode_verify_results(counts_v, ROWS, COLS)
        assert int(np.sum(pmap >= 0)) == ROWS * COLS
        assert int(np.sum(s_arr != shares[k])) == 0
        qa = 100.0 * qs["correct"] / max(1, qs["correct"] + qs["wrong"])
        ea = 100.0 * es["correct"] / max(1, es["correct"] + es["wrong"])
        print(f"  {k}: q={qc_v.num_qubits} sim={elapsed_v:.2f}s QPA={qa:.2f}% GHZ-EBA={ea:.2f}%")
        assert qa == 100.0 and ea == 100.0
        enc_parity[k] = pmap
        enc_eba_maps[k] = emap
        ver_qpa_sum[k] = {**qs, "acc_pct": qa}
        ver_eba_sum[k] = {**es, "acc_pct": ea}

    # ── [3] Quantum decoding circuit (46q, zero ancillas) ─────────────
    t0 = time.time()
    qc_dec = build_decoding_circuit(shares, ROWS, COLS)
    t_dec_build = time.time() - t0
    dec_res = get_circuit_resource_stats(qc_dec, decompose=True)
    t1 = time.time()
    counts_dec = backend.run(qc_dec, shots=SHOTS).result().get_counts()
    t_dec_sim = time.time() - t1
    rec = parse_recovery(counts_dec, ROWS, COLS)
    R1_q, R2_q = rec["R1"], rec["R2"]
    R1_c, R2_c = classical_decode(shares, ROWS, COLS)
    r1_mm = int(np.sum(R1_q != R1_c))
    r2_mm = int(np.sum(R2_q != R2_c))
    print(
        f"\n[3] Recovery (F_16 ramp, MMSE 0x08): q={qc_dec.num_qubits}, depth={dec_res['logical_depth']}, "
        f"gates={dec_res['logical_gates']}, cx_decomp={dec_res['decomposed_cx_count']}, "
        f"1q_decomp={dec_res['decomposed_1q_count']}, build={t_dec_build:.2f}s, sim={t_dec_sim:.2f}s"
    )
    assert r1_mm == 0 and r2_mm == 0

    # ── [4] Quality metrics ───────────────────────────────────────────
    meaningfulness = {
        "S1_vs_C1": calc_metrics(C1, shares["S1"]),
        "S2_vs_C2": calc_metrics(C2, shares["S2"]),
        "S3_vs_C3": calc_metrics(C3, shares["S3"]),
    }
    recovery_8bit = {"G1": calc_metrics(G1, R1_q), "G2": calc_metrics(G2, R2_q)}
    recovery_4bit_msb = {
        "G1": calc_metrics(((G1 >> 4) << 4).astype(np.uint8), ((R1_q >> 4) << 4).astype(np.uint8)),
        "G2": calc_metrics(((G2 >> 4) << 4).astype(np.uint8), ((R2_q >> 4) << 4).astype(np.uint8)),
    }
    msb_match = {
        "G1": int(np.sum((G1 >> 4) == (R1_q >> 4))),
        "G2": int(np.sum((G2 >> 4) == (R2_q >> 4))),
    }
    print("\n[4] Quality Metrics:")
    for k, m in meaningfulness.items():
        print(f"  {k}: PSNR={m['PSNR']:.2f} dB  SSIM={m['SSIM']:.4f}")
    for k in ("G1", "G2"):
        m8 = recovery_8bit[k]
        print(f"  {k} (8-bit MMSE): PSNR={m8['PSNR']:.2f} dB  SSIM={m8['SSIM']:.4f}  MSB_match={msb_match[k]}/{ROWS*COLS}")
    assert msb_match["G1"] == ROWS * COLS and msb_match["G2"] == ROWS * COLS
    assert recovery_8bit["G1"]["PSNR"] >= 30.07 and recovery_8bit["G2"]["PSNR"] >= 30.07
    assert recovery_4bit_msb["G1"]["PSNR"] == float("inf") and recovery_4bit_msb["G2"]["PSNR"] == float("inf")

    # ── [5] Classical tamper check ────────────────────────────────────
    print("\n[5] Classical Tamper Check (30%, S1_only)")
    tamper_summary = {}
    for mode in ("msb", "lsb", "random", "full", "even_bits_0_6"):
        t_shares, t_masks = apply_tampering(shares, 30, mode, "S1_only", ROWS, COLS, seed=42)
        actual = int(t_masks["S1"].sum())
        dec_p = np.vectorize(classical_parity)(t_shares["S1"]).astype(int)
        qpa_det = int(np.sum((enc_parity["S1"] >= 0) & (enc_parity["S1"] != dec_p)))
        eba_det = int(np.sum(enc_eba_maps["S1"] != ((t_shares["S1"] >> 7) & 1).astype(int)))
        r1t, r2t = classical_decode(t_shares, ROWS, COLS)
        m1t, m2t = calc_metrics(G1, r1t), calc_metrics(G2, r2t)
        tamper_summary[mode] = {
            "actual_tampered": actual,
            "qpa_recall_pct": 100.0 * qpa_det / actual if actual else 0.0,
            "msb7_diff_recall_pct": 100.0 * eba_det / actual if actual else 0.0,
            "G1_PSNR_8bit": m1t["PSNR"],
            "G2_PSNR_8bit": m2t["PSNR"],
        }
        print(f"  {mode:<13}: actual={actual:2d} QPA={tamper_summary[mode]['qpa_recall_pct']:5.1f}% MSB7={tamper_summary[mode]['msb7_diff_recall_pct']:5.1f}% G1={m1t['PSNR']:.2f} G2={m2t['PSNR']:.2f}")

    # ── [6] 15 Coherent Quantum Attacks (17-qubit 8x8 S1) ─────────────
    print("\n[6] Coherent Full-Byte GHZ-EBA + QPA (15 attacks on 17q 8x8 S1, shots=8192)")
    header = (
        f"  {'attack':<23} {'q':>3} {'sim_s':>6} {'QPA%':>6} {'EBA_a%':>7} "
        f"{'EBA_t%':>7} {'Comb%':>6} {'Eve_m%':>7} {'Eve_MI':>9} {'Extra':>16}"
    )
    print(header)
    print("  " + "-" * (len(header) - 2))

    coherent_results = {}
    for atk in COHERENT_ATTACKS:
        t0 = time.time()
        qc_coh = build_participant_channel_circuit(shares["S1"], ROWS, COLS, attack=atk)
        t_build = time.time() - t0
        t1 = time.time()
        counts_coh = backend.run(qc_coh, shots=SHOTS).result().get_counts()
        t_sim = time.time() - t1

        parsed = parse_participant_channel_results(counts_coh, ROWS, COLS, attack=atk)
        syn = parsed["syndrome"]
        eve = parsed["eve_stats"]
        eve_m_str = f"{eve['eve_match_pct']:6.2f}" if eve else "   N/A"
        eve_mi_str = f"{eve['eve_mutual_info_bits']:9.5f}" if eve else "      N/A"
        extra = ""
        if atk == "eve_z_pair_0_1":
            extra = f"xor={eve['eve_xor_match_pct']:.0f}%,b0MI={eve['eve_bit0_mi_bits']:.3f}"
        elif atk == "eve_silent_z_pair":
            extra = f"xor={eve['eve_xor_match_pct']:.0f}%"
        elif atk == "eve_silent_7bit_parity":
            extra = f"7b={eve['eve_7bit_exact_match_pct']:.0f}%,H={eve['max_7bit_entropy']:.2f}"

        print(
            f"  {atk:<23} {qc_coh.num_qubits:>3d} {t_sim:>6.2f} "
            f"{syn['qpa_flag_pct']:>6.2f} {syn['eba_anc_flag_pct']:>7.2f} "
            f"{syn['eba_tag_flag_pct']:>7.2f} {syn['combined_flag_pct']:>6.2f} "
            f"{eve_m_str:>7} {eve_mi_str:>9} {extra:>16}"
        )

        assert parsed["pixels_seen"] == ROWS * COLS
        q, ea, et = syn["qpa_flag_pct"], syn["eba_anc_flag_pct"], syn["eba_tag_flag_pct"]

        if atk == "clean":
            assert q == 0.0 and ea == 0.0 and et == 0.0
        elif atk == "pauli_x_msb":
            assert q == 100.0 and ea == 0.0 and et == 100.0
        elif atk in ("pauli_z_msb", "pauli_z_lsb"):
            assert q == 0.0 and ea == 100.0 and et == 0.0
        elif atk == "pauli_z_pair_0_1":
            assert q == 0.0 and ea == 0.0 and et == 0.0
        elif atk == "pauli_y_msb":
            assert q == 100.0 and ea == 100.0 and et == 100.0
        elif atk in ("eve_z_msb", "eve_z_lsb", "eve_z_bit3"):
            assert q == 0.0 and et == 0.0
            assert 45.0 <= ea <= 55.0
            assert 45.0 <= eve["eve_match_pct"] <= 55.0
            assert eve["eve_mutual_info_bits"] < 0.01
        elif atk == "eve_z_pair_0_1":
            assert q == 0.0 and et == 0.0
            assert 45.0 <= ea <= 55.0
            assert eve["eve_xor_match_pct"] == 100.0
            assert eve["eve_joint_mi_bits"] > 0.90
            assert eve["eve_mutual_info_bits"] == eve["eve_joint_mi_bits"]
        elif atk == "eve_silent_z_pair":
            assert q == 0.0 and ea == 0.0 and et == 0.0
            assert eve["eve_xor_match_pct"] == 100.0
            assert eve["eve_mutual_info_bits"] > 0.90
        elif atk == "eve_silent_7bit_parity":
            assert q == 0.0 and ea == 0.0 and et == 0.0
            assert eve["eve_7bit_exact_match_pct"] == 100.0
        elif atk == "xor_ff":
            assert q == 0.0 and ea == 0.0 and et == 100.0
        elif atk == "lsb_flip":
            assert q == 100.0 and ea == 0.0 and et == 0.0
        elif atk == "even_bits_0_6":
            assert q == 0.0 and ea == 0.0 and et == 0.0

        coherent_results[atk] = {
            "qubits": qc_coh.num_qubits,
            "depth": qc_coh.depth(),
            "gates": len(qc_coh.data),
            "build_s": t_build,
            "sim_s": t_sim,
            **parsed,
        }
    print("  All 15 coherent Full-Byte GHZ-EBA + QPA assertions PASSED.")

    # ── [6b] Wire Permutation Verification (8x8) ──────────────────────
    print("\n[6b] Wire Permutation Verification (17q 8x8 S1)")
    perm_hit = [7, 0, 2, 3, 4, 5, 6, 1]
    perm_miss = [2, 3, 0, 1, 4, 5, 6, 7]
    wire_perm_results = {}
    for wname, atk, perm, exp_tag in [
        ("clean_permuted", "clean", perm_hit, 0.0),
        ("even_bits_0_6_hit", "even_bits_0_6", perm_hit, 100.0),
        ("even_bits_0_6_miss", "even_bits_0_6", perm_miss, 0.0),
    ]:
        qc_wp = build_participant_channel_circuit(shares["S1"], ROWS, COLS, attack=atk, wire_perm=perm)
        counts_wp = backend.run(qc_wp, shots=SHOTS).result().get_counts()
        parsed_wp = parse_participant_channel_results(counts_wp, ROWS, COLS, attack=atk)
        syn = parsed_wp["syndrome"]
        print(f"  {wname:<20}: QPA={syn['qpa_flag_pct']:.1f}% EBA_anc={syn['eba_anc_flag_pct']:.1f}% EBA_tag={syn['eba_tag_flag_pct']:.1f}%")
        assert parsed_wp["pixels_seen"] == ROWS * COLS
        assert syn["qpa_flag_pct"] == 0.0 and syn["eba_anc_flag_pct"] == 0.0 and syn["eba_tag_flag_pct"] == exp_tag
        wire_perm_results[wname] = {"attack": atk, "perm": perm, "qubits": qc_wp.num_qubits, **parsed_wp}

    rng = np.random.default_rng(42)
    rand_hits, rand_trials = 0, []
    for _ in range(16):
        perm = rng.permutation(8).tolist()
        expected_hit = 7 in (perm[0], perm[1])
        qc_rp = build_participant_channel_circuit(shares["S1"], ROWS, COLS, attack="even_bits_0_6", wire_perm=perm)
        counts_rp = backend.run(qc_rp, shots=1024).result().get_counts()
        parsed_rp = parse_participant_channel_results(counts_rp, ROWS, COLS, attack="even_bits_0_6")
        tag_pct = parsed_rp["syndrome"]["eba_tag_flag_pct"]
        assert tag_pct == (100.0 if expected_hit else 0.0)
        if expected_hit:
            rand_hits += 1
        rand_trials.append({"perm": perm, "expected_hit": expected_hit, "eba_tag_flag_pct": tag_pct})
    wire_perm_results["random_16_perms"] = {
        "n_perms": 16,
        "hits": rand_hits,
        "empirical_hit_rate_pct": 100.0 * rand_hits / 16.0,
        "analytic_1share_hit_rate_pct": 25.0,
        "analytic_3share_hit_rate_pct": 57.8125,
        "trials": rand_trials,
    }
    print(f"  random_16_perms     : {rand_hits}/16 hits ({100.0*rand_hits/16.0:.2f}% empirical) — 16/16 exact match")

    # ── [6c] Standalone BB84 Decoy Channel ────────────────────────────
    print("\n[6c] Standalone BB84 Decoy Channel Verification (trials=200, seed=42)")
    bb84_results = {}
    for n_dec in (32, 64):
        key_l = f"L{n_dec}"
        bb84_results[key_l] = {}
        for atk in BB84_ATTACKS:
            res = simulate_bb84_decoy_channel(n_decoys=n_dec, attack=atk, trials=200, seed=42, backend=backend)
            print(f"  L={n_dec:2d} {atk:<20} det={res['det_pct']:6.2f}% (an={res['analytic_det_pct']:6.2f}%) QBER={res['qber_pct']:5.2f}%")
            if atk == "clean":
                assert res["det_pct"] == 0.0 and res["qber_pct"] == 0.0
            elif atk == "intercept_resend_z":
                assert res["det_pct"] >= 98.0 and 21.0 <= res["qber_pct"] <= 29.0
            elif atk in ("pauli_x_100pct", "pauli_z_100pct"):
                assert res["det_pct"] == 100.0 and 45.0 <= res["qber_pct"] <= 55.0
            elif atk == "pauli_x_30pct":
                assert res["det_pct"] >= (95.0 if n_dec == 32 else 98.0) and 11.0 <= res["qber_pct"] <= 19.0
            bb84_results[key_l][atk] = res

    # ── [6d] 8x8 Noisy-Channel Sweep ──────────────────────────────────
    noisy_results = run_noisy_channel_sweep(shares["S1"], ROWS, COLS, backend)

    # ── [7] 32x32 Per-Participant Benchmark (Real RSS + Decomposed) ───
    bench_32 = None
    if args.skip_32:
        print("\n[7] 32x32 benchmark skipped (--skip-32).")
    else:
        print("\n[7] 32x32 Per-Participant Benchmark (21q+eve, shots=32768, real RSS + decomposed gates)")
        r32, c32, shots_32 = 32, 32, 32768
        g1_32 = load_set_a_img("secret_1", r32, c32)
        g2_32 = load_set_a_img("secret_2", r32, c32)
        c1_32 = load_set_a_img("cover_1", r32, c32)
        c2_32 = load_set_a_img("cover_2", r32, c32)
        c3_32 = load_set_a_img("cover_3", r32, c32)
        pad_32 = generate_random_pad(r32, c32, seed=2026)
        s1_32 = classical_encode_shares(g1_32, g2_32, c1_32, c2_32, c3_32, pad_32)["S1"]

        bench_32 = {}
        for atk in BENCH32_ATTACKS:
            rss_before = get_process_rss_mb()
            t0 = time.time()
            qc32 = build_participant_channel_circuit(s1_32, r32, c32, attack=atk)
            t_build = time.time() - t0
            res32 = get_circuit_resource_stats(qc32, decompose=True)
            t1 = time.time()
            counts32 = backend.run(qc32, shots=shots_32).result().get_counts()
            t_sim = time.time() - t1
            rss_after = get_process_rss_mb()
            peak_rss_32 = get_process_peak_rss_mb()

            parsed32 = parse_participant_channel_results(counts32, r32, c32, attack=atk)
            syn = parsed32["syndrome"]
            eve = parsed32["eve_stats"]
            print(
                f"  32x32 [{atk:<22}]: q={res32['qubits']} depth={res32['logical_depth']} "
                f"cx={res32['decomposed_cx_count']} 1q={res32['decomposed_1q_count']} "
                f"build={t_build:.2f}s sim={t_sim:.2f}s RSS={rss_before:.1f}->{rss_after:.1f} MB (peak={peak_rss_32:.1f} MB) "
                f"QPA={syn['qpa_flag_pct']:.1f}% EBA_a={syn['eba_anc_flag_pct']:.1f}% EBA_t={syn['eba_tag_flag_pct']:.1f}%"
            )
            assert parsed32["pixels_seen"] == r32 * c32
            if atk == "clean":
                assert syn["qpa_flag_pct"] == 0.0 and syn["eba_anc_flag_pct"] == 0.0 and syn["eba_tag_flag_pct"] == 0.0
            elif atk in ("eve_z_msb", "eve_z_lsb"):
                assert syn["qpa_flag_pct"] == 0.0 and syn["eba_tag_flag_pct"] == 0.0
                assert 45.0 <= syn["eba_anc_flag_pct"] <= 55.0
                assert eve["eve_mutual_info_bits"] < 0.01
            elif atk == "eve_silent_z_pair":
                assert syn["qpa_flag_pct"] == 0.0 and syn["eba_anc_flag_pct"] == 0.0 and syn["eba_tag_flag_pct"] == 0.0
                assert eve["eve_xor_match_pct"] == 100.0 and eve["eve_mutual_info_bits"] > 0.90
            elif atk == "eve_silent_7bit_parity":
                assert syn["qpa_flag_pct"] == 0.0 and syn["eba_anc_flag_pct"] == 0.0 and syn["eba_tag_flag_pct"] == 0.0
                assert eve["eve_7bit_exact_match_pct"] == 100.0
            elif atk == "even_bits_0_6":
                assert syn["qpa_flag_pct"] == 0.0 and syn["eba_anc_flag_pct"] == 0.0 and syn["eba_tag_flag_pct"] == 0.0

            bench_32[atk] = {
                "image_size": f"{r32}x{c32}",
                "shots": shots_32,
                "qubits": res32["qubits"],
                "logical_gates": res32["logical_gates"],
                "logical_depth": res32["logical_depth"],
                "decomposed_cx_count": res32["decomposed_cx_count"],
                "decomposed_1q_count": res32["decomposed_1q_count"],
                "decomp_method": res32["decomp_method"],
                "build_s": t_build,
                "sim_s": t_sim,
                "rss_before_mb": rss_before,
                "rss_after_mb": rss_after,
                "peak_rss_mb": peak_rss_32,
                **parsed32,
            }
        print("  All 32x32 benchmark assertions PASSED.")

    # Save arrays and JSON report
    for k in ("S1", "S2", "S3"):
        np.save(os.path.join(OUT_DIR, f"{k}.npy"), shares[k])
    np.save(os.path.join(OUT_DIR, "pad_K.npy"), pad_K)
    np.save(os.path.join(OUT_DIR, "R1.npy"), R1_q)
    np.save(os.path.join(OUT_DIR, "R2.npy"), R2_q)

    def sanitize(obj):
        if isinstance(obj, float) and np.isinf(obj):
            return "inf"
        if isinstance(obj, dict):
            return {k: sanitize(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [sanitize(v) for v in obj]
        return obj

    total_time = time.time() - t_all
    report = {
        "image_size": f"{ROWS}x{COLS}",
        "shots": SHOTS,
        "total_time_s": total_time,
        "encoding": {
            **enc_res,
            "build_s": t_enc_build,
            "sim_s": t_enc_sim,
            "rss_before_mb": rss_b,
            "rss_after_mb": rss_a,
            "peak_rss_mb": peak_rss_enc,
            "share_verification": share_mismatches,
        },
        "decode_verify": {"qpa": ver_qpa_sum, "eba": ver_eba_sum},
        "recovery": {
            **dec_res,
            "build_s": t_dec_build,
            "sim_s": t_dec_sim,
            "quantum_vs_classical_mismatch": {"R1": r1_mm, "R2": r2_mm},
            "msb_exact_match": msb_match,
        },
        "meaningfulness": meaningfulness,
        "recovery_8bit": recovery_8bit,
        "recovery_4bit_msb": recovery_4bit_msb,
        "tamper_30pct_S1_only": tamper_summary,
        "coherent_ghz_eba_8x8": coherent_results,
        "wire_perm_8x8_S1": wire_perm_results,
        "bb84_decoy": bb84_results,
        "noisy_channel_sweep_8x8": noisy_results,
        "benchmark_32x32": bench_32,
    }
    report_path = os.path.join(OUT_DIR, "smoke_test_8x8_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(sanitize(report), f, indent=2)
    print(f"\nTotal elapsed: {total_time:.2f}s")
    print(f"Report saved -> {report_path}")


if __name__ == "__main__":
    main()
