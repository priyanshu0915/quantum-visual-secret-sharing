# Meaningful Quantum Visual Secret Sharing (NEQR + $\mathbb{F}_{16}$ Mixing + Dual-Layer Authentication)

Reproducible simulation code, datasets, verification logs, and publication figure artifacts for the manuscript:

> **Hiding Multiple Images in Plain Sight: Meaningful Quantum Visual Secret Sharing with Dual-Layer Authentication**

All quantum circuits are executed on the exact decision-diagram simulator **MQT DDSIM** (`qiskit==2.6.3`, `mqt.ddsim==2.7.0`) on CPU. Every reported metric, table value, and figure in the repository is generated directly from executed scripts with fixed RNG seeds.

---

## Architecture Overview (Separated Three-Role Circuits)

For $n \ge 2$ grayscale 8-bit secrets $\{G_1, \dots, G_n\}$ and $n+1$ natural covers $\{C_1, \dots, C_{n+1}\}$ of size $N \times N = 2^m \times 2^m$ ($n_{\mathrm{pos}} = 2m$):

| Circuit Role | Builder (`qvss_utils.py`) | General-$n$ Qubits | $32 \times 32$, $n=2$ | $8 \times 8$, $n=2$ | Core Phase Gates ($n=2$) |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Dealer Share Generation** | `build_encoding_circuit` | $n_{\mathrm{pos}} + 24n + 20$ | **78 q** | **74 q** | 42 logical CNOTs ($\mathbb{F}_{16}$ mixing + local 4-bit pad $K$) |
| **Per-Participant Channel & Verify** | `build_participant_channel_circuit` | $n_{\mathrm{pos}} + 11$ (+ `n_eve`) | **21 q** / share | **17 q** / share | QPA (8 CX) + Full-Byte GHZ-EBA ($H$ + 9 CX) + opt. $\pi$ |
| **Zero-Ancilla MMSE Decoder** | `build_decoding_circuit` | $n_{\mathrm{pos}} + 16n + 8$ | **50 q** | **46 q** | 36 logical CNOTs + 2 $X$ (`0x08` MMSE midpoint) |

- **Secrecy core:** 4-bit per-pixel random pad $K \in \{0, \dots, 15\}$ (generated locally, discarded after encoding; never transmitted) + out-of-place $\mathbb{F}_{16} = \mathbb{F}_2[x]/(x^4 + x + 1)$ mixing with $\alpha = x$ (5 CNOTs per `add_gf16_mul_x_cx`).
- **Implementation note ($n=2$):** In `qvss_utils.py`, `S1` encodes `G2[MSB4]` and `S2` encodes `G1[MSB4]` (`S1 = K ^ G2`, `S2 = K ^ G1`, `S3 = K ^ alpha*(G1 ^ G2)`). This is an exact index swap relative to the manuscript's symmetric general-$n$ notation and leaves all metrics identical.
- **Explicit blind spots & trade-offs audited:** `even_bits_0_6`, `pauli_z_pair_0_1`, `eve_silent_z_pair`, `eve_silent_7bit_parity`, the $(2,3)$ ramp pairwise-XOR leakage trade-off, and the trusted check-qubit custody model (`qpa`, `anc`, `tag` outside untrusted channel $\mathcal{E}$, co-located at verify).

---

## Verified Key Results ($32 \times 32$ MQT DDSIM, Sets A–E, 32,768 Shots)

From `outputs/neqr_recovered_bigimages/metrics_summary.csv`, `outputs/neqr_shares_eba/set_A/encoding_meta.json`, and `outputs/neqr_recovered_bigimages/decoding_resources_summary.json`:

| Metric | Value | Notes |
| :--- | :---: | :--- |
| Share vs. Cover PSNR (`S1 / S2 / S3`) | `31.90 ± 0.23` / `31.93 ± 0.14` / `31.72 ± 0.18` dB | 5-set mean ± std |
| Recovery PSNR — MMSE (`0x08`, `G1 / G2`) | `34.72 ± 0.23` / `34.80 ± 0.22` dB | **1024/1024** exact MSB4 match on all 5 sets |
| Recovery PSNR — Zero-fill (`0x00`, `G1 / G2`) | `28.90` / `29.27` dB | Baseline comparison |
| Recovery PSNR — Random-fill (`G1 / G2`) | `31.83` / `31.73` dB | Baseline comparison (`seed=2026`) |
| 78q Dealer (Set A) | `83,995` logical gates (`42` Phase 3 CX) | `830.05 s`, peak RSS `201.52 MB` |
| 50q Decoder (Sets A–E) | `42,616–43,020` logical gates (`36` CX + `2` X) | `47.17–86.74 s`, peak RSS `204.75–334.96 MB` |

---

## Environment Setup

Tested on **Windows 11**, **Python 3.12.10** (CPU only, 16 GB RAM):

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

See `outputs/paper_figures/env_versions.json` for exact recorded package versions.

---

## Full Reproduction Pipeline

Fixed seeds: `seed=2026 + set_idx` for per-pixel random pads `K`, and `seed=42` for tampering, wire permutations, and BB84 decoys.

Run sequentially from the repository root:

```bash
# 1. Prepare deterministic 5-dataset benchmark (Sets A-E, no Lena)
python prepare_datasets.py

# 2. 8x8 full workflow, 15 coherent quantum attacks, wire perm., BB84 decoys, noisy-channel sweep, and 32x32 benchmark
python smoke_test_8x8.py

# 3. 32x32 separated Dealer (78q) + per-participant encode-verify (21q) across Sets A-E
#    (Add `--sets A` to benchmark a single set in a fresh process.)
python encoding_eba_bigger_images.py

# 4. 32x32 zero-ancilla quantum Decoder (50q) + MMSE/zero-fill/random-fill baselines + LSB leakage audit
python decoding_verification_bigger_images.py

# 5. 75 classical tamper configs (+1 baseline), 25% spatial occlusion, and consolidated security matrix
python decoding_verification_robustness_bigger_images.py

# 6. Auxiliary verification & metric summaries
python compute_all_psnr.py
python compute_8bit_psnr.py
python compute_results_metrics.py
python verify_fix.py

# 7. Regenerate Fig. 5 (256x256 algebraic visual grid + 32x32 DDSIM bit-exact check) & Fig. 6 (noisy-channel FPR)
python generate_paper_figures.py
```

---

## Repository Layout

```text
.
├── qvss_utils.py                                 # Core F_16, NEQR, QPA, GHZ-EBA, wire-perm, BB84, and decoder builders
├── prepare_datasets.py                           # Builds Sets A-E with SHA-256 manifest
├── smoke_test_8x8.py                             # 8x8 end-to-end + coherent attacks + noise sweep + 32x32 benchmark
├── encoding_eba_bigger_images.py                 # 32x32 Dealer (78q) + per-participant verify (21q)
├── decoding_verification_bigger_images.py        # 32x32 zero-ancilla Decoder (50q) + LSB leakage audit
├── decoding_verification_robustness_bigger_images.py  # 75 tamper + 6 occlusion + security_detection_matrix.csv
├── generate_paper_figures.py                     # Fig. 5 (256x256 grid) + Fig. 6 (noisy-channel FPR + PGFPlots .tex)
├── compute_all_psnr.py / compute_8bit_psnr.py / compute_results_metrics.py / verify_fix.py
├── datasets/set_{A..E}/                          # Deterministic grayscale PNG datasets (no Lena)
├── outputs/
│   ├── dataset_manifest.json                     # SHA-256 provenance of Sets A-E
│   ├── smoke_test_8x8/                           # Coherent attacks, noisy_channel_sweep.csv, report JSON
│   ├── neqr_shares_eba/set_{A..E}/               # Shares, parity/EBA maps, encoding_meta.json
│   ├── neqr_recovered_bigimages/                 # metrics_summary.csv, lsb_leakage_audit.csv, decoding_resources_summary.json
│   ├── neqr_robustness_bigimages/                # tamper/occlusion CSVs, security_detection_matrix.csv, plots
│   └── paper_figures/                            # env_versions.json, Fig. 5 PNG/PDF/JSON, Fig. 6 PNG/PDF/PGFPlots .tex
├── requirements.txt
└── README.md
```

---

## License & Citation

Manuscript under review. Please cite the accompanying paper if you use this code or datasets.
