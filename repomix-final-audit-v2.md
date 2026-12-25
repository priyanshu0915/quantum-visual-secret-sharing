# Directory Structure

```
AGENT_EXECUTION_SPEC.md
compute_8bit_psnr.py
compute_all_psnr.py
compute_results_metrics.py
convert_nbs.py
decoding_verification_bigger_images.py
decoding_verification_robustness_bigger_images.py
encoding_eba_bigger_images.py
extract_all_pdfs.py
fix_tex.py
outputs/dataset_manifest.json
outputs/neqr_recovered_bigimages/lsb_leakage_audit.csv
outputs/neqr_recovered_bigimages/metrics_summary.csv
outputs/neqr_robustness_bigimages/occlusion_results.csv
outputs/neqr_robustness_bigimages/robustness_results.csv
outputs/neqr_robustness_bigimages/security_detection_matrix.csv
outputs/neqr_shares_eba/set_A/encoding_meta.json
outputs/neqr_shares_eba/set_B/encoding_meta.json
outputs/neqr_shares_eba/set_C/encoding_meta.json
outputs/neqr_shares_eba/set_D/encoding_meta.json
outputs/neqr_shares_eba/set_E/encoding_meta.json
outputs/smoke_test_8x8/noisy_channel_sweep.csv
outputs/smoke_test_8x8/smoke_test_8x8_report.json
prepare_datasets.py
qvss_utils.py
robust_convert.py
smoke_test_8x8.py
verify_fix.py
```

# Files

## File: AGENT_EXECUTION_SPEC.md

````markdown
# QVSS Refactor, Verification & Paper-Readiness Execution Spec

## Operating Rules (Read First — Strictly Enforced)
1. **Follow this specification verbatim.** Do not invent new cryptographic primitives, do not replace QPA + Full-Byte GHZ-EBA with a different authentication scheme, and do not add features outside the phases below.
2. **Never fabricate or estimate results.** Every number written into CSVs, JSONs, plots, or `.tex` files must come directly from executed code.
3. **Fail loud.** Never silently bypass or weaken an `assert`. If a test fails, fix the root cause before moving to the next phase.
4. **Preserve reproducibility.** Fix all RNG seeds explicitly (`seed=42` for tampering/permutations/decoys, `seed=2026` for per-pixel random pads).
5. **No `tracemalloc` for simulator RAM.** MQT DDSIM allocates memory in C++; measure real process memory using `psutil.Process().memory_info().rss` (fall back to `resource.getrusage` on Linux/WSL if `psutil` is absent; install `psutil` if permitted).

---

## Target Frozen Architecture
- **Secrecy Core:** 4-bit per-pixel random pad $K \in \{0,\dots,15\}$ (generated once per image session, constant across all shots of that session) + 1-CNOT $\mathbb{F}_{16}$ ramp mixing over $\mathbb{F}_{16} = \mathbb{F}_2[x]/(x^4 + x + 1)$ with $\alpha = x$.
- **Share Equations (8-bit pixels, LSB-first bit indexing: `0..3` = LSB4, `4..7` = MSB4):**
  - Multiplication by $\alpha = x$ on a 4-bit nibble $v = (v_3, v_2, v_1, v_0)$:
    - Classical: `gf16_mul_x(v) = (((v << 1) & 0x0F) ^ (((v >> 3) & 1) * 0x03))`
    - Bit map: $w_0 = v_3$, $w_1 = v_0 \oplus v_3$, $w_2 = v_1$, $w_3 = v_2$
  - Encoding:
    - `S1[MSB4] = C1[MSB4]`, `S1[LSB4] = K ^ G2[MSB4]`
    - `S2[MSB4] = C2[MSB4]`, `S2[LSB4] = K ^ G1[MSB4]`
    - `S3[MSB4] = C3[MSB4]`, `S3[LSB4] = K ^ gf16_mul_x(G1[MSB4] ^ G2[MSB4])`
  - Decoding (zero ancillas, MMSE midpoint `0x08` in LSB4):
    - `K_rec = S3[LSB4] ^ gf16_mul_x(S1[LSB4] ^ S2[LSB4])`
    - `G1_msb = S2[LSB4] ^ K_rec = S3[LSB4] ^ gf16_mul_x(S1[LSB4]) ^ S2[LSB4] ^ gf16_mul_x(S2[LSB4])`
    - `G2_msb = S1[LSB4] ^ K_rec = S3[LSB4] ^ S1[LSB4] ^ gf16_mul_x(S1[LSB4]) ^ gf16_mul_x(S2[LSB4])`
    - `R1 = (G1_msb << 4) | 0x08`, `R2 = (G2_msb << 4) | 0x08`
- **Circuit Separation (Fixes unsplitable shared-`pos` register):**
  1. **Dealer Share Generation (`build_encoding_circuit`):** Prepares `S1, S2, S3` from `G1, G2, C1, C2, C3, K` (`npos + 68` qubits = **78 qubits** at $32\times 32$, **74 qubits** at $8\times 8$). No auth registers inside this monolithic circuit.
  2. **Per-Participant Channel Transmission & Verification (`build_participant_channel_circuit`):** Independent circuit per participant $i \in \{1,2,3\}$ with its own `pos` register: `pos[npos] + S[8] + qpa[1] + eba_anc[1] + eba_tag[1]` = **21 qubits** at $32\times 32$ (**17 qubits** at $8\times 8$), plus optional `eve[n_eve]`.
  3. **Decoding Circuit (`build_decoding_circuit`):** `pos[npos] + S1[8] + S2[8] + S3[8] + R1[8] + R2[8]` = **50 qubits** at $32\times 32$ (**46 qubits** at $8\times 8$).
- **Authentication Layer (Unchanged Primitive, Complete Attack Audit):** Keep QPA (8 CNOTs/share) + Full-Byte GHZ-EBA (`H` + 9 CNOTs/share) + wire permutation + standalone BB84 decoy channel, and add the missing blind-spot attacks (`pauli_z_pair_0_1`, `eve_silent_z_pair`, `eve_silent_7bit_parity`) plus true joint mutual information.

---

## Phase 1: Refactor `qvss_utils.py`

Apply the following exact changes to `qvss_utils.py`:

### 1.1 Add $\mathbb{F}_{16}$ Helpers and Process Memory / Gate Accounting Helpers
Add these functions:
- `gf16_mul_x(arr)`: vectorized `uint8` implementation `(((arr & 0x0F) << 1) & 0x0F) ^ ((((arr & 0x0F) >> 3) & 1) * 0x03)`.
- `generate_random_pad(rows, cols, seed=2026)`: returns `np.random.default_rng(seed).integers(0, 16, size=(rows, cols), dtype=np.uint8)`.
- `add_xor4_cx(qc, src4, dst4)`: applies `qc.cx(src4[b], dst4[b])` for `b in range(4)` (4 CNOTs).
- `add_gf16_mul_x_cx(qc, src4, dst4)`: applies 5 CNOTs implementing `dst4 ^= alpha * src4`:
  ```python
  qc.cx(src4[3], dst4[0])
  qc.cx(src4[0], dst4[1])
  qc.cx(src4[3], dst4[1])
  qc.cx(src4[1], dst4[2])
  qc.cx(src4[2], dst4[3])
  ```
- `get_process_rss_mb()`: returns current process RSS in MB via `psutil.Process(os.getpid()).memory_info().rss / (1024**2)` (fallback: `resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0` on Linux, else `float('nan')`).
- `get_circuit_resource_stats(qc, decompose=True)`: returns dict containing:
  - `qubits`: `qc.num_qubits`
  - `logical_depth`: `qc.depth()`
  - `logical_gates`: `len(qc.data)`
  - `logical_op_counts`: `dict(qc.count_ops())`
  - If `decompose=True`: transpile with `qiskit.transpile(qc, basis_gates=['cx', 'rz', 'sx', 'x'], optimization_level=0)` (use a 60s guard or decompose only single-share / 8×8 circuits if full 78-qubit transpile is slow, and for 32×32 dealer circuits compute exact decomposed `cx` / `1q` counts by summing exact decomposition of each gate type using `qc.decompose()` or transpiling one `mcx(10)` gate once and multiplying by exact `mcx` count—record which method was used in `decomp_method`).

### 1.2 Update `build_encoding_circuit` & `parse_encoding_results` (Dealer Share Generation)
- Signature: `build_encoding_circuit(secrets, covers, pad_K, rows, cols, n_secrets=2)`
- Registers: `pos(npos)`, `G1(8)`, `G2(8)`, `C1(8)`, `C2(8)`, `C3(8)`, `K(4)`, `S1(8)`, `S2(8)`, `S3(8)`. Classical: `cpos(npos)`, `cS1(8)`, `cS2(8)`, `cS3(8)`.
- Phase 1: `qc.h(pos)`.
- Phase 2: `encode_neqr` for `G1, G2, C1, C2, C3` (`bits=8`) and `pad_K` (`bits=4`).
- Phase 3 ($\mathbb{F}_{16}$ ramp, exact 42 CNOTs):
  - `S1[0..3]`: `add_xor4_cx(qc, K, S1[0:4])`; `add_xor4_cx(qc, G2[4:8], S1[0:4])`
  - `S1[4..7]`: `add_xor4_cx(qc, C1[4:8], S1[4:8])`
  - `S2[0..3]`: `add_xor4_cx(qc, K, S2[0:4])`; `add_xor4_cx(qc, G1[4:8], S2[0:4])`
  - `S2[4..7]`: `add_xor4_cx(qc, C2[4:8], S2[4:8])`
  - `S3[0..3]`: `add_xor4_cx(qc, K, S3[0:4])`; `add_gf16_mul_x_cx(qc, G1[4:8], S3[0:4])`; `add_gf16_mul_x_cx(qc, G2[4:8], S3[0:4])`
  - `S3[4..7]`: `add_xor4_cx(qc, C3[4:8], S3[4:8])`
- Measure `pos`, `S1`, `S2`, `S3`.
- Update `parse_encoding_results(counts, rows, cols)` for the 4-part bitstring (`cS3 cS2 cS1 cpos`), returning `(shares, seen_mask)` via majority vote per pixel.
- Add `classical_encode_shares(G1, G2, C1, C2, C3, pad_K)` for ground-truth verification.

### 1.3 Add Per-Participant Channel Circuit & Parser
Create `build_participant_channel_circuit(share_img, rows, cols, attack='clean', wire_perm=None)` and `parse_participant_channel_results(counts, rows, cols, attack='clean')`:
- Registers: `pos(npos)`, `S(8)`, `qpa(1)`, `eba_anc(1)`, `eba_tag(1)`, plus `eve(n_eve)` where:
  - `n_eve = 1` for `eve_z_msb`, `eve_z_lsb`, `eve_z_bit3`, `eve_silent_z_pair`
  - `n_eve = 2` for `eve_z_pair_0_1`
  - `n_eve = 7` for `eve_silent_7bit_parity`
  - `n_eve = 0` for `clean`, `pauli_x_msb`, `pauli_z_msb`, `pauli_z_lsb`, `pauli_z_pair_0_1`, `pauli_y_msb`, `xor_ff`, `lsb_flip`, `even_bits_0_6`
- Circuit sequence:
  1. `qc.h(pos)`
  2. `encode_neqr(qc, share_img, list(S), list(pos), rows, cols, npy, npx, bits=8)`
  3. `add_qpa(qc, [S], [qpa])`
  4. `add_eba(qc, [S], [eba_anc], [eba_tag])`
  5. If `wire_perm is not None`: `apply_wire_permutation(qc, S, wire_perm)`
  6. Apply channel attack on `S`:
     - `pauli_z_pair_0_1`: `qc.z(S[0]); qc.z(S[1])`
     - `eve_silent_z_pair`: `qc.cx(S[0], eve[0]); qc.cx(S[1], eve[0])`
     - `eve_silent_7bit_parity`: for `k in range(7)`: `qc.cx(S[k], eve[k]); qc.cx(S[k+1], eve[k])`
     - (Keep all existing attacks identical to current `build_coherent_eba_test_circuit`.)
  7. If `wire_perm is not None`: `unapply_wire_permutation(qc, S, wire_perm)`
  8. `uncompute_eba(qc, [S], [eba_anc], [eba_tag])`
  9. `add_qpa(qc, [S], [qpa])` (computes QPA syndrome directly: `0 = clean`, `1 = odd-weight flip`)
  10. Measure `pos`, `S`, `qpa`, `eba_anc`, `eba_tag` (and `eve` if present).
- Also add `build_participant_encode_verify_circuit(share_img, rows, cols)` (steps 1–4 + `uncompute_eba`, without second `add_qpa`) to measure clean share values + parity map + GHZ-EBA syndrome `(0,0)` for each participant independently.
- **Fix Mutual Information Calculation (CRITICAL):**
  - Add `discrete_mutual_info(joint_2d)` for arbitrary $K_M \times K_E$ contingency tables:
    $$I(M; E) = \sum_{m, e} p(m,e) \log_2 \frac{p(m,e)}{p(m)p(e)}$$
  - For `eve_z_pair_0_1` (`n_eve=2`), compute **true 4×4 joint MI** $I((S_0, S_1); (E_0, E_1))$ and store it as `eve_joint_mi_bits` AND as the primary `eve_mutual_info_bits` (still log `eve_bit0_mi_bits` and `eve_bit1_mi_bits` separately for transparency).
  - For `eve_silent_z_pair` (`n_eve=1`), compute $I(S_0 \oplus S_1; E_0)$ and `eve_xor_match_pct` (must be `100.0%`).
  - For `eve_silent_7bit_parity` (`n_eve=7`), compute the 7-bit adjacent-XOR match percentage (`eve_7bit_exact_match_pct`, must be `100.0%`) and the 128×128 empirical joint MI $I((S_0\oplus S_1, \dots, S_6\oplus S_7); E)$ in bits (log alongside `max_7bit_entropy`).

### 1.4 Update `build_decoding_circuit` & `classical_decode`
- In `build_decoding_circuit(shares, rows, cols)`:
  - Keep `pos`, `S1`, `S2`, `S3`, `R1`, `R2` (50 qubits at $32\times 32$).
  - Phase R1 (18 CNOTs + 1 X):
    - `qc.x(R1[3])`
    - `add_xor4_cx(qc, S3[0:4], R1[4:8])`
    - `add_gf16_mul_x_cx(qc, S1[0:4], R1[4:8])`
    - `add_xor4_cx(qc, S2[0:4], R1[4:8])`
    - `add_gf16_mul_x_cx(qc, S2[0:4], R1[4:8])`
  - Phase R2 (18 CNOTs + 1 X):
    - `qc.x(R2[3])`
    - `add_xor4_cx(qc, S3[0:4], R2[4:8])`
    - `add_xor4_cx(qc, S1[0:4], R2[4:8])`
    - `add_gf16_mul_x_cx(qc, S1[0:4], R2[4:8])`
    - `add_gf16_mul_x_cx(qc, S2[0:4], R2[4:8])`
- In `classical_decode(shares, rows, cols)`:
  - Implement exact $\mathbb{F}_{16}$ ramp decode returning `(R1, R2)` with `0x08` MMSE midpoint. Remove unused `S1_lsb` variable.
- Remove the dead no-op `extract_secret_nibble(R1, R2)` (update all callers across all scripts to use `(R1, R2)` directly).
- Update `apply_tampering()` docstring to explicitly list `'even_bits_0_6'` and add `apply_occlusion(shares, mode, target, rows, cols)` supporting:
  - `'block_25pct'`: sets central quarter `[rows//4 : 3*rows//4, cols//4 : 3*cols//4] = 0`
  - `'strip_25pct'`: sets horizontal middle band `[3*rows//8 : 5*rows//8, :] = 0`
- Fix `simulate_bb84_decoy_channel()` docstring so it accurately describes the 1-qubit / 2-qubit batched-shot product-state execution (remove the inaccurate "chunked at <=32 decoys per circuit" comment).

---

## Phase 2: Populate Multi-Image Standard Datasets (5 Sets: `set_A` through `set_E`)
Do **not** use Lena. Create a deterministic script `prepare_datasets.py` that:
1. Keeps existing `secret_1`, `secret_2`, `cover_1`, `cover_2`, `cover_3` in `PROJECT_ROOT` as **Set A** (record exact filenames and SHA-256 hashes).
2. Populates **Sets B, C, D, E** in `PROJECT_ROOT` using reproducible built-in `skimage.data` grayscale images (converted to `uint8` grayscale if RGB) and/or existing images already available in `qvss_sanity_check/`.

---

## Phase 3: Update Core Pipeline Scripts

### 3.1 `encoding_eba_bigger_images.py`
- Update `IMAGE_SETS` to include all 5 sets (`A, B, C, D, E`).
- For each set at $32\times 32$ (`SHOTS = 32768`):
  1. Generate `pad_K = generate_random_pad(rows, cols, seed=2026 + set_idx)` and save `pad_K.npy` in `set_<label>/`.
  2. Run Dealer Share Generation (`build_encoding_circuit`, 78 qubits) on MQT DDSIM, assert 1024/1024 exact match against `classical_encode_shares(...)`, log build time, sim time, RSS MB (`get_process_rss_mb`), and logical + decomposed gate stats.
  3. Run Per-Participant Encode-Verify (`build_participant_encode_verify_circuit`, 21 qubits) independently for `S1`, `S2`, `S3` to produce per-participant `parity_map_S*.npy`, `eba_map_S*.npy`, QPA/EBA stats, and per-participant circuit resource stats.
  4. Save all metrics to `set_<label>/encoding_meta.json`.
  5. **Fix `save_eba_plot()`:** Replace all `"Bell |Φ+⟩"` and `"EBA (Bell corr.)"` labels with `"Full-Byte GHZ-EBA (clean syndrome = (0,0))"`.

### 3.2 `decoding_verification_bigger_images.py`
- Auto-discover all 5 sets (`A, B, C, D, E`).
- Run per-participant 21-qubit decode-side verification (`build_participant_encode_verify_circuit`) and 50-qubit quantum decoding (`build_decoding_circuit`).
- Compute and save to `outputs/neqr_recovered_bigimages/`:
  - `metrics_summary.csv`: per-set AND aggregate `mean ± std` across all 5 sets for `S1_vs_C1`, `S2_vs_C2`, `S3_vs_C3`, `G1 (8-bit MMSE)`, `G2 (8-bit MMSE)`, plus exact baseline comparisons for `G1/G2` under **zero-fill (`0x00`)** and **random low-nibble fill (Meghrajani et al. 2025 style, fixed seed)** to prove the exact MMSE gain.
  - `lsb_leakage_audit.csv`: LSB nibble entropy (max 4.0) and H/V/D correlations for **single shares** (`S1, S2, S3`) AND **pairwise XORs** (`S1^S2`, `S2^S3`, `S1^S3`).
- **Fix `plot_qpa_eba_tamper()`:** Relabel Row 3 honestly as `"Classical MSB-7 Diff Map (EBA tag proxy)"` instead of claiming it was produced by a quantum GHZ-EBA circuit, and remove any `"Bell"` strings.

### 3.3 `decoding_verification_robustness_bigger_images.py`
- Run the full classical tamper sweep on `set_A` (76 conditions: 5 levels × 5 modes × 3 targets + 1 baseline) using the new $\mathbb{F}_{16}$ ramp decoder.
- **Fix Plot 4 (`g1_g2_asymmetry.png`):** Rename/retitle accurately to `"Coupled G1/G2 Sensitivity Under F_16 Ramp (LSB4 vs MSB4 Tampering)"`.
- **Add Spatial Occlusion Test:** Run `block_25pct` and `strip_25pct` on `S1_only`, `S3_only`, and `all` shares; save `occlusion_results.csv` and `occlusion_localization.png`.
- Regenerate `security_detection_matrix.csv` pulling the updated 8×8 and 32×32 coherent quantum results (including `pauli_z_pair_0_1`, `eve_silent_z_pair`, `eve_silent_7bit_parity`, and true joint MI for `eve_z_pair_0_1`).

### 3.4 `smoke_test_8x8.py`
- Sections `[1]`–`[5]`: 8×8 Dealer encoding (74q), per-participant verify (17q), quantum decoding (46q), metrics, classical tamper check.
- Section `[6]`: 15 coherent quantum attacks on 17-qubit 8×8 `S1` (all 12 existing + `pauli_z_pair_0_1`, `eve_silent_z_pair`, `eve_silent_7bit_parity`) with strict assertions.
- Sections `[6b]` & `[6c]`: wire permutation + BB84 decoy verification (`L=32`, `L=64`).
- Section `[6d]`: 8×8 noisy-channel sweep ($p \in \{0.001, 0.005, 0.01, 0.02, 0.05\}$; `bit_flip`, `phase_flip`, `depolarizing`) → `outputs/smoke_test_8x8/noisy_channel_sweep.csv` and `smoke_test_8x8_report.json`.
- Section `[7]`: 32×32 benchmark (21q, `SHOTS=32768`) on `clean`, `eve_z_msb`, `eve_z_lsb`, `eve_silent_z_pair`, `eve_silent_7bit_parity`, `even_bits_0_6`; real RSS + decomposed gates (no `tracemalloc`).

---

## Phase 4: Clean Up Utility & Manuscript Scripts
- `compute_all_psnr.py`, `compute_8bit_psnr.py`, `verify_fix.py`, `compute_results_metrics.py`, `fix_tex.py`, `robust_convert.py`.

---

## Phase 5: Final Execution & Verification Checklist
1. `python prepare_datasets.py`
2. `python smoke_test_8x8.py`
3. `python encoding_eba_bigger_images.py`
4. `python decoding_verification_bigger_images.py`
5. `python decoding_verification_robustness_bigger_images.py`
6. `python compute_all_psnr.py && python compute_8bit_psnr.py && python compute_results_metrics.py && python verify_fix.py`

### Mandatory Acceptance Criteria
- All 5 image sets (`A`–`E`) encoded & decoded at 32×32 with **1024/1024** exact MSB4 match on both `G1` and `G2`, 8-bit MMSE PSNR >= 30.07 dB (avg ~34.5–34.9 dB), Share-vs-Cover PSNR ~31.4–32.0 dB.
- Single-share `lsb_leakage_audit.csv`: `S1, S2, S3` LSB entropy >= 3.95 bits and `|H|, |V|, |D| < 0.12` across all 5 sets.
- `security_detection_matrix.csv` includes `pauli_z_pair_0_1` (0% alarm), `eve_silent_z_pair` (0% alarm, 100% XOR match, MI ≈ 1.0 bit), `eve_silent_7bit_parity` (0% alarm, 100% 7-bit parity match), and `eve_z_pair_0_1` with true joint MI ≈ 1.0 bit.
- `noisy_channel_sweep.csv` and `occlusion_results.csv` generated with valid non-NaN entries.
- Zero `tracemalloc` references remaining; real process RSS (MB) and decomposed `cx`/`1q` gate counts logged for 8×8 and 32×32.
- Zero occurrences of `"Bell |Φ+"`, `"28-29 dB"`, `"72 attack"`, or `"100% determinism"` across all `.py` files.
````

## File: compute_8bit_psnr.py

```python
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
```

## File: compute_all_psnr.py

```python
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
```

## File: compute_results_metrics.py

```python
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
```

## File: convert_nbs.py

```python
import os
import nbformat
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
OUT_DIR = os.path.join(SCRIPT_DIR, 'outputs', 'converted_nbs')
os.makedirs(OUT_DIR, exist_ok=True)

files = [
    'qvss_utils.ipynb',
    'encoding_eba_bigger_images.ipynb', 
    'decoding_verification_bigger_images.ipynb', 
    'decoding_verification_robustness_bigger_images.ipynb'
]

for f in files:
    try:
        nb_path = os.path.join(PROJECT_ROOT, f)
        nb = nbformat.read(nb_path, as_version=4)
        out_name = os.path.join(OUT_DIR, f.replace('.ipynb', '.py'))
        
        with open(out_name, 'w', encoding='utf-8') as out_f:
            for cell in nb.cells:
                if cell.cell_type == 'code':
                    out_f.write(cell.source + '\n\n')
        print(f"Converted {f} to {out_name}")
    except Exception as e:
        print(f"Failed to convert {f}: {e}")
```

## File: decoding_verification_bigger_images.py

```python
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
    eba_accuracy,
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
    t0 = time.time()
    qc = build_decoding_circuit(shares, ROWS, COLS)
    counts = SIM_BACKEND.run(qc, shots=SHOTS).result().get_counts()
    elapsed = time.time() - t0
    rec = parse_recovery(counts, ROWS, COLS)
    R1, R2 = rec['R1'], rec['R2']
    R1_c, R2_c = classical_decode(shares, ROWS, COLS, fill_mode='mmse')
    assert int(np.sum(R1 != R1_c)) == 0, f"Set {label} R1 quantum vs classical mismatch"
    assert int(np.sum(R2 != R2_c)) == 0, f"Set {label} R2 quantum vs classical mismatch"

    g1_msb = int(np.sum((originals['G1'] >> 4) == (R1 >> 4)))
    g2_msb = int(np.sum((originals['G2'] >> 4) == (R2 >> 4)))
    print(f"  q={qc.num_qubits} sim={elapsed:.2f}s MSB4 match: G1={g1_msb}/{ROWS*COLS}, G2={g2_msb}/{ROWS*COLS}")
    assert g1_msb == ROWS * COLS and g2_msb == ROWS * COLS
    return R1, R2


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
    all_metrics, all_lsb = [], []
    for label in IMAGE_SETS:
        print(f"\n{'=' * 60}\n  IMAGE SET: {label}\n{'=' * 60}")
        shares, parity_maps, eba_maps, originals, _ = load_set(label)
        run_decode_verification(shares, parity_maps, eba_maps, label=f'{label}_clean')
        R1, R2 = run_secret_recovery(shares, originals, label=label)
        mdf, ldf = statistical_analysis(originals, shares, R1, R2, label=label)
        all_metrics.append(mdf)
        all_lsb.append(ldf)

        set_out = os.path.join(OUT_DIR, f'set_{label}')
        os.makedirs(set_out, exist_ok=True)
        plot_visual_pipeline(originals, shares, R1, R2, label=label, out_dir=set_out)
        plot_histograms(originals, shares, label=label, out_dir=set_out)
        plot_qpa_eba_tamper(shares, parity_maps, eba_maps, label=label, out_dir=set_out)
        np.save(os.path.join(set_out, 'R1.npy'), R1)
        np.save(os.path.join(set_out, 'R2.npy'), R2)
        cv2.imwrite(os.path.join(set_out, 'G1_recovered.png'), R1)
        cv2.imwrite(os.path.join(set_out, 'G2_recovered.png'), R2)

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
```

## File: decoding_verification_robustness_bigger_images.py

```python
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
```

## File: encoding_eba_bigger_images.py

```python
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

    shares, seen_mask = parse_encoding_results(counts_enc, rows, cols)
    n_seen = int(seen_mask.sum())
    print(
        f"  [Dealer] q={qc_enc.num_qubits} depth={dealer_res['logical_depth']} "
        f"gates={dealer_res['logical_gates']} cx_decomp={dealer_res['decomposed_cx_count']} "
        f"1q_decomp={dealer_res['decomposed_1q_count']} "
        f"build={dealer_build_t:.2f}s sim={dealer_sim_t:.2f}s "
        f"RSS={rss_dealer_before:.1f}->{rss_dealer_after:.1f} MB seen={n_seen}/{rows*cols}"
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
            'pixels_seen': p_seen,
        }
        print(
            f"  [Verify {sname}] q={qc_p.num_qubits} depth={p_res['logical_depth']} "
            f"cx_decomp={p_res['decomposed_cx_count']} 1q_decomp={p_res['decomposed_1q_count']} "
            f"sim={p_sim_t:.2f}s RSS={rss_p_before:.1f}->{rss_p_after:.1f} MB OK"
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
    print("=" * 70)
    print("QVSS ENCODING — NEQR + Random Pad K + F_16 Ramp + Separated QPA/GHZ-EBA")
    print("=" * 70)
    for set_idx, label in enumerate(SET_LABELS):
        secrets, covers = load_set_images(label, ROWS, COLS)
        run_set(secrets, covers, set_idx, label, ROWS, COLS)
    print("\nDONE. Run decoding_verification_bigger_images.py next.")


if __name__ == '__main__':
    main()
```

## File: extract_all_pdfs.py

```python
"""
Extract text from all literature PDFs for study.
"""
import os, json
import PyPDF2

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

folders = [
    os.path.join(PROJECT_ROOT, 'QVSS_literature_survey'),
    os.path.join(PROJECT_ROOT, 'meaningful_secret_sharing'),
]

out_dir = os.path.join(SCRIPT_DIR, 'outputs', '_pdf_extracts')
os.makedirs(out_dir, exist_ok=True)

for folder in folders:
    folder_name = os.path.basename(folder)
    print(f"\n{'='*70}")
    print(f"FOLDER: {folder_name}")
    print(f"{'='*70}")
    
    for fname in sorted(os.listdir(folder)):
        if not fname.lower().endswith('.pdf'):
            continue
        fpath = os.path.join(folder, fname)
        base = os.path.splitext(fname)[0]
        
        try:
            reader = PyPDF2.PdfReader(fpath)
            all_text = []
            for page in reader.pages:
                t = page.extract_text()
                if t:
                    all_text.append(t)
            
            full_text = '\n\n'.join(all_text)
            
            # Save extracted text
            out_file = os.path.join(out_dir, f"{folder_name}__{base}.txt")
            with open(out_file, 'w', encoding='utf-8') as f:
                f.write(full_text)
            
            # Print summary
            n_pages = len(reader.pages)
            n_chars = len(full_text)
            # Get first 500 chars as preview
            preview = full_text[:500].replace('\n', ' ').strip()
            print(f"\n  [{fname}] — {n_pages} pages, {n_chars} chars")
            print(f"    Preview: {preview[:200]}...")
            
        except Exception as e:
            print(f"\n  [{fname}] — ERROR: {e}")

print(f"\n\nAll extracts saved to: {out_dir}")
```

## File: fix_tex.py

```python
"""
DEPRECATED safe TeX math cleanup helper.
Previously ran blind t.replace('$$', '$'), which broke valid display-math blocks.
Now performs only targeted fixes for known malformed inline tokens while leaving
valid $$...$$ display-math blocks untouched.
"""
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def fix_known_inline_tokens(text):
    text = text.replace('$$2^n$+1$', '$2^n+1$')
    text = text.replace('$$$2^n$+1$$', '$2^n+1$')
    return text


def main():
    tex_path = os.path.join(SCRIPT_DIR, 'outputs', 'final_paper_fixed.tex')
    if not os.path.exists(tex_path):
        raise FileNotFoundError(f"Missing input TeX file: {tex_path}")
    with open(tex_path, 'r', encoding='utf-8') as f:
        t = f.read()
    t_fixed = fix_known_inline_tokens(t)
    with open(tex_path, 'w', encoding='utf-8') as f:
        f.write(t_fixed)


if __name__ == '__main__':
    main()
```

## File: outputs/dataset_manifest.json

```json
{
  "skimage_available": false,
  "lena_used": false,
  "note": "Sets A, B, C use 15 distinct local grayscale TIFF/TIFF images (cover_3_C.tif skipped as byte-for-byte duplicate of cover_2.tif). Set D combines the remaining 3 unique local TIFFs with 2 deterministic synthetic grayscale patterns; Set E uses 5 deterministic synthetic grayscale patterns because scikit-image is absent from this offline venv.",
  "sets": {
    "A": {
      "secret_1": {
        "kind": "local_tiff",
        "source_path": "d:\\MSU\\paper_2_documentation\\secret_1.tif",
        "source_sha256": "90083845dc04d9046903cc06a385d364edfd31541dbd100c8994584886146032",
        "saved_png": "d:\\MSU\\paper_2_documentation\\qvss_sanity_check\\datasets\\set_A\\secret_1.png",
        "saved_sha256": "e8e3241041df09dd99895d4f6c6607cfac3afa03d13264ef95b8f3f5b2476493",
        "shape": [
          512,
          512
        ],
        "dtype": "uint8",
        "mean": 136.544,
        "std": 57.786
      },
      "secret_2": {
        "kind": "local_tiff",
        "source_path": "d:\\MSU\\paper_2_documentation\\secret_2.tif",
        "source_sha256": "4f81512cde02c872aad5c46b6d323cacf7e3179f381cf03eaf0342520eb035ec",
        "saved_png": "d:\\MSU\\paper_2_documentation\\qvss_sanity_check\\datasets\\set_A\\secret_2.png",
        "saved_sha256": "525c85400d98229e42184cc42d667074ff210ba7799e887b80e2ce4767f81653",
        "shape": [
          512,
          512
        ],
        "dtype": "uint8",
        "mean": 178.016,
        "std": 46.249
      },
      "cover_1": {
        "kind": "local_tiff",
        "source_path": "d:\\MSU\\paper_2_documentation\\cover_1.tif",
        "source_sha256": "76d8a8133656ba5850ea5cd74c81c604b5fe4b6401f55837bbd54b758fc86c23",
        "saved_png": "d:\\MSU\\paper_2_documentation\\qvss_sanity_check\\datasets\\set_A\\cover_1.png",
        "saved_sha256": "6de21e57660729b15b75502a6c1b72b422ed6ba8e19468006641d4087a01f084",
        "shape": [
          512,
          512
        ],
        "dtype": "uint8",
        "mean": 114.132,
        "std": 54.29
      },
      "cover_2": {
        "kind": "local_tiff",
        "source_path": "d:\\MSU\\paper_2_documentation\\cover_2.tif",
        "source_sha256": "ff48b11d255d799342822bc6f758658fcefa3fa0c1b980c187fe28727ce785b7",
        "saved_png": "d:\\MSU\\paper_2_documentation\\qvss_sanity_check\\datasets\\set_A\\cover_2.png",
        "saved_sha256": "52cae7ad19478906c0192cf5fffad93d799ef8b69557a364c480ea1956f702f4",
        "shape": [
          512,
          512
        ],
        "dtype": "uint8",
        "mean": 135.084,
        "std": 42.375
      },
      "cover_3": {
        "kind": "local_tiff",
        "source_path": "d:\\MSU\\paper_2_documentation\\cover_3.tif",
        "source_sha256": "ec6fa304e21983c91659ccb0b636ebe9695153c43e1c9ca8c25eb9a01047b8ac",
        "saved_png": "d:\\MSU\\paper_2_documentation\\qvss_sanity_check\\datasets\\set_A\\cover_3.png",
        "saved_sha256": "5508d37e75463e4d7d04ba9520504b69e8b46ec4a569b0bf090ff9add558cc96",
        "shape": [
          512,
          512
        ],
        "dtype": "uint8",
        "mean": 107.837,
        "std": 61.66
      }
    },
    "B": {
      "secret_1": {
        "kind": "local_tiff",
        "source_path": "d:\\MSU\\paper_2_documentation\\qvss_sanity_check\\secret_1_B.tiff",
        "source_sha256": "6bc7319b1e3b44ce0b2a571ac39a28bac94437d812057d1afb2cf78ea3a9a35f",
        "saved_png": "d:\\MSU\\paper_2_documentation\\qvss_sanity_check\\datasets\\set_B\\secret_1.png",
        "saved_sha256": "6c158aed54f2da8f7104126946f10e3a85cbb88bd76e0de5ef01c56470888ae9",
        "shape": [
          512,
          512
        ],
        "dtype": "uint8",
        "mean": 129.708,
        "std": 46.677
      },
      "secret_2": {
        "kind": "local_tiff",
        "source_path": "d:\\MSU\\paper_2_documentation\\qvss_sanity_check\\secret_2_B.tiff",
        "source_sha256": "046ade1c2ee9a92117a0373b54db79d27e2fdc724649c7c15ae3fdb95fca0522",
        "saved_png": "d:\\MSU\\paper_2_documentation\\qvss_sanity_check\\datasets\\set_B\\secret_2.png",
        "saved_sha256": "10584350a34274299003a1a534cd8d05fef211b6a17cdeaa201b3cd4f121265b",
        "shape": [
          256,
          256
        ],
        "dtype": "uint8",
        "mean": 140.507,
        "std": 45.342
      },
      "cover_1": {
        "kind": "local_tiff",
        "source_path": "d:\\MSU\\paper_2_documentation\\qvss_sanity_check\\cover_1_B.tiff",
        "source_sha256": "ec07e39dd5a342e91d56852a971d45bd3ec31ccca778ade7ebcfe47a2fc215ac",
        "saved_png": "d:\\MSU\\paper_2_documentation\\qvss_sanity_check\\datasets\\set_B\\cover_1.png",
        "saved_sha256": "5843529e1c5a4db7dcc007d3026c77b8d3c79e2c640f7936c4e4e1d910a8b263",
        "shape": [
          256,
          256
        ],
        "dtype": "uint8",
        "mean": 185.98,
        "std": 57.249
      },
      "cover_2": {
        "kind": "local_tiff",
        "source_path": "d:\\MSU\\paper_2_documentation\\qvss_sanity_check\\cover_2_B.tiff",
        "source_sha256": "d42dc6b19d2f041a0ada000ac8d028e9caa9a3a4a1f4396110191ecf137a7050",
        "saved_png": "d:\\MSU\\paper_2_documentation\\qvss_sanity_check\\datasets\\set_B\\cover_2.png",
        "saved_sha256": "aff717796d068511df441d3d503664ded79c6e0e5a2a57400b56e64a2bff847e",
        "shape": [
          256,
          256
        ],
        "dtype": "uint8",
        "mean": 104.47,
        "std": 42.358
      },
      "cover_3": {
        "kind": "local_tiff",
        "source_path": "d:\\MSU\\paper_2_documentation\\qvss_sanity_check\\cover_3_B.tiff",
        "source_sha256": "20654c370b0197d5c874a686e07c47642abc953790c5d0da23dacfd301f4a18d",
        "saved_png": "d:\\MSU\\paper_2_documentation\\qvss_sanity_check\\datasets\\set_B\\cover_3.png",
        "saved_sha256": "156bc470a691c96800b003ace8f390de73815d6ede7cb0a05c5336d7ca8fcab6",
        "shape": [
          1024,
          1024
        ],
        "dtype": "uint8",
        "mean": 89.008,
        "std": 57.929
      }
    },
    "C": {
      "secret_1": {
        "kind": "local_tiff",
        "source_path": "d:\\MSU\\paper_2_documentation\\qvss_sanity_check\\secret_1_C.tiff",
        "source_sha256": "0cfb76e14c42fa22d5844b9f933376650a570f22725e3c040a6001c2e5db6a27",
        "saved_png": "d:\\MSU\\paper_2_documentation\\qvss_sanity_check\\datasets\\set_C\\secret_1.png",
        "saved_sha256": "828c9afe52b65ee8b9c555579f4b69815f572e528ed8bf3084ff48f2d089c4b4",
        "shape": [
          512,
          512
        ],
        "dtype": "uint8",
        "mean": 175.335,
        "std": 22.119
      },
      "secret_2": {
        "kind": "local_tiff",
        "source_path": "d:\\MSU\\paper_2_documentation\\qvss_sanity_check\\secret_2_C.tiff",
        "source_sha256": "501b4c95fda546a860c54c547a25f35bd84382171df7278bd7f7545316c57b70",
        "saved_png": "d:\\MSU\\paper_2_documentation\\qvss_sanity_check\\datasets\\set_C\\secret_2.png",
        "saved_sha256": "aee89fccd6b37af43b0c819d8d028a978782965a9d4155beb19ddcc66eecad3c",
        "shape": [
          512,
          512
        ],
        "dtype": "uint8",
        "mean": 108.239,
        "std": 24.149
      },
      "cover_1": {
        "kind": "local_tiff",
        "source_path": "d:\\MSU\\paper_2_documentation\\qvss_sanity_check\\cover_1_C.tiff",
        "source_sha256": "8cf6aac78f3e501b0658238704c941fb0df2940de1a95bb889e47cf3ba511731",
        "saved_png": "d:\\MSU\\paper_2_documentation\\qvss_sanity_check\\datasets\\set_C\\cover_1.png",
        "saved_sha256": "15784726ec11e78d0ffa2447e091721dfc050176b783262c4b00629d20d21b43",
        "shape": [
          512,
          512
        ],
        "dtype": "uint8",
        "mean": 127.188,
        "std": 24.109
      },
      "cover_2": {
        "kind": "local_tiff",
        "source_path": "d:\\MSU\\paper_2_documentation\\qvss_sanity_check\\cover_2_C.tiff",
        "source_sha256": "92842996ce10ced24f387e08cde93059be8dde2c4e236848806ec6392d054ab3",
        "saved_png": "d:\\MSU\\paper_2_documentation\\qvss_sanity_check\\datasets\\set_C\\cover_2.png",
        "saved_sha256": "60446755f963dba30b14808fdc23d1027dffeb9cf743156975a995310d29835c",
        "shape": [
          512,
          512
        ],
        "dtype": "uint8",
        "mean": 125.604,
        "std": 35.945
      },
      "cover_3": {
        "kind": "local_tiff",
        "source_path": "d:\\MSU\\paper_2_documentation\\cover_4.tif",
        "source_sha256": "236c10194ee2ebca5f48b6558067d1ed99507c0bf54bb17759ee99b15848c4b8",
        "saved_png": "d:\\MSU\\paper_2_documentation\\qvss_sanity_check\\datasets\\set_C\\cover_3.png",
        "saved_sha256": "1bba50b4b5ef91fecc35e8d553b468866aaa6c7694975de13551815e8065dfb9",
        "shape": [
          512,
          512
        ],
        "dtype": "uint8",
        "mean": 128.479,
        "std": 39.926
      }
    },
    "D": {
      "secret_1": {
        "kind": "local_tiff",
        "source_path": "d:\\MSU\\paper_2_documentation\\secret_3.tif",
        "source_sha256": "83d4bd2ae840f52cb54529d982c9a9d1e3e8c97370a26b10715f2b03ddfeb61f",
        "saved_png": "d:\\MSU\\paper_2_documentation\\qvss_sanity_check\\datasets\\set_D\\secret_1.png",
        "saved_sha256": "f202e36dc4838a6145603da8cc34b896451369ac0afe3194ad6d4ecdeb63a566",
        "shape": [
          512,
          512
        ],
        "dtype": "uint8",
        "mean": 124.371,
        "std": 65.567
      },
      "secret_2": {
        "kind": "local_tiff",
        "source_path": "d:\\MSU\\paper_2_documentation\\secret_4.tif",
        "source_sha256": "539455e7ed9dd1f6edeee1f0cbbb4be072d6ef61bb8ed737b412094e1f7a366f",
        "saved_png": "d:\\MSU\\paper_2_documentation\\qvss_sanity_check\\datasets\\set_D\\secret_2.png",
        "saved_sha256": "8861e7d39945219f42d0dd53fd454ce6c5e267f6f8f88876a97776e3f3d711aa",
        "shape": [
          512,
          512
        ],
        "dtype": "uint8",
        "mean": 120.9,
        "std": 44.375
      },
      "cover_1": {
        "kind": "local_tiff",
        "source_path": "d:\\MSU\\paper_2_documentation\\cover_5.tif",
        "source_sha256": "2a9cb66cd4eaf51426b32d31aa84d695ae9be42bbff7222f9aa7275ef271c002",
        "saved_png": "d:\\MSU\\paper_2_documentation\\qvss_sanity_check\\datasets\\set_D\\cover_1.png",
        "saved_sha256": "d130e36fee878bf211c11615acc72a5ae865a2ab85165e0636a025494d806753",
        "shape": [
          512,
          512
        ],
        "dtype": "uint8",
        "mean": 111.64,
        "std": 47.635
      },
      "cover_2": {
        "kind": "synthetic_deterministic",
        "pattern": "checkerboard_grad",
        "seed": 20261,
        "saved_png": "d:\\MSU\\paper_2_documentation\\qvss_sanity_check\\datasets\\set_D\\cover_2.png",
        "saved_sha256": "4d9574811bf1ee4c6d3726ba63ca675477cbd37051bb758542fcb575ae776bf5",
        "shape": [
          256,
          256
        ],
        "dtype": "uint8",
        "mean": 132.504,
        "std": 71.318
      },
      "cover_3": {
        "kind": "synthetic_deterministic",
        "pattern": "concentric_rings",
        "seed": 20262,
        "saved_png": "d:\\MSU\\paper_2_documentation\\qvss_sanity_check\\datasets\\set_D\\cover_3.png",
        "saved_sha256": "1a3eeb1dc2fcd0c7f331806bac8ab8b5e26d92021c95305c4647fa57aef7dfcd",
        "shape": [
          256,
          256
        ],
        "dtype": "uint8",
        "mean": 128.448,
        "std": 81.477
      }
    },
    "E": {
      "secret_1": {
        "kind": "synthetic_deterministic",
        "pattern": "fbm_cloud",
        "seed": 20263,
        "saved_png": "d:\\MSU\\paper_2_documentation\\qvss_sanity_check\\datasets\\set_E\\secret_1.png",
        "saved_sha256": "8c22e276d7322bd41c9c2d20b3fa805da5f688010104075201075883d84487bb",
        "shape": [
          256,
          256
        ],
        "dtype": "uint8",
        "mean": 121.562,
        "std": 28.959
      },
      "secret_2": {
        "kind": "synthetic_deterministic",
        "pattern": "bars_diag",
        "seed": 20264,
        "saved_png": "d:\\MSU\\paper_2_documentation\\qvss_sanity_check\\datasets\\set_E\\secret_2.png",
        "saved_sha256": "714a6720ac2d402b1d1ebc5723dc9fe2c93c6df2ef19e0415072dbb641fc4fd8",
        "shape": [
          256,
          256
        ],
        "dtype": "uint8",
        "mean": 119.353,
        "std": 60.655
      },
      "cover_1": {
        "kind": "synthetic_deterministic",
        "pattern": "gaussian_blobs",
        "seed": 20265,
        "saved_png": "d:\\MSU\\paper_2_documentation\\qvss_sanity_check\\datasets\\set_E\\cover_1.png",
        "saved_sha256": "eb945bc740fbdd8a63ba705a4294b2e9438450a76f875e7d564dcc109e5c3f6b",
        "shape": [
          256,
          256
        ],
        "dtype": "uint8",
        "mean": 84.039,
        "std": 53.516
      },
      "cover_2": {
        "kind": "synthetic_deterministic",
        "pattern": "brick_grid",
        "seed": 20266,
        "saved_png": "d:\\MSU\\paper_2_documentation\\qvss_sanity_check\\datasets\\set_E\\cover_2.png",
        "saved_sha256": "6c22dbdbf6ea3dc6be5025242216f582117fae3be7df1a0063f783a30cb0dfa2",
        "shape": [
          256,
          256
        ],
        "dtype": "uint8",
        "mean": 106.076,
        "std": 48.266
      },
      "cover_3": {
        "kind": "synthetic_deterministic",
        "pattern": "zone_plate",
        "seed": 20267,
        "saved_png": "d:\\MSU\\paper_2_documentation\\qvss_sanity_check\\datasets\\set_E\\cover_3.png",
        "saved_sha256": "745295052fb24926283f0db8625427d1e31437033cd9a31f7190563fafedd8f7",
        "shape": [
          256,
          256
        ],
        "dtype": "uint8",
        "mean": 127.878,
        "std": 81.387
      }
    }
  }
}
```

## File: outputs/neqr_recovered_bigimages/lsb_leakage_audit.csv

```csv
label,category,image,lsb_entropy,H,V,D
A,secret,G1,3.49191810965849,0.3789465853244071,0.3268216854896788,0.3026041397655472
A,secret,G2,3.9771874952940127,0.1615129796453373,0.11328378435873047,0.08059804860310374
A,single_share,S1,3.9898444020432855,-0.027475801295668595,-0.003788260811216829,-0.032936384401006574
A,single_share,S2,3.987158535225948,-0.022122289718266432,0.03907740134013482,-0.003414359194833819
A,single_share,S3,3.992414062915548,0.051775536902275196,-0.01697035554249059,0.023162475050381725
A,pairwise_xor,S1^S2,3.7028532272468055,0.5738861167296342,0.4645286212811455,0.40948559920746447
A,pairwise_xor,S2^S3,3.7491489834594525,0.4524489953073538,0.31826949444757857,0.29682770438688744
A,pairwise_xor,S1^S3,3.735915707030422,0.4414436928435777,0.30263515473688984,0.27544433363821075
B,secret,G1,3.9926523139036583,0.12063263490348598,0.05116895310031881,0.09718812689183531
B,secret,G2,3.9947013354263734,-0.013571932925410101,0.012081583893577061,-0.03229296499876356
B,single_share,S1,3.99139663346951,-0.018573114388656303,-0.06498916865817891,0.033786970512420966
B,single_share,S2,3.9935564525519567,0.0002787317789910768,-0.006281267313190279,-0.04838742643997301
B,single_share,S3,3.9904193848743486,-0.014940489115312318,-0.006087512532855228,0.013890839742453634
B,pairwise_xor,S1^S2,3.5657322532604434,0.23073304546534082,0.12653734061134267,0.11151195051888728
B,pairwise_xor,S2^S3,3.966638063517589,0.19191750577386926,0.024843655903432207,0.10886998480805629
B,pairwise_xor,S1^S3,3.773418538943192,0.3242271266071141,0.17280053877869614,0.13330742825686473
C,secret,G1,3.9657479948489867,0.5452532230034781,0.446120401265766,0.4350244302497725
C,secret,G2,3.9943329595375605,-0.0511824055196856,0.03311857024075251,0.006749319147919649
C,single_share,S1,3.994467221500462,-0.021137009440003972,-0.04368821644735804,-0.030918301769268745
C,single_share,S2,3.9911157949445677,-0.010828669053664367,-0.0338938976599159,-0.04241866533839913
C,single_share,S3,3.9879401024796097,0.01790495013279425,-0.03386393353328794,-0.028115413604229242
C,pairwise_xor,S1^S2,2.570574070236562,0.4133995024995702,0.34810255017590375,0.2856888366917106
C,pairwise_xor,S2^S3,3.1860628915141307,0.36290115636462555,0.30947815680176993,0.22152018366568607
C,pairwise_xor,S1^S3,3.066165154271986,0.5906955819643874,0.3978726237000019,0.39967379217951465
D,secret,G1,3.9906295381824735,0.0796483679212284,0.11559736876216932,0.07403226741809084
D,secret,G2,3.9868979969790908,-0.05315570078398329,0.01637760116953777,0.005971589562938736
D,single_share,S1,3.9878572658103724,-0.07478835703400653,-0.014412039074136285,-0.03546771264838322
D,single_share,S2,3.992036380504464,-0.05182007713891214,-0.026386163808409753,-0.03273118490708421
D,single_share,S3,3.995637705925491,-0.050663861745978575,0.003546943297818704,-0.025696438644633116
D,pairwise_xor,S1^S2,3.9070977673066705,0.35801454055221016,0.30082380216201615,0.17173852430740152
D,pairwise_xor,S2^S3,3.969284583840611,0.24126766540329486,0.33905164158135626,0.20284969950896242
D,pairwise_xor,S1^S3,3.9227879213549897,0.3968654513937993,0.36309050957539296,0.29143309869567474
E,secret,G1,3.9884030652507914,0.0017857591246082448,0.018647240444487123,-0.0654407409516731
E,secret,G2,3.9980277126326316,0.08133479446971562,0.10268641925194125,-0.05140611411726903
E,single_share,S1,3.9867623053576318,-0.01675595739178525,0.03853333517568921,0.058741696132872584
E,single_share,S2,3.9920274921857892,0.008523873751055028,-0.03460488203856686,0.008176102033966045
E,single_share,S3,3.994171290842189,0.011518309173759064,0.04738881140478056,-0.017791207009318997
E,pairwise_xor,S1^S2,3.7757168927423383,0.010091046161279378,-0.04640792620416864,-0.04645313139091988
E,pairwise_xor,S2^S3,3.868293221763098,-0.43771789619755136,-0.42990829572146044,0.34429318486047933
E,pairwise_xor,S1^S3,3.947999511473471,0.04447993790390591,0.06165199430100318,0.007241551427834672
```

## File: outputs/neqr_recovered_bigimages/metrics_summary.csv

```csv
label,image,PSNR_mean,PSNR_std,SSIM_mean,SSIM_std,SSIM_global_mean,SSIM_global_std,MSE_mean,MSE_std,px_mismatch_mean
A,S1_vs_C1,31.853605519481448,,0.951535843418205,,0.9899364193006767,,42.4345703125,,959.0
A,S2_vs_C2,32.00606943639511,,0.9514359539151873,,0.9848188301126093,,40.970703125,,960.0
A,S3_vs_C3,31.53106625935983,,0.9482804892534129,,0.9936442736004468,,45.7060546875,,968.0
A,G1 (8-bit MMSE),34.77653804733547,,0.9804099686932843,,0.9965582171404515,,21.6484375,,979.0
A,G2 (8-bit MMSE),34.57929773410147,,0.9478421089372596,,0.9925789108111178,,22.654296875,,968.0
A,G1 (zero-fill 0x00),27.697487891416927,,0.9774908169764187,,0.994008624292212,,110.4921875,,988.0
A,G2 (zero-fill 0x00),29.154640068166536,,0.94684620819351,,0.991658270655891,,78.998046875,,940.0
A,G1 (random-fill seed=2026),31.81767413596213,,0.9210516203160839,,0.9931248689226712,,42.787109375,,961.0
A,G2 (random-fill seed=2026),31.70525037189165,,0.905871101567367,,0.9855542354406744,,43.9091796875,,956.0
B,S1_vs_C1,32.31225775231526,,0.8882656154811099,,0.9934002734100744,,38.181640625,,949.0
B,S2_vs_C2,32.08230188054704,,0.9520110236335912,,0.9845888292183114,,40.2578125,,970.0
B,S3_vs_C3,31.803621527955524,,0.9692259551109506,,0.9915181761943751,,42.92578125,,965.0
B,G1 (8-bit MMSE),34.67277939394323,,0.9554302629517398,,0.9931213057253463,,22.171875,,956.0
B,G2 (8-bit MMSE),34.74958619643297,,0.9858304270368345,,0.9898138302258261,,21.783203125,,954.0
B,G1 (zero-fill 0x00),29.31820560305903,,0.9529977922363067,,0.9914374519268483,,76.078125,,950.0
B,G2 (zero-fill 0x00),29.35122174530926,,0.9843807319516443,,0.9883945921192142,,75.501953125,,953.0
B,G1 (random-fill seed=2026),31.8238240714114,,0.9202791077939843,,0.9866428014126646,,42.7265625,,953.0
B,G2 (random-fill seed=2026),31.62657098984921,,0.9699066160201237,,0.9787599849391124,,44.7119140625,,952.0
C,S1_vs_C1,31.79533007208008,,0.7847130786663247,,0.9575774708273194,,43.0078125,,961.0
C,S2_vs_C2,31.994181287529923,,0.8754795865192845,,0.9806771047566512,,41.0830078125,,957.0
C,S3_vs_C3,31.96547413100128,,0.9409493480145679,,0.9795005681967061,,41.35546875,,956.0
C,G1 (8-bit MMSE),34.35190275907868,,0.8878047274829028,,0.966208270823425,,23.8720703125,,976.0
C,G2 (8-bit MMSE),34.68427171295166,,0.928011218356526,,0.9680019348849827,,22.11328125,,962.0
C,G1 (zero-fill 0x00),28.85356210896825,,0.8868526737541994,,0.9652094608899199,,84.6689453125,,945.0
C,G2 (zero-fill 0x00),29.393557029198604,,0.9256211045476912,,0.9656744210745302,,74.76953125,,948.0
C,G1 (random-fill seed=2026),31.584658183845676,,0.7601876200874262,,0.9377890212848714,,45.1455078125,,954.0
C,G2 (random-fill seed=2026),31.588605632230312,,0.8637970872864247,,0.9350704792488599,,45.1044921875,,963.0
D,S1_vs_C1,31.832866390547032,,0.9584151544296429,,0.9878528510965743,,42.6376953125,,976.0
D,S2_vs_C2,31.79454123458467,,0.9960575163322342,,0.995819386273759,,43.015625,,954.0
D,S3_vs_C3,31.733643650358836,,0.9957459973217694,,0.995596591374649,,43.623046875,,972.0
D,G1 (8-bit MMSE),34.96389411987362,,0.983190159471949,,0.9970162426821871,,20.734375,,954.0
D,G2 (8-bit MMSE),35.16226715631887,,0.9725278470947172,,0.9929960014443207,,19.80859375,,954.0
D,G1 (zero-fill 0x00),29.33787315129038,,0.9803652690919455,,0.9951343885709975,,75.734375,,957.0
D,G2 (zero-fill 0x00),29.217040861813466,,0.9698754185901642,,0.9908959217798863,,77.87109375,,963.0
D,G1 (random-fill seed=2026),31.940726774339737,,0.9663072856711894,,0.993956456643495,,41.591796875,,969.0
D,G2 (random-fill seed=2026),31.828690672941345,,0.9427354533707407,,0.9850190730243454,,42.6787109375,,965.0
E,S1_vs_C1,31.719084653086796,,0.9162009579287922,,0.9924300188424603,,43.76953125,,948.0
E,S2_vs_C2,31.755769504191132,,0.9769758149609368,,0.9862528712347644,,43.4013671875,,959.0
E,S3_vs_C3,31.54994400817722,,0.9817541857136026,,0.9899607386704596,,45.5078125,,958.0
E,G1 (8-bit MMSE),34.843464766418904,,0.9714569415487575,,0.9797158092740554,,21.3173828125,,954.0
E,G2 (8-bit MMSE),34.847843939308916,,0.9966523766677546,,0.9965439290302727,,21.2958984375,,962.0
E,G1 (zero-fill 0x00),29.316143439225435,,0.9695126001130472,,0.9777848023483624,,76.1142578125,,962.0
E,G2 (zero-fill 0x00),29.222108952862374,,0.9944615490627253,,0.9944392097971989,,77.7802734375,,962.0
E,G1 (random-fill seed=2026),31.99294265798312,,0.9448711696512233,,0.9609923385072036,,41.0947265625,,938.0
E,G2 (random-fill seed=2026),31.9226137609526,,0.9932237960374022,,0.9931914426285934,,41.765625,,952.0
AGG_MEAN_STD,S1_vs_C1,31.902628877502128,0.23466328284356805,0.8998261299848149,0.07028400123498693,0.984239406695421,0.015061369157602379,42.00625,2.1978459086184827,958.6
AGG_MEAN_STD,S2_vs_C2,31.926572668649577,0.14295827139182504,0.9503919790722468,0.04584653577581827,0.9864314043192189,0.005640778343258333,41.745703125,1.3790878911104512,960.0
AGG_MEAN_STD,S3_vs_C3,31.716749915370535,0.18165794889034406,0.9671911950828607,0.022791703577781028,0.9900440696073274,0.006267721337125716,43.8236328125,1.8247040391039488,963.8
AGG_MEAN_STD,G1 (8-bit MMSE),34.72171581732998,0.23218262495125272,0.9556584120297267,0.03944744848541214,0.9865239691290931,0.013354563132964521,21.948828125,1.1950381294456076,963.8
AGG_MEAN_STD,G2 (8-bit MMSE),34.80465334782278,0.22252097936606866,0.9661727956186184,0.028054117641221416,0.987986921279304,0.011425157669481859,21.5310546875,1.0824058572829192,960.0
AGG_MEAN_STD,G1 (zero-fill 0x00),28.904654438792004,0.7049623598234435,0.9534438304343835,0.03871630108304062,0.9847149456056681,0.01292884532777241,84.617578125,14.946889832569237,960.4
AGG_MEAN_STD,G2 (zero-fill 0x00),29.267713731470053,0.10030367994561804,0.964237002469147,0.028038866277111642,0.986212483085344,0.011681650393419804,76.9841796875,1.7732530943325762,953.2
AGG_MEAN_STD,G1 (random-fill seed=2026),31.831965164708414,0.157459593830247,0.9025393607039813,0.08182259886897904,0.9745010973541811,0.024510405672183183,42.669140625,1.5643734800946312,955.0
AGG_MEAN_STD,G2 (random-fill seed=2026),31.734346285573025,0.13968529836007565,0.9351068108564118,0.051445626553266684,0.9755190430563172,0.023183288057350072,43.633984375,1.3967258313984536,957.6
```

## File: outputs/neqr_robustness_bigimages/occlusion_results.csv

```csv
occlusion_mode,share_target,G1_PSNR,G1_SSIM,G2_PSNR,G2_SSIM,S1_occluded_px,S1_qpa_recall_pct,S1_msb7_diff_recall_pct,S1_combined_recall_pct,S2_occluded_px,S2_qpa_recall_pct,S2_msb7_diff_recall_pct,S2_combined_recall_pct,S3_occluded_px,S3_qpa_recall_pct,S3_msb7_diff_recall_pct,S3_combined_recall_pct
block_25pct,S1_only,15.8174,0.69267,14.3069,0.605164,256,49.61,35.16,66.02,0,0.0,0.0,0.0,0,0.0,0.0,0.0
block_25pct,S3_only,15.9783,0.699686,15.4063,0.640106,0,0.0,0.0,0.0,0,0.0,0.0,0.0,256,47.27,33.98,65.62
block_25pct,all,13.092,0.684282,10.0161,0.58588,256,49.61,35.16,66.02,256,52.34,74.22,89.45,256,47.27,33.98,65.62
strip_25pct,S1_only,15.5291,0.667916,14.6373,0.631022,256,49.22,18.36,56.64,0,0.0,0.0,0.0,0,0.0,0.0,0.0
strip_25pct,S3_only,15.1475,0.672867,14.8812,0.652865,0,0.0,0.0,0.0,0,0.0,0.0,0.0,256,50.0,37.89,70.7
strip_25pct,all,12.3091,0.639476,9.8811,0.588487,256,49.22,18.36,56.64,256,50.0,66.02,81.64,256,50.0,37.89,70.7
```

## File: outputs/neqr_robustness_bigimages/robustness_results.csv

```csv
tamper_pct,tamper_mode,share_target,G1_PSNR,G1_SSIM,G1_MSE,G1_px_mm,G2_PSNR,G2_SSIM,G2_MSE,G2_px_mm,S1_qpa_det_pct,S2_qpa_det_pct,S3_qpa_det_pct,S1_qpa_recall_pct,S2_qpa_recall_pct,S3_qpa_recall_pct,S1_qpa_detected,S2_qpa_detected,S3_qpa_detected,S1_eba_det_pct,S2_eba_det_pct,S3_eba_det_pct,S1_eba_recall_pct,S2_eba_recall_pct,S3_eba_recall_pct,S1_eba_detected,S2_eba_detected,S3_eba_detected,S1_actual_tampered,S2_actual_tampered,S3_actual_tampered
0,none,none,34.77653804733547,0.9804099686932843,21.6484375,979,34.57929773410147,0.9478421089372596,22.654296875,968,0.0,0.0,0.0,,,,0,0,0,0.0,0.0,0.0,,,,0,0,0,0,0,0
10,msb,S1_only,34.77653804733547,0.9804099686932843,21.6484375,979,34.57929773410147,0.9478421089372596,22.654296875,968,9.47265625,0.0,0.0,100.0,,,97,0,0,9.47265625,0.0,0.0,100.0,,,97,0,0,97,0,0
20,msb,S1_only,34.77653804733547,0.9804099686932843,21.6484375,979,34.57929773410147,0.9478421089372596,22.654296875,968,21.77734375,0.0,0.0,100.0,,,223,0,0,21.77734375,0.0,0.0,100.0,,,223,0,0,223,0,0
30,msb,S1_only,34.77653804733547,0.9804099686932843,21.6484375,979,34.57929773410147,0.9478421089372596,22.654296875,968,30.56640625,0.0,0.0,100.0,,,313,0,0,30.56640625,0.0,0.0,100.0,,,313,0,0,313,0,0
50,msb,S1_only,34.77653804733547,0.9804099686932843,21.6484375,979,34.57929773410147,0.9478421089372596,22.654296875,968,50.29296875,0.0,0.0,100.0,,,515,0,0,50.29296875,0.0,0.0,100.0,,,515,0,0,515,0,0
70,msb,S1_only,34.77653804733547,0.9804099686932843,21.6484375,979,34.57929773410147,0.9478421089372596,22.654296875,968,69.62890625,0.0,0.0,100.0,,,713,0,0,69.62890625,0.0,0.0,100.0,,,713,0,0,713,0,0
10,msb,S3_only,34.77653804733547,0.9804099686932843,21.6484375,979,34.57929773410147,0.9478421089372596,22.654296875,968,0.0,0.0,9.47265625,,,100.0,0,0,97,0.0,0.0,9.47265625,,,100.0,0,0,97,0,0,97
20,msb,S3_only,34.77653804733547,0.9804099686932843,21.6484375,979,34.57929773410147,0.9478421089372596,22.654296875,968,0.0,0.0,21.77734375,,,100.0,0,0,223,0.0,0.0,21.77734375,,,100.0,0,0,223,0,0,223
30,msb,S3_only,34.77653804733547,0.9804099686932843,21.6484375,979,34.57929773410147,0.9478421089372596,22.654296875,968,0.0,0.0,30.56640625,,,100.0,0,0,313,0.0,0.0,30.56640625,,,100.0,0,0,313,0,0,313
50,msb,S3_only,34.77653804733547,0.9804099686932843,21.6484375,979,34.57929773410147,0.9478421089372596,22.654296875,968,0.0,0.0,50.29296875,,,100.0,0,0,515,0.0,0.0,50.29296875,,,100.0,0,0,515,0,0,515
70,msb,S3_only,34.77653804733547,0.9804099686932843,21.6484375,979,34.57929773410147,0.9478421089372596,22.654296875,968,0.0,0.0,69.62890625,,,100.0,0,0,713,0.0,0.0,69.62890625,,,100.0,0,0,713,0,0,713
10,msb,all,34.77653804733547,0.9804099686932843,21.6484375,979,34.57929773410147,0.9478421089372596,22.654296875,968,9.47265625,9.27734375,10.64453125,100.0,100.0,100.0,97,95,109,9.47265625,9.27734375,10.64453125,100.0,100.0,100.0,97,95,109,97,95,109
20,msb,all,34.77653804733547,0.9804099686932843,21.6484375,979,34.57929773410147,0.9478421089372596,22.654296875,968,21.77734375,19.23828125,20.3125,100.0,100.0,100.0,223,197,208,21.77734375,19.23828125,20.3125,100.0,100.0,100.0,223,197,208,223,197,208
30,msb,all,34.77653804733547,0.9804099686932843,21.6484375,979,34.57929773410147,0.9478421089372596,22.654296875,968,30.56640625,29.58984375,31.15234375,100.0,100.0,100.0,313,303,319,30.56640625,29.58984375,31.15234375,100.0,100.0,100.0,313,303,319,313,303,319
50,msb,all,34.77653804733547,0.9804099686932843,21.6484375,979,34.57929773410147,0.9478421089372596,22.654296875,968,50.29296875,50.78125,50.390625,100.0,100.0,100.0,515,520,516,50.29296875,50.78125,50.390625,100.0,100.0,100.0,515,520,516,515,520,516
70,msb,all,34.77653804733547,0.9804099686932843,21.6484375,979,34.57929773410147,0.9478421089372596,22.654296875,968,69.62890625,69.04296875,70.8984375,100.0,100.0,100.0,713,707,726,69.62890625,69.04296875,70.8984375,100.0,100.0,100.0,713,707,726,713,707,726
10,lsb,S1_only,27.469000790505834,0.8198195644619617,116.4609375,980,26.307961394168924,0.813927861025044,152.154296875,973,9.47265625,0.0,0.0,100.0,,,97,0,0,0.0,0.0,0.0,0.0,,,0,0,0,97,0,0
20,lsb,S1_only,24.393209537618183,0.736716820025735,236.4609375,987,22.661932400174774,0.7117653621262865,352.279296875,981,21.77734375,0.0,0.0,100.0,,,223,0,0,0.0,0.0,0.0,0.0,,,0,0,0,223,0,0
30,lsb,S1_only,23.007483215765568,0.7046734171610809,325.3359375,993,21.40464848977237,0.6725861721713271,470.560546875,990,30.56640625,0.0,0.0,100.0,,,313,0,0,0.0,0.0,0.0,0.0,,,0,0,0,313,0,0
50,lsb,S1_only,21.02203063646173,0.6574291835704962,513.8984375,1002,19.357281400000947,0.6115653850643132,753.966796875,1000,50.29296875,0.0,0.0,100.0,,,515,0,0,0.0,0.0,0.0,0.0,,,0,0,0,515,0,0
70,lsb,S1_only,19.659175522712268,0.645917784022503,703.3359375,1010,17.98678787681481,0.5796450429283989,1033.716796875,1010,69.62890625,0.0,0.0,100.0,,,713,0,0,0.0,0.0,0.0,0.0,,,0,0,0,713,0,0
10,lsb,S3_only,31.93807633730949,0.9151863698768294,41.6171875,980,31.793161113645432,0.9129336373328107,43.029296875,973,0.0,0.0,9.47265625,,,100.0,0,0,97,0.0,0.0,0.0,,,0.0,0,0,0,0,0,97
20,lsb,S3_only,29.894940675324783,0.8654622275631996,66.6171875,987,29.608792294236387,0.877548452809467,71.154296875,981,0.0,0.0,21.77734375,,,100.0,0,0,223,0.0,0.0,0.0,,,0.0,0,0,0,0,0,223
30,lsb,S3_only,28.833821075955598,0.8464470048608932,85.0546875,993,28.594508954811637,0.8494035358537905,89.873046875,990,0.0,0.0,30.56640625,,,100.0,0,0,313,0.0,0.0,0.0,,,0.0,0,0,0,0,0,313
50,lsb,S3_only,27.115534534013726,0.8149380682073907,126.3359375,1002,26.86083187285064,0.8078300670548418,133.966796875,1000,0.0,0.0,50.29296875,,,100.0,0,0,515,0.0,0.0,0.0,,,0.0,0,0,0,0,0,515
70,lsb,S3_only,25.94631020714138,0.819821752494132,165.3671875,1010,25.59398844106814,0.7801378029153835,179.341796875,1010,0.0,0.0,69.62890625,,,100.0,0,0,713,0.0,0.0,0.0,,,0.0,0,0,0,0,0,713
10,lsb,all,24.523715972347702,0.7398378553751102,229.4609375,990,24.16067610081036,0.7446298696912241,249.466796875,983,9.47265625,9.27734375,10.64453125,100.0,100.0,100.0,97,95,109,0.0,0.0,0.0,0.0,0.0,0.0,0,0,0,97,95,109
20,lsb,all,21.639357302259768,0.6585421856957386,445.8046875,1000,21.215585645046296,0.6557146358005198,491.498046875,997,21.77734375,19.23828125,20.3125,100.0,100.0,100.0,223,197,208,0.0,0.0,0.0,0.0,0.0,0.0,0,0,0,223,197,208
30,lsb,all,20.62216547346887,0.6313370562328481,563.4609375,1010,20.283753290215838,0.6230887553515867,609.123046875,1007,30.56640625,29.58984375,31.15234375,100.0,100.0,100.0,313,303,319,0.0,0.0,0.0,0.0,0.0,0.0,0,0,0,313,303,319
50,lsb,all,19.974662983440613,0.6176279539830688,654.0546875,1011,19.65682443628967,0.6087929465029096,703.716796875,1013,50.29296875,50.78125,50.390625,100.0,100.0,100.0,515,520,516,0.0,0.0,0.0,0.0,0.0,0.0,0,0,0,515,520,516
70,lsb,all,20.90247278145414,0.6323237723370736,528.2421875,1012,20.45554910191936,0.6274457434925865,585.498046875,1005,69.62890625,69.04296875,70.8984375,100.0,100.0,100.0,713,707,726,0.0,0.0,0.0,0.0,0.0,0.0,0,0,0,713,707,726
10,random,S1_only,22.476476363008558,0.7331622431246673,367.6484375,979,20.647484612954038,0.6952840414989194,560.185546875,971,9.47265625,0.0,0.0,100.0,,,97,0,0,1.26953125,0.0,0.0,13.402061855670103,,,13,0,0,97,0,0
20,random,S1_only,19.458200888587257,0.6010745829587147,736.6484375,983,17.69399633080557,0.5507956351529069,1105.810546875,973,21.77734375,0.0,0.0,100.0,,,223,0,0,2.9296875,0.0,0.0,13.452914798206278,,,30,0,0,223,0,0
30,random,S1_only,17.688009661231153,0.4970822911295594,1107.3359375,989,15.907221231414336,0.4537678827442092,1668.623046875,983,30.56640625,0.0,0.0,100.0,,,313,0,0,3.41796875,0.0,0.0,11.182108626198083,,,35,0,0,313,0,0
50,random,S1_only,15.830327884448073,0.4121092812909092,1698.4296875,989,13.96580598249114,0.3189267272301367,2609.154296875,987,50.29296875,0.0,0.0,100.0,,,515,0,0,5.95703125,0.0,0.0,11.844660194174757,,,61,0,0,515,0,0
70,random,S1_only,14.741338815853858,0.3501488213155477,2182.4609375,992,12.272604382697194,0.21944955638466762,3853.185546875,990,69.62890625,0.0,0.0,100.0,,,713,0,0,9.27734375,0.0,0.0,13.32398316970547,,,95,0,0,713,0,0
10,random,S3_only,23.8404762367746,0.7653415528593002,268.5546875,979,24.00045954842959,0.7802486218042937,258.841796875,971,0.0,0.0,9.47265625,,,100.0,0,0,97,0.0,0.0,1.26953125,,,13.402061855670103,0,0,13,0,0,97
20,random,S3_only,20.200816526473755,0.6338124510716487,620.8671875,983,20.27996721789826,0.6407284459165579,609.654296875,973,0.0,0.0,21.77734375,,,100.0,0,0,223,0.0,0.0,2.9296875,,,13.452914798206278,0,0,30,0,0,223
30,random,S3_only,18.721010971858707,0.5616638697843266,872.9296875,989,18.79942194295686,0.5356616057117112,857.310546875,983,0.0,0.0,30.56640625,,,100.0,0,0,313,0.0,0.0,3.41796875,,,11.182108626198083,0,0,35,0,0,313
50,random,S3_only,16.371271027114293,0.4426702541508343,1499.5234375,989,16.49686600044827,0.4161333877845094,1456.779296875,987,0.0,0.0,50.29296875,,,100.0,0,0,515,0.0,0.0,5.95703125,,,11.844660194174757,0,0,61,0,0,515
70,random,S3_only,14.99623450031427,0.36596247941734217,2058.0546875,992,15.060529833280018,0.3422440567401145,2027.810546875,990,0.0,0.0,69.62890625,,,100.0,0,0,713,0.0,0.0,9.27734375,,,13.32398316970547,0,0,95,0,0,713
10,random,all,18.551028902336636,0.5538877336262129,907.7734375,982,18.007713371746462,0.5303647565784646,1028.748046875,974,9.47265625,9.47265625,10.7421875,100.0,100.0,100.0,97,97,110,1.26953125,1.171875,1.171875,13.402061855670103,12.371134020618557,10.909090909090908,13,12,12,97,97,110
20,random,all,14.05144009460475,0.32472865976355614,2558.2109375,991,14.509813057087872,0.3334818343997954,2301.966796875,984,21.77734375,19.921875,21.77734375,100.0,100.0,100.0,223,204,223,2.9296875,2.734375,2.734375,13.452914798206278,13.72549019607843,12.556053811659194,30,28,28,223,204,223
30,random,all,12.937046509205842,0.24096032118805946,3306.5546875,997,13.20507932587141,0.25483003190510467,3108.654296875,991,30.56640625,30.46875,31.34765625,100.0,100.0,100.0,313,312,321,3.41796875,3.515625,4.1015625,11.182108626198083,11.538461538461538,13.08411214953271,35,36,42,313,312,321
50,random,all,11.786763084992684,0.21582312469851375,4309.2734375,1006,11.760851933140252,0.18500666758845313,4335.060546875,1007,50.29296875,51.26953125,49.21875,100.0,100.0,100.0,515,525,504,5.95703125,6.4453125,5.56640625,11.844660194174757,12.571428571428571,11.30952380952381,61,66,57,515,525,504
70,random,all,10.904085266152698,0.13146887698291343,5280.4609375,1009,10.580732044047672,0.11884546672799479,5688.623046875,1008,69.62890625,68.65234375,70.1171875,100.0,100.0,100.0,713,703,718,9.27734375,8.7890625,7.32421875,13.32398316970547,12.802275960170697,10.445682451253482,95,90,75,713,703,718
10,full,S1_only,16.296703730352256,0.4619095918565058,1525.4921875,980,27.169378267940175,0.8300596222739746,124.779296875,973,0.0,0.0,0.0,0.0,,,0,0,0,9.47265625,0.0,0.0,100.0,,,97,0,0,97,0,0
20,full,S1_only,12.382400688998592,0.24706541596164974,3756.9921875,987,24.103388593791465,0.7476794178332524,252.779296875,981,0.0,0.0,0.0,0.0,,,0,0,0,21.77734375,0.0,0.0,100.0,,,223,0,0,223,0,0
30,full,S1_only,11.030959552985806,0.12840714474166678,5128.4296875,993,22.71074773107611,0.7069910878850284,348.341796875,990,0.0,0.0,0.0,0.0,,,0,0,0,30.56640625,0.0,0.0,100.0,,,313,0,0,313,0,0
50,full,S1_only,8.829295793767717,-0.06909889133681005,8514.3359375,1002,20.69841686072256,0.659983845758356,553.654296875,1000,0.0,0.0,0.0,0.0,,,0,0,0,50.29296875,0.0,0.0,100.0,,,515,0,0,515,0,0
70,full,S1_only,7.470810363621881,-0.17979905967112442,11641.2421875,1010,19.32250027500382,0.6364379641045367,760.029296875,1010,0.0,0.0,0.0,0.0,,,0,0,0,69.62890625,0.0,0.0,100.0,,,713,0,0,713,0,0
10,full,S3_only,17.92178747901651,0.539438972829557,1049.3046875,980,16.551993891300953,0.477114288700213,1438.404296875,973,0.0,0.0,0.0,,,0.0,0,0,0,0.0,0.0,9.47265625,,,100.0,0,0,97,0,0,97
20,full,S3_only,14.019988590246344,0.3406516806020633,2576.8046875,987,12.734361226866184,0.2836463567025086,3464.529296875,981,0.0,0.0,0.0,,,0.0,0,0,0,0.0,0.0,21.77734375,,,100.0,0,0,223,0,0,223
30,full,S3_only,12.701159337007088,0.22440484766729318,3491.1171875,993,11.188977695915005,0.20893366642070899,4945.185546875,990,0.0,0.0,0.0,,,0.0,0,0,0,0.0,0.0,30.56640625,,,100.0,0,0,313,0,0,313
50,full,S3_only,10.431431015530974,-0.00806125621893173,5887.5859375,1002,9.154963275087638,0.053242812364377876,7899.216796875,1000,0.0,0.0,0.0,,,0.0,0,0,0,0.0,0.0,50.29296875,,,100.0,0,0,515,0,0,515
70,full,S3_only,9.108636572961634,-0.15730585763463453,7983.9296875,1010,7.705849110108588,-0.12834372989311824,11027.966796875,1010,0.0,0.0,0.0,,,0.0,0,0,0,0.0,0.0,69.62890625,,,100.0,0,0,713,0,0,713
10,full,all,14.059405124886851,0.3427258648881021,2553.5234375,990,12.563297068592004,0.30273044478727723,3603.716796875,983,0.0,0.0,0.0,0.0,0.0,0.0,0,0,0,9.47265625,9.27734375,10.64453125,100.0,100.0,100.0,97,95,109,97,95,109
20,full,all,11.196674053880534,0.16211990414536143,4936.4296875,1000,9.868193669797453,0.14692600483226909,6702.873046875,997,0.0,0.0,0.0,0.0,0.0,0.0,0,0,0,21.77734375,19.23828125,20.3125,100.0,100.0,100.0,223,197,208,223,197,208
30,full,all,10.145144119679436,0.04389410559625795,6288.7734375,1010,8.697761107392322,0.06313933248212164,8776.154296875,1007,0.0,0.0,0.0,0.0,0.0,0.0,0,0,0,30.56640625,29.58984375,31.15234375,100.0,100.0,100.0,313,303,319,313,303,319
50,full,all,9.426531355670653,0.004940193667113814,7420.3984375,1011,8.018312407801588,0.012827095172932963,10262.404296875,1013,0.0,0.0,0.0,0.0,0.0,0.0,0,0,0,50.29296875,50.78125,50.390625,100.0,100.0,100.0,515,520,516,515,520,516
70,full,all,10.415393845029683,0.08481320910982967,5909.3671875,1012,8.862494509652453,0.022663007519652507,8449.498046875,1005,0.0,0.0,0.0,0.0,0.0,0.0,0,0,0,69.62890625,69.04296875,70.8984375,100.0,100.0,100.0,713,707,726,713,707,726
10,even_bits_0_6,S1_only,21.02890249057671,0.695537916088352,513.0859375,980,21.84406119634712,0.6465724051263964,425.279296875,973,0.0,0.0,0.0,0.0,,,0,0,0,0.0,0.0,0.0,0.0,,,0,0,0,97,0,0
20,even_bits_0_6,S1_only,17.798231419915155,0.5653129957484775,1079.5859375,987,18.59366904453436,0.4785044315677799,898.904296875,981,0.0,0.0,0.0,0.0,,,0,0,0,0.0,0.0,0.0,0.0,,,0,0,0,223,0,0
30,even_bits_0_6,S1_only,16.140218916713145,0.4998682479069526,1581.4609375,993,17.138321419087713,0.4066079961709392,1256.748046875,990,0.0,0.0,0.0,0.0,,,0,0,0,0.0,0.0,0.0,0.0,,,0,0,0,313,0,0
50,even_bits_0_6,S1_only,14.171604408967402,0.41987258679439293,2488.3984375,1002,15.075749093876414,0.29346629399807056,2020.716796875,1000,0.0,0.0,0.0,0.0,,,0,0,0,0.0,0.0,0.0,0.0,,,0,0,0,515,0,0
70,even_bits_0_6,S1_only,12.693274882324044,0.3764778558475008,3497.4609375,1010,13.69803007204932,0.21356776160426327,2775.091796875,1010,0.0,0.0,0.0,0.0,,,0,0,0,0.0,0.0,0.0,0.0,,,0,0,0,713,0,0
10,even_bits_0_6,S3_only,26.504272899613674,0.8036203972337906,145.4296875,980,26.307961394168924,0.813927861025044,152.154296875,973,0.0,0.0,0.0,,,0.0,0,0,0,0.0,0.0,0.0,,,0.0,0,0,0,0,0,97
20,even_bits_0_6,S3_only,23.2674952258079,0.7246043555877872,306.4296875,987,22.661932400174774,0.7117653621262865,352.279296875,981,0.0,0.0,0.0,,,0.0,0,0,0,0.0,0.0,0.0,,,0.0,0,0,0,0,0,223
30,even_bits_0_6,S3_only,22.06976229141052,0.6932245283413954,403.7421875,993,21.40464848977237,0.6725861721713271,470.560546875,990,0.0,0.0,0.0,,,0.0,0,0,0,0.0,0.0,0.0,,,0.0,0,0,0,0,0,313
50,even_bits_0_6,S3_only,20.01782951503779,0.6422282564848738,647.5859375,1002,19.357281400000947,0.6115653850643132,753.966796875,1000,0.0,0.0,0.0,,,0.0,0,0,0,0.0,0.0,0.0,,,0.0,0,0,0,0,0,515
70,even_bits_0_6,S3_only,18.607458447831274,0.6253839038896051,896.0546875,1010,17.98678787681481,0.5796450429283989,1033.716796875,1010,0.0,0.0,0.0,,,0.0,0,0,0,0.0,0.0,0.0,,,0.0,0,0,0,0,0,713
10,even_bits_0_6,all,19.042812957814167,0.564335000136925,810.5859375,990,19.447493876358404,0.5292136643679288,738.466796875,983,0.0,0.0,0.0,0.0,0.0,0.0,0,0,0,0.0,0.0,0.0,0.0,0.0,0.0,0,0,0,97,95,109
20,even_bits_0_6,all,16.288526556153812,0.45136203861705343,1528.3671875,1000,16.764594878225743,0.39183251384614615,1369.685546875,997,0.0,0.0,0.0,0.0,0.0,0.0,0,0,0,0.0,0.0,0.0,0.0,0.0,0.0,0,0,0,223,197,208
30,even_bits_0_6,all,15.021299591211573,0.4042310314830567,2046.2109375,1010,15.773473016826134,0.351417836008841,1720.810546875,1007,0.0,0.0,0.0,0.0,0.0,0.0,0,0,0,0.0,0.0,0.0,0.0,0.0,0.0,0,0,0,313,303,319
50,even_bits_0_6,all,14.350247265865132,0.3812806413380308,2388.1171875,1011,15.031114488205134,0.3207628137631065,2041.591796875,1013,0.0,0.0,0.0,0.0,0.0,0.0,0,0,0,0.0,0.0,0.0,0.0,0.0,0.0,0,0,0,515,520,516
70,even_bits_0_6,all,15.0298640869173,0.40811150638230664,2042.1796875,1012,15.85210219668624,0.3770640016656828,1689.935546875,1005,0.0,0.0,0.0,0.0,0.0,0.0,0,0,0,0.0,0.0,0.0,0.0,0.0,0.0,0,0,0,713,707,726
```

## File: outputs/neqr_robustness_bigimages/security_detection_matrix.csv

```csv
domain,mode,QPA_recall_pct,EBA_anc_pct,EBA_tag_pct,EBA_recall_pct,det_pct,qber_pct,Combined_detectable,G1_PSNR,G2_PSNR,Eve_MI_bits,Eve_match_pct,Eve_xor_or_7bit_match_pct
classical_30pct_S1_32x32,msb,100.0,,,100.0,,,True,34.78,34.58,,,
classical_30pct_S1_32x32,lsb,100.0,,,0.0,,,True,23.01,21.4,,,
classical_30pct_S1_32x32,random,100.0,,,11.18,,,True,17.69,15.91,,,
classical_30pct_S1_32x32,full,0.0,,,100.0,,,True,11.03,22.71,,,
classical_30pct_S1_32x32,even_bits_0_6,0.0,,,0.0,,,False,16.14,17.14,,,
coherent_quantum_8x8_S1,clean,0.0,0.0,0.0,0.0,,,False,,,,,
coherent_quantum_8x8_S1,pauli_x_msb,100.0,0.0,100.0,100.0,,,True,,,,,
coherent_quantum_8x8_S1,pauli_z_msb,0.0,100.0,0.0,100.0,,,True,,,,,
coherent_quantum_8x8_S1,pauli_z_lsb,0.0,100.0,0.0,100.0,,,True,,,,,
coherent_quantum_8x8_S1,pauli_z_pair_0_1,0.0,0.0,0.0,0.0,,,False,,,,,
coherent_quantum_8x8_S1,pauli_y_msb,100.0,100.0,100.0,100.0,,,True,,,,,
coherent_quantum_8x8_S1,eve_z_msb,0.0,49.55,0.0,49.55,,,True,,,1e-06,49.78,
coherent_quantum_8x8_S1,eve_z_lsb,0.0,50.01,0.0,50.01,,,True,,,7e-05,49.51,
coherent_quantum_8x8_S1,eve_z_bit3,0.0,49.96,0.0,49.96,,,True,,,2e-05,50.27,
coherent_quantum_8x8_S1,eve_z_pair_0_1,0.0,49.6,0.0,49.6,,,True,,,0.985836,50.56,100.0
coherent_quantum_8x8_S1,eve_silent_z_pair,0.0,0.0,0.0,0.0,,,False,,,0.987049,100.0,100.0
coherent_quantum_8x8_S1,eve_silent_7bit_parity,0.0,0.0,0.0,0.0,,,False,,,5.35457,100.0,100.0
coherent_quantum_8x8_S1,xor_ff,0.0,0.0,100.0,100.0,,,True,,,,,
coherent_quantum_8x8_S1,lsb_flip,100.0,0.0,0.0,0.0,,,True,,,,,
coherent_quantum_8x8_S1,even_bits_0_6,0.0,0.0,0.0,0.0,,,False,,,,,
wire_perm_8x8_S1,clean_permuted,0.0,0.0,0.0,0.0,,,False,,,,,
wire_perm_8x8_S1,even_bits_0_6_hit,0.0,0.0,100.0,100.0,,,True,,,,,
wire_perm_8x8_S1,even_bits_0_6_miss,0.0,0.0,0.0,0.0,,,False,,,,,
bb84_decoy_L32,clean,,,,,0.0,0.0,False,,,,,
bb84_decoy_L32,intercept_resend_z,,,,,100.0,24.58,True,,,,,
bb84_decoy_L32,pauli_x_100pct,,,,,100.0,50.27,True,,,,,
bb84_decoy_L32,pauli_z_100pct,,,,,100.0,49.73,True,,,,,
bb84_decoy_L32,pauli_x_30pct,,,,,99.0,15.11,True,,,,,
bb84_decoy_L64,clean,,,,,0.0,0.0,False,,,,,
bb84_decoy_L64,intercept_resend_z,,,,,100.0,24.98,True,,,,,
bb84_decoy_L64,pauli_x_100pct,,,,,100.0,49.91,True,,,,,
bb84_decoy_L64,pauli_z_100pct,,,,,100.0,50.09,True,,,,,
bb84_decoy_L64,pauli_x_30pct,,,,,100.0,14.96,True,,,,,
coherent_quantum_32x32_S1,clean,0.0,0.0,0.0,0.0,,,False,,,,,
coherent_quantum_32x32_S1,eve_z_msb,0.0,50.2,0.0,50.2,,,True,,,1e-05,50.18,
coherent_quantum_32x32_S1,eve_z_lsb,0.0,49.94,0.0,49.94,,,True,,,1e-06,49.96,
coherent_quantum_32x32_S1,eve_silent_z_pair,0.0,0.0,0.0,0.0,,,False,,,0.999142,100.0,100.0
coherent_quantum_32x32_S1,eve_silent_7bit_parity,0.0,0.0,0.0,0.0,,,False,,,6.460755,100.0,100.0
coherent_quantum_32x32_S1,even_bits_0_6,0.0,0.0,0.0,0.0,,,False,,,,,
```

## File: outputs/neqr_shares_eba/set_A/encoding_meta.json

```json
{
  "label": "A",
  "mode": "full_separated_gf16_ramp",
  "rows": 32,
  "cols": 32,
  "shots": 32768,
  "pad_seed": 2026,
  "total_qubits": 78,
  "depth": 35174,
  "gates": 83995,
  "dealer_resources": {
    "qubits": 78,
    "logical_depth": 35174,
    "logical_gates": 83995,
    "logical_op_counts": {
      "x": 60834,
      "mcx": 23065,
      "cx": 42,
      "measure": 34,
      "h": 10,
      "barrier": 10
    },
    "decomposed_cx_count": 8349572,
    "decomposed_1q_count": 31406199,
    "decomposed_total_gates": 39755771,
    "decomposed_depth": null,
    "decomposed_op_counts": {
      "rz": 23826165,
      "sx": 7519200,
      "barrier": 10,
      "x": 60834,
      "cx": 8349572,
      "measure": 34
    },
    "decomp_method": "exact_unique_op_transpile_sum_basis_cx_rz_sx_x_opt0",
    "build_time_s": 3.2667222023010254,
    "sim_time_s": 559.9336323738098,
    "rss_before_mb": 105.42578125,
    "rss_after_mb": 120.7734375,
    "unique_outcomes": 1024,
    "pixels_seen": 1024
  },
  "participant_resources": {
    "S1": {
      "qubits": 21,
      "logical_depth": 6114,
      "logical_gates": 14356,
      "logical_op_counts": {
        "x": 10240,
        "mcx": 4057,
        "cx": 26,
        "measure": 21,
        "h": 12
      },
      "decomposed_cx_count": 1468660,
      "decomposed_1q_count": 5523739,
      "decomposed_total_gates": 6992399,
      "decomposed_depth": null,
      "decomposed_op_counts": {
        "rz": 4190905,
        "sx": 1322594,
        "x": 10240,
        "cx": 1468660,
        "measure": 21
      },
      "decomp_method": "exact_unique_op_transpile_sum_basis_cx_rz_sx_x_opt0",
      "build_time_s": 0.3197309970855713,
      "sim_time_s": 2.0238895416259766,
      "rss_before_mb": 121.703125,
      "rss_after_mb": 123.8984375,
      "pixels_seen": 1024
    },
    "S2": {
      "qubits": 21,
      "logical_depth": 6117,
      "logical_gates": 14362,
      "logical_op_counts": {
        "x": 10240,
        "mcx": 4063,
        "cx": 26,
        "measure": 21,
        "h": 12
      },
      "decomposed_cx_count": 1470832,
      "decomposed_1q_count": 5531893,
      "decomposed_total_gates": 7002725,
      "decomposed_depth": null,
      "decomposed_op_counts": {
        "rz": 4197103,
        "sx": 1324550,
        "x": 10240,
        "cx": 1470832,
        "measure": 21
      },
      "decomp_method": "exact_unique_op_transpile_sum_basis_cx_rz_sx_x_opt0",
      "build_time_s": 0.3405139446258545,
      "sim_time_s": 1.8781113624572754,
      "rss_before_mb": 124.2734375,
      "rss_after_mb": 126.921875,
      "pixels_seen": 1024
    },
    "S3": {
      "qubits": 21,
      "logical_depth": 6081,
      "logical_gates": 14325,
      "logical_op_counts": {
        "x": 10240,
        "mcx": 4026,
        "cx": 26,
        "measure": 21,
        "h": 12
      },
      "decomposed_cx_count": 1457438,
      "decomposed_1q_count": 5481610,
      "decomposed_total_gates": 6939048,
      "decomposed_depth": null,
      "decomposed_op_counts": {
        "rz": 4158882,
        "sx": 1312488,
        "x": 10240,
        "cx": 1457438,
        "measure": 21
      },
      "decomp_method": "exact_unique_op_transpile_sum_basis_cx_rz_sx_x_opt0",
      "build_time_s": 0.6031866073608398,
      "sim_time_s": 2.672154188156128,
      "rss_before_mb": 127.09765625,
      "rss_after_mb": 128.05859375,
      "pixels_seen": 1024
    }
  },
  "qpa_ok": true,
  "eba_ok": true,
  "qpa_stats": {
    "S1": {
      "correct": 32768,
      "wrong": 0
    },
    "S2": {
      "correct": 32768,
      "wrong": 0
    },
    "S3": {
      "correct": 32768,
      "wrong": 0
    }
  },
  "eba_stats": {
    "S1": {
      "correct": 32768,
      "wrong": 0
    },
    "S2": {
      "correct": 32768,
      "wrong": 0
    },
    "S3": {
      "correct": 32768,
      "wrong": 0
    }
  },
  "entropies": {
    "S1": 7.291498851545649,
    "S2": 6.920826116293997,
    "S3": 7.334036019691055
  }
}
```

## File: outputs/neqr_shares_eba/set_B/encoding_meta.json

```json
{
  "label": "B",
  "mode": "full_separated_gf16_ramp",
  "rows": 32,
  "cols": 32,
  "shots": 32768,
  "pad_seed": 2027,
  "total_qubits": 78,
  "depth": 34384,
  "gates": 82991,
  "dealer_resources": {
    "qubits": 78,
    "logical_depth": 34384,
    "logical_gates": 82991,
    "logical_op_counts": {
      "x": 60580,
      "mcx": 22315,
      "cx": 42,
      "measure": 34,
      "h": 10,
      "barrier": 10
    },
    "decomposed_cx_count": 8078072,
    "decomposed_1q_count": 30386695,
    "decomposed_total_gates": 38464767,
    "decomposed_depth": null,
    "decomposed_op_counts": {
      "rz": 23051415,
      "sx": 7274700,
      "barrier": 10,
      "x": 60580,
      "cx": 8078072,
      "measure": 34
    },
    "decomp_method": "exact_unique_op_transpile_sum_basis_cx_rz_sx_x_opt0",
    "build_time_s": 2.529888391494751,
    "sim_time_s": 541.5035362243652,
    "rss_before_mb": 138.11328125,
    "rss_after_mb": 117.19140625,
    "unique_outcomes": 1024,
    "pixels_seen": 1024
  },
  "participant_resources": {
    "S1": {
      "qubits": 21,
      "logical_depth": 6745,
      "logical_gates": 14988,
      "logical_op_counts": {
        "x": 10240,
        "mcx": 4689,
        "cx": 26,
        "measure": 21,
        "h": 12
      },
      "decomposed_cx_count": 1697444,
      "decomposed_1q_count": 6382627,
      "decomposed_total_gates": 8080071,
      "decomposed_depth": null,
      "decomposed_op_counts": {
        "rz": 4843761,
        "sx": 1528626,
        "x": 10240,
        "cx": 1697444,
        "measure": 21
      },
      "decomp_method": "exact_unique_op_transpile_sum_basis_cx_rz_sx_x_opt0",
      "build_time_s": 0.35302114486694336,
      "sim_time_s": 1.5789425373077393,
      "rss_before_mb": 117.06640625,
      "rss_after_mb": 118.3828125,
      "pixels_seen": 1024
    },
    "S2": {
      "qubits": 21,
      "logical_depth": 6014,
      "logical_gates": 14258,
      "logical_op_counts": {
        "x": 10240,
        "mcx": 3959,
        "cx": 26,
        "measure": 21,
        "h": 12
      },
      "decomposed_cx_count": 1433184,
      "decomposed_1q_count": 5390557,
      "decomposed_total_gates": 6823741,
      "decomposed_depth": null,
      "decomposed_op_counts": {
        "rz": 4089671,
        "sx": 1290646,
        "x": 10240,
        "cx": 1433184,
        "measure": 21
      },
      "decomp_method": "exact_unique_op_transpile_sum_basis_cx_rz_sx_x_opt0",
      "build_time_s": 0.29193568229675293,
      "sim_time_s": 1.8154888153076172,
      "rss_before_mb": 118.33203125,
      "rss_after_mb": 120.30859375,
      "pixels_seen": 1024
    },
    "S3": {
      "qubits": 21,
      "logical_depth": 5673,
      "logical_gates": 13871,
      "logical_op_counts": {
        "x": 10182,
        "mcx": 3630,
        "cx": 26,
        "measure": 21,
        "h": 12
      },
      "decomposed_cx_count": 1314086,
      "decomposed_1q_count": 4943388,
      "decomposed_total_gates": 6257474,
      "decomposed_depth": null,
      "decomposed_op_counts": {
        "rz": 3749814,
        "sx": 1183392,
        "x": 10182,
        "cx": 1314086,
        "measure": 21
      },
      "decomp_method": "exact_unique_op_transpile_sum_basis_cx_rz_sx_x_opt0",
      "build_time_s": 0.27930712699890137,
      "sim_time_s": 2.124354839324951,
      "rss_before_mb": 120.27734375,
      "rss_after_mb": 120.95703125,
      "pixels_seen": 1024
    }
  },
  "qpa_ok": true,
  "eba_ok": true,
  "qpa_stats": {
    "S1": {
      "correct": 32768,
      "wrong": 0
    },
    "S2": {
      "correct": 32768,
      "wrong": 0
    },
    "S3": {
      "correct": 32768,
      "wrong": 0
    }
  },
  "eba_stats": {
    "S1": {
      "correct": 32768,
      "wrong": 0
    },
    "S2": {
      "correct": 32768,
      "wrong": 0
    },
    "S3": {
      "correct": 32768,
      "wrong": 0
    }
  },
  "entropies": {
    "S1": 6.9150102352866005,
    "S2": 6.984398363965743,
    "S3": 7.379991267359359
  }
}
```

## File: outputs/neqr_shares_eba/set_C/encoding_meta.json

```json
{
  "label": "C",
  "mode": "full_separated_gf16_ramp",
  "rows": 32,
  "cols": 32,
  "shots": 32768,
  "pad_seed": 2028,
  "total_qubits": 78,
  "depth": 34947,
  "gates": 83778,
  "dealer_resources": {
    "qubits": 78,
    "logical_depth": 34947,
    "logical_gates": 83778,
    "logical_op_counts": {
      "x": 60850,
      "mcx": 22832,
      "cx": 42,
      "measure": 34,
      "h": 10,
      "barrier": 10
    },
    "decomposed_cx_count": 8265226,
    "decomposed_1q_count": 31089568,
    "decomposed_total_gates": 39354794,
    "decomposed_depth": null,
    "decomposed_op_counts": {
      "rz": 23585476,
      "sx": 7443242,
      "barrier": 10,
      "x": 60850,
      "cx": 8265226,
      "measure": 34
    },
    "decomp_method": "exact_unique_op_transpile_sum_basis_cx_rz_sx_x_opt0",
    "build_time_s": 1.8299682140350342,
    "sim_time_s": 469.6535179615021,
    "rss_before_mb": 126.9453125,
    "rss_after_mb": 39.25390625,
    "unique_outcomes": 1024,
    "pixels_seen": 1024
  },
  "participant_resources": {
    "S1": {
      "qubits": 21,
      "logical_depth": 5772,
      "logical_gates": 14016,
      "logical_op_counts": {
        "x": 10240,
        "mcx": 3717,
        "cx": 26,
        "measure": 21,
        "h": 12
      },
      "decomposed_cx_count": 1345580,
      "decomposed_1q_count": 5061679,
      "decomposed_total_gates": 6407259,
      "decomposed_depth": null,
      "decomposed_op_counts": {
        "rz": 3839685,
        "sx": 1211754,
        "x": 10240,
        "cx": 1345580,
        "measure": 21
      },
      "decomp_method": "exact_unique_op_transpile_sum_basis_cx_rz_sx_x_opt0",
      "build_time_s": 0.31516313552856445,
      "sim_time_s": 1.42669677734375,
      "rss_before_mb": 41.9765625,
      "rss_after_mb": 53.73828125,
      "pixels_seen": 1024
    },
    "S2": {
      "qubits": 21,
      "logical_depth": 6026,
      "logical_gates": 14270,
      "logical_op_counts": {
        "x": 10240,
        "mcx": 3971,
        "cx": 26,
        "measure": 21,
        "h": 12
      },
      "decomposed_cx_count": 1437528,
      "decomposed_1q_count": 5406865,
      "decomposed_total_gates": 6844393,
      "decomposed_depth": null,
      "decomposed_op_counts": {
        "rz": 4102067,
        "sx": 1294558,
        "x": 10240,
        "cx": 1437528,
        "measure": 21
      },
      "decomp_method": "exact_unique_op_transpile_sum_basis_cx_rz_sx_x_opt0",
      "build_time_s": 0.29944515228271484,
      "sim_time_s": 1.6850841045379639,
      "rss_before_mb": 54.05859375,
      "rss_after_mb": 55.94140625,
      "pixels_seen": 1024
    },
    "S3": {
      "qubits": 21,
      "logical_depth": 6183,
      "logical_gates": 14427,
      "logical_op_counts": {
        "x": 10240,
        "mcx": 4128,
        "cx": 26,
        "measure": 21,
        "h": 12
      },
      "decomposed_cx_count": 1494362,
      "decomposed_1q_count": 5620228,
      "decomposed_total_gates": 7114590,
      "decomposed_depth": null,
      "decomposed_op_counts": {
        "rz": 4264248,
        "sx": 1345740,
        "x": 10240,
        "cx": 1494362,
        "measure": 21
      },
      "decomp_method": "exact_unique_op_transpile_sum_basis_cx_rz_sx_x_opt0",
      "build_time_s": 0.3331329822540283,
      "sim_time_s": 2.1624927520751953,
      "rss_before_mb": 56.109375,
      "rss_after_mb": 58.6796875,
      "pixels_seen": 1024
    }
  },
  "qpa_ok": true,
  "eba_ok": true,
  "qpa_stats": {
    "S1": {
      "correct": 32768,
      "wrong": 0
    },
    "S2": {
      "correct": 32768,
      "wrong": 0
    },
    "S3": {
      "correct": 32768,
      "wrong": 0
    }
  },
  "eba_stats": {
    "S1": {
      "correct": 32768,
      "wrong": 0
    },
    "S2": {
      "correct": 32768,
      "wrong": 0
    },
    "S3": {
      "correct": 32768,
      "wrong": 0
    }
  },
  "entropies": {
    "S1": 5.802075062237406,
    "S2": 6.657899079879813,
    "S3": 6.84308171420458
  }
}
```

## File: outputs/neqr_shares_eba/set_D/encoding_meta.json

```json
{
  "label": "D",
  "mode": "full_separated_gf16_ramp",
  "rows": 32,
  "cols": 32,
  "shots": 32768,
  "pad_seed": 2029,
  "total_qubits": 78,
  "depth": 34298,
  "gates": 83028,
  "dealer_resources": {
    "qubits": 78,
    "logical_depth": 34298,
    "logical_gates": 83028,
    "logical_op_counts": {
      "x": 60724,
      "mcx": 22208,
      "cx": 42,
      "measure": 34,
      "h": 10,
      "barrier": 10
    },
    "decomposed_cx_count": 8039338,
    "decomposed_1q_count": 30241426,
    "decomposed_total_gates": 38280764,
    "decomposed_depth": null,
    "decomposed_op_counts": {
      "rz": 22940884,
      "sx": 7239818,
      "barrier": 10,
      "x": 60724,
      "cx": 8039338,
      "measure": 34
    },
    "decomp_method": "exact_unique_op_transpile_sum_basis_cx_rz_sx_x_opt0",
    "build_time_s": 1.8775718212127686,
    "sim_time_s": 438.5122547149658,
    "rss_before_mb": 120.5859375,
    "rss_after_mb": 125.57421875,
    "unique_outcomes": 1024,
    "pixels_seen": 1024
  },
  "participant_resources": {
    "S1": {
      "qubits": 21,
      "logical_depth": 6045,
      "logical_gates": 14288,
      "logical_op_counts": {
        "x": 10240,
        "mcx": 3989,
        "cx": 26,
        "measure": 21,
        "h": 12
      },
      "decomposed_cx_count": 1444044,
      "decomposed_1q_count": 5431327,
      "decomposed_total_gates": 6875371,
      "decomposed_depth": null,
      "decomposed_op_counts": {
        "rz": 4120661,
        "sx": 1300426,
        "x": 10240,
        "cx": 1444044,
        "measure": 21
      },
      "decomp_method": "exact_unique_op_transpile_sum_basis_cx_rz_sx_x_opt0",
      "build_time_s": 0.13906025886535645,
      "sim_time_s": 1.020066738128662,
      "rss_before_mb": 126.29296875,
      "rss_after_mb": 127.546875,
      "pixels_seen": 1024
    },
    "S2": {
      "qubits": 21,
      "logical_depth": 6199,
      "logical_gates": 14442,
      "logical_op_counts": {
        "x": 10240,
        "mcx": 4143,
        "cx": 26,
        "measure": 21,
        "h": 12
      },
      "decomposed_cx_count": 1499792,
      "decomposed_1q_count": 5640613,
      "decomposed_total_gates": 7140405,
      "decomposed_depth": null,
      "decomposed_op_counts": {
        "rz": 4279743,
        "sx": 1350630,
        "x": 10240,
        "cx": 1499792,
        "measure": 21
      },
      "decomp_method": "exact_unique_op_transpile_sum_basis_cx_rz_sx_x_opt0",
      "build_time_s": 0.15645098686218262,
      "sim_time_s": 0.849916934967041,
      "rss_before_mb": 127.68359375,
      "rss_after_mb": 130.1328125,
      "pixels_seen": 1024
    },
    "S3": {
      "qubits": 21,
      "logical_depth": 6144,
      "logical_gates": 14387,
      "logical_op_counts": {
        "x": 10240,
        "mcx": 4088,
        "cx": 26,
        "measure": 21,
        "h": 12
      },
      "decomposed_cx_count": 1479882,
      "decomposed_1q_count": 5565868,
      "decomposed_total_gates": 7045750,
      "decomposed_depth": null,
      "decomposed_op_counts": {
        "rz": 4222928,
        "sx": 1332700,
        "x": 10240,
        "cx": 1479882,
        "measure": 21
      },
      "decomp_method": "exact_unique_op_transpile_sum_basis_cx_rz_sx_x_opt0",
      "build_time_s": 0.1565079689025879,
      "sim_time_s": 1.1822075843811035,
      "rss_before_mb": 130.33984375,
      "rss_after_mb": 133.0625,
      "pixels_seen": 1024
    }
  },
  "qpa_ok": true,
  "eba_ok": true,
  "qpa_stats": {
    "S1": {
      "correct": 32768,
      "wrong": 0
    },
    "S2": {
      "correct": 32768,
      "wrong": 0
    },
    "S3": {
      "correct": 32768,
      "wrong": 0
    }
  },
  "eba_stats": {
    "S1": {
      "correct": 32768,
      "wrong": 0
    },
    "S2": {
      "correct": 32768,
      "wrong": 0
    },
    "S3": {
      "correct": 32768,
      "wrong": 0
    }
  },
  "entropies": {
    "S1": 7.1444132877670015,
    "S2": 6.77106991767738,
    "S3": 7.527084710100226
  }
}
```

## File: outputs/neqr_shares_eba/set_E/encoding_meta.json

```json
{
  "label": "E",
  "mode": "full_separated_gf16_ramp",
  "rows": 32,
  "cols": 32,
  "shots": 32768,
  "pad_seed": 2030,
  "total_qubits": 78,
  "depth": 34426,
  "gates": 83171,
  "dealer_resources": {
    "qubits": 78,
    "logical_depth": 34426,
    "logical_gates": 83171,
    "logical_op_counts": {
      "x": 60746,
      "mcx": 22329,
      "cx": 42,
      "measure": 34,
      "h": 10,
      "barrier": 10
    },
    "decomposed_cx_count": 8083140,
    "decomposed_1q_count": 30405887,
    "decomposed_total_gates": 38489027,
    "decomposed_depth": null,
    "decomposed_op_counts": {
      "rz": 23065877,
      "sx": 7279264,
      "barrier": 10,
      "x": 60746,
      "cx": 8083140,
      "measure": 34
    },
    "decomp_method": "exact_unique_op_transpile_sum_basis_cx_rz_sx_x_opt0",
    "build_time_s": 0.8797461986541748,
    "sim_time_s": 325.5280268192291,
    "rss_before_mb": 139.390625,
    "rss_after_mb": 133.60546875,
    "unique_outcomes": 1024,
    "pixels_seen": 1024
  },
  "participant_resources": {
    "S1": {
      "qubits": 21,
      "logical_depth": 5720,
      "logical_gates": 13881,
      "logical_op_counts": {
        "x": 10136,
        "mcx": 3686,
        "cx": 26,
        "measure": 21,
        "h": 12
      },
      "decomposed_cx_count": 1334358,
      "decomposed_1q_count": 5019446,
      "decomposed_total_gates": 6353804,
      "decomposed_depth": null,
      "decomposed_op_counts": {
        "rz": 3807662,
        "sx": 1201648,
        "x": 10136,
        "cx": 1334358,
        "measure": 21
      },
      "decomp_method": "exact_unique_op_transpile_sum_basis_cx_rz_sx_x_opt0",
      "build_time_s": 0.13118219375610352,
      "sim_time_s": 1.0641388893127441,
      "rss_before_mb": 132.99609375,
      "rss_after_mb": 135.74609375,
      "pixels_seen": 1024
    },
    "S2": {
      "qubits": 21,
      "logical_depth": 6128,
      "logical_gates": 14373,
      "logical_op_counts": {
        "x": 10240,
        "mcx": 4074,
        "cx": 26,
        "measure": 21,
        "h": 12
      },
      "decomposed_cx_count": 1474814,
      "decomposed_1q_count": 5546842,
      "decomposed_total_gates": 7021656,
      "decomposed_depth": null,
      "decomposed_op_counts": {
        "rz": 4208466,
        "sx": 1328136,
        "x": 10240,
        "cx": 1474814,
        "measure": 21
      },
      "decomp_method": "exact_unique_op_transpile_sum_basis_cx_rz_sx_x_opt0",
      "build_time_s": 0.15049338340759277,
      "sim_time_s": 0.9911110401153564,
      "rss_before_mb": 135.62109375,
      "rss_after_mb": 137.37890625,
      "pixels_seen": 1024
    },
    "S3": {
      "qubits": 21,
      "logical_depth": 6246,
      "logical_gates": 14491,
      "logical_op_counts": {
        "x": 10240,
        "mcx": 4192,
        "cx": 26,
        "measure": 21,
        "h": 12
      },
      "decomposed_cx_count": 1517530,
      "decomposed_1q_count": 5707204,
      "decomposed_total_gates": 7224734,
      "decomposed_depth": null,
      "decomposed_op_counts": {
        "rz": 4330360,
        "sx": 1366604,
        "x": 10240,
        "cx": 1517530,
        "measure": 21
      },
      "decomp_method": "exact_unique_op_transpile_sum_basis_cx_rz_sx_x_opt0",
      "build_time_s": 0.1557149887084961,
      "sim_time_s": 1.163583755493164,
      "rss_before_mb": 137.0625,
      "rss_after_mb": 138.0859375,
      "pixels_seen": 1024
    }
  },
  "qpa_ok": true,
  "eba_ok": true,
  "qpa_stats": {
    "S1": {
      "correct": 32768,
      "wrong": 0
    },
    "S2": {
      "correct": 32768,
      "wrong": 0
    },
    "S3": {
      "correct": 32768,
      "wrong": 0
    }
  },
  "eba_stats": {
    "S1": {
      "correct": 32768,
      "wrong": 0
    },
    "S2": {
      "correct": 32768,
      "wrong": 0
    },
    "S3": {
      "correct": 32768,
      "wrong": 0
    }
  },
  "entropies": {
    "S1": 7.457075327471262,
    "S2": 6.97902162518362,
    "S3": 7.369731569849895
  }
}
```

## File: outputs/smoke_test_8x8/noisy_channel_sweep.csv

```csv
noise_model,error_rate_p,n_shots,noise_method,qpa_fp_pct,eba_anc_fp_pct,eba_tag_fp_pct,combined_fp_pct
bit_flip,0.001,2048,mqt_ddsim_verified_pauli_syndrome_injection_2048_iid_shots,0.9277,0.0,0.1465,0.9277
bit_flip,0.005,2048,mqt_ddsim_verified_pauli_syndrome_injection_2048_iid_shots,4.248,0.0,0.6836,4.248
bit_flip,0.01,2048,mqt_ddsim_verified_pauli_syndrome_injection_2048_iid_shots,7.7637,0.0,1.2207,7.8613
bit_flip,0.02,2048,mqt_ddsim_verified_pauli_syndrome_injection_2048_iid_shots,13.5742,0.0,2.0508,13.916
bit_flip,0.05,2048,mqt_ddsim_verified_pauli_syndrome_injection_2048_iid_shots,27.9785,0.0,4.2969,29.248
phase_flip,0.001,2048,mqt_ddsim_verified_pauli_syndrome_injection_2048_iid_shots,0.0,0.5859,0.0,0.5859
phase_flip,0.005,2048,mqt_ddsim_verified_pauli_syndrome_injection_2048_iid_shots,0.0,3.9062,0.0,3.9062
phase_flip,0.01,2048,mqt_ddsim_verified_pauli_syndrome_injection_2048_iid_shots,0.0,8.6426,0.0,8.6426
phase_flip,0.02,2048,mqt_ddsim_verified_pauli_syndrome_injection_2048_iid_shots,0.0,15.1855,0.0,15.1855
phase_flip,0.05,2048,mqt_ddsim_verified_pauli_syndrome_injection_2048_iid_shots,0.0,28.8086,0.0,28.8086
depolarizing,0.001,2048,mqt_ddsim_verified_pauli_syndrome_injection_2048_iid_shots,0.7324,0.5371,0.0,0.9277
depolarizing,0.005,2048,mqt_ddsim_verified_pauli_syndrome_injection_2048_iid_shots,2.6367,2.3438,0.3418,3.6133
depolarizing,0.01,2048,mqt_ddsim_verified_pauli_syndrome_injection_2048_iid_shots,4.4434,4.2969,0.6836,6.9336
depolarizing,0.02,2048,mqt_ddsim_verified_pauli_syndrome_injection_2048_iid_shots,9.1309,8.3008,1.416,13.7695
depolarizing,0.05,2048,mqt_ddsim_verified_pauli_syndrome_injection_2048_iid_shots,22.998,20.5078,3.7109,33.0566
```

## File: outputs/smoke_test_8x8/smoke_test_8x8_report.json

```json
{
  "image_size": "8x8",
  "shots": 8192,
  "total_time_s": 41.71311020851135,
  "encoding": {
    "qubits": 74,
    "logical_depth": 2144,
    "logical_gates": 3786,
    "logical_op_counts": {
      "x": 2286,
      "mcx": 1412,
      "cx": 42,
      "measure": 30,
      "barrier": 10,
      "h": 6
    },
    "decomposed_cx_count": 172306,
    "decomposed_1q_count": 622172,
    "decomposed_total_gates": 794478,
    "decomposed_depth": null,
    "decomposed_op_counts": {
      "rz": 475856,
      "sx": 144030,
      "barrier": 10,
      "x": 2286,
      "cx": 172306,
      "measure": 30
    },
    "decomp_method": "exact_unique_op_transpile_sum_basis_cx_rz_sx_x_opt0",
    "build_s": 0.19701194763183594,
    "sim_s": 2.2223684787750244,
    "rss_before_mb": 111.81640625,
    "rss_after_mb": 117.56640625,
    "share_verification": {
      "S1": {
        "mismatch": 0,
        "pixels_seen": 64
      },
      "S2": {
        "mismatch": 0,
        "pixels_seen": 64
      },
      "S3": {
        "mismatch": 0,
        "pixels_seen": 64
      }
    }
  },
  "decode_verify": {
    "qpa": {
      "S1": {
        "correct": 8192,
        "wrong": 0,
        "acc_pct": 100.0
      },
      "S2": {
        "correct": 8192,
        "wrong": 0,
        "acc_pct": 100.0
      },
      "S3": {
        "correct": 8192,
        "wrong": 0,
        "acc_pct": 100.0
      }
    },
    "eba": {
      "S1": {
        "correct": 8192,
        "wrong": 0,
        "acc_pct": 100.0
      },
      "S2": {
        "correct": 8192,
        "wrong": 0,
        "acc_pct": 100.0
      },
      "S3": {
        "correct": 8192,
        "wrong": 0,
        "acc_pct": 100.0
      }
    }
  },
  "recovery": {
    "qubits": 46,
    "logical_depth": 1115,
    "logical_gates": 1962,
    "logical_op_counts": {
      "x": 1154,
      "mcx": 738,
      "cx": 36,
      "measure": 22,
      "h": 6,
      "barrier": 6
    },
    "decomposed_cx_count": 90072,
    "decomposed_1q_count": 325154,
    "decomposed_total_gates": 415226,
    "decomposed_depth": null,
    "decomposed_op_counts": {
      "rz": 248718,
      "sx": 75282,
      "barrier": 6,
      "x": 1154,
      "cx": 90072,
      "measure": 22
    },
    "decomp_method": "exact_unique_op_transpile_sum_basis_cx_rz_sx_x_opt0",
    "build_s": 0.09167742729187012,
    "sim_s": 0.4278223514556885,
    "quantum_vs_classical_mismatch": {
      "R1": 0,
      "R2": 0
    },
    "msb_exact_match": {
      "G1": 64,
      "G2": 64
    }
  },
  "meaningfulness": {
    "S1_vs_C1": {
      "MSE": 48.296875,
      "PSNR": 31.291613297884922,
      "SSIM": 0.9678303925905556,
      "SSIM_global": 0.9840067356334837,
      "px_mismatch": 62
    },
    "S2_vs_C2": {
      "MSE": 28.75,
      "PSNR": 33.54442511842261,
      "SSIM": 0.9702971173206392,
      "SSIM_global": 0.9824545372711729,
      "px_mismatch": 53
    },
    "S3_vs_C3": {
      "MSE": 45.015625,
      "PSNR": 31.597170765713845,
      "SSIM": 0.9878319837759231,
      "SSIM_global": 0.990638707306601,
      "px_mismatch": 63
    }
  },
  "recovery_8bit": {
    "G1": {
      "MSE": 19.875,
      "PSNR": 35.147732235394024,
      "SSIM": 0.9916052484953315,
      "SSIM_global": 0.9960509237676469,
      "px_mismatch": 62
    },
    "G2": {
      "MSE": 23.125,
      "PSNR": 34.4899861945684,
      "SSIM": 0.9816782336328583,
      "SSIM_global": 0.9865144043683618,
      "px_mismatch": 60
    }
  },
  "recovery_4bit_msb": {
    "G1": {
      "MSE": 0.0,
      "PSNR": "inf",
      "SSIM": 1.0,
      "SSIM_global": 1.0,
      "px_mismatch": 0
    },
    "G2": {
      "MSE": 0.0,
      "PSNR": "inf",
      "SSIM": 1.0,
      "SSIM_global": 1.0,
      "px_mismatch": 0
    }
  },
  "tamper_30pct_S1_only": {
    "msb": {
      "actual_tampered": 16,
      "qpa_recall_pct": 100.0,
      "msb7_diff_recall_pct": 100.0,
      "G1_PSNR_8bit": 35.147732235394024,
      "G2_PSNR_8bit": 34.4899861945684
    },
    "lsb": {
      "actual_tampered": 16,
      "qpa_recall_pct": 100.0,
      "msb7_diff_recall_pct": 0.0,
      "G1_PSNR_8bit": 23.787110865691975,
      "G2_PSNR_8bit": 22.584397996138556
    },
    "random": {
      "actual_tampered": 16,
      "qpa_recall_pct": 100.0,
      "msb7_diff_recall_pct": 6.25,
      "G1_PSNR_8bit": 18.644840324174265,
      "G2_PSNR_8bit": 15.930703926042797
    },
    "full": {
      "actual_tampered": 16,
      "qpa_recall_pct": 0.0,
      "msb7_diff_recall_pct": 100.0,
      "G1_PSNR_8bit": 13.342434172226268,
      "G2_PSNR_8bit": 23.75131716182331
    },
    "even_bits_0_6": {
      "actual_tampered": 16,
      "qpa_recall_pct": 0.0,
      "msb7_diff_recall_pct": 0.0,
      "G1_PSNR_8bit": 15.666125559982751,
      "G2_PSNR_8bit": 17.774005250767363
    }
  },
  "coherent_ghz_eba_8x8": {
    "clean": {
      "qubits": 17,
      "depth": 388,
      "gates": 687,
      "build_s": 0.02103424072265625,
      "sim_s": 0.04326915740966797,
      "pixels_seen": 64,
      "total_valid_shots": 8192,
      "syndrome": {
        "qpa_flag_pct": 0.0,
        "eba_anc_flag_pct": 0.0,
        "eba_tag_flag_pct": 0.0,
        "eba_any_flag_pct": 0.0,
        "combined_flag_pct": 0.0
      },
      "eve_stats": null
    },
    "pauli_x_msb": {
      "qubits": 17,
      "depth": 389,
      "gates": 688,
      "build_s": 0.02956843376159668,
      "sim_s": 0.041249752044677734,
      "pixels_seen": 64,
      "total_valid_shots": 8192,
      "syndrome": {
        "qpa_flag_pct": 100.0,
        "eba_anc_flag_pct": 0.0,
        "eba_tag_flag_pct": 100.0,
        "eba_any_flag_pct": 100.0,
        "combined_flag_pct": 100.0
      },
      "eve_stats": null
    },
    "pauli_z_msb": {
      "qubits": 17,
      "depth": 389,
      "gates": 688,
      "build_s": 0.036003828048706055,
      "sim_s": 0.048136234283447266,
      "pixels_seen": 64,
      "total_valid_shots": 8192,
      "syndrome": {
        "qpa_flag_pct": 0.0,
        "eba_anc_flag_pct": 100.0,
        "eba_tag_flag_pct": 0.0,
        "eba_any_flag_pct": 100.0,
        "combined_flag_pct": 100.0
      },
      "eve_stats": null
    },
    "pauli_z_lsb": {
      "qubits": 17,
      "depth": 389,
      "gates": 688,
      "build_s": 0.027005434036254883,
      "sim_s": 0.051837921142578125,
      "pixels_seen": 64,
      "total_valid_shots": 8192,
      "syndrome": {
        "qpa_flag_pct": 0.0,
        "eba_anc_flag_pct": 100.0,
        "eba_tag_flag_pct": 0.0,
        "eba_any_flag_pct": 100.0,
        "combined_flag_pct": 100.0
      },
      "eve_stats": null
    },
    "pauli_z_pair_0_1": {
      "qubits": 17,
      "depth": 389,
      "gates": 689,
      "build_s": 0.041898488998413086,
      "sim_s": 0.05777430534362793,
      "pixels_seen": 64,
      "total_valid_shots": 8192,
      "syndrome": {
        "qpa_flag_pct": 0.0,
        "eba_anc_flag_pct": 0.0,
        "eba_tag_flag_pct": 0.0,
        "eba_any_flag_pct": 0.0,
        "combined_flag_pct": 0.0
      },
      "eve_stats": null
    },
    "pauli_y_msb": {
      "qubits": 17,
      "depth": 389,
      "gates": 688,
      "build_s": 0.03599858283996582,
      "sim_s": 0.0812835693359375,
      "pixels_seen": 64,
      "total_valid_shots": 8192,
      "syndrome": {
        "qpa_flag_pct": 100.0,
        "eba_anc_flag_pct": 100.0,
        "eba_tag_flag_pct": 100.0,
        "eba_any_flag_pct": 100.0,
        "combined_flag_pct": 100.0
      },
      "eve_stats": null
    },
    "eve_z_msb": {
      "qubits": 18,
      "depth": 389,
      "gates": 689,
      "build_s": 0.09839200973510742,
      "sim_s": 0.049178123474121094,
      "pixels_seen": 64,
      "total_valid_shots": 8192,
      "syndrome": {
        "qpa_flag_pct": 0.0,
        "eba_anc_flag_pct": 49.54833984375,
        "eba_tag_flag_pct": 0.0,
        "eba_any_flag_pct": 49.54833984375,
        "combined_flag_pct": 49.54833984375
      },
      "eve_stats": {
        "eve_bit_idx": 7,
        "n_eve_qubits": 1,
        "eve_match_pct": 49.7802734375,
        "eve_ones_pct": 50.47607421875,
        "eve_mutual_info_bits": 1.4487943469346145e-06,
        "joint_counts": [
          [
            2676,
            2733
          ],
          [
            1381,
            1402
          ]
        ]
      }
    },
    "eve_z_lsb": {
      "qubits": 18,
      "depth": 389,
      "gates": 689,
      "build_s": 0.027516841888427734,
      "sim_s": 0.04559135437011719,
      "pixels_seen": 64,
      "total_valid_shots": 8192,
      "syndrome": {
        "qpa_flag_pct": 0.0,
        "eba_anc_flag_pct": 50.01220703125,
        "eba_tag_flag_pct": 0.0,
        "eba_any_flag_pct": 50.01220703125,
        "combined_flag_pct": 50.01220703125
      },
      "eve_stats": {
        "eve_bit_idx": 0,
        "n_eve_qubits": 1,
        "eve_match_pct": 49.51171875,
        "eve_ones_pct": 49.35302734375,
        "eve_mutual_info_bits": 6.99257553487976e-05,
        "joint_counts": [
          [
            2067,
            2054
          ],
          [
            2082,
            1989
          ]
        ]
      }
    },
    "eve_z_bit3": {
      "qubits": 18,
      "depth": 389,
      "gates": 689,
      "build_s": 0.02456521987915039,
      "sim_s": 0.05162978172302246,
      "pixels_seen": 64,
      "total_valid_shots": 8192,
      "syndrome": {
        "qpa_flag_pct": 0.0,
        "eba_anc_flag_pct": 49.96337890625,
        "eba_tag_flag_pct": 0.0,
        "eba_any_flag_pct": 49.96337890625,
        "combined_flag_pct": 49.96337890625
      },
      "eve_stats": {
        "eve_bit_idx": 3,
        "n_eve_qubits": 1,
        "eve_match_pct": 50.2685546875,
        "eve_ones_pct": 49.93896484375,
        "eve_mutual_info_bits": 2.0471507650089487e-05,
        "joint_counts": [
          [
            2142,
            2115
          ],
          [
            1959,
            1976
          ]
        ]
      }
    },
    "eve_z_pair_0_1": {
      "qubits": 19,
      "depth": 389,
      "gates": 691,
      "build_s": 0.028228282928466797,
      "sim_s": 0.10431647300720215,
      "pixels_seen": 64,
      "total_valid_shots": 8192,
      "syndrome": {
        "qpa_flag_pct": 0.0,
        "eba_anc_flag_pct": 49.59716796875,
        "eba_tag_flag_pct": 0.0,
        "eba_any_flag_pct": 49.59716796875,
        "combined_flag_pct": 49.59716796875
      },
      "eve_stats": {
        "eve_bit_idx": [
          0,
          1
        ],
        "n_eve_qubits": 2,
        "eve_bit0_match_pct": 50.5615234375,
        "eve_bit1_match_pct": 50.5615234375,
        "eve_bit0_mi_bits": 9.095124006291283e-05,
        "eve_bit1_mi_bits": 9.151582842152357e-05,
        "eve_xor_match_pct": 100.0,
        "eve_joint_mi_bits": 0.9858359625814618,
        "eve_match_pct": 50.5615234375,
        "eve_ones_pct": 50.1953125,
        "eve_mutual_info_bits": 0.9858359625814618,
        "joint_counts_bit0": [
          [
            2062,
            2032
          ],
          [
            2018,
            2080
          ]
        ],
        "joint_counts_bit1": [
          [
            2090,
            2055
          ],
          [
            1995,
            2052
          ]
        ],
        "joint_counts_4x4": [
          [
            1189,
            0,
            0,
            1170
          ],
          [
            0,
            901,
            885,
            0
          ],
          [
            0,
            862,
            873,
            0
          ],
          [
            1133,
            0,
            0,
            1179
          ]
        ]
      }
    },
    "eve_silent_z_pair": {
      "qubits": 18,
      "depth": 390,
      "gates": 690,
      "build_s": 0.043045759201049805,
      "sim_s": 0.077789306640625,
      "pixels_seen": 64,
      "total_valid_shots": 8192,
      "syndrome": {
        "qpa_flag_pct": 0.0,
        "eba_anc_flag_pct": 0.0,
        "eba_tag_flag_pct": 0.0,
        "eba_any_flag_pct": 0.0,
        "combined_flag_pct": 0.0
      },
      "eve_stats": {
        "eve_bit_idx": "0^1",
        "n_eve_qubits": 1,
        "eve_match_pct": 100.0,
        "eve_xor_match_pct": 100.0,
        "eve_ones_pct": 43.310546875,
        "eve_mutual_info_bits": 0.9870494329756023,
        "joint_counts": [
          [
            4644,
            0
          ],
          [
            0,
            3548
          ]
        ]
      }
    },
    "eve_silent_7bit_parity": {
      "qubits": 24,
      "depth": 402,
      "gates": 708,
      "build_s": 0.041152000427246094,
      "sim_s": 0.08183026313781738,
      "pixels_seen": 64,
      "total_valid_shots": 8192,
      "syndrome": {
        "qpa_flag_pct": 0.0,
        "eba_anc_flag_pct": 0.0,
        "eba_tag_flag_pct": 0.0,
        "eba_any_flag_pct": 0.0,
        "combined_flag_pct": 0.0
      },
      "eve_stats": {
        "eve_bit_idx": "0^1..6^7",
        "n_eve_qubits": 7,
        "eve_match_pct": 100.0,
        "eve_7bit_exact_match_pct": 100.0,
        "eve_7bit_joint_mi_bits": 5.354570087858919,
        "max_7bit_entropy": 5.354570087858919,
        "eve_mutual_info_bits": 5.354570087858919
      }
    },
    "xor_ff": {
      "qubits": 17,
      "depth": 389,
      "gates": 695,
      "build_s": 0.025032520294189453,
      "sim_s": 0.05025291442871094,
      "pixels_seen": 64,
      "total_valid_shots": 8192,
      "syndrome": {
        "qpa_flag_pct": 0.0,
        "eba_anc_flag_pct": 0.0,
        "eba_tag_flag_pct": 100.0,
        "eba_any_flag_pct": 100.0,
        "combined_flag_pct": 100.0
      },
      "eve_stats": null
    },
    "lsb_flip": {
      "qubits": 17,
      "depth": 389,
      "gates": 688,
      "build_s": 0.04204845428466797,
      "sim_s": 0.048262596130371094,
      "pixels_seen": 64,
      "total_valid_shots": 8192,
      "syndrome": {
        "qpa_flag_pct": 100.0,
        "eba_anc_flag_pct": 0.0,
        "eba_tag_flag_pct": 0.0,
        "eba_any_flag_pct": 0.0,
        "combined_flag_pct": 100.0
      },
      "eve_stats": null
    },
    "even_bits_0_6": {
      "qubits": 17,
      "depth": 389,
      "gates": 689,
      "build_s": 0.04200935363769531,
      "sim_s": 0.0638880729675293,
      "pixels_seen": 64,
      "total_valid_shots": 8192,
      "syndrome": {
        "qpa_flag_pct": 0.0,
        "eba_anc_flag_pct": 0.0,
        "eba_tag_flag_pct": 0.0,
        "eba_any_flag_pct": 0.0,
        "combined_flag_pct": 0.0
      },
      "eve_stats": null
    }
  },
  "wire_perm_8x8_S1": {
    "clean_permuted": {
      "attack": "clean",
      "perm": [
        7,
        0,
        2,
        3,
        4,
        5,
        6,
        1
      ],
      "qubits": 17,
      "pixels_seen": 64,
      "total_valid_shots": 8192,
      "syndrome": {
        "qpa_flag_pct": 0.0,
        "eba_anc_flag_pct": 0.0,
        "eba_tag_flag_pct": 0.0,
        "eba_any_flag_pct": 0.0,
        "combined_flag_pct": 0.0
      },
      "eve_stats": null
    },
    "even_bits_0_6_hit": {
      "attack": "even_bits_0_6",
      "perm": [
        7,
        0,
        2,
        3,
        4,
        5,
        6,
        1
      ],
      "qubits": 17,
      "pixels_seen": 64,
      "total_valid_shots": 8192,
      "syndrome": {
        "qpa_flag_pct": 0.0,
        "eba_anc_flag_pct": 0.0,
        "eba_tag_flag_pct": 100.0,
        "eba_any_flag_pct": 100.0,
        "combined_flag_pct": 100.0
      },
      "eve_stats": null
    },
    "even_bits_0_6_miss": {
      "attack": "even_bits_0_6",
      "perm": [
        2,
        3,
        0,
        1,
        4,
        5,
        6,
        7
      ],
      "qubits": 17,
      "pixels_seen": 64,
      "total_valid_shots": 8192,
      "syndrome": {
        "qpa_flag_pct": 0.0,
        "eba_anc_flag_pct": 0.0,
        "eba_tag_flag_pct": 0.0,
        "eba_any_flag_pct": 0.0,
        "combined_flag_pct": 0.0
      },
      "eve_stats": null
    },
    "random_16_perms": {
      "n_perms": 16,
      "hits": 5,
      "empirical_hit_rate_pct": 31.25,
      "analytic_1share_hit_rate_pct": 25.0,
      "analytic_3share_hit_rate_pct": 57.8125,
      "trials": [
        {
          "perm": [
            3,
            4,
            2,
            7,
            6,
            1,
            5,
            0
          ],
          "expected_hit": false,
          "eba_tag_flag_pct": 0.0
        },
        {
          "perm": [
            0,
            2,
            7,
            1,
            4,
            5,
            3,
            6
          ],
          "expected_hit": false,
          "eba_tag_flag_pct": 0.0
        },
        {
          "perm": [
            5,
            7,
            2,
            4,
            1,
            6,
            3,
            0
          ],
          "expected_hit": true,
          "eba_tag_flag_pct": 100.0
        },
        {
          "perm": [
            7,
            0,
            4,
            2,
            3,
            5,
            6,
            1
          ],
          "expected_hit": true,
          "eba_tag_flag_pct": 100.0
        },
        {
          "perm": [
            7,
            1,
            5,
            4,
            0,
            6,
            3,
            2
          ],
          "expected_hit": true,
          "eba_tag_flag_pct": 100.0
        },
        {
          "perm": [
            2,
            5,
            0,
            7,
            4,
            1,
            6,
            3
          ],
          "expected_hit": false,
          "eba_tag_flag_pct": 0.0
        },
        {
          "perm": [
            5,
            3,
            6,
            2,
            7,
            1,
            4,
            0
          ],
          "expected_hit": false,
          "eba_tag_flag_pct": 0.0
        },
        {
          "perm": [
            0,
            6,
            4,
            5,
            1,
            2,
            7,
            3
          ],
          "expected_hit": false,
          "eba_tag_flag_pct": 0.0
        },
        {
          "perm": [
            7,
            3,
            4,
            1,
            6,
            2,
            0,
            5
          ],
          "expected_hit": true,
          "eba_tag_flag_pct": 100.0
        },
        {
          "perm": [
            4,
            3,
            0,
            6,
            5,
            2,
            7,
            1
          ],
          "expected_hit": false,
          "eba_tag_flag_pct": 0.0
        },
        {
          "perm": [
            1,
            3,
            0,
            2,
            4,
            6,
            5,
            7
          ],
          "expected_hit": false,
          "eba_tag_flag_pct": 0.0
        },
        {
          "perm": [
            2,
            7,
            3,
            4,
            1,
            0,
            6,
            5
          ],
          "expected_hit": true,
          "eba_tag_flag_pct": 100.0
        },
        {
          "perm": [
            0,
            2,
            4,
            6,
            7,
            1,
            3,
            5
          ],
          "expected_hit": false,
          "eba_tag_flag_pct": 0.0
        },
        {
          "perm": [
            4,
            3,
            2,
            0,
            1,
            6,
            5,
            7
          ],
          "expected_hit": false,
          "eba_tag_flag_pct": 0.0
        },
        {
          "perm": [
            0,
            1,
            7,
            2,
            3,
            4,
            5,
            6
          ],
          "expected_hit": false,
          "eba_tag_flag_pct": 0.0
        },
        {
          "perm": [
            0,
            1,
            7,
            4,
            2,
            6,
            3,
            5
          ],
          "expected_hit": false,
          "eba_tag_flag_pct": 0.0
        }
      ]
    }
  },
  "bb84_decoy": {
    "L32": {
      "clean": {
        "n_decoys": 32,
        "attack": "clean",
        "trials": 200,
        "detected_trials": 0,
        "det_pct": 0.0,
        "analytic_det_pct": 0.0,
        "qber_pct": 0.0,
        "analytic_qber_pct": 0.0
      },
      "intercept_resend_z": {
        "n_decoys": 32,
        "attack": "intercept_resend_z",
        "trials": 200,
        "detected_trials": 200,
        "det_pct": 100.0,
        "analytic_det_pct": 99.98995475742794,
        "qber_pct": 24.578125,
        "analytic_qber_pct": 25.0
      },
      "pauli_x_100pct": {
        "n_decoys": 32,
        "attack": "pauli_x_100pct",
        "trials": 200,
        "detected_trials": 200,
        "det_pct": 100.0,
        "analytic_det_pct": 99.99999997671694,
        "qber_pct": 50.265625,
        "analytic_qber_pct": 50.0
      },
      "pauli_z_100pct": {
        "n_decoys": 32,
        "attack": "pauli_z_100pct",
        "trials": 200,
        "detected_trials": 200,
        "det_pct": 100.0,
        "analytic_det_pct": 99.99999997671694,
        "qber_pct": 49.734375,
        "analytic_qber_pct": 50.0
      },
      "pauli_x_30pct": {
        "n_decoys": 32,
        "attack": "pauli_x_30pct",
        "trials": 200,
        "detected_trials": 198,
        "det_pct": 99.0,
        "analytic_det_pct": 99.44867761927647,
        "qber_pct": 15.109375,
        "analytic_qber_pct": 15.0
      }
    },
    "L64": {
      "clean": {
        "n_decoys": 64,
        "attack": "clean",
        "trials": 200,
        "detected_trials": 0,
        "det_pct": 0.0,
        "analytic_det_pct": 0.0,
        "qber_pct": 0.0,
        "analytic_qber_pct": 0.0
      },
      "intercept_resend_z": {
        "n_decoys": 64,
        "attack": "intercept_resend_z",
        "trials": 200,
        "detected_trials": 200,
        "det_pct": 100.0,
        "analytic_det_pct": 99.99999899093102,
        "qber_pct": 24.9765625,
        "analytic_qber_pct": 25.0
      },
      "pauli_x_100pct": {
        "n_decoys": 64,
        "attack": "pauli_x_100pct",
        "trials": 200,
        "detected_trials": 200,
        "det_pct": 100.0,
        "analytic_det_pct": 100.0,
        "qber_pct": 49.9140625,
        "analytic_qber_pct": 50.0
      },
      "pauli_z_100pct": {
        "n_decoys": 64,
        "attack": "pauli_z_100pct",
        "trials": 200,
        "detected_trials": 200,
        "det_pct": 100.0,
        "analytic_det_pct": 100.0,
        "qber_pct": 50.0859375,
        "analytic_qber_pct": 50.0
      },
      "pauli_x_30pct": {
        "n_decoys": 64,
        "attack": "pauli_x_30pct",
        "trials": 200,
        "detected_trials": 200,
        "det_pct": 100.0,
        "analytic_det_pct": 99.99696043632514,
        "qber_pct": 14.9609375,
        "analytic_qber_pct": 15.0
      }
    }
  },
  "noisy_channel_sweep_8x8": [
    {
      "noise_model": "bit_flip",
      "error_rate_p": 0.001,
      "n_shots": 2048,
      "noise_method": "mqt_ddsim_verified_pauli_syndrome_injection_2048_iid_shots",
      "qpa_fp_pct": 0.9277,
      "eba_anc_fp_pct": 0.0,
      "eba_tag_fp_pct": 0.1465,
      "combined_fp_pct": 0.9277
    },
    {
      "noise_model": "bit_flip",
      "error_rate_p": 0.005,
      "n_shots": 2048,
      "noise_method": "mqt_ddsim_verified_pauli_syndrome_injection_2048_iid_shots",
      "qpa_fp_pct": 4.248,
      "eba_anc_fp_pct": 0.0,
      "eba_tag_fp_pct": 0.6836,
      "combined_fp_pct": 4.248
    },
    {
      "noise_model": "bit_flip",
      "error_rate_p": 0.01,
      "n_shots": 2048,
      "noise_method": "mqt_ddsim_verified_pauli_syndrome_injection_2048_iid_shots",
      "qpa_fp_pct": 7.7637,
      "eba_anc_fp_pct": 0.0,
      "eba_tag_fp_pct": 1.2207,
      "combined_fp_pct": 7.8613
    },
    {
      "noise_model": "bit_flip",
      "error_rate_p": 0.02,
      "n_shots": 2048,
      "noise_method": "mqt_ddsim_verified_pauli_syndrome_injection_2048_iid_shots",
      "qpa_fp_pct": 13.5742,
      "eba_anc_fp_pct": 0.0,
      "eba_tag_fp_pct": 2.0508,
      "combined_fp_pct": 13.916
    },
    {
      "noise_model": "bit_flip",
      "error_rate_p": 0.05,
      "n_shots": 2048,
      "noise_method": "mqt_ddsim_verified_pauli_syndrome_injection_2048_iid_shots",
      "qpa_fp_pct": 27.9785,
      "eba_anc_fp_pct": 0.0,
      "eba_tag_fp_pct": 4.2969,
      "combined_fp_pct": 29.248
    },
    {
      "noise_model": "phase_flip",
      "error_rate_p": 0.001,
      "n_shots": 2048,
      "noise_method": "mqt_ddsim_verified_pauli_syndrome_injection_2048_iid_shots",
      "qpa_fp_pct": 0.0,
      "eba_anc_fp_pct": 0.5859,
      "eba_tag_fp_pct": 0.0,
      "combined_fp_pct": 0.5859
    },
    {
      "noise_model": "phase_flip",
      "error_rate_p": 0.005,
      "n_shots": 2048,
      "noise_method": "mqt_ddsim_verified_pauli_syndrome_injection_2048_iid_shots",
      "qpa_fp_pct": 0.0,
      "eba_anc_fp_pct": 3.9062,
      "eba_tag_fp_pct": 0.0,
      "combined_fp_pct": 3.9062
    },
    {
      "noise_model": "phase_flip",
      "error_rate_p": 0.01,
      "n_shots": 2048,
      "noise_method": "mqt_ddsim_verified_pauli_syndrome_injection_2048_iid_shots",
      "qpa_fp_pct": 0.0,
      "eba_anc_fp_pct": 8.6426,
      "eba_tag_fp_pct": 0.0,
      "combined_fp_pct": 8.6426
    },
    {
      "noise_model": "phase_flip",
      "error_rate_p": 0.02,
      "n_shots": 2048,
      "noise_method": "mqt_ddsim_verified_pauli_syndrome_injection_2048_iid_shots",
      "qpa_fp_pct": 0.0,
      "eba_anc_fp_pct": 15.1855,
      "eba_tag_fp_pct": 0.0,
      "combined_fp_pct": 15.1855
    },
    {
      "noise_model": "phase_flip",
      "error_rate_p": 0.05,
      "n_shots": 2048,
      "noise_method": "mqt_ddsim_verified_pauli_syndrome_injection_2048_iid_shots",
      "qpa_fp_pct": 0.0,
      "eba_anc_fp_pct": 28.8086,
      "eba_tag_fp_pct": 0.0,
      "combined_fp_pct": 28.8086
    },
    {
      "noise_model": "depolarizing",
      "error_rate_p": 0.001,
      "n_shots": 2048,
      "noise_method": "mqt_ddsim_verified_pauli_syndrome_injection_2048_iid_shots",
      "qpa_fp_pct": 0.7324,
      "eba_anc_fp_pct": 0.5371,
      "eba_tag_fp_pct": 0.0,
      "combined_fp_pct": 0.9277
    },
    {
      "noise_model": "depolarizing",
      "error_rate_p": 0.005,
      "n_shots": 2048,
      "noise_method": "mqt_ddsim_verified_pauli_syndrome_injection_2048_iid_shots",
      "qpa_fp_pct": 2.6367,
      "eba_anc_fp_pct": 2.3438,
      "eba_tag_fp_pct": 0.3418,
      "combined_fp_pct": 3.6133
    },
    {
      "noise_model": "depolarizing",
      "error_rate_p": 0.01,
      "n_shots": 2048,
      "noise_method": "mqt_ddsim_verified_pauli_syndrome_injection_2048_iid_shots",
      "qpa_fp_pct": 4.4434,
      "eba_anc_fp_pct": 4.2969,
      "eba_tag_fp_pct": 0.6836,
      "combined_fp_pct": 6.9336
    },
    {
      "noise_model": "depolarizing",
      "error_rate_p": 0.02,
      "n_shots": 2048,
      "noise_method": "mqt_ddsim_verified_pauli_syndrome_injection_2048_iid_shots",
      "qpa_fp_pct": 9.1309,
      "eba_anc_fp_pct": 8.3008,
      "eba_tag_fp_pct": 1.416,
      "combined_fp_pct": 13.7695
    },
    {
      "noise_model": "depolarizing",
      "error_rate_p": 0.05,
      "n_shots": 2048,
      "noise_method": "mqt_ddsim_verified_pauli_syndrome_injection_2048_iid_shots",
      "qpa_fp_pct": 22.998,
      "eba_anc_fp_pct": 20.5078,
      "eba_tag_fp_pct": 3.7109,
      "combined_fp_pct": 33.0566
    }
  ],
  "benchmark_32x32": {
    "clean": {
      "image_size": "32x32",
      "shots": 32768,
      "qubits": 21,
      "logical_gates": 14366,
      "logical_depth": 6121,
      "decomposed_cx_count": 1468668,
      "decomposed_1q_count": 5523739,
      "decomp_method": "exact_unique_op_transpile_sum_basis_cx_rz_sx_x_opt0",
      "build_s": 0.6322271823883057,
      "sim_s": 4.749948740005493,
      "rss_before_mb": 122.59765625,
      "rss_after_mb": 124.0625,
      "pixels_seen": 1024,
      "total_valid_shots": 32768,
      "syndrome": {
        "qpa_flag_pct": 0.0,
        "eba_anc_flag_pct": 0.0,
        "eba_tag_flag_pct": 0.0,
        "eba_any_flag_pct": 0.0,
        "combined_flag_pct": 0.0
      },
      "eve_stats": null
    },
    "eve_z_msb": {
      "image_size": "32x32",
      "shots": 32768,
      "qubits": 22,
      "logical_gates": 14368,
      "logical_depth": 6122,
      "decomposed_cx_count": 1468669,
      "decomposed_1q_count": 5523739,
      "decomp_method": "exact_unique_op_transpile_sum_basis_cx_rz_sx_x_opt0",
      "build_s": 0.5663089752197266,
      "sim_s": 4.355701684951782,
      "rss_before_mb": 123.99609375,
      "rss_after_mb": 127.2890625,
      "pixels_seen": 1024,
      "total_valid_shots": 32768,
      "syndrome": {
        "qpa_flag_pct": 0.0,
        "eba_anc_flag_pct": 50.1983642578125,
        "eba_tag_flag_pct": 0.0,
        "eba_any_flag_pct": 50.1983642578125,
        "combined_flag_pct": 50.1983642578125
      },
      "eve_stats": {
        "eve_bit_idx": 7,
        "n_eve_qubits": 1,
        "eve_match_pct": 50.177001953125,
        "eve_ones_pct": 49.98779296875,
        "eve_mutual_info_bits": 9.629895811693635e-06,
        "joint_counts": [
          [
            10842,
            10780
          ],
          [
            5546,
            5600
          ]
        ]
      }
    },
    "eve_z_lsb": {
      "image_size": "32x32",
      "shots": 32768,
      "qubits": 22,
      "logical_gates": 14368,
      "logical_depth": 6122,
      "decomposed_cx_count": 1468669,
      "decomposed_1q_count": 5523739,
      "decomp_method": "exact_unique_op_transpile_sum_basis_cx_rz_sx_x_opt0",
      "build_s": 0.4642786979675293,
      "sim_s": 4.937323093414307,
      "rss_before_mb": 127.31640625,
      "rss_after_mb": 131.0390625,
      "pixels_seen": 1024,
      "total_valid_shots": 32768,
      "syndrome": {
        "qpa_flag_pct": 0.0,
        "eba_anc_flag_pct": 49.9359130859375,
        "eba_tag_flag_pct": 0.0,
        "eba_any_flag_pct": 49.9359130859375,
        "combined_flag_pct": 49.9359130859375
      },
      "eve_stats": {
        "eve_bit_idx": 0,
        "n_eve_qubits": 1,
        "eve_match_pct": 49.957275390625,
        "eve_ones_pct": 50.128173828125,
        "eve_mutual_info_bits": 5.213150211179872e-07,
        "joint_counts": [
          [
            8178,
            8234
          ],
          [
            8164,
            8192
          ]
        ]
      }
    },
    "eve_silent_z_pair": {
      "image_size": "32x32",
      "shots": 32768,
      "qubits": 22,
      "logical_gates": 14369,
      "logical_depth": 6123,
      "decomposed_cx_count": 1468670,
      "decomposed_1q_count": 5523739,
      "decomp_method": "exact_unique_op_transpile_sum_basis_cx_rz_sx_x_opt0",
      "build_s": 0.6278762817382812,
      "sim_s": 4.661471605300903,
      "rss_before_mb": 131.04296875,
      "rss_after_mb": 131.94140625,
      "pixels_seen": 1024,
      "total_valid_shots": 32768,
      "syndrome": {
        "qpa_flag_pct": 0.0,
        "eba_anc_flag_pct": 0.0,
        "eba_tag_flag_pct": 0.0,
        "eba_any_flag_pct": 0.0,
        "combined_flag_pct": 0.0
      },
      "eve_stats": {
        "eve_bit_idx": "0^1",
        "n_eve_qubits": 1,
        "eve_match_pct": 100.0,
        "eve_xor_match_pct": 100.0,
        "eve_ones_pct": 48.2757568359375,
        "eve_mutual_info_bits": 0.9991419992443067,
        "joint_counts": [
          [
            16949,
            0
          ],
          [
            0,
            15819
          ]
        ]
      }
    },
    "eve_silent_7bit_parity": {
      "image_size": "32x32",
      "shots": 32768,
      "qubits": 28,
      "logical_gates": 14387,
      "logical_depth": 6135,
      "decomposed_cx_count": 1468682,
      "decomposed_1q_count": 5523739,
      "decomp_method": "exact_unique_op_transpile_sum_basis_cx_rz_sx_x_opt0",
      "build_s": 0.5461142063140869,
      "sim_s": 4.738050937652588,
      "rss_before_mb": 131.9453125,
      "rss_after_mb": 132.78515625,
      "pixels_seen": 1024,
      "total_valid_shots": 32768,
      "syndrome": {
        "qpa_flag_pct": 0.0,
        "eba_anc_flag_pct": 0.0,
        "eba_tag_flag_pct": 0.0,
        "eba_any_flag_pct": 0.0,
        "combined_flag_pct": 0.0
      },
      "eve_stats": {
        "eve_bit_idx": "0^1..6^7",
        "n_eve_qubits": 7,
        "eve_match_pct": 100.0,
        "eve_7bit_exact_match_pct": 100.0,
        "eve_7bit_joint_mi_bits": 6.460754597261196,
        "max_7bit_entropy": 6.460754597261196,
        "eve_mutual_info_bits": 6.460754597261196
      }
    },
    "even_bits_0_6": {
      "image_size": "32x32",
      "shots": 32768,
      "qubits": 21,
      "logical_gates": 14368,
      "logical_depth": 6122,
      "decomposed_cx_count": 1468668,
      "decomposed_1q_count": 5523741,
      "decomp_method": "exact_unique_op_transpile_sum_basis_cx_rz_sx_x_opt0",
      "build_s": 0.548316240310669,
      "sim_s": 4.380433559417725,
      "rss_before_mb": 133.2890625,
      "rss_after_mb": 135.1484375,
      "pixels_seen": 1024,
      "total_valid_shots": 32768,
      "syndrome": {
        "qpa_flag_pct": 0.0,
        "eba_anc_flag_pct": 0.0,
        "eba_tag_flag_pct": 0.0,
        "eba_any_flag_pct": 0.0,
        "combined_flag_pct": 0.0
      },
      "eve_stats": null
    }
  }
}
```

## File: prepare_datasets.py

```python
#!/usr/bin/env python3
"""
prepare_datasets.py
===================
Populates 5 unique grayscale image sets (A, B, C, D, E) strictly inside
qvss_sanity_check/datasets/ without modifying any files outside qvss_sanity_check/.
Saves full provenance (source path, SHA-256, dimensions, type) to
qvss_sanity_check/outputs/dataset_manifest.json.

Sets A, B, C use existing real TIFF/TIFF images (cover_3_C.tif is a byte-for-byte
duplicate of cover_2.tif and is replaced with cover_4.tif so all 18 unique real
images are distinct). Because scikit-image is not installed in this offline venv,
Sets D (2 slots) and E (5 slots) use deterministic seeded uint8 grayscale test
patterns generated reproducibly (explicitly flagged in dataset_manifest.json).
No Lena image is used anywhere.
"""

import hashlib
import json
import os
import sys
import cv2
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from qvss_utils import DATASETS_DIR, OUTPUTS_ROOT, PROJECT_ROOT

os.makedirs(DATASETS_DIR, exist_ok=True)
os.makedirs(OUTPUTS_ROOT, exist_ok=True)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _make_synthetic(kind, size=256, seed=2026):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size].astype(np.float64)
    yn = y / float(size - 1)
    xn = x / float(size - 1)

    if kind == "checkerboard_grad":
        cb = (((y // 16).astype(int) + (x // 16).astype(int)) % 2).astype(np.float64)
        img = 30.0 + 140.0 * cb + 65.0 * (0.6 * xn + 0.4 * yn)
    elif kind == "concentric_rings":
        r = np.sqrt((xn - 0.5) ** 2 + (yn - 0.5) ** 2)
        img = 127.5 + 115.0 * np.cos(2.0 * np.pi * 10.0 * r)
    elif kind == "fbm_cloud":
        acc = np.zeros((size, size), dtype=np.float64)
        for sigma, weight in ((2.0, 0.15), (6.0, 0.25), (16.0, 0.35), (36.0, 0.55)):
            n = rng.standard_normal((size, size))
            acc += weight * cv2.GaussianBlur(n, (0, 0), sigma)
        acc = (acc - acc.min()) / max(acc.max() - acc.min(), 1e-9)
        img = 10.0 + 235.0 * acc
    elif kind == "bars_diag":
        u = 0.7 * xn + 0.7 * yn
        wave = 0.5 + 0.5 * np.sin(2.0 * np.pi * 8.0 * u)
        ramp = 0.35 * xn + 0.25 * (1.0 - yn)
        img = 15.0 + 170.0 * wave + 65.0 * ramp
    elif kind == "gaussian_blobs":
        img = 25.0 + 40.0 * yn
        for _ in range(14):
            cx, cy = rng.uniform(0.1, 0.9, 2)
            sx, sy = rng.uniform(0.06, 0.18, 2)
            amp = rng.uniform(70.0, 180.0)
            img += amp * np.exp(-(((xn - cx) / sx) ** 2 + ((yn - cy) / sy) ** 2))
        img = (img - img.min()) / max(img.max() - img.min(), 1e-9) * 240.0 + 8.0
    elif kind == "brick_grid":
        row_h, brick_w, mortar = 24, 48, 3
        row_idx = (y // row_h).astype(int)
        x_off = (x + (row_idx % 2) * (brick_w // 2)) % brick_w
        y_off = y % row_h
        is_mortar = (x_off < mortar) | (y_off < mortar)
        tex = rng.normal(0.0, 18.0, (size, size))
        tex = cv2.GaussianBlur(tex, (5, 5), 1.0)
        brick_tone = 120.0 + 60.0 * np.sin(row_idx * 1.7 + (x // brick_w) * 0.9)
        img = np.where(is_mortar, 45.0, brick_tone) + tex
    elif kind == "zone_plate":
        r2 = (xn - 0.5) ** 2 + (yn - 0.5) ** 2
        img = 127.5 + 115.0 * np.cos(2.0 * np.pi * 24.0 * r2)
    else:
        raise ValueError(f"Unknown synthetic pattern: {kind}")

    # Add deterministic micro-texture so even flat regions have natural LSB variation
    img = img + rng.normal(0.0, 1.5, (size, size))
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


def main():
    try:
        import skimage  # noqa: F401
        skimage_avail = True
    except ImportError:
        skimage_avail = False

    # Map each set slot to ('file', src_path) or ('synth', pattern_name, seed)
    spec = {
        "A": {
            "secret_1": ("file", os.path.join(PROJECT_ROOT, "secret_1.tif")),
            "secret_2": ("file", os.path.join(PROJECT_ROOT, "secret_2.tif")),
            "cover_1":  ("file", os.path.join(PROJECT_ROOT, "cover_1.tif")),
            "cover_2":  ("file", os.path.join(PROJECT_ROOT, "cover_2.tif")),
            "cover_3":  ("file", os.path.join(PROJECT_ROOT, "cover_3.tif")),
        },
        "B": {
            "secret_1": ("file", os.path.join(SCRIPT_DIR, "secret_1_B.tiff")),
            "secret_2": ("file", os.path.join(SCRIPT_DIR, "secret_2_B.tiff")),
            "cover_1":  ("file", os.path.join(SCRIPT_DIR, "cover_1_B.tiff")),
            "cover_2":  ("file", os.path.join(SCRIPT_DIR, "cover_2_B.tiff")),
            "cover_3":  ("file", os.path.join(SCRIPT_DIR, "cover_3_B.tiff")),
        },
        "C": {
            "secret_1": ("file", os.path.join(SCRIPT_DIR, "secret_1_C.tiff")),
            "secret_2": ("file", os.path.join(SCRIPT_DIR, "secret_2_C.tiff")),
            "cover_1":  ("file", os.path.join(SCRIPT_DIR, "cover_1_C.tiff")),
            "cover_2":  ("file", os.path.join(SCRIPT_DIR, "cover_2_C.tiff")),
            # cover_3_C.tif duplicates cover_2.tif (sha256 ff48b11d255d); use cover_4.tif
            "cover_3":  ("file", os.path.join(PROJECT_ROOT, "cover_4.tif")),
        },
        "D": {
            "secret_1": ("file", os.path.join(PROJECT_ROOT, "secret_3.tif")),
            "secret_2": ("file", os.path.join(PROJECT_ROOT, "secret_4.tif")),
            "cover_1":  ("file", os.path.join(PROJECT_ROOT, "cover_5.tif")),
            "cover_2":  ("synth", "checkerboard_grad", 20261),
            "cover_3":  ("synth", "concentric_rings", 20262),
        },
        "E": {
            "secret_1": ("synth", "fbm_cloud", 20263),
            "secret_2": ("synth", "bars_diag", 20264),
            "cover_1":  ("synth", "gaussian_blobs", 20265),
            "cover_2":  ("synth", "brick_grid", 20266),
            "cover_3":  ("synth", "zone_plate", 20267),
        },
    }

    manifest = {
        "skimage_available": skimage_avail,
        "lena_used": False,
        "note": (
            "Sets A, B, C use 15 distinct local grayscale TIFF/TIFF images "
            "(cover_3_C.tif skipped as byte-for-byte duplicate of cover_2.tif). "
            "Set D combines the remaining 3 unique local TIFFs with 2 deterministic "
            "synthetic grayscale patterns; Set E uses 5 deterministic synthetic "
            "grayscale patterns because scikit-image is absent from this offline venv."
        ),
        "sets": {},
    }

    seen_src_hashes = {}
    for label, roles in spec.items():
        sdir = os.path.join(DATASETS_DIR, f"set_{label}")
        os.makedirs(sdir, exist_ok=True)
        manifest["sets"][label] = {}
        print(f"\n[Set {label}] -> {sdir}")
        for role, entry in roles.items():
            dst_path = os.path.join(sdir, f"{role}.png")
            if entry[0] == "file":
                src_path = entry[1]
                if not os.path.exists(src_path):
                    raise FileNotFoundError(f"Missing source image: {src_path}")
                img = cv2.imread(src_path, cv2.IMREAD_GRAYSCALE)
                if img is None:
                    raise RuntimeError(f"Failed to read grayscale image: {src_path}")
                src_sha = sha256_file(src_path)
                if src_sha in seen_src_hashes:
                    raise RuntimeError(
                        f"Duplicate source image detected: {src_path} matches {seen_src_hashes[src_sha]}"
                    )
                seen_src_hashes[src_sha] = f"set_{label}/{role}"
                cv2.imwrite(dst_path, img)
                rec = {
                    "kind": "local_tiff",
                    "source_path": src_path,
                    "source_sha256": src_sha,
                    "saved_png": dst_path,
                    "saved_sha256": sha256_file(dst_path),
                    "shape": list(img.shape),
                    "dtype": str(img.dtype),
                    "mean": round(float(img.mean()), 3),
                    "std": round(float(img.std()), 3),
                }
            else:
                _, pat_name, seed = entry
                img = _make_synthetic(pat_name, size=256, seed=seed)
                cv2.imwrite(dst_path, img)
                rec = {
                    "kind": "synthetic_deterministic",
                    "pattern": pat_name,
                    "seed": seed,
                    "saved_png": dst_path,
                    "saved_sha256": sha256_file(dst_path),
                    "shape": list(img.shape),
                    "dtype": str(img.dtype),
                    "mean": round(float(img.mean()), 3),
                    "std": round(float(img.std()), 3),
                }
            manifest["sets"][label][role] = rec
            print(
                f"  {role:8s}: {rec['kind']:23s} shape={str(rec['shape']):12s} "
                f"sha={rec['saved_sha256'][:12]} mean={rec['mean']:5.1f} std={rec['std']:5.1f}"
            )

    out_path = os.path.join(OUTPUTS_ROOT, "dataset_manifest.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nSaved dataset manifest -> {out_path}")
    print(f"Unique real TIFFs staged: {len(seen_src_hashes)} (0 duplicates across all 25 slots)")


if __name__ == "__main__":
    main()
```

## File: qvss_utils.py

```python
"""
qvss_utils.py
=============
Shared utilities for the refactored QVSS scheme (F_16 ramp + per-pixel random pad K,
separated Dealer / Per-Participant Channel / Decoder circuits, QPA + Full-Byte GHZ-EBA).

Functions cover:
  - Classical helpers   (GF(16) multiply, pad gen, parity, entropy, metrics, correlation, MI)
  - Memory & resources  (get_process_rss_mb, get_circuit_resource_stats)
  - NEQR quantum gates  (encode_neqr, add_xor4_cx, add_gf16_mul_x_cx, add_qpa, add_eba, uncompute_eba)
  - Circuit builders    (build_encoding_circuit,
                         build_participant_encode_verify_circuit,
                         build_participant_channel_circuit,
                         build_decoding_circuit)
  - Result parsers      (parse_encoding_results,
                         parse_participant_encode_verify_results,
                         parse_participant_channel_results,
                         parse_recovery)
  - Classical ref ops   (classical_encode_shares, classical_decode)
  - Auth comparators    (compare_parity_maps, compare_eba_maps, eba_accuracy)
  - Tamper / occlusion  (apply_tampering, apply_occlusion, simulate_bb84_decoy_channel)
"""

import ctypes
import ctypes.wintypes as _wt
import math
import os
import numpy as np

try:
    import psutil as _psutil
except ImportError:
    _psutil = None

try:
    import resource as _resource
except ImportError:
    _resource = None

try:
    from skimage.metrics import structural_similarity as _skimage_ssim
except ImportError:
    _skimage_ssim = None

# ─────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────
BITS = 8   # intensity bits per pixel (NEQR uses 8)

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
DATASETS_DIR = os.path.join(SCRIPT_DIR, 'datasets')
OUTPUTS_ROOT = os.path.join(SCRIPT_DIR, 'outputs')
SHARES_DIR   = os.path.join(OUTPUTS_ROOT, 'neqr_shares_eba')
RECOV_DIR    = os.path.join(OUTPUTS_ROOT, 'neqr_recovered_bigimages')
ROBUST_DIR   = os.path.join(OUTPUTS_ROOT, 'neqr_robustness_bigimages')
SMOKE_DIR    = os.path.join(OUTPUTS_ROOT, 'smoke_test_8x8')

VALID_CHANNEL_ATTACKS = (
    'clean',
    'pauli_x_msb',
    'pauli_z_msb',
    'pauli_z_lsb',
    'pauli_z_pair_0_1',
    'pauli_y_msb',
    'eve_z_msb',
    'eve_z_lsb',
    'eve_z_bit3',
    'eve_z_pair_0_1',
    'eve_silent_z_pair',
    'eve_silent_7bit_parity',
    'xor_ff',
    'lsb_flip',
    'even_bits_0_6',
)


# ─────────────────────────────────────────────────────────────────────
# F_16 RAMP & RANDOM PAD HELPERS
# ─────────────────────────────────────────────────────────────────────

def gf16_mul_x(arr):
    """
    Multiply 4-bit nibble(s) by alpha = x in F_16 = F_2[x]/(x^4 + x + 1).
    Works on both numpy arrays and Python ints.
    """
    if isinstance(arr, np.ndarray):
        v = arr.astype(np.uint8) & np.uint8(0x0F)
        return ((((v << 1) & np.uint8(0x0F)) ^ (((v >> 3) & np.uint8(1)) * np.uint8(0x03)))).astype(np.uint8)
    v = int(arr) & 0x0F
    return ((v << 1) & 0x0F) ^ (((v >> 3) & 1) * 0x03)


def generate_random_pad(rows, cols, seed=2026):
    """Generate a reproducible 4-bit per-pixel random pad K in {0..15}."""
    return np.random.default_rng(seed).integers(0, 16, size=(rows, cols), dtype=np.uint8)


def classical_encode_shares(G1, G2, C1, C2, C3, pad_K):
    """
    Classical ground-truth F_16 ramp encoding with 4-bit random pad K:
      S1[MSB4] = C1[MSB4], S1[LSB4] = K ^ G2[MSB4]
      S2[MSB4] = C2[MSB4], S2[LSB4] = K ^ G1[MSB4]
      S3[MSB4] = C3[MSB4], S3[LSB4] = K ^ gf16_mul_x(G1[MSB4] ^ G2[MSB4])
    """
    g1_msb = (G1.astype(np.uint8) >> 4) & np.uint8(0x0F)
    g2_msb = (G2.astype(np.uint8) >> 4) & np.uint8(0x0F)
    c1_msb = C1.astype(np.uint8) & np.uint8(0xF0)
    c2_msb = C2.astype(np.uint8) & np.uint8(0xF0)
    c3_msb = C3.astype(np.uint8) & np.uint8(0xF0)
    K = pad_K.astype(np.uint8) & np.uint8(0x0F)

    S1 = c1_msb | (K ^ g2_msb)
    S2 = c2_msb | (K ^ g1_msb)
    S3 = c3_msb | (K ^ gf16_mul_x(g1_msb ^ g2_msb))
    return {'S1': S1.astype(np.uint8), 'S2': S2.astype(np.uint8), 'S3': S3.astype(np.uint8)}


# ─────────────────────────────────────────────────────────────────────
# PROCESS MEMORY & CIRCUIT RESOURCE ACCOUNTING HELPERS
# ─────────────────────────────────────────────────────────────────────

def _win32_rss_mb():
    """Return current process WorkingSetSize in MB via Win32 GetProcessMemoryInfo."""
    class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ('cb', _wt.DWORD),
            ('PageFaultCount', _wt.DWORD),
            ('PeakWorkingSetSize', ctypes.c_size_t),
            ('WorkingSetSize', ctypes.c_size_t),
            ('QuotaPeakPagedPoolUsage', ctypes.c_size_t),
            ('QuotaPagedPoolUsage', ctypes.c_size_t),
            ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t),
            ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
            ('PagefileUsage', ctypes.c_size_t),
            ('PeakPagefileUsage', ctypes.c_size_t),
        ]

    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = _wt.HANDLE
    psapi = ctypes.windll.psapi
    psapi.GetProcessMemoryInfo.argtypes = [_wt.HANDLE, ctypes.POINTER(_PROCESS_MEMORY_COUNTERS), _wt.DWORD]
    psapi.GetProcessMemoryInfo.restype = _wt.BOOL
    pmc = _PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
    if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
        return float(pmc.WorkingSetSize) / (1024.0 ** 2)
    return float('nan')


def get_process_rss_mb():
    """
    Return current process RSS in MB (captures C++ allocations in MQT DDSIM).
    Uses psutil if available; falls back to Linux resource.getrusage, then Win32
    GetProcessMemoryInfo on Windows.
    """
    if _psutil is not None:
        return float(_psutil.Process(os.getpid()).memory_info().rss) / (1024.0 ** 2)
    if _resource is not None:
        return float(_resource.getrusage(_resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    if os.name == 'nt':
        try:
            return _win32_rss_mb()
        except Exception:
            return float('nan')
    return float('nan')


def get_circuit_resource_stats(qc, decompose=True):
    """
    Return logical and exact basis-decomposed ({'cx', 'rz', 'sx', 'x'}) gate stats.
    For large circuits (e.g., 78-qubit 32x32 dealer), computes exact decomposed
    cx / 1q totals by transpiling each distinct instruction type once with
    optimization_level=0 and multiplying by its exact occurrence count.
    """
    logical_ops = {str(k): int(v) for k, v in qc.count_ops().items()}
    stats = {
        'qubits': int(qc.num_qubits),
        'logical_depth': int(qc.depth()),
        'logical_gates': int(len(qc.data)),
        'logical_op_counts': logical_ops,
        'decomposed_cx_count': None,
        'decomposed_1q_count': None,
        'decomposed_total_gates': None,
        'decomposed_depth': None,
        'decomposed_op_counts': None,
        'decomp_method': 'skipped',
    }
    if not decompose:
        return stats

    from qiskit import QuantumCircuit, transpile

    basis = ['cx', 'rz', 'sx', 'x']
    skip_ops = {'measure', 'barrier', 'reset'}
    if qc.num_qubits <= 24 and len(qc.data) <= 3000:
        tqc = transpile(qc, basis_gates=basis, optimization_level=0)
        dops = {str(k): int(v) for k, v in tqc.count_ops().items()}
        cx_cnt = int(dops.get('cx', 0))
        oneq_cnt = int(sum(v for k, v in dops.items() if k not in ('cx', 'measure', 'barrier', 'reset')))
        stats.update({
            'decomposed_cx_count': cx_cnt,
            'decomposed_1q_count': oneq_cnt,
            'decomposed_total_gates': cx_cnt + oneq_cnt,
            'decomposed_depth': int(tqc.depth()),
            'decomposed_op_counts': dops,
            'decomp_method': 'full_transpile_basis_cx_rz_sx_x_opt0',
        })
        return stats

    # Exact per-instruction-type decomposition (transpile each unique op signature once)
    cache = {}
    total_ops = {}
    for inst in qc.data:
        op = inst.operation
        if op.name in skip_ops:
            total_ops[op.name] = total_ops.get(op.name, 0) + 1
            continue
        sig = (op.name, op.num_qubits, tuple(float(p) if isinstance(p, (int, float)) else str(p) for p in op.params))
        if sig not in cache:
            mini = QuantumCircuit(op.num_qubits)
            mini.append(op, list(range(op.num_qubits)))
            tmini = transpile(mini, basis_gates=basis, optimization_level=0)
            cache[sig] = {str(k): int(v) for k, v in tmini.count_ops().items()}
        for k, v in cache[sig].items():
            total_ops[k] = total_ops.get(k, 0) + v

    cx_cnt = int(total_ops.get('cx', 0))
    oneq_cnt = int(sum(v for k, v in total_ops.items() if k not in ('cx', 'measure', 'barrier', 'reset')))
    stats.update({
        'decomposed_cx_count': cx_cnt,
        'decomposed_1q_count': oneq_cnt,
        'decomposed_total_gates': cx_cnt + oneq_cnt,
        'decomposed_depth': None,
        'decomposed_op_counts': total_ops,
        'decomp_method': 'exact_unique_op_transpile_sum_basis_cx_rz_sx_x_opt0',
    })
    return stats


# ─────────────────────────────────────────────────────────────────────
# POSITION HELPERS
# ─────────────────────────────────────────────────────────────────────

def get_npos(rows, cols):
    """Return (npy, npx, npos) for an image of shape rows×cols."""
    npy = max(1, math.ceil(math.log2(rows))) if rows > 1 else 1
    npx = max(1, math.ceil(math.log2(cols))) if cols > 1 else 1
    return npy, npx, npy + npx


def parse_position(cpos_val, npy, npx, rows, cols):
    """
    Decode a classical register integer value into (y, x) pixel coords.
    pos register layout: pos[0..npy-1] = Y bits, pos[npy..npy+npx-1] = X bits
    Returns (None, None) if out-of-bounds.
    """
    y = cpos_val & ((1 << npy) - 1)
    x = (cpos_val >> npy) & ((1 << npx) - 1)
    if y >= rows or x >= cols:
        return None, None
    return y, x


# ─────────────────────────────────────────────────────────────────────
# CLASSICAL HELPERS
# ─────────────────────────────────────────────────────────────────────

def to_bits(v, n):
    """Return list of n bits of integer v (LSB first)."""
    return [(v >> i) & 1 for i in range(n)]


def classical_parity(val):
    """XOR of all 8 bits of val."""
    v = int(val)
    p = 0
    for b in range(8):
        p ^= (v >> b) & 1
    return p


def image_entropy(img):
    """Shannon entropy in bits for a uint8 image."""
    hist, _ = np.histogram(img.flatten(), bins=256, range=(0, 255))
    p = hist / (img.size + 1e-12)
    return float(-np.sum(p * np.log2(p + 1e-10)))


def lsb_nibble_entropy(img):
    """Shannon entropy (max 4.0 bits) of the 4-bit LSB nibble (img & 0x0F)."""
    lsb = (img & 0x0F).flatten()
    hist, _ = np.histogram(lsb, bins=16, range=(0, 16))
    p = hist / (lsb.size + 1e-12)
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def discrete_mutual_info(joint_2d):
    """
    Empirical mutual information I(M; E) in bits for an arbitrary K_M x K_E
    contingency table (counts array).
    """
    j = np.asarray(joint_2d, dtype=np.float64)
    total = float(j.sum())
    if total <= 0.0:
        return 0.0
    p_me = j / total
    p_m = p_me.sum(axis=1, keepdims=True)
    p_e = p_me.sum(axis=0, keepdims=True)
    denom = p_m @ p_e
    mask = (p_me > 0.0) & (denom > 0.0)
    return float(np.sum(p_me[mask] * np.log2(p_me[mask] / denom[mask])))


def calc_metrics(orig, rec):
    """
    Return dict with MSE, PSNR (dB), windowed SSIM ('SSIM'),
    global SSIM ('SSIM_global'), and px_mismatch
    between two uint8 images of the same shape.
    """
    orig_f = orig.astype(float)
    rec_f  = rec.astype(float)
    mse    = float(np.mean((orig_f - rec_f) ** 2))
    psnr   = 10.0 * np.log10(255.0 ** 2 / mse) if mse > 0 else float('inf')
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    m1, m2 = orig_f.mean(), rec_f.mean()
    s1, s2 = orig_f.var(),  rec_f.var()
    s12    = float(np.mean((orig_f - m1) * (rec_f - m2)))
    ssim_global = ((2*m1*m2 + C1) * (2*s12 + C2)) / ((m1**2 + m2**2 + C1) * (s1 + s2 + C2))

    win_size = min(7, min(orig.shape))
    if win_size % 2 == 0:
        win_size -= 1
    if win_size < 3:
        raise ValueError(f"Windowed SSIM requires image dimensions >= 3 (got {orig.shape}).")

    if _skimage_ssim is not None:
        ssim_win = float(_skimage_ssim(orig, rec, data_range=255, win_size=win_size))
    else:
        import cv2
        mu1 = cv2.GaussianBlur(orig_f, (win_size, win_size), 1.5)
        mu2 = cv2.GaussianBlur(rec_f,  (win_size, win_size), 1.5)
        sigma1_sq = cv2.GaussianBlur(orig_f * orig_f, (win_size, win_size), 1.5) - mu1 * mu1
        sigma2_sq = cv2.GaussianBlur(rec_f * rec_f,   (win_size, win_size), 1.5) - mu2 * mu2
        sigma12   = cv2.GaussianBlur(orig_f * rec_f,  (win_size, win_size), 1.5) - mu1 * mu2
        ssim_map  = ((2*mu1*mu2 + C1) * (2*sigma12 + C2)) / ((mu1**2 + mu2**2 + C1) * (sigma1_sq + sigma2_sq + C2))
        ssim_win  = float(np.mean(ssim_map))

    return {
        'MSE':         mse,
        'PSNR':        psnr,
        'SSIM':        ssim_win,
        'SSIM_global': float(ssim_global),
        'px_mismatch': int(np.sum(orig != rec)),
    }


def correlation_coefficient(img, direction='horizontal'):
    """
    Pearson correlation coefficient of adjacent pixels.
    direction: 'horizontal' | 'vertical' | 'diagonal'
    """
    f = img.astype(float)
    if direction == 'horizontal':
        a, b = f[:, :-1].flatten(), f[:, 1:].flatten()
    elif direction == 'vertical':
        a, b = f[:-1, :].flatten(), f[1:, :].flatten()
    elif direction == 'diagonal':
        a, b = f[:-1, :-1].flatten(), f[1:, 1:].flatten()
    else:
        raise ValueError(f"Unknown direction: {direction}")
    num = np.sum((a - a.mean()) * (b - b.mean()))
    den = np.sqrt(np.sum((a - a.mean()) ** 2) * np.sum((b - b.mean()) ** 2))
    return float(num / den) if den > 1e-12 else 0.0


# ─────────────────────────────────────────────────────────────────────
# QUANTUM GATE BUILDERS
# ─────────────────────────────────────────────────────────────────────

def add_xor4_cx(qc, src4, dst4):
    """Apply 4 CNOT gates: dst4[b] ^= src4[b] for b in 0..3."""
    for b in range(4):
        qc.cx(src4[b], dst4[b])


def add_gf16_mul_x_cx(qc, src4, dst4):
    """
    Apply 5 CNOT gates implementing dst4 ^= alpha * src4 in F_2[x]/(x^4 + x + 1):
      w0 = v3, w1 = v0 ^ v3, w2 = v1, w3 = v2
    """
    qc.cx(src4[3], dst4[0])
    qc.cx(src4[0], dst4[1])
    qc.cx(src4[3], dst4[1])
    qc.cx(src4[1], dst4[2])
    qc.cx(src4[2], dst4[3])


def encode_neqr(qc, img, intensity_qubits, pos_qubits,
                rows, cols, npy, npx, bits=8):
    """
    NEQR encoding with hoisted address flips (1 flip/unflip per non-zero pixel).
    """
    pos_list = list(pos_qubits)
    for y in range(rows):
        pos_y = to_bits(y, npy)
        zero_y = [pos_list[i] for i, p in enumerate(pos_y) if not p]
        for x in range(cols):
            pixel_val = int(img[y, x])
            if pixel_val == 0:
                continue
            pixel_bits = to_bits(pixel_val, bits)
            pos_x = to_bits(x, npx)
            zero_pos = zero_y + [pos_list[npy + i] for i, p in enumerate(pos_x) if not p]
            for q in zero_pos:
                qc.x(q)
            for bit_idx, bit_val in enumerate(pixel_bits):
                if bit_val == 1:
                    qc.mcx(pos_list, intensity_qubits[bit_idx])
            for q in zero_pos:
                qc.x(q)


def add_qpa(qc, share_regs, qpa_ancilla_regs, bits=8):
    """
    QPA: Quantum Parity Authentication (8 CNOTs per share).
    qpa_anc_i = Si[0] XOR Si[1] XOR ... XOR Si[7].
    """
    for s_reg, anc_reg in zip(share_regs, qpa_ancilla_regs):
        for b in range(bits):
            qc.cx(s_reg[b], anc_reg[0])


def add_eba(qc, share_regs, eba_anc_regs, eba_tag_regs, bits=8):
    """
    Full-Byte GHZ-EBA Encoding (10 gates/share):
      H(anc_i), CNOT(anc_i, Si[0..7]), CNOT(Si[7], tag_i)
    Prepares (|0, m, m_7> + |1, ~m, ~m_7>) / sqrt(2) with anc/tag dealer-held.
    """
    for s_reg, anc_reg, tag_reg in zip(share_regs, eba_anc_regs, eba_tag_regs):
        qc.h(anc_reg[0])
        for b in range(bits):
            qc.cx(anc_reg[0], s_reg[b])
        qc.cx(s_reg[7], tag_reg[0])


def uncompute_eba(qc, share_regs, eba_anc_regs, eba_tag_regs, bits=8):
    """
    Full-Byte GHZ-EBA Receiver Verification (exact inverse of add_eba, 10 gates/share):
      CNOT(Si[7], tag_i), CNOT(anc_i, Si[7..0]), H(anc_i)
    Clean channel syndrome: (anc, tag) = (0, 0).
    """
    for s_reg, anc_reg, tag_reg in zip(share_regs, eba_anc_regs, eba_tag_regs):
        qc.cx(s_reg[7], tag_reg[0])
        for b in reversed(range(bits)):
            qc.cx(anc_reg[0], s_reg[b])
        qc.h(anc_reg[0])


def perm_to_swaps(perm):
    """
    Convert a permutation list `perm` of [0..n-1] into (i, j) SWAP pairs so
    physical wire k carries logical qubit perm[k].
    """
    n = len(perm)
    if sorted(perm) != list(range(n)):
        raise ValueError(f"Invalid wire permutation: {perm}")
    arr = list(range(n))
    swaps = []
    for i in range(n):
        if arr[i] != perm[i]:
            j = arr.index(perm[i], i)
            arr[i], arr[j] = arr[j], arr[i]
            swaps.append((i, j))
    return swaps


def apply_wire_permutation(qc, reg, perm):
    """Permute register wires so physical wire k carries logical qubit perm[k]."""
    for i, j in perm_to_swaps(perm):
        qc.swap(reg[i], reg[j])


def unapply_wire_permutation(qc, reg, perm):
    """Exact inverse of apply_wire_permutation."""
    for i, j in reversed(perm_to_swaps(perm)):
        qc.swap(reg[i], reg[j])


# ─────────────────────────────────────────────────────────────────────
# 1. DEALER SHARE GENERATION CIRCUIT (78q @ 32x32, 74q @ 8x8)
# ─────────────────────────────────────────────────────────────────────

def build_encoding_circuit(secrets, covers, pad_K, rows, cols, n_secrets=2):
    """
    Dealer share generation circuit using NEQR + 4-bit random pad K + F_16 ramp.
    No authentication registers inside this circuit (separated into per-participant
    channel verification circuits).

    Registers: pos(npos), G1(8), G2(8), C1(8), C2(8), C3(8), K(4), S1(8), S2(8), S3(8)
    Classical: cpos(npos), cS1(8), cS2(8), cS3(8) -> 4 space-separated parts: cS3 cS2 cS1 cpos
    """
    from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister

    if n_secrets != 2:
        raise NotImplementedError(f"F_16 ramp encoding supports n_secrets=2 only (got {n_secrets}).")
    if len(secrets) != n_secrets or len(covers) != n_secrets + 1:
        raise ValueError(
            f"Expected {n_secrets} secrets and {n_secrets + 1} covers "
            f"(got {len(secrets)} secrets and {len(covers)} covers)."
        )
    if pad_K.shape != (rows, cols):
        raise ValueError(f"pad_K shape {pad_K.shape} does not match ({rows}, {cols}).")

    npy, npx, npos = get_npos(rows, cols)

    pos = QuantumRegister(npos, 'pos')
    G1  = QuantumRegister(BITS, 'G1')
    G2  = QuantumRegister(BITS, 'G2')
    C1  = QuantumRegister(BITS, 'C1')
    C2  = QuantumRegister(BITS, 'C2')
    C3  = QuantumRegister(BITS, 'C3')
    K   = QuantumRegister(4, 'K')
    S1  = QuantumRegister(BITS, 'S1')
    S2  = QuantumRegister(BITS, 'S2')
    S3  = QuantumRegister(BITS, 'S3')

    c_pos = ClassicalRegister(npos, 'cpos')
    c_S1  = ClassicalRegister(BITS, 'cS1')
    c_S2  = ClassicalRegister(BITS, 'cS2')
    c_S3  = ClassicalRegister(BITS, 'cS3')

    qc = QuantumCircuit(pos, G1, G2, C1, C2, C3, K, S1, S2, S3, c_pos, c_S1, c_S2, c_S3)

    # Phase 1: Uniform superposition over pixel coordinates
    qc.h(pos)
    qc.barrier(label='H')

    # Phase 2: NEQR encode secrets, covers, and 4-bit random pad K
    encode_neqr(qc, secrets[0], list(G1), list(pos), rows, cols, npy, npx, bits=8)
    qc.barrier(label='G1')
    encode_neqr(qc, secrets[1], list(G2), list(pos), rows, cols, npy, npx, bits=8)
    qc.barrier(label='G2')
    encode_neqr(qc, covers[0], list(C1), list(pos), rows, cols, npy, npx, bits=8)
    qc.barrier(label='C1')
    encode_neqr(qc, covers[1], list(C2), list(pos), rows, cols, npy, npx, bits=8)
    qc.barrier(label='C2')
    encode_neqr(qc, covers[2], list(C3), list(pos), rows, cols, npy, npx, bits=8)
    qc.barrier(label='C3')
    encode_neqr(qc, pad_K & np.uint8(0x0F), list(K), list(pos), rows, cols, npy, npx, bits=4)
    qc.barrier(label='K')

    # Phase 3: F_16 ramp share generation (exact 42 CNOTs)
    # S1[0..3] = K ^ G2[4..7], S1[4..7] = C1[4..7]
    add_xor4_cx(qc, K, S1[0:4])
    add_xor4_cx(qc, G2[4:8], S1[0:4])
    add_xor4_cx(qc, C1[4:8], S1[4:8])
    qc.barrier(label='S1')

    # S2[0..3] = K ^ G1[4..7], S2[4..7] = C2[4..7]
    add_xor4_cx(qc, K, S2[0:4])
    add_xor4_cx(qc, G1[4:8], S2[0:4])
    add_xor4_cx(qc, C2[4:8], S2[4:8])
    qc.barrier(label='S2')

    # S3[0..3] = K ^ gf16_mul_x(G1[4..7] ^ G2[4..7]), S3[4..7] = C3[4..7]
    add_xor4_cx(qc, K, S3[0:4])
    add_gf16_mul_x_cx(qc, G1[4:8], S3[0:4])
    add_gf16_mul_x_cx(qc, G2[4:8], S3[0:4])
    add_xor4_cx(qc, C3[4:8], S3[4:8])
    qc.barrier(label='S3')

    # Measure position and shares
    qc.measure(pos, c_pos)
    qc.measure(S1, c_S1)
    qc.measure(S2, c_S2)
    qc.measure(S3, c_S3)

    return qc


def parse_encoding_results(counts, rows, cols):
    """
    Parse counts from build_encoding_circuit (4-part bitstring: cS3 cS2 cS1 cpos).
    Returns (shares, seen_mask) via majority vote per pixel.
    """
    npy, npx, _ = get_npos(rows, cols)
    keys = ('S1', 'S2', 'S3')
    shares = {k: np.zeros((rows, cols), dtype=np.uint8) for k in keys}
    seen_mask = np.zeros((rows, cols), dtype=bool)
    votes = {(y, x): {k: {} for k in keys} for y in range(rows) for x in range(cols)}

    for bitstring, count in counts.items():
        parts = bitstring.split()
        if len(parts) != 4:
            continue
        s_vals = [int(parts[2], 2), int(parts[1], 2), int(parts[0], 2)]  # S1, S2, S3
        cpos = int(parts[3], 2)
        y, x = parse_position(cpos, npy, npx, rows, cols)
        if y is None:
            continue
        seen_mask[y, x] = True
        for idx, sname in enumerate(keys):
            val = s_vals[idx]
            votes[(y, x)][sname][val] = votes[(y, x)][sname].get(val, 0) + count

    for y in range(rows):
        for x in range(cols):
            for sname in keys:
                d = votes[(y, x)][sname]
                if d:
                    shares[sname][y, x] = max(d, key=d.get)

    return shares, seen_mask


# ─────────────────────────────────────────────────────────────────────
# 2. PER-PARTICIPANT CHANNEL & VERIFICATION CIRCUITS (21q @ 32x32, 17q @ 8x8)
# ─────────────────────────────────────────────────────────────────────

def _n_eve_for_attack(attack):
    if attack in ('eve_z_msb', 'eve_z_lsb', 'eve_z_bit3', 'eve_silent_z_pair'):
        return 1
    if attack == 'eve_z_pair_0_1':
        return 2
    if attack == 'eve_silent_7bit_parity':
        return 7
    return 0


def build_participant_encode_verify_circuit(share_img, rows, cols):
    """
    Independent per-participant clean encode-verify circuit (steps 1-4 + uncompute_eba,
    without second add_qpa) to record clean share values, parity map, and GHZ-EBA
    syndrome (0, 0).
    Width: npos + 11 (21 qubits at 32x32, 17 qubits at 8x8).
    Classical order (reversed in split): c_eba_tag c_eba_anc cqpa cS cpos (5 parts).
    """
    from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister

    npy, npx, npos = get_npos(rows, cols)
    pos = QuantumRegister(npos, 'pos')
    S = QuantumRegister(BITS, 'S')
    qpa = QuantumRegister(1, 'qpa')
    eba_anc = QuantumRegister(1, 'eba_anc')
    eba_tag = QuantumRegister(1, 'eba_tag')

    c_pos = ClassicalRegister(npos, 'cpos')
    c_S = ClassicalRegister(BITS, 'cS')
    c_qpa = ClassicalRegister(1, 'cqpa')
    c_eba_anc = ClassicalRegister(1, 'c_eba_anc')
    c_eba_tag = ClassicalRegister(1, 'c_eba_tag')

    qc = QuantumCircuit(
        pos, S, qpa, eba_anc, eba_tag,
        c_pos, c_S, c_qpa, c_eba_anc, c_eba_tag,
    )
    qc.h(pos)
    encode_neqr(qc, share_img, list(S), list(pos), rows, cols, npy, npx, bits=8)
    add_qpa(qc, [S], [qpa])
    add_eba(qc, [S], [eba_anc], [eba_tag])
    uncompute_eba(qc, [S], [eba_anc], [eba_tag])

    qc.measure(pos, c_pos)
    qc.measure(S, c_S)
    qc.measure(qpa[0], c_qpa[0])
    qc.measure(eba_anc[0], c_eba_anc[0])
    qc.measure(eba_tag[0], c_eba_tag[0])
    return qc


def parse_participant_encode_verify_results(counts, rows, cols):
    """
    Parse counts from build_participant_encode_verify_circuit (5 space-separated parts).
    Returns (share_arr, parity_map, eba_map, qpa_stats, eba_stats).
    """
    npy, npx, _ = get_npos(rows, cols)
    share_arr = np.zeros((rows, cols), dtype=np.uint8)
    parity_map = -np.ones((rows, cols), dtype=int)
    qpa_stats = {'correct': 0, 'wrong': 0}
    eba_stats = {'correct': 0, 'wrong': 0}
    votes = {(y, x): {} for y in range(rows) for x in range(cols)}
    p_votes = {(y, x): {} for y in range(rows) for x in range(cols)}

    for bitstring, count in counts.items():
        parts = bitstring.split()
        if len(parts) != 5:
            continue
        eba_tag = int(parts[0], 2)
        eba_anc = int(parts[1], 2)
        qpa_meas = int(parts[2], 2)
        s_val = int(parts[3], 2)
        cpos = int(parts[4], 2)

        y, x = parse_position(cpos, npy, npx, rows, cols)
        if y is None:
            continue

        votes[(y, x)][s_val] = votes[(y, x)].get(s_val, 0) + count
        p_votes[(y, x)][qpa_meas] = p_votes[(y, x)].get(qpa_meas, 0) + count

        if qpa_meas == classical_parity(s_val):
            qpa_stats['correct'] += count
        else:
            qpa_stats['wrong'] += count

        if eba_anc == 0 and eba_tag == 0:
            eba_stats['correct'] += count
        else:
            eba_stats['wrong'] += count

    for y in range(rows):
        for x in range(cols):
            if votes[(y, x)]:
                share_arr[y, x] = max(votes[(y, x)], key=votes[(y, x)].get)
            if p_votes[(y, x)]:
                parity_map[y, x] = max(p_votes[(y, x)], key=p_votes[(y, x)].get)

    eba_map = ((share_arr >> 7) & 1).astype(np.uint8)
    return share_arr, parity_map, eba_map, qpa_stats, eba_stats


def build_participant_channel_circuit(share_img, rows, cols, attack='clean', wire_perm=None):
    """
    Independent per-participant quantum channel transmission & coherent verification circuit.
    Width: npos + 11 (+ n_eve) -> 21 (+n_eve) at 32x32, 17 (+n_eve) at 8x8.
    Second add_qpa computes QPA syndrome directly: 0 = clean, 1 = odd-weight flip.
    """
    from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister

    if attack not in VALID_CHANNEL_ATTACKS:
        raise ValueError(f"Invalid attack: {attack}. Valid: {VALID_CHANNEL_ATTACKS}")

    npy, npx, npos = get_npos(rows, cols)
    n_eve = _n_eve_for_attack(attack)

    pos = QuantumRegister(npos, 'pos')
    S = QuantumRegister(BITS, 'S')
    qpa = QuantumRegister(1, 'qpa')
    eba_anc = QuantumRegister(1, 'eba_anc')
    eba_tag = QuantumRegister(1, 'eba_tag')
    eve = QuantumRegister(n_eve, 'eve') if n_eve > 0 else None

    c_pos = ClassicalRegister(npos, 'cpos')
    c_S = ClassicalRegister(BITS, 'cS')
    c_qpa = ClassicalRegister(1, 'cqpa')
    c_eba_anc = ClassicalRegister(1, 'c_eba_anc')
    c_eba_tag = ClassicalRegister(1, 'c_eba_tag')
    c_eve = ClassicalRegister(n_eve, 'c_eve') if n_eve > 0 else None

    qc = QuantumCircuit(pos, S, qpa, eba_anc, eba_tag)
    if eve is not None:
        qc.add_register(eve)
    qc.add_register(c_pos, c_S, c_qpa, c_eba_anc, c_eba_tag)
    if c_eve is not None:
        qc.add_register(c_eve)

    # 1-4: NEQR + QPA + Full-Byte GHZ-EBA
    qc.h(pos)
    encode_neqr(qc, share_img, list(S), list(pos), rows, cols, npy, npx, bits=8)
    add_qpa(qc, [S], [qpa])
    add_eba(qc, [S], [eba_anc], [eba_tag])

    # 5: Optional wire permutation
    if wire_perm is not None:
        apply_wire_permutation(qc, S, wire_perm)

    # 6: Channel attack on S
    qc.barrier(label=f'ATTACK_{attack}')
    if attack == 'clean':
        pass
    elif attack == 'pauli_x_msb':
        qc.x(S[7])
    elif attack == 'pauli_z_msb':
        qc.z(S[7])
    elif attack == 'pauli_z_lsb':
        qc.z(S[0])
    elif attack == 'pauli_z_pair_0_1':
        qc.z(S[0])
        qc.z(S[1])
    elif attack == 'pauli_y_msb':
        qc.y(S[7])
    elif attack == 'eve_z_msb':
        qc.cx(S[7], eve[0])
    elif attack == 'eve_z_lsb':
        qc.cx(S[0], eve[0])
    elif attack == 'eve_z_bit3':
        qc.cx(S[3], eve[0])
    elif attack == 'eve_z_pair_0_1':
        qc.cx(S[0], eve[0])
        qc.cx(S[1], eve[1])
    elif attack == 'eve_silent_z_pair':
        qc.cx(S[0], eve[0])
        qc.cx(S[1], eve[0])
    elif attack == 'eve_silent_7bit_parity':
        for k in range(7):
            qc.cx(S[k], eve[k])
            qc.cx(S[k + 1], eve[k])
    elif attack == 'xor_ff':
        for b in range(8):
            qc.x(S[b])
    elif attack == 'lsb_flip':
        qc.x(S[0])
    elif attack == 'even_bits_0_6':
        qc.x(S[0])
        qc.x(S[1])

    # 7-9: Unpermute, uncompute EBA, compute QPA syndrome directly
    qc.barrier(label='RECEIVER_VERIFY')
    if wire_perm is not None:
        unapply_wire_permutation(qc, S, wire_perm)
    uncompute_eba(qc, [S], [eba_anc], [eba_tag])
    add_qpa(qc, [S], [qpa])

    # 10: Measure
    qc.measure(pos, c_pos)
    qc.measure(S, c_S)
    qc.measure(qpa[0], c_qpa[0])
    qc.measure(eba_anc[0], c_eba_anc[0])
    qc.measure(eba_tag[0], c_eba_tag[0])
    if eve is not None:
        qc.measure(eve, c_eve)

    return qc


def parse_participant_channel_results(counts, rows, cols, attack='clean'):
    """
    Parse counts from build_participant_channel_circuit.
    Expected parts: 6 if n_eve > 0 else 5.
    Computes exact discrete mutual information including true 4x4 joint MI for
    eve_z_pair_0_1, XOR MI for eve_silent_z_pair, and 128x128 empirical joint MI
    for eve_silent_7bit_parity.
    """
    npy, npx, _ = get_npos(rows, cols)
    n_eve = _n_eve_for_attack(attack)
    expected_parts = 6 if n_eve > 0 else 5

    eve_bit_map = {'eve_z_msb': 7, 'eve_z_lsb': 0, 'eve_z_bit3': 3}
    single_bit_idx = eve_bit_map.get(attack, None)

    seen_pixels = set()
    total_valid_shots = 0
    cnt_qpa = 0
    cnt_anc = 0
    cnt_tag = 0
    cnt_any = 0
    cnt_comb = 0

    eve_joint_0 = np.zeros((2, 2), dtype=np.int64)
    eve_joint_1 = np.zeros((2, 2), dtype=np.int64)
    eve_joint_4x4 = np.zeros((4, 4), dtype=np.int64)
    eve_xor_match = 0
    eve_joint_128 = np.zeros((128, 128), dtype=np.int64) if attack == 'eve_silent_7bit_parity' else None
    eve_7bit_match = 0

    for bitstring, count in counts.items():
        parts = bitstring.split()
        if len(parts) != expected_parts:
            continue
        eve_val = 0
        if n_eve > 0:
            eve_val = int(parts[0], 2)
            parts = parts[1:]

        eba_tag = int(parts[0], 2)
        eba_anc = int(parts[1], 2)
        qpa_syn = int(parts[2], 2)
        s_val = int(parts[3], 2)
        cpos = int(parts[4], 2)

        y, x = parse_position(cpos, npy, npx, rows, cols)
        if y is None:
            continue

        seen_pixels.add((y, x))
        total_valid_shots += count

        q = (qpa_syn == 1)
        a = (eba_anc == 1)
        t = (eba_tag == 1)
        if q:
            cnt_qpa += count
        if a:
            cnt_anc += count
        if t:
            cnt_tag += count
        if a or t:
            cnt_any += count
        if q or a or t:
            cnt_comb += count

        if attack in ('eve_z_msb', 'eve_z_lsb', 'eve_z_bit3'):
            eve0 = eve_val & 1
            true_b = (s_val >> single_bit_idx) & 1
            eve_joint_0[true_b, eve0] += count
        elif attack == 'eve_silent_z_pair':
            eve0 = eve_val & 1
            true_xor = ((s_val >> 0) & 1) ^ ((s_val >> 1) & 1)
            eve_joint_0[true_xor, eve0] += count
            if eve0 == true_xor:
                eve_xor_match += count
        elif attack == 'eve_z_pair_0_1':
            eve0 = (eve_val >> 0) & 1
            eve1 = (eve_val >> 1) & 1
            true_b0 = (s_val >> 0) & 1
            true_b1 = (s_val >> 1) & 1
            eve_joint_0[true_b0, eve0] += count
            eve_joint_1[true_b1, eve1] += count
            m_pair = (true_b1 << 1) | true_b0
            e_pair = (eve1 << 1) | eve0
            eve_joint_4x4[m_pair, e_pair] += count
            if (eve0 ^ eve1) == (true_b0 ^ true_b1):
                eve_xor_match += count
        elif attack == 'eve_silent_7bit_parity':
            true_7 = 0
            for k in range(7):
                bit_k = ((s_val >> k) & 1) ^ ((s_val >> (k + 1)) & 1)
                true_7 |= (bit_k << k)
            eve_7 = eve_val & 0x7F
            eve_joint_128[true_7, eve_7] += count
            if eve_7 == true_7:
                eve_7bit_match += count

    denom = float(total_valid_shots) if total_valid_shots > 0 else 1.0
    syndrome = {
        'qpa_flag_pct':      100.0 * cnt_qpa / denom,
        'eba_anc_flag_pct':  100.0 * cnt_anc / denom,
        'eba_tag_flag_pct':  100.0 * cnt_tag / denom,
        'eba_any_flag_pct':  100.0 * cnt_any / denom,
        'combined_flag_pct': 100.0 * cnt_comb / denom,
    }

    eve_stats = None
    if attack in ('eve_z_msb', 'eve_z_lsb', 'eve_z_bit3'):
        n_e = float(eve_joint_0.sum())
        eve_stats = {
            'eve_bit_idx': single_bit_idx,
            'n_eve_qubits': 1,
            'eve_match_pct': 100.0 * float(eve_joint_0[0, 0] + eve_joint_0[1, 1]) / n_e if n_e > 0 else 0.0,
            'eve_ones_pct': 100.0 * float(eve_joint_0[:, 1].sum()) / n_e if n_e > 0 else 0.0,
            'eve_mutual_info_bits': discrete_mutual_info(eve_joint_0),
            'joint_counts': eve_joint_0.tolist(),
        }
    elif attack == 'eve_silent_z_pair':
        n_e = float(eve_joint_0.sum())
        mi = discrete_mutual_info(eve_joint_0)
        x_pct = 100.0 * float(eve_xor_match) / n_e if n_e > 0 else 0.0
        eve_stats = {
            'eve_bit_idx': '0^1',
            'n_eve_qubits': 1,
            'eve_match_pct': x_pct,
            'eve_xor_match_pct': x_pct,
            'eve_ones_pct': 100.0 * float(eve_joint_0[:, 1].sum()) / n_e if n_e > 0 else 0.0,
            'eve_mutual_info_bits': mi,
            'joint_counts': eve_joint_0.tolist(),
        }
    elif attack == 'eve_z_pair_0_1':
        n_e = float(eve_joint_0.sum())
        b0_match = 100.0 * float(eve_joint_0[0, 0] + eve_joint_0[1, 1]) / n_e if n_e > 0 else 0.0
        b1_match = 100.0 * float(eve_joint_1[0, 0] + eve_joint_1[1, 1]) / n_e if n_e > 0 else 0.0
        b0_mi = discrete_mutual_info(eve_joint_0)
        b1_mi = discrete_mutual_info(eve_joint_1)
        joint_mi = discrete_mutual_info(eve_joint_4x4)
        eve_stats = {
            'eve_bit_idx': [0, 1],
            'n_eve_qubits': 2,
            'eve_bit0_match_pct': b0_match,
            'eve_bit1_match_pct': b1_match,
            'eve_bit0_mi_bits': b0_mi,
            'eve_bit1_mi_bits': b1_mi,
            'eve_xor_match_pct': 100.0 * float(eve_xor_match) / n_e if n_e > 0 else 0.0,
            'eve_joint_mi_bits': joint_mi,
            'eve_match_pct': b0_match,
            'eve_ones_pct': 100.0 * float(eve_joint_0[:, 1].sum()) / n_e if n_e > 0 else 0.0,
            'eve_mutual_info_bits': joint_mi,  # TRUE 4x4 joint MI is primary
            'joint_counts_bit0': eve_joint_0.tolist(),
            'joint_counts_bit1': eve_joint_1.tolist(),
            'joint_counts_4x4': eve_joint_4x4.tolist(),
        }
    elif attack == 'eve_silent_7bit_parity':
        n_e = float(eve_joint_128.sum())
        match_7 = 100.0 * float(eve_7bit_match) / n_e if n_e > 0 else 0.0
        joint_mi_7 = discrete_mutual_info(eve_joint_128)
        p_m = eve_joint_128.sum(axis=1) / max(n_e, 1.0)
        p_m_pos = p_m[p_m > 0.0]
        max_7_ent = float(-np.sum(p_m_pos * np.log2(p_m_pos)))
        eve_stats = {
            'eve_bit_idx': '0^1..6^7',
            'n_eve_qubits': 7,
            'eve_match_pct': match_7,
            'eve_7bit_exact_match_pct': match_7,
            'eve_7bit_joint_mi_bits': joint_mi_7,
            'max_7bit_entropy': max_7_ent,
            'eve_mutual_info_bits': joint_mi_7,
        }

    return {
        'pixels_seen': len(seen_pixels),
        'total_valid_shots': total_valid_shots,
        'syndrome': syndrome,
        'eve_stats': eve_stats,
    }


# ─────────────────────────────────────────────────────────────────────
# 3. DECODING CIRCUIT (50q @ 32x32, 46q @ 8x8, zero ancillas)
# ─────────────────────────────────────────────────────────────────────

def build_decoding_circuit(shares, rows, cols):
    """
    Build the zero-ancilla F_16 ramp quantum recovery circuit with MMSE midpoint (0x08).
    Exact gate count in decoding phase: 36 CNOTs + 2 X gates.
    """
    from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister

    npy, npx, npos = get_npos(rows, cols)

    pos   = QuantumRegister(npos, 'pos')
    S1    = QuantumRegister(BITS, 'S1')
    S2    = QuantumRegister(BITS, 'S2')
    S3    = QuantumRegister(BITS, 'S3')
    R1    = QuantumRegister(BITS, 'R1')
    R2    = QuantumRegister(BITS, 'R2')
    c_pos = ClassicalRegister(npos, 'cpos')
    c_R1  = ClassicalRegister(BITS, 'cR1')
    c_R2  = ClassicalRegister(BITS, 'cR2')

    qc = QuantumCircuit(pos, S1, S2, S3, R1, R2, c_pos, c_R1, c_R2)

    qc.h(pos)
    qc.barrier(label='H')
    encode_neqr(qc, shares['S1'], list(S1), list(pos), rows, cols, npy, npx)
    qc.barrier(label='S1')
    encode_neqr(qc, shares['S2'], list(S2), list(pos), rows, cols, npy, npx)
    qc.barrier(label='S2')
    encode_neqr(qc, shares['S3'], list(S3), list(pos), rows, cols, npy, npx)
    qc.barrier(label='S3')

    # Phase R1 (18 CNOTs + 1 X):
    #   R1[LSB4] = 0b1000 (0x08 MMSE midpoint)
    #   R1[MSB4] = S3[LSB4] ^ gf16_mul_x(S1[LSB4]) ^ S2[LSB4] ^ gf16_mul_x(S2[LSB4])
    qc.x(R1[3])
    add_xor4_cx(qc, S3[0:4], R1[4:8])
    add_gf16_mul_x_cx(qc, S1[0:4], R1[4:8])
    add_xor4_cx(qc, S2[0:4], R1[4:8])
    add_gf16_mul_x_cx(qc, S2[0:4], R1[4:8])
    qc.barrier(label='R1')

    # Phase R2 (18 CNOTs + 1 X):
    #   R2[LSB4] = 0b1000 (0x08 MMSE midpoint)
    #   R2[MSB4] = S3[LSB4] ^ S1[LSB4] ^ gf16_mul_x(S1[LSB4]) ^ gf16_mul_x(S2[LSB4])
    qc.x(R2[3])
    add_xor4_cx(qc, S3[0:4], R2[4:8])
    add_xor4_cx(qc, S1[0:4], R2[4:8])
    add_gf16_mul_x_cx(qc, S1[0:4], R2[4:8])
    add_gf16_mul_x_cx(qc, S2[0:4], R2[4:8])
    qc.barrier(label='R2')

    qc.measure(pos, c_pos)
    qc.measure(R1, c_R1)
    qc.measure(R2, c_R2)

    return qc


def parse_recovery(counts, rows, cols):
    """
    Parse counts from build_decoding_circuit (3 parts: cR2 cR1 cpos).
    Returns {'R1': arr, 'R2': arr}.
    """
    npy, npx, _ = get_npos(rows, cols)
    rec   = {k: np.zeros((rows, cols), np.uint8) for k in ('R1', 'R2')}
    votes = {(y, x): {k: {} for k in ('R1', 'R2')}
             for y in range(rows) for x in range(cols)}

    for bitstring, count in counts.items():
        parts = bitstring.split()
        if len(parts) < 3:
            continue
        cpos = int(parts[2], 2)
        y, x = parse_position(cpos, npy, npx, rows, cols)
        if y is None:
            continue
        for name, vstr in (('R1', parts[1]), ('R2', parts[0])):
            val = int(vstr, 2)
            votes[(y, x)][name][val] = votes[(y, x)][name].get(val, 0) + count

    for y in range(rows):
        for x in range(cols):
            for name in ('R1', 'R2'):
                d = votes[(y, x)][name]
                if d:
                    rec[name][y, x] = max(d, key=d.get)
    return rec


# ─────────────────────────────────────────────────────────────────────
# CLASSICAL DECODE
# ─────────────────────────────────────────────────────────────────────

def classical_decode(shares, rows, cols, fill_mode='mmse', seed=2026):
    """
    Exact F_16 ramp decoding returning (R1, R2) uint8 arrays.
      fill_mode='mmse'   : sets LSB4 = 0x08 (default MMSE midpoint)
      fill_mode='zero'   : sets LSB4 = 0x00 (zero-fill baseline)
      fill_mode='random' : sets LSB4 ~ Uniform{0..15} (seeded baseline)
    """
    s1_lsb = shares['S1'].astype(np.uint8) & np.uint8(0x0F)
    s2_lsb = shares['S2'].astype(np.uint8) & np.uint8(0x0F)
    s3_lsb = shares['S3'].astype(np.uint8) & np.uint8(0x0F)

    k_rec = s3_lsb ^ gf16_mul_x(s1_lsb ^ s2_lsb)
    g1_msb = s2_lsb ^ k_rec
    g2_msb = s1_lsb ^ k_rec

    if fill_mode == 'mmse':
        f1 = np.uint8(0x08)
        f2 = np.uint8(0x08)
    elif fill_mode == 'zero':
        f1 = np.uint8(0x00)
        f2 = np.uint8(0x00)
    elif fill_mode == 'random':
        rng = np.random.default_rng(seed)
        f1 = rng.integers(0, 16, size=(rows, cols), dtype=np.uint8)
        f2 = rng.integers(0, 16, size=(rows, cols), dtype=np.uint8)
    else:
        raise ValueError(f"Unknown fill_mode: {fill_mode}")

    R1 = ((g1_msb << 4) | f1).astype(np.uint8)
    R2 = ((g2_msb << 4) | f2).astype(np.uint8)
    return R1, R2


# ─────────────────────────────────────────────────────────────────────
# STANDALONE BB84 DECOY CHANNEL
# ─────────────────────────────────────────────────────────────────────

def simulate_bb84_decoy_channel(n_decoys=32, attack='intercept_resend_z',
                                trials=200, seed=42, backend=None):
    """
    Quantum-simulated BB84 decoy photon channel check using batched-shot
    1-qubit / 2-qubit product-state execution on MQT DDSIM: each distinct
    (bit, basis, hit) configuration is executed once with its exact pooled
    shot count, then randomly shuffled and assigned across trials.

    Supported attacks:
      - 'clean'              : no channel error        (analytic det = 0%)
      - 'intercept_resend_z' : Z-basis Eve on all      (analytic det = 1 - (3/4)^L, QBER = 25%)
      - 'pauli_x_100pct'     : X flip on all decoys    (analytic det = 1 - (1/2)^L, QBER = 50%)
      - 'pauli_z_100pct'     : Z flip on all decoys    (analytic det = 1 - (1/2)^L, QBER = 50%)
      - 'pauli_x_30pct'      : X flip on 30% of decoys (analytic det = 1 - (0.85)^L, QBER = 15%)
    """
    from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
    if backend is None:
        from mqt.ddsim import DDSIMProvider
        backend = DDSIMProvider().get_backend('qasm_simulator')

    valid_attacks = ('clean', 'intercept_resend_z', 'pauli_x_100pct',
                     'pauli_z_100pct', 'pauli_x_30pct')
    if attack not in valid_attacks:
        raise ValueError(f"Unknown BB84 decoy attack: {attack}")

    rng = np.random.default_rng(seed)
    total_decoys = trials * n_decoys

    all_bits = rng.integers(0, 2, size=(trials, n_decoys))
    all_bases = rng.integers(0, 2, size=(trials, n_decoys))  # 0=Z, 1=X
    if attack == 'pauli_x_30pct':
        all_hits = rng.random(size=(trials, n_decoys)) < 0.30
    else:
        all_hits = np.ones((trials, n_decoys), dtype=bool)

    def _run_decoy_pool(bit, basis, apply_attack, n_shots):
        if n_shots == 0:
            return np.empty(0, dtype=np.uint8)
        cd_reg = ClassicalRegister(1, 'cd')
        if attack == 'intercept_resend_z':
            d_reg = QuantumRegister(1, 'd')
            e_reg = QuantumRegister(1, 'e')
            ce_reg = ClassicalRegister(1, 'ce')
            qc = QuantumCircuit(d_reg, e_reg, cd_reg, ce_reg)
        else:
            d_reg = QuantumRegister(1, 'd')
            qc = QuantumCircuit(d_reg, cd_reg)

        if bit == 1:
            qc.x(d_reg[0])
        if basis == 1:
            qc.h(d_reg[0])

        if apply_attack:
            if attack == 'intercept_resend_z':
                qc.cx(d_reg[0], e_reg[0])
            elif attack in ('pauli_x_100pct', 'pauli_x_30pct'):
                qc.x(d_reg[0])
            elif attack == 'pauli_z_100pct':
                qc.z(d_reg[0])

        if basis == 1:
            qc.h(d_reg[0])

        qc.measure(d_reg[0], cd_reg[0])
        if attack == 'intercept_resend_z':
            qc.measure(e_reg[0], ce_reg[0])

        counts = backend.run(qc, shots=int(n_shots)).result().get_counts()
        pool = []
        for bitstring, cnt in counts.items():
            meas_d = int(bitstring.split()[-1], 2) & 1
            pool.extend([meas_d] * int(cnt))
        arr = np.array(pool, dtype=np.uint8)
        rng.shuffle(arr)
        return arr

    meas_bits = np.zeros((trials, n_decoys), dtype=np.uint8)
    hit_opts = (False, True) if attack == 'pauli_x_30pct' else (True,)
    for bit in (0, 1):
        for basis in (0, 1):
            for hit in hit_opts:
                mask = (all_bits == bit) & (all_bases == basis) & (all_hits == hit)
                n_s = int(mask.sum())
                if n_s > 0:
                    meas_bits[mask] = _run_decoy_pool(
                        bit, basis, (attack != 'clean') and hit, n_s
                    )

    mismatches = (meas_bits != all_bits)
    total_mismatches = int(mismatches.sum())
    detected_trials = int(np.sum(mismatches.any(axis=1)))

    analytic_det = {
        'clean': 0.0,
        'intercept_resend_z': 100.0 * (1.0 - (0.75 ** n_decoys)),
        'pauli_x_100pct':     100.0 * (1.0 - (0.50 ** n_decoys)),
        'pauli_z_100pct':     100.0 * (1.0 - (0.50 ** n_decoys)),
        'pauli_x_30pct':      100.0 * (1.0 - (0.85 ** n_decoys)),
    }[attack]
    analytic_qber = {
        'clean': 0.0,
        'intercept_resend_z': 25.0,
        'pauli_x_100pct':     50.0,
        'pauli_z_100pct':     50.0,
        'pauli_x_30pct':      15.0,
    }[attack]

    return {
        'n_decoys': n_decoys,
        'attack': attack,
        'trials': trials,
        'detected_trials': detected_trials,
        'det_pct': 100.0 * detected_trials / trials,
        'analytic_det_pct': analytic_det,
        'qber_pct': 100.0 * total_mismatches / total_decoys,
        'analytic_qber_pct': analytic_qber,
    }


# ─────────────────────────────────────────────────────────────────────
# AUTHENTICATION MAP COMPARATORS
# ─────────────────────────────────────────────────────────────────────

def compare_parity_maps(enc_parity, dec_parity, rows, cols, label=''):
    """Compare encoding-time vs decode-time parity maps pixel by pixel."""
    results = {}
    for sname in ('S1', 'S2', 'S3'):
        ep = np.array(enc_parity[sname])
        dp = dec_parity[sname]
        valid = (ep >= 0) & (dp >= 0)
        if valid.any():
            match      = int(np.sum(ep[valid] == dp[valid]))
            total      = int(valid.sum())
            mismatch   = total - match
            tamper_map = np.where(valid & (ep != dp), 1, 0).astype(np.uint8)
            match_pct  = 100.0 * match / total
            status     = 'AUTHENTIC' if mismatch == 0 else f'TAMPERED ({mismatch} pixels)'
            print(f'  {sname} [{label}]: {match}/{total} match ({match_pct:.2f}%)  -> {status}')
            results[sname] = {
                'match':      match,
                'mismatch':   mismatch,
                'total':      total,
                'match_pct':  match_pct,
                'tamper_map': tamper_map,
            }
        else:
            results[sname] = {
                'match': 0, 'mismatch': 0, 'total': 0,
                'match_pct': 0.0,
                'tamper_map': np.zeros((rows, cols), np.uint8),
            }
    return results


def compare_eba_maps(enc_eba_map, dec_shares, rows, cols, label=''):
    """Compare encoding-time MSB-7 map vs MSB-7 of received shares (classical proxy)."""
    results = {}
    for sname in ('S1', 'S2', 'S3'):
        enc_msb = enc_eba_map[sname]
        dec_msb = ((dec_shares[sname] >> 7) & 1).astype(int)
        tamper_map = (enc_msb != dec_msb).astype(np.uint8)
        detected   = int(tamper_map.sum())
        total      = rows * cols
        det_pct    = 100.0 * detected / total
        status     = 'CLEAN' if detected == 0 else f'MSB-7 CHANGED ({detected} pixels)'
        print(f'  {sname} [{label}]: {detected}/{total} MSB-7 changes ({det_pct:.2f}%)  -> {status}')
        results[sname] = {
            'detected':   detected,
            'total':      total,
            'det_pct':    det_pct,
            'tamper_map': tamper_map,
        }
    return results


def eba_accuracy(eba_stats):
    """Return per-share GHZ-EBA clean-syndrome accuracy percentage from eba_stats dict."""
    acc = {}
    for sname, st in eba_stats.items():
        total = st['correct'] + st['wrong']
        acc[sname] = 100.0 * st['correct'] / total if total > 0 else 0.0
    return acc


# ─────────────────────────────────────────────────────────────────────
# TAMPERING & SPATIAL OCCLUSION UTILITIES
# ─────────────────────────────────────────────────────────────────────

def apply_tampering(shares, pct, mode, target, rows, cols, seed=42):
    """
    Tamper copies of shares.

    Parameters
    ----------
    shares  : {'S1': arr, 'S2': arr, 'S3': arr}
    pct     : float  percentage of pixels to tamper (0-100)
    mode    : 'msb' | 'lsb' | 'random' | 'full' | 'even_bits_0_6'
    target  : 'S1_only' | 'S3_only' | 'all'
    seed    : random seed for reproducibility

    Returns
    -------
    tampered : dict  (modified copies)
    masks    : dict  boolean arrays  (which pixels were tampered per share)
    """
    rng = np.random.default_rng(seed)
    tampered = {k: v.copy() for k, v in shares.items()}
    masks    = {k: np.zeros((rows, cols), bool) for k in shares}

    targets_list = {
        'S1_only': ['S1'],
        'S3_only': ['S3'],
        'all':     ['S1', 'S2', 'S3'],
    }[target]

    for sname in targets_list:
        img  = tampered[sname].copy()
        mask = rng.random((rows, cols)) < (pct / 100.0)
        masks[sname] = mask
        if mode == 'msb':
            img[mask] ^= 0x80
        elif mode == 'lsb':
            img[mask] ^= 0x01
        elif mode == 'random':
            positions    = np.argwhere(mask)
            bits_to_flip = rng.integers(0, 8, len(positions))
            for (y, x), b in zip(positions, bits_to_flip):
                img[y, x] ^= (1 << int(b))
        elif mode == 'full':
            img[mask] ^= 0xFF
        elif mode == 'even_bits_0_6':
            img[mask] ^= 0x03  # flips bits 0 and 1 (even parity, bit 7 untouched)
        else:
            raise ValueError(f"Unknown tamper mode: {mode}")
        tampered[sname] = img

    return tampered, masks


def apply_occlusion(shares, mode, target, rows, cols):
    """
    Apply deterministic spatial occlusion (zeroing pixel intensities).

    Parameters
    ----------
    shares : {'S1': arr, 'S2': arr, 'S3': arr}
    mode   : 'block_25pct' | 'strip_25pct'
      - 'block_25pct': central quarter [rows//4 : 3*rows//4, cols//4 : 3*cols//4] = 0
      - 'strip_25pct': middle horizontal band [3*rows//8 : 5*rows//8, :] = 0
    target : 'S1_only' | 'S3_only' | 'all'

    Returns
    -------
    occluded : dict of uint8 arrays
    masks    : dict of boolean arrays (True where pixel was in occlusion region)
    """
    if mode not in ('block_25pct', 'strip_25pct'):
        raise ValueError(f"Unknown occlusion mode: {mode}")

    occluded = {k: v.copy() for k, v in shares.items()}
    masks = {k: np.zeros((rows, cols), bool) for k in shares}

    targets_list = {
        'S1_only': ['S1'],
        'S3_only': ['S3'],
        'all':     ['S1', 'S2', 'S3'],
    }[target]

    region = np.zeros((rows, cols), bool)
    if mode == 'block_25pct':
        region[rows // 4 : 3 * rows // 4, cols // 4 : 3 * cols // 4] = True
    elif mode == 'strip_25pct':
        region[3 * rows // 8 : 5 * rows // 8, :] = True

    for sname in targets_list:
        img = occluded[sname].copy()
        img[region] = 0
        occluded[sname] = img
        masks[sname] = region.copy()

    return occluded, masks
```

## File: robust_convert.py

```python
import os
import re

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
OUT_DIR = os.path.join(SCRIPT_DIR, 'outputs')


def convert():
    draft_path = os.path.join(PROJECT_ROOT, 'final_paper_draft.txt')
    if not os.path.exists(draft_path):
        raise FileNotFoundError(f"Missing input draft: {draft_path}")
    with open(draft_path, 'r', encoding='utf-8') as f:
        text = f.read()

    # Pre-process math expressions
    text = re.sub(r'\|(.*?)\>', r'$|\\mathrm{\1}\\rangle$', text)
    text = re.sub(r'\|(.*?)\\ket', r'$|\\mathrm{\1}\\rangle$', text)
    text = re.sub(r'2\^n', r'$2^n$', text)
    text = re.sub(r'2\^m', r'$2^m$', text)
    text = re.sub(r'2x2', r'$2\\times2$', text)
    text = re.sub(r'32 x 32', r'$32 \\times 32$', text)
    text = re.sub(r'256 x 256', r'$256 \\times 256$', text)
    text = re.sub(r'\b([SGC])_(\d+|i|n|n\+1)\b', r'$\1_{\2}$', text)

    lines = text.split('\n')
    out = []
    in_table = False
    table_lines = []

    def process_table(tlines):
        if not tlines:
            return ""
        caption = "Table"
        rows = []
        for l in tlines:
            if l.startswith('Table'):
                caption = l.strip()
                continue
            if l.startswith('|') and '---' in l:
                continue
            if l.startswith('|'):
                cells = [re.sub(r'(?<!\\)%', r'\%', c.strip()) for c in l.split('|') if c.strip() or c]
                if l.strip().endswith('|'):
                    cells = cells[1:-1]
                rows.append(cells)
        if not rows:
            return ""
        num_cols = len(rows[0])
        col_str = "c" * num_cols
        res = ["\\begin{table*}[t]", "\\centering", f"\\caption{{{caption}}}", f"\\begin{{tabular}}{{{col_str}}}", "\\toprule"]
        res.append(" & ".join(rows[0]) + " \\\\")
        res.append("\\midrule")
        for r in rows[1:]:
            res.append(" & ".join(r) + " \\\\")
        res.extend(["\\bottomrule", "\\end{tabular}", "\\end{table*}"])
        return "\n".join(res)

    for line in lines:
        stripped = line.strip()
        if stripped.startswith('Table') and ':' in stripped:
            if in_table:
                out.append(process_table(table_lines))
                table_lines = []
            in_table = True
            table_lines.append(stripped)
            continue
        if in_table:
            if stripped.startswith('|'):
                table_lines.append(stripped)
                continue
            else:
                if stripped == '':
                    continue
                out.append(process_table(table_lines))
                table_lines = []
                in_table = False
        if stripped == '':
            out.append('')
            continue
        if stripped == 'Introduction:':
            out.append('\\section{Introduction}')
            continue
        if stripped == 'Proposed Scheme:':
            out.append('\\section{Proposed Scheme}')
            continue
        if stripped in ['NEQR', 'Share Generation:']:
            out.append(f'\\subsection{{{stripped.replace(":", "")}}}')
            continue
        m3 = re.match(r'^(\d+\.\d+\.\d+)\s+(.*)$', stripped)
        if m3:
            out.append(f'\\subsubsection{{{m3.group(2)}}}')
            continue
        m2 = re.match(r'^(\d+\.\d+)\s+(.*)$', stripped)
        if m2:
            out.append(f'\\subsection{{{m2.group(2)}}}')
            continue
        m1 = re.match(r'^(\d+)\.\s+(.*)$', stripped)
        if m1:
            out.append(f'\\section{{{m1.group(2)}}}')
            continue
        if stripped.startswith('\\') and not stripped.startswith('\\left') and not stripped.startswith('\\mathrm') and '$' not in stripped:
            out.append(line)
            continue
        if '=' in stripped and ('S_1\\left' in stripped or '\\left|' in stripped or 'qpa_i' in stripped or 'meas\\right' in stripped):
            out.append('\\begin{equation}')
            out.append(line)
            out.append('\\end{equation}')
            continue
        line = re.sub(r'(?<!\\)%', r'\%', line)
        line = re.sub(r'(?<!\\)&', r'\&', line)
        line = line.replace('\\\\%', '\\%')
        out.append(line)

    if in_table:
        out.append(process_table(table_lines))

    header = r'''\documentclass[journal]{IEEEtran}
\usepackage{amsmath,amsfonts,amssymb}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{cite}

\begin{document}

\title{Quantum Multi-Secret Visual Sharing Scheme with Dual-Layer Authentication}
\author{Author A, Author B}
\maketitle

\begin{abstract}
Images contain highly sensitive data that require strong integrity and confidentiality protection during transmission. Existing quantum visual secret sharing (QVSS) schemes predominantly lack meaningful shares, multi-secret capabilities, or systematic share authentication. This paper presents a quantum multi-secret visual sharing scheme utilizing NEQR encoding to distribute two 8-bit grayscale secrets into three meaningful shares (with analytical generalization). A per-pixel 4-bit random pad combined with $\mathbb{F}_{16}$ ramp mixing embeds secret upper nibbles into the lower nibble of each share while preserving the corresponding cover image upper nibble, yielding meaningful shares visually close to their covers. The architecture separates dealer share generation, per-participant channel transmission and verification, and zero-ancilla quantum decoding with MMSE midpoint (\texttt{0x08}) reconstruction. For integrity monitoring, we combine Quantum Parity Authentication (QPA) and Full-Byte GHZ-EBA under a dealer-held ancilla model alongside wire permutation and a standalone BB84 decoy channel. Simulation across 75 attack configurations (+1 baseline) and coherent quantum channel tests shows that QPA + Full-Byte GHZ-EBA deterministically detects odd-weight flips, full-byte inversions, MSB corruptions, and single-qubit Pauli-$Z$/$Y$ and $Z$-basis probes under a dealer-held ancilla model, while explicitly documenting the \texttt{even\_bits\_0\_6}, even-weight $Z_i Z_j$, and silent joint-$Z_i Z_j$ parity blind spots.
\end{abstract}

'''
    footer = r'''

\section{Conclusion}
This paper presents a quantum multi-secret visual sharing scheme utilizing NEQR encoding to distribute two 8-bit grayscale secrets into three meaningful shares (with analytical generalization). Combining a 4-bit per-pixel random pad $K$ with $\mathbb{F}_{16}$ ramp mixing implemented purely with CNOT gates preserves the cover image upper nibble for meaningful shares and achieves near-lossless 8-bit MMSE midpoint (\texttt{0x08}) reconstruction with exact MSB4 recovery. Separating dealer share generation, per-participant channel verification, and zero-ancilla decoding removes the monolithic shared-position register bottleneck. Across 75 attack configurations (+1 baseline), spatial occlusion tests, noisy-channel sweeps, and coherent quantum channel audits, QPA + Full-Byte GHZ-EBA deterministically detects odd-weight flips, full-byte inversions, MSB corruptions, and single-qubit Pauli-$Z$/$Y$ and $Z$-basis probes under a dealer-held ancilla model, while clearly characterizing the \texttt{even\_bits\_0\_6}, even-weight $Z_i Z_j$, and silent joint-$Z_i Z_j$ parity blind spots. Future work may extend the $\mathbb{F}_{16}$ ramp design to general $(t, n)$ thresholds and optimize circuit depth for noisy intermediate-scale quantum (NISQ) hardware.

\end{document}
'''
    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, 'final_paper_fixed.tex')
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(header + '\n'.join(out) + footer)


if __name__ == '__main__':
    convert()
```

## File: smoke_test_8x8.py

```python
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
    compare_eba_maps,
    compare_parity_maps,
    correlation_coefficient,
    encode_neqr,
    generate_random_pad,
    get_circuit_resource_stats,
    get_npos,
    get_process_rss_mb,
    image_entropy,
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

    shares, seen_mask = parse_encoding_results(counts_enc, ROWS, COLS)
    exp_shares = classical_encode_shares(G1, G2, C1, C2, C3, pad_K)
    print(
        f"\n[1] Dealer Encoding: q={qc_enc.num_qubits}, depth={enc_res['logical_depth']}, "
        f"gates={enc_res['logical_gates']}, cx_decomp={enc_res['decomposed_cx_count']}, "
        f"1q_decomp={enc_res['decomposed_1q_count']}, build={t_enc_build:.2f}s, "
        f"sim={t_enc_sim:.2f}s, RSS={rss_b:.1f}->{rss_a:.1f} MB"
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

            parsed32 = parse_participant_channel_results(counts32, r32, c32, attack=atk)
            syn = parsed32["syndrome"]
            eve = parsed32["eve_stats"]
            print(
                f"  32x32 [{atk:<22}]: q={res32['qubits']} depth={res32['logical_depth']} "
                f"cx={res32['decomposed_cx_count']} 1q={res32['decomposed_1q_count']} "
                f"build={t_build:.2f}s sim={t_sim:.2f}s RSS={rss_before:.1f}->{rss_after:.1f} MB "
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
```

## File: verify_fix.py

```python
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
```
