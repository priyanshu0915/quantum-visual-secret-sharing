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
