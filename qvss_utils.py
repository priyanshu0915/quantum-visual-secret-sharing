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
import sys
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

def _win32_mem_mb():
    """Return (WorkingSetSize_MB, PeakWorkingSetSize_MB) via Win32 GetProcessMemoryInfo."""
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
        return (
            float(pmc.WorkingSetSize) / (1024.0 ** 2),
            float(pmc.PeakWorkingSetSize) / (1024.0 ** 2),
        )
    return (float('nan'), float('nan'))


def get_process_rss_mb():
    """
    Return current process RSS in MB (captures C++ allocations in MQT DDSIM).
    Uses psutil if available; falls back to Linux/macOS resource.getrusage, then
    Win32 GetProcessMemoryInfo on Windows.
    """
    if _psutil is not None:
        return float(_psutil.Process(os.getpid()).memory_info().rss) / (1024.0 ** 2)
    if _resource is not None:
        divisor = (1024.0 ** 2) if sys.platform == 'darwin' else 1024.0
        return float(_resource.getrusage(_resource.RUSAGE_SELF).ru_maxrss) / divisor
    if os.name == 'nt':
        try:
            return _win32_mem_mb()[0]
        except Exception:
            return float('nan')
    return float('nan')


def get_process_peak_rss_mb():
    """
    Return true process peak RSS (high-water mark) in MB.
    Uses psutil peak_wset on Windows, resource.getrusage ru_maxrss on Linux/macOS,
    Win32 PeakWorkingSetSize on Windows, or falls back to get_process_rss_mb().
    """
    if _psutil is not None:
        mi = _psutil.Process(os.getpid()).memory_info()
        if hasattr(mi, 'peak_wset'):
            return float(mi.peak_wset) / (1024.0 ** 2)
    if _resource is not None:
        divisor = (1024.0 ** 2) if sys.platform == 'darwin' else 1024.0
        return float(_resource.getrusage(_resource.RUSAGE_SELF).ru_maxrss) / divisor
    if os.name == 'nt':
        try:
            return _win32_mem_mb()[1]
        except Exception:
            return float('nan')
    return get_process_rss_mb()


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
