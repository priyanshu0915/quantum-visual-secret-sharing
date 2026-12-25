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
Images contain highly sensitive data that require strong integrity and confidentiality protection during transmission. Existing quantum visual secret sharing (QVSS) schemes predominantly lack meaningful shares, multi-secret capabilities, or systematic share authentication. This paper presents a quantum multi-secret visual sharing scheme utilizing NEQR encoding to distribute two 8-bit grayscale secrets into three meaningful shares (with analytical generalization). A per-pixel 4-bit random pad combined with $\mathbb{F}_{16}$ ramp mixing embeds secret upper nibbles into the lower nibble of each share while preserving the corresponding cover image upper nibble, yielding meaningful shares visually close to their covers. The architecture separates dealer share generation, per-participant channel transmission and verification, and zero-ancilla quantum decoding with MMSE midpoint (\texttt{0x08}) reconstruction. For integrity monitoring, we combine Quantum Parity Authentication (QPA) and Full-Byte GHZ-EBA under a dealer-held ancilla model alongside wire permutation and a standalone BB84 decoy channel. Simulation across 75 attack configurations (+1 baseline) and coherent quantum channel tests shows that QPA + Full-Byte GHZ-EBA deterministically detects odd-weight flips, full-byte inversions, MSB corruptions, and single-qubit Pauli-$Z$/$Y$ errors, and probabilistically detects single-qubit $Z$-basis eavesdropping probes ($50\%$ per shot; $P_{\mathrm{miss}} = 2^{-k}$) under a dealer-held ancilla model, while explicitly documenting the \texttt{even\_bits\_0\_6}, even-weight $Z_i Z_j$, and silent joint-$Z_i Z_j$ parity blind spots.
\end{abstract}

'''
    footer = r'''

\section{Conclusion}
This paper presents a quantum multi-secret visual sharing scheme utilizing NEQR encoding to distribute two 8-bit grayscale secrets into three meaningful shares (with analytical generalization). Combining a 4-bit per-pixel random pad $K$ with $\mathbb{F}_{16}$ ramp mixing implemented purely with CNOT gates preserves the cover image upper nibble for meaningful shares and achieves near-lossless 8-bit MMSE midpoint (\texttt{0x08}) reconstruction with exact MSB4 recovery. Separating dealer share generation, per-participant channel verification, and zero-ancilla decoding removes the monolithic shared-position register bottleneck. Across 75 attack configurations (+1 baseline), spatial occlusion tests, noisy-channel sweeps, and coherent quantum channel audits, QPA + Full-Byte GHZ-EBA deterministically detects odd-weight flips, full-byte inversions, MSB corruptions, and single-qubit Pauli-$Z$/$Y$ errors, and probabilistically detects single-qubit $Z$-basis eavesdropping probes ($50\%$ per shot; $P_{\mathrm{miss}} = 2^{-k}$) under a dealer-held ancilla model, while clearly characterizing the \texttt{even\_bits\_0\_6}, even-weight $Z_i Z_j$, and silent joint-$Z_i Z_j$ parity blind spots. Future work may extend the $\mathbb{F}_{16}$ ramp design to general $(t, n)$ thresholds and optimize circuit depth for noisy intermediate-scale quantum (NISQ) hardware.

\end{document}
'''
    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, 'final_paper_fixed.tex')
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(header + '\n'.join(out) + footer)


if __name__ == '__main__':
    convert()
