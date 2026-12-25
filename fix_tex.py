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
