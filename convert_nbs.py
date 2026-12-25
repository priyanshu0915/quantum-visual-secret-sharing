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
