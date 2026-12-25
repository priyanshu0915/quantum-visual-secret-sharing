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
