"""Stage III probability curves for GGT at the quartiles of ALT (Fig. 2b and Fig. S1b; decision D52).

Uses clinical_extension.curves_pair, the function that produces the GGT-UREA curves of Fig. 2a, so both panels
are computed in one place. Keys follow clinical_extension_summary.json ('urea' fields hold the moderator, ALT).

Usage: python pair_curves.py --code-dir CODE --file WORKBOOK --output OUT.json
"""
import argparse, hashlib, json, platform, sys
from pathlib import Path
import numpy as np, pandas as pd, scipy

ap = argparse.ArgumentParser()
ap.add_argument('--code-dir', type=Path, required=True); ap.add_argument('--file', type=Path, required=True)
ap.add_argument('--output', type=Path, required=True)
a = ap.parse_args()
if a.output.exists(): ap.error('Output exists; choose a new path (never overwrite).')
sys.path.insert(0, str(Path(__file__).resolve().parent))
import clinical_extension as ce
ce.setup(a.code_dir)
cohort, raw, _ = ce.build(a.file)
rep = dict(analysis='Stage III probability curves for GGT at the quartiles of ALT (D52)',
           workbook_sha256=hashlib.sha256(a.file.read_bytes()).hexdigest(),
           versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__),
           curves={f'GGT_by_ALT_{m}': ce.curves_pair(cohort, raw, 'GGT', 'ALT', quadratic=(m == 'quadratic')) for m in ('linear', 'quadratic')})
a.output.parent.mkdir(parents=True, exist_ok=True)
a.output.write_text(json.dumps(rep, ensure_ascii=False, indent=1, allow_nan=False, default=float), encoding='utf-8')
print('written', a.output)
