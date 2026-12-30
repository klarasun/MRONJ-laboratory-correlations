"""D77 (pre-registered): covariate-adjusted scatter data for ALT-GGT and GGT-UREA, and leave-one-out correlation differences.
Uses the preprocessing and adjustment of the differential correlation analysis (FoldPreprocessor, di_adjust, di_correlations).
Usage: python loo_D77.py --code-dir CODE --file WORKBOOK --output OUT.json"""
import argparse, json, sys
from pathlib import Path
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('--code-dir', type=Path, required=True); ap.add_argument('--file', type=Path, required=True); ap.add_argument('--output', type=Path, required=True)
a = ap.parse_args()
if a.output.exists(): ap.error('Output exists; choose a new path (never overwrite).')
sys.path.insert(0, str(a.code_dir.resolve())); sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import data, experiment as ex, clinical_extension as ce
ce.setup(a.code_dir)
cohort, raw, _ = ce.build(a.file)
PAIRS = (('ALT', 'GGT'), ('GGT', 'UREA'))
def adjusted(c):
    t = ex.FoldPreprocessor(.30).fit(c).transform(c); cols = list(c.X.columns)
    return ex.di_adjust(t.X, t.C, t.y), t.y, cols
def diffs(c):
    r, y, cols = adjusted(c)
    ij = np.array([[cols.index(u), cols.index(v)] for u, v in PAIRS])
    rho, counts = ex.di_correlations(r, y, ij)
    return rho, counts, r, y, cols
rho, counts, r, y, cols = diffs(cohort)
out = dict(rule='D77', full={f'{u}-{v}': dict(r_nonsevere=float(rho[0, k]), r_severe=float(rho[1, k]), diff=float(rho[1, k] - rho[0, k]),
                                             n_nonsevere=int(counts[0][k]), n_severe=int(counts[1][k])) for k, (u, v) in enumerate(PAIRS)})
out['scatter'] = {}
for u, v in PAIRS:
    iu, iv = cols.index(u), cols.index(v)
    out['scatter'][f'{u}-{v}'] = {g: dict(x=[float(q) for q in r[(y == k) & np.isfinite(r[:, iu]) & np.isfinite(r[:, iv]), iu]],
                                         yv=[float(q) for q in r[(y == k) & np.isfinite(r[:, iu]) & np.isfinite(r[:, iv]), iv]]) for k, g in ((0, 'nonsevere'), (1, 'severe'))}
rows = cohort.X.index.to_numpy(); loo = {f'{u}-{v}': [] for u, v in PAIRS}
for i in range(len(rows)):
    keep = np.flatnonzero(np.arange(len(rows)) != i)
    rh, _, _, _, _ = diffs(cohort.subset(keep))
    for k, (u, v) in enumerate(PAIRS): loo[f'{u}-{v}'].append(float(rh[1, k] - rh[0, k]))
out['leave_one_out'] = {}
for key, vals in loo.items():
    vals = np.array(vals); full = out['full'][key]['diff']; j = int(np.argmax(np.abs(vals - full)))
    out['leave_one_out'][key] = dict(min=float(vals.min()), max=float(vals.max()), most_influential_row=int(rows[j]), diff_without_it=float(vals[j]))
a.output.parent.mkdir(parents=True, exist_ok=True)
a.output.write_text(json.dumps(out, indent=1)); print(json.dumps({k: out[k] for k in ('full', 'leave_one_out')}, indent=1))
