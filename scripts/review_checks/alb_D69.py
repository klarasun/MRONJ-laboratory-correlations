"""D69 (pre-registered): replication of Feng 2021 (serum albumin < 40 g/L and stage III), secondary threshold 35 g/L."""
import sys, json
from pathlib import Path
import numpy as np
import argparse
ap = argparse.ArgumentParser(); ap.add_argument('--code-dir', type=Path, required=True); ap.add_argument('--file', type=Path, required=True); ap.add_argument('--output', type=Path, required=True)
a = ap.parse_args()
if a.output.exists(): ap.error('Output exists; choose a new path (never overwrite).')
CODE = a.code_dir; SCR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE)); sys.path.insert(0, str(SCR))
import data, experiment as ex, clinical_extension as ce
ce.setup(CODE)
cohort, raw, _ = ce.build(a.file)
alb = raw['ALB'].to_numpy(float)
out = dict(n_missing=int(np.isnan(alb).sum()))
rows = []
for thr in (40., 35.):
    flag = np.where(np.isfinite(alb), (alb < thr).astype(float), np.nan)
    r = ce.firth_flag(cohort, flag); r.pop('context_terms', None)
    d, lo, hi = ce.newcombe_diff(r['flag_severe'], r['n_severe'], r['flag_nonsevere'], r['n_nonsevere'])
    rows.append(dict(threshold=thr, **r, prevalence_difference=float(d), ci95_newcombe=[float(lo), float(hi)]))
holm = ex.di_adjust_p([r['p'] for r in rows], 'holm')
for r, h in zip(rows, holm): r['p_holm_2'] = float(h)
out['thresholds'] = rows
a.output.write_text(json.dumps(out, indent=1, default=float))
for r in rows:
    print(f"ALB < {r['threshold']:.0f}: {r['flag_nonsevere']}/{r['n_nonsevere']} vs {r['flag_severe']}/{r['n_severe']}; OR {r['OR']:.3f} ({r['OR_profile_ci95'][0]:.3f}-{r['OR_profile_ci95'][1]:.3f}); P {r['p']:.4f}; Holm {r['p_holm_2']:.4f}; diff {100*r['prevalence_difference']:.1f} pp ({100*r['ci95_newcombe'][0]:.1f} to {100*r['ci95_newcombe'][1]:.1f})")
print('ALB missing', out['n_missing'])
