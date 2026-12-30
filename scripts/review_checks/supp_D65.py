"""D65 supplementary analyses (pre-registered): (A) CHE within the period with CHE testing; (B) WBC < 4.0 threshold."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.special import expit
from scipy.stats import norm
import argparse
ap = argparse.ArgumentParser(); ap.add_argument('--code-dir', type=Path, required=True); ap.add_argument('--file', type=Path, required=True); ap.add_argument('--output', type=Path, required=True)
a = ap.parse_args()
if a.output.exists(): ap.error('Output exists; choose a new path (never overwrite).')
CODE = a.code_dir; SCR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE)); sys.path.insert(0, str(SCR))
import data, experiment as ex, clinical_extension as ce
ce.setup(CODE)
f = a.file
cohort, raw, _ = ce.build(f)
rows = cohort.X.index.to_numpy(); y = cohort.y.astype(int); C = cohort.C
def context(idx):   # same construction as supplementary_analyses.context (extra=False)
    c = C.iloc[idx]; cols = [np.ones(len(idx))]; names = ['intercept']
    age = c.age.to_numpy(float); cols.append((age - age.mean()) / age.std())
    for k in ('sex', 'underlying_disease', 'drug_type'):
        v = c[k].astype(str).to_numpy(); lv, ct = np.unique(v, return_counts=True)
        order = sorted(lv, key=lambda s: (-int(ct[list(lv).index(s)]), s))
        for level in order[1:]: cols.append((v == level).astype(float))
    keep = []
    for j in range(len(cols)):
        if np.linalg.matrix_rank(np.column_stack([cols[k] for k in keep + [j]])) > len(keep): keep.append(j)
    return np.column_stack([cols[j] for j in keep])
z = lambda x: (x - x.mean()) / x.std()
def logit_test(idx, Z):
    Cm = context(idx); X0 = Cm; X1 = np.column_stack([Cm, Z])
    f0, f1 = ex.cc_fit(X0, y[idx]), ex.cc_fit(X1, y[idx])
    return dict(n=len(idx), n_severe=int(y[idx].sum()), **ex.cc_effect(f1, X1.shape[1] - 1), **ex.cc_lrt(f0, f1))
def weighted_logit(X, yy, w, iters=100):
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = expit(X @ b); W = w * p * (1 - p)
        step = np.linalg.solve(X.T @ (W[:, None] * X), X.T @ (w * (yy - p))); b += step
        if np.max(np.abs(step)) < 1e-10: break
    p = expit(X @ b); A = X.T @ ((w * p * (1 - p))[:, None] * X); B = X.T @ (((w * (yy - p)) ** 2)[:, None] * X)
    Ai = np.linalg.inv(A); return b, Ai @ B @ Ai
che = raw['CHE'].to_numpy(float); avail = np.isfinite(che); logche = np.log1p(che)
alb = raw['ALB'].to_numpy(float); alt = cohort.X['ALT'].to_numpy(float)
out = {}
# (A) period with CHE testing: worksheet rows 122-287
per = rows >= 122
assert avail[~per].sum() == 0
ip = np.flatnonzero(per); ia = np.flatnonzero(per & avail)
A = dict(n_period=int(per.sum()), n_recorded=int(ia.size), n_severe_period=int(y[ip].sum()), n_severe_recorded=int(y[ia].sum()))
A['complete_case'] = logit_test(ia, z(logche[ia])[:, None])
ok = per & np.isfinite(alb) & np.isfinite(alt); io = np.flatnonzero(ok)
Xa = np.column_stack([context(io), y[io], z(alb[io]), z(alt[io])]); fa = ex.cc_fit(Xa, avail[io].astype(float))
if fa['status'] != 'PASS':   # pre-registered model; no ad hoc substitute (D65)
    A['ipw_within_period'] = dict(status=fa['status'], reason=fa.get('reason'), n_period_complete=int(io.size),
                                  n_not_recorded=int((ok & ~avail).sum()), recording_model='covariates + stage + ALB + log(1+ALT), fitted within the period')
else:
    pa = pd.Series(fa['prob'], index=io); iw = np.flatnonzero(ok & avail)
    w = avail[io].mean() / pa.loc[iw].to_numpy()
    X = np.column_stack([context(iw), z(logche[iw])]); b, V = weighted_logit(X, y[iw].astype(float), w); j = X.shape[1] - 1; se = np.sqrt(V[j, j])
    A['ipw_within_period'] = dict(status='PASS', n=int(iw.size), OR=float(np.exp(b[j])), OR_ci95_robust=[float(np.exp(b[j] - 1.959964 * se)), float(np.exp(b[j] + 1.959964 * se))],
                                  p_wald_robust=float(2 * norm.sf(abs(b[j] / se))), weights=dict(min=float(w.min()), max=float(w.max())))
Cf, names, refs, dropped = ex.cc_context_matrix(cohort, ia)
Xf = np.column_stack([Cf, z(logche[ia])]); jf = Xf.shape[1] - 1
full = ce.firth_fit(Xf, y[ia].astype(float)); red = ce.firth_fit(Xf, y[ia].astype(float), fixed=(jf, 0.), start=full['b'])
from scipy.stats import chi2
stat = max(0., 2 * (full['pll'] - red['pll'])); ci = ce.firth_profile_ci(Xf, y[ia].astype(float), jf, full)
A['firth_recorded'] = dict(n=int(ia.size), OR=float(np.exp(full['b'][jf])), OR_profile_ci95=[float(np.exp(c)) for c in ci], penalized_LRT=stat, p=float(chi2.sf(stat, 1)))
out['A_CHE_testing_period'] = A
# (B) WBC < 4.0
wbc = raw['WBC'].to_numpy(float); flag = np.where(np.isfinite(wbc), (wbc < 4.0).astype(float), np.nan)
r = ce.firth_flag(cohort, flag); d, lo, hi = ce.newcombe_diff(r['flag_severe'], r['n_severe'], r['flag_nonsevere'], r['n_nonsevere'])
out['B_WBC_below_4'] = dict(r, prevalence_difference_severe_minus_nonsevere=float(d), ci95_newcombe=[float(lo), float(hi)],
                            min_WBC_stage_III=float(np.nanmin(wbc[y == 1])))
a.output.write_text(json.dumps(out, indent=1, default=float))
print(json.dumps(out, indent=1, default=float)[:2500])
