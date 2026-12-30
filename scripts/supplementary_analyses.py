"""Supplementary analyses approved on 2026-12-19 (decision log D14): P1, P2, P4, P7.

Reuses data loading and model helpers of the original analysis (data.py,
experiment.py) and of the rewritten extension (clinical_extension.py).
Writes aggregate results only.

Usage:
  python supplementary_analyses.py --code-dir CODE --file WORKBOOK.xlsx --output OUT.json
"""
import argparse, hashlib, json, platform, sys
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from scipy.special import expit
from scipy.stats import chi2, chi2_contingency, mannwhitneyu, norm, spearmanr

ap = argparse.ArgumentParser()
ap.add_argument('--code-dir', type=Path, required=True)
ap.add_argument('--file', type=Path, required=True)
ap.add_argument('--sheet', default='导出筛选结果')
ap.add_argument('--output', type=Path, required=True)
a = ap.parse_args()
if a.output.exists(): ap.error('Output exists; choose a new path (never overwrite).')
sys.path.insert(0, str(a.code_dir.resolve())); sys.path.insert(0, str(Path(__file__).resolve().parent))
import data, experiment as ex, clinical_extension as ce
ce.setup(a.code_dir)

cohort, raw, _ = ce.build(a.file, a.sheet)
df = data.load_table(a.file, a.sheet, 0)
rows = cohort.X.index; y = cohort.y.astype(int); n = len(y)
col = lambda key: next(c for c in df.columns if key in c and '__dup' not in c)
duration = data.numeric(df.loc[rows, col('病程')])[0].to_numpy(float)
route = df.loc[rows, col('给药方式')].map(data.clean_text).astype(str).to_numpy()
pus = df.loc[rows, col('溢脓')].map(data.clean_text).astype(str).to_numpy()
swelling = df.loc[rows, col('牙龈红肿')].map(data.clean_text).astype(str).to_numpy()
fistula = df.loc[rows, col('瘘管')].map(data.clean_text).astype(str).to_numpy()
C = cohort.C
out = dict(analysis='Supplementary analyses P1, P2, P4, P7 (decision log D14)',
           workbook_sha256=hashlib.sha256(a.file.read_bytes()).hexdigest(),
           versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__))


def context(idx, extra=False):
    """Same construction as experiment.cc_context_matrix; optionally adds
    standardized log(1 + disease duration in months) and route of administration."""
    c = C.iloc[idx]; cols = [np.ones(len(idx))]; names = ['intercept']
    age = c.age.to_numpy(float); cols.append((age - age.mean()) / age.std()); names.append('age')
    cats = {k: c[k].astype(str).to_numpy() for k in ('sex', 'underlying_disease', 'drug_type')}
    if extra:
        d = np.log1p(duration[idx]); cols.append((d - d.mean()) / d.std()); names.append('log1p_duration')
        cats['route'] = route[idx]
    for k, v in cats.items():
        lv, ct = np.unique(v, return_counts=True); order = sorted(lv, key=lambda s: (-int(ct[list(lv).index(s)]), s))
        for level in order[1:]: cols.append((v == level).astype(float)); names.append(f'{k}={level}')
    keep, dropped = [], []
    for j in range(len(cols)):
        if np.linalg.matrix_rank(np.column_stack([cols[k] for k in keep + [j]])) > len(keep): keep.append(j)
        else: dropped.append(names[j])
    return np.column_stack([cols[j] for j in keep]), [names[j] for j in keep], dropped


def zscore(x):
    return (x - x.mean()) / x.std()


def logit_test(idx, Z, extra=False):
    """Covariates (+ Z[:, :-1]) versus the same model + Z[:, -1]; effect of the last column."""
    Cm, names, dropped = context(idx, extra)
    X0 = np.column_stack([Cm, Z[:, :-1]]) if Z.shape[1] > 1 else Cm
    X1 = np.column_stack([Cm, Z])
    f0, f1 = ex.cc_fit(X0, y[idx]), ex.cc_fit(X1, y[idx])
    if f0['status'] != 'PASS' or f1['status'] != 'PASS':
        return dict(n=len(idx), status='NOT_ESTIMABLE', reason=(f1 if f1['status'] != 'PASS' else f0).get('reason'), dropped=dropped)
    return dict(n=len(idx), n_nonsevere=int((y[idx] == 0).sum()), n_severe=int((y[idx] == 1).sum()), status='PASS',
                **ex.cc_effect(f1, X1.shape[1] - 1), **ex.cc_lrt(f0, f1), dropped_redundant=dropped)


def weighted_logit(X, yy, w, iters=100):
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = expit(X @ b); W = w * p * (1 - p)
        step = np.linalg.solve(X.T @ (W[:, None] * X), X.T @ (w * (yy - p))); b += step
        if np.max(np.abs(step)) < 1e-10: break
    p = expit(X @ b); A = X.T @ ((w * p * (1 - p))[:, None] * X); B = X.T @ (((w * (yy - p)) ** 2)[:, None] * X)
    Ainv = np.linalg.inv(A); V = Ainv @ B @ Ainv
    return b, V


che = raw['CHE'].to_numpy(float); avail = np.isfinite(che)
logche = np.log1p(che)
alb = raw['ALB'].to_numpy(float)
lab = lambda k: cohort.X[k].to_numpy(float)  # transformed scale used in Table 1 analyses

# ---------------------------------------------------------------- P1
p1 = {}
tab = lambda v: pd.crosstab(pd.Series(v, name='value'), pd.Series(np.where(avail, 'with_CHE', 'without_CHE'), name='group'))
def cat_compare(v):
    t = tab(v); stat, p, dof, _ = chi2_contingency(t.to_numpy())
    return dict(counts={str(k): {g: int(t.loc[k, g]) for g in t.columns} for k in t.index}, chi_square=float(stat), df=int(dof), p=float(p))
p1['a_availability'] = dict(
    n_with=int(avail.sum()), n_without=int((~avail).sum()),
    stage=cat_compare(np.where(y == 1, 'III', 'I/II')), drug_type=cat_compare(C.drug_type.astype(str).to_numpy()),
    underlying_disease=cat_compare(C.underlying_disease.astype(str).to_numpy()), sex=cat_compare(C.sex.astype(str).to_numpy()),
    age=dict(median_with=float(np.median(C.age[avail])), median_without=float(np.median(C.age[~avail])),
             p_mann_whitney=float(mannwhitneyu(C.age[avail], C.age[~avail]).pvalue)))
# Is recording associated with stage after covariates? (outcome: CHE recorded)
idx_all = np.arange(n); Cm, _, _ = context(idx_all)
fa0, fa1 = ex.cc_fit(Cm, avail.astype(float)), ex.cc_fit(np.column_stack([Cm, y]), avail.astype(float))
p1['a_availability']['stage_III_on_recording'] = dict(**ex.cc_effect(fa1, Cm.shape[1]), **ex.cc_lrt(fa0, fa1))

# b. Inverse probability weighting
idx = np.flatnonzero(avail)
base = logit_test(idx, zscore(logche[idx])[:, None])
Xa = np.column_stack([Cm, y, zscore(alb), zscore(lab('ALT'))])
fa = ex.cc_fit(Xa, avail.astype(float)); pa = fa['prob']
w_all = avail.mean() / pa; w = w_all[idx]
Cb, _, _ = context(idx); X = np.column_stack([Cb, zscore(logche[idx])])
b, V = weighted_logit(X, y[idx].astype(float), w); j = X.shape[1] - 1; se = np.sqrt(V[j, j])
p1['b_ipw'] = dict(unweighted_reference=base, availability_model='covariates + stage + ALB + log(1+ALT), all 286 patients',
                   weights=dict(min=float(w.min()), max=float(w.max()), effective_n=float(w.sum() ** 2 / (w ** 2).sum())),
                   OR=float(np.exp(b[j])), OR_ci95_robust=[float(np.exp(b[j] - 1.959964 * se)), float(np.exp(b[j] + 1.959964 * se))],
                   p_wald_robust=float(2 * norm.sf(abs(b[j] / se))), note='Robust variance ignores estimation of the weights')
hi = np.isin(C.drug_type.astype(str).to_numpy(), ['2', '3']) & avail
p1['b_high_recording_drug_groups'] = dict(definition='denosumab or both agents, CHE recorded', **logit_test(np.flatnonzero(hi), zscore(logche[hi])[:, None]))

# c. Adding albumin (and hepatic enzymes)
p1['c_spearman_CHE_ALB'] = dict(rho=float(spearmanr(che[idx], alb[idx]).statistic), n=int(len(idx)))
p1['c_with_ALB'] = logit_test(idx, np.column_stack([zscore(alb[idx]), zscore(logche[idx])]))
ok = avail & np.isfinite(lab('ALT')) & np.isfinite(lab('GGT')); i2 = np.flatnonzero(ok)
p1['c_with_ALB_ALT_GGT'] = logit_test(i2, np.column_stack([zscore(alb[i2]), zscore(lab('ALT')[i2]), zscore(lab('GGT')[i2]), zscore(logche[i2])]))
out['P1_CHE'] = p1

# ---------------------------------------------------------------- P2
wbc = raw['WBC'].to_numpy(float); leuk = wbc < 3.5
p2 = {'a_by_local_sign': {}, 'b_by_disease': {}, 'b_by_drug': {}}
signs = {'pus': pus == '1', 'gingival_swelling': swelling == '1', 'fistula_any': np.isin(fistula, ['1', '2'])}
for s, m in signs.items():
    r = {}
    for g, gname in ((0, 'stage_I_II'), (1, 'stage_III')):
        sel = y == g; d = {}
        for present, lab_ in ((True, 'present'), (False, 'absent')):
            mm = sel & (m == present)
            d[lab_] = dict(n=int(mm.sum()), leukopenia=int(leuk[mm].sum()),
                           wbc_median=float(np.median(wbc[mm])) if mm.any() else None,
                           wbc_q1=float(np.quantile(wbc[mm], .25)) if mm.any() else None,
                           wbc_q3=float(np.quantile(wbc[mm], .75)) if mm.any() else None)
        a1, a0 = wbc[sel & m], wbc[sel & ~m]
        d['wbc_mann_whitney_p_descriptive'] = float(mannwhitneyu(a1, a0).pvalue) if len(a1) and len(a0) else None
        r[gname] = d
    p2['a_by_local_sign'][s] = r
for key, v in (('b_by_disease', C.underlying_disease.astype(str).to_numpy()), ('b_by_drug', C.drug_type.astype(str).to_numpy())):
    for level in sorted(set(v)):
        mm = v == level
        p2[key][level] = dict(n_nonsevere=int((mm & (y == 0)).sum()), leukopenia_nonsevere=int((mm & (y == 0) & leuk).sum()),
                              n_severe=int((mm & (y == 1)).sum()), leukopenia_severe=int((mm & (y == 1) & leuk).sum()))
p2['note'] = 'Extraoral fistula, bone exposure and pathological fracture contribute to AAOMS staging; these descriptions are not adjusted models.'
out['P2_leukopenia'] = p2

# ---------------------------------------------------------------- P4
p4 = {'route_by_drug': {str(k): {str(c): int(v) for c, v in r.items()} for k, r in pd.crosstab(C.drug_type.astype(str).to_numpy(), route).iterrows()},
      'duration_months': dict(median=float(np.median(duration)), q1=float(np.quantile(duration, .25)), q3=float(np.quantile(duration, .75)))}
for extra in (False, True):
    tag = 'extended' if extra else 'reference'
    res = {'CHE': logit_test(idx, zscore(logche[idx])[:, None], extra)}
    for fl, v in (('leukopenia', leuk), ('neutropenia', raw['NEUT#'].to_numpy(float) < 1.8)):
        ii = np.flatnonzero(np.isfinite(raw['WBC' if fl == 'leukopenia' else 'NEUT#'].to_numpy(float)))
        Cm2, names, dropped = context(ii, extra); Xf = np.column_stack([Cm2, v[ii].astype(float)]); jf = Xf.shape[1] - 1
        full = ce.firth_fit(Xf, y[ii].astype(float)); red = ce.firth_fit(Xf, y[ii].astype(float), fixed=(jf, 0.), start=full['b'])
        ci = ce.firth_profile_ci(Xf, y[ii].astype(float), jf, full)
        res[fl] = dict(n=len(ii), OR=float(np.exp(full['b'][jf])), OR_profile_ci95=[float(np.exp(c)) for c in ci],
                       p=float(chi2.sf(max(0., 2 * (full['pll'] - red['pll'])), 1)), dropped_redundant=dropped)
    for pair in (('GGT', 'UREA'), ('ALT', 'UREA')):
        x = cohort.X[list(pair)].to_numpy(float); ii = np.flatnonzero(np.isfinite(x).all(axis=1))
        mu, sd = ex.cc_scale(cohort, pair); z = (x[ii] - mu) / sd
        res[f'{pair[0]}x{pair[1]}'] = logit_test(ii, np.column_stack([z, z[:, 0] * z[:, 1]]), extra)
    p4[tag] = res
p4['note'] = 'Extended covariates: reference covariates + standardized log(1 + disease duration) + route of administration (as recorded).'
out['P4_additional_covariates'] = p4

# ---------------------------------------------------------------- P7
sub = df.loc[rows]
exact = sub.map(lambda v: repr(v)).duplicated(keep=False)
labs = pd.Series(['|'.join(repr(float(v)) for v in r) for r in cohort.X.round(10).to_numpy()], index=cohort.X.index); lab_dup = labs.duplicated(keep=False)
keyc = [col('年龄'), col('性别'), col('用药原因'), col('药物类型'), col('病程'), col('给药方式'), col('MRONJ部位'), col('MRONJ分期')]
key_dup = sub[keyc].astype(str).duplicated(keep=False)
out['P7_duplicates'] = dict(n_rows=int(len(sub)), exact_duplicate_rows=int(exact.sum()),
                            identical_23_lab_vectors=int(lab_dup.sum()), identical_clinical_key=int(key_dup.sum()),
                            clinical_key_fields=['age', 'sex', 'indication', 'drug type', 'duration', 'route', 'site', 'stage'],
                            sheet_rows_identical_clinical_key=[int(i) + 2 for i in sub.index[key_dup]],
                            sheet_rows_identical_lab_vectors=[int(i) + 2 for i in sub.index[lab_dup]])

a.output.parent.mkdir(parents=True, exist_ok=True)
a.output.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding='utf-8')
print('written', a.output)
