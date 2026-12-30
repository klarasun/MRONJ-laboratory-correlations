"""MRONJ clinical extension analyses, rewritten from the Methods of
main_final_clinical_revised.tex because the original code is no longer available.

Reuses data loading (data.py) and the logistic, LRT and Holm helpers of the
existing analysis (experiment.py) so that definitions match Table 1 and Table 4.

Run:
  python clinical_extension.py --code-dir PATH/TO/MRONJ/code \
      --file "PATH/TO/De-identified clinical and laboratory dataset of surgically treated MRONJ patients.xlsx" \
      --output clinical_extension_summary.json
Output: aggregate results only (no patient-level records).
"""
from __future__ import annotations
import argparse, hashlib, json, platform, sys
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from scipy.special import expit
from scipy.stats import chi2, norm

Z95 = 1.959963984540054


def setup(code_dir):
    sys.path.insert(0, str(Path(code_dir).resolve()))
    global data, ex
    import data, experiment as ex  # noqa: E402


# ---------------------------------------------------------------- variables
EXTRA_COLUMNS = {  # Chinese column header in the workbook (first occurrence)
    'CRP': 'C反应蛋白*mg/L', 'SAA': '血清淀粉样蛋白A*mg/L', 'ALP': '碱性磷酸酶',
    'CHE': '胆碱酯酶', 'ALC': '淋巴细胞绝对数\n*109/L', 'eGFR_recorded': '估算肾小球滤过率'}
LOG1P = ('CRP', 'SAA', 'ALP', 'CHE', 'NLR')
ORDER = ('CRP', 'SAA', 'ALP', 'CHE', 'ALC', 'NLR', 'eGFR_recorded', 'PNI')


def pick_column(df, base, rows):
    """Duplicate fields: most numeric observations, first occurrence on ties."""
    cands = [c for c in df.columns if c == base or c.startswith(base + '__dup')]
    counts = [int(data.numeric(df.loc[rows, c])[0].notna().sum()) for c in cands]
    best = cands[int(np.argmax(counts))]  # argmax returns the first maximum
    return best, dict(zip(cands, counts))


def raw_numeric(df, col, rows):
    """Inequality-qualified values (e.g. '<4.80', '>320') are non-numeric -> missing."""
    a, nonnumeric = data.numeric(df.loc[rows, col])
    return a.mask(a < 0), nonnumeric


def build(workbook, sheet='导出筛选结果'):
    cohort = data.load_cohort(workbook, sheet, True)
    df = data.load_table(Path(workbook), sheet, 0)
    rows = cohort.X.index
    raw, audit = {}, {}
    for k, base in EXTRA_COLUMNS.items():
        col, counts = pick_column(df, data.header_text(base), rows)
        raw[k], bad = raw_numeric(df, col, rows)
        audit[k] = dict(selected=col, numeric_counts=counts, nonnumeric_set_missing=bad)
    lab = {k: data.header_text(c) for k, c, _, _ in data.LAB_SPECS}
    for k in ('WBC', 'NEUT#', 'LYM%', 'ALB', 'CREA', 'GGT', 'ALT', 'UREA'):
        raw[k], _ = raw_numeric(df, lab[k], rows)
    raw = pd.DataFrame(raw, index=rows)
    raw['NLR'] = raw['NEUT#'] / raw['ALC']
    raw['PNI'] = raw['ALB'] + 5 * raw['ALC']
    # Sensitivity definitions
    raw['ALC_calc'] = raw['WBC'] * raw['LYM%'] / 100
    raw['NLR_calc'] = raw['NEUT#'] / raw['ALC_calc']
    raw['PNI_calc'] = raw['ALB'] + 5 * raw['ALC_calc']
    raw['eGFR_CKDEPI2021'] = ckd_epi_2021(raw['CREA'], cohort.C['age'], cohort.C['sex'])
    return cohort, raw, audit


def ckd_epi_2021(crea_umol, age, sex):
    """2021 CKD-EPI creatinine equation (Inker et al. 2021). Creatinine in umol/L.
    Sex is coded '男' (male) / '女' (female) in the workbook (counts reported in the output)."""
    scr = crea_umol / 88.4
    female = sex.astype(str) == '女'
    kappa = np.where(female, 0.7, 0.9); alpha = np.where(female, -0.241, -0.302)
    r = scr / kappa
    e = 142 * np.minimum(r, 1) ** alpha * np.maximum(r, 1) ** -1.200 * 0.9938 ** age
    return pd.Series(np.where(female, e * 1.012, e), index=crea_umol.index)


def ext_cohort(cohort, raw, cols):
    X = pd.DataFrame({k: (np.log1p(raw[k]) if k in LOG1P or k.split('_')[0] in LOG1P else raw[k]) for k in cols}, index=raw.index)
    return data.Cohort(X, cohort.C, cohort.y, cohort.stage, {}, {})


# ------------------------------------------------- 8-measure extension (Table 2)
def extension(cohort, raw, cols, subset=None):
    ec = ext_cohort(cohort, raw, cols)
    desc, adj = [], []
    for k in cols:
        x = raw[k].to_numpy(float)
        desc.append(dict(measure=k, **ex.cc_group_summary(x, cohort.y)))
        adj.append(dict(measure=k, **ex.cc_models(ec, (k,), subset=subset, scale=ex.cc_scale(ec, (k,)))))
    ex.cc_adjust(desc, 'p_mann_whitney'); ex.cc_adjust(adj)
    return desc, adj


def coverage(cohort, raw):
    y = cohort.y; out = {}
    for k in ('CRP', 'SAA'):
        obs = raw[k].notna().to_numpy()
        out[k] = dict(coverage_nonsevere=float(obs[y == 0].mean()), coverage_severe=float(obs[y == 1].mean()),
                      eligible=bool(obs[y == 0].mean() >= .7 and obs[y == 1].mean() >= .7))
    return out


# --------------------------------------------------------- Firth logistic
def firth_fit(X, y, fixed=None, start=None, max_iter=200, tol=1e-9):
    """Firth penalized logistic regression. `fixed`=(j, value) constrains b_j while the
    penalty keeps the full design (penalized LRT / profile likelihood convention)."""
    n, p = X.shape; b = np.zeros(p) if start is None else start.copy()
    free = np.ones(p, bool)
    if fixed is not None: b[fixed[0]] = fixed[1]; free[fixed[0]] = False

    def pll(b):
        pr = expit(X @ b); w = pr * (1 - pr)
        sign, logdet = np.linalg.slogdet(X.T @ (w[:, None] * X))
        return float(np.sum(y * np.log(np.clip(pr, 1e-300, 1)) + (1 - y) * np.log(np.clip(1 - pr, 1e-300, 1))) + .5 * logdet)

    cur = pll(b)
    for it in range(max_iter):
        pr = expit(X @ b); w = pr * (1 - pr)
        I = X.T @ (w[:, None] * X); Iinv = np.linalg.inv(I)
        h = w * np.einsum('ij,jk,ik->i', X, Iinv, X)
        U = X.T @ (y - pr + h * (.5 - pr))
        If = I[np.ix_(free, free)]
        step = np.zeros(p); step[free] = np.linalg.solve(If, U[free])
        t = 1.
        while True:
            nb = b + t * step; new = pll(nb)
            if new >= cur - 1e-12 or t < 1e-8: break
            t /= 2
        b, delta, cur = nb, new - cur, new
        if np.max(np.abs(U[free])) < tol: break
    pr = expit(X @ b); w = pr * (1 - pr)
    V = np.linalg.inv(X.T @ (w[:, None] * X))
    return dict(b=b, pll=cur, V=V, iterations=it + 1, max_score=float(np.max(np.abs(U[free]))))


def firth_profile_ci(X, y, j, full, level=.95):
    from scipy.optimize import brentq
    crit = chi2.ppf(level, 1); bj = full['b'][j]; se = np.sqrt(full['V'][j, j])
    def g(t):
        return 2 * (full['pll'] - firth_fit(X, y, fixed=(j, t), start=full['b'])['pll']) - crit
    lo_a, hi_a = bj - 1e-6, bj + 1e-6
    lo_b = bj - 2 * se
    while g(lo_b) < 0: lo_b -= 2 * se
    hi_b = bj + 2 * se
    while g(hi_b) < 0: hi_b += 2 * se
    return [float(brentq(g, lo_b, lo_a, xtol=1e-10)), float(brentq(g, hi_a, hi_b, xtol=1e-10))]


def firth_flag(cohort, flag, subset=None):
    ok = np.isfinite(flag) & cohort.C[list(ex.CC_CONTEXT)].notna().all(axis=1).to_numpy()
    if subset is not None: ok &= subset
    idx = np.flatnonzero(ok); y = cohort.y[idx].astype(float); f = flag[idx]
    C, names, refs, dropped = ex.cc_context_matrix(cohort, idx)
    X = np.column_stack([C, f]); j = X.shape[1] - 1
    full = firth_fit(X, y); red = firth_fit(X, y, fixed=(j, 0.), start=full['b'])
    stat = max(0., 2 * (full['pll'] - red['pll'])); p = float(chi2.sf(stat, 1))
    ci = firth_profile_ci(X, y, j, full)
    counts = dict(flag_nonsevere=int(f[y == 0].sum()), n_nonsevere=int((y == 0).sum()),
                  flag_severe=int(f[y == 1].sum()), n_severe=int((y == 1).sum()))
    return dict(n=len(idx), **counts, beta=float(full['b'][j]), OR=float(np.exp(full['b'][j])),
                OR_profile_ci95=[float(np.exp(c)) for c in ci], penalized_LRT=stat, p=p,
                iterations=full['iterations'], max_score=full['max_score'], context_terms=names)


def newcombe_diff(x1, n1, x2, n2):
    """Newcombe hybrid score CI for p1 - p2 (Wilson intervals)."""
    def wilson(x, n):
        p = x / n; d = 1 + Z95 ** 2 / n; c = p + Z95 ** 2 / (2 * n)
        r = Z95 * np.sqrt(p * (1 - p) / n + Z95 ** 2 / (4 * n * n))
        return (c - r) / d, (c + r) / d
    p1, p2 = x1 / n1, x2 / n2; l1, u1 = wilson(x1, n1); l2, u2 = wilson(x2, n2); d = p1 - p2
    return d, d - np.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + np.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


def blood_flags(cohort, raw):
    wbc = raw['WBC'].to_numpy(float); neut = raw['NEUT#'].to_numpy(float)
    flags = {'leukopenia': np.where(np.isfinite(wbc), (wbc < 3.5).astype(float), np.nan),
             'neutropenia': np.where(np.isfinite(neut), (neut < 1.8).astype(float), np.nan)}
    disease = cohort.C.underlying_disease.astype(str)
    subsets = {'all': None, 'stage_II_III': cohort.stage != 1,
               'malignancy_only': disease.isin(['2', '3', '4', '5', '6', '7']).to_numpy()}
    out = {}
    for s, mask in subsets.items():
        rows = [dict(flag=k, **firth_flag(cohort, v, mask)) for k, v in flags.items()]
        holm = ex.di_adjust_p([r['p'] for r in rows], 'holm')
        for r, h in zip(rows, holm): r['p_holm_2'] = float(h); r['p_bonferroni_13'] = float(min(1., 13 * r['p']))
        out[s] = rows
    r = out['all'][0]
    d, lo, hi = newcombe_diff(r['flag_severe'], r['n_severe'], r['flag_nonsevere'], r['n_nonsevere'])
    out['leukopenia_prevalence_difference_severe_minus_nonsevere'] = dict(difference=d, ci95_newcombe=[lo, hi])
    return out


# ---------------------------------------------- clinical association curves
def curves(cohort, raw_values, enzyme, quadratic=False, n_grid=101):
    """Stage III probability curves for an enzyme at the quartiles of UREA (Fig. 2a)."""
    return curves_pair(cohort, raw_values, enzyme, 'UREA', quadratic, n_grid)


def curves_pair(cohort, raw_values, enzyme, moderator, quadratic=False, n_grid=101):
    """Stage III probability across `enzyme` at the quartiles of `moderator` (decision D52: Fig. 2b shows GGT
    at the quartiles of ALT). For moderator UREA the output is identical to the previous curves()."""
    pair = (enzyme, moderator)
    x = cohort.X[list(pair)].to_numpy(float)
    valid = np.isfinite(x).all(axis=1) & cohort.C[list(ex.CC_CONTEXT)].notna().all(axis=1).to_numpy()
    idx = np.flatnonzero(valid); y = cohort.y[idx]
    mu, sd = ex.cc_scale(cohort, pair); C, *_ = ex.cc_context_matrix(cohort, idx)
    z = (x[idx] - mu) / sd
    def design(z):
        main = np.column_stack([C, z])
        X0 = np.column_stack([main, z * z]) if quadratic else main
        return np.column_stack([X0, z[:, 0] * z[:, 1]])
    fit = ex.cc_fit(design(z), y)
    if fit['status'] != 'PASS': return dict(status=fit['status'], reason=fit.get('reason'))
    b, V = fit['b'], fit['V']
    # Recorded values from the workbook (not expm1 of the log1p values): the round trip changes the
    # last bits of the floats differently across platforms, which moved UREA values lying exactly on a
    # tertile cut into a different tertile on Windows (decision D32).
    raw = raw_values[list(pair)].to_numpy(float)[idx]
    urea_q = np.quantile(raw[:, 1], [.25, .5, .75])
    # UREA tertiles as right-closed intervals; values on a cut point join the lower tertile.
    tert = np.quantile(raw[:, 1], [1 / 3, 2 / 3]); grp = np.digitize(raw[:, 1], tert, right=True)
    lo = max(np.quantile(raw[grp == g, 0], .05) for g in range(3))
    hi = min(np.quantile(raw[grp == g, 0], .95) for g in range(3))
    grid = np.linspace(lo, hi, n_grid); out = dict(status='PASS', n=len(idx), enzyme=enzyme, quadratic=quadratic,
                                                   urea_quartiles=urea_q.tolist(), urea_tertile_cuts=tert.tolist(),
                                                   enzyme_range=[float(lo), float(hi)], curves={})
    if moderator != 'UREA':   # the key names above refer to UREA; keep them and record the moderator explicitly
        out['moderator'] = moderator
    for qname, u in zip(('Q25', 'Q50', 'Q75'), urea_q):
        est, cl, cu = [], [], []
        for e in grid:
            zz = (np.log1p(np.array([[e, u]])) - mu) / sd
            Xg = design(np.repeat(zz, len(idx), axis=0))
            pr = expit(Xg @ b); P = pr.mean(); g = (pr * (1 - pr)) @ Xg / len(idx)
            se_logit = np.sqrt(g @ V @ g) / (P * (1 - P)); lg = np.log(P / (1 - P))
            est.append(P); cl.append(expit(lg - Z95 * se_logit)); cu.append(expit(lg + Z95 * se_logit))
        out['curves'][qname] = dict(urea=float(u), enzyme=grid.tolist(), probability=est, ci_low=cl, ci_high=cu)
    return out


# ------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--code-dir', type=Path, required=True)
    ap.add_argument('--file', type=Path, required=True)
    ap.add_argument('--sheet', default='导出筛选结果')
    ap.add_argument('--output', type=Path, default=Path('clinical_extension_summary.json'))
    a = ap.parse_args()
    if a.output.exists(): ap.error('Output exists; choose a new path (never overwrite).')
    setup(a.code_dir)
    cohort, raw, audit = build(a.file, a.sheet)
    y = cohort.y
    rep = dict(analysis='Clinical extension analyses (rewritten from manuscript Methods)',
               workbook_sha256=hashlib.sha256(a.file.read_bytes()).hexdigest(),
               versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__),
               column_audit=audit, sex_coding_counts={str(k): int(v) for k, v in cohort.C['sex'].value_counts().items()})
    desc, adj = extension(cohort, raw, ORDER)
    rep.update(extension_descriptive=desc, extension_adjusted=adj, crp_saa_coverage=coverage(cohort, raw))
    sens_cols = ('ALC_calc', 'NLR_calc', 'PNI_calc', 'eGFR_CKDEPI2021')
    d2, a2 = extension(cohort, raw, sens_cols)
    rep.update(sensitivity_descriptive=d2, sensitivity_adjusted=a2)
    alc = raw[['ALC', 'ALC_calc']].dropna()
    dif = (alc['ALC'] - alc['ALC_calc']).abs() > 1e-6
    rep['alc_recorded_vs_calculated'] = dict(n_both=int(len(alc)),
        n_differ_nonsevere=int(dif[pd.Series(y, index=raw.index).loc[alc.index] == 0].sum()),
        n_differ_severe=int(dif[pd.Series(y, index=raw.index).loc[alc.index] == 1].sum()))
    drug = cohort.C['drug_type'].astype(str)
    rep['che_availability_by_drug'] = {d: dict(n=int((drug == d).sum()), with_che=int(raw.loc[drug == d, 'CHE'].notna().sum())) for d in sorted(drug.unique())}
    rep['blood_flags'] = blood_flags(cohort, raw)
    rep['blood_flags_note'] = 'The definition of the 13 previously screened flags is not stated in the manuscript; only the factor 13 is applied.'
    rep['curves'] = {f'{e}_{m}': curves(cohort, raw, e, quadratic=(m == 'quadratic')) for e in ('GGT', 'ALT') for m in ('linear', 'quadratic')}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(rep, ensure_ascii=False, indent=1, allow_nan=False, default=float), encoding='utf-8')
    print('written', a.output)


if __name__ == '__main__':
    main()
