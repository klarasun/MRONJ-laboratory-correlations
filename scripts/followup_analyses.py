"""Follow-up analyses approved on 2026-12-20 (decision log D17-D26).

Parts (run separately; each writes followup_<part>.json):
  p10      staging-consistency scenarios S0 (as recorded), S1 (10 disputed stage II
           records excluded), S2 (10 records reclassified to stage III): single-biomarker
           comparisons, extension measures, Firth models, eight interaction models
  p10net   differential correlation analysis (Pearson, 1,999 bootstrap replicates) for S1, S2
  p6       eight interaction models with restricted cubic spline (3 knots) main effects
  p4b      reference covariates + log(1 + disease duration) only (route not included)
  p3       distribution of continuous WBC by stage (descriptive) and draft figure

The disputed records (sheet rows 41, 65, 69, 76, 81, 118, 125, 129, 134, 204) are stage II
records with an extraoral fistula or pathological fracture. Original labels are never
changed on disk; S1 and S2 are pre-specified sensitivity scenarios.

Usage: python followup_analyses.py --code-dir CODE --file WORKBOOK --part PART --outdir DIR [--preview-dir DIR] [--font NAME]
"""
import argparse, dataclasses, hashlib, json, platform, sys
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from scipy.special import expit
from scipy.stats import chi2

ap = argparse.ArgumentParser()
ap.add_argument('--code-dir', type=Path, required=True); ap.add_argument('--file', type=Path, required=True)
ap.add_argument('--part', required=True, choices=['p10', 'p10net', 'p6', 'p4b', 'p3'])
ap.add_argument('--outdir', type=Path, required=True); ap.add_argument('--preview-dir', type=Path)
ap.add_argument('--font', default='Liberation Sans')
a = ap.parse_args()
out = a.outdir / f'followup_{a.part}.json'
if out.exists(): ap.error(f'{out} exists; never overwrite')
sys.path.insert(0, str(a.code_dir.resolve())); sys.path.insert(0, str(Path(__file__).resolve().parent))
import data, experiment as ex, clinical_extension as ce
ce.setup(a.code_dir)
cohort, raw, _ = ce.build(a.file)
df = data.load_table(a.file, '导出筛选结果', 0)
DISPUTED_ROWS = [41, 65, 69, 76, 81, 118, 125, 129, 134, 204]
pos = np.flatnonzero(np.isin(cohort.X.index, [r - 2 for r in DISPUTED_ROWS]))
assert len(pos) == 10 and set(cohort.stage[pos]) == {2}
rep = dict(part=a.part, workbook_sha256=hashlib.sha256(a.file.read_bytes()).hexdigest(),
           versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__))


def scenario(name):
    if name == 'S0_recorded': return cohort, raw
    if name == 'S1_excluded':
        keep = np.setdiff1d(np.arange(len(cohort.y)), pos)
        return cohort.subset(keep), raw.iloc[keep]
    y = cohort.y.copy(); st = cohort.stage.copy(); y[pos] = 1; st[pos] = 3
    return dataclasses.replace(cohort, y=y, stage=st, audit={}), raw


def counts(c):
    return dict(nonsevere=int((c.y == 0).sum()), severe=int((c.y == 1).sum()))


# ------------------------------------------------------------------ P10 (non-network)
if a.part == 'p10':
    rep['disputed_records'] = dict(sheet_rows=DISPUTED_ROWS,
        leukopenia=int((raw['WBC'].to_numpy(float)[pos] < 3.5).sum()), neutropenia=int((raw['NEUT#'].to_numpy(float)[pos] < 1.8).sum()),
        che_recorded=int(np.isfinite(raw['CHE'].to_numpy(float)[pos]).sum()))
    rep['scenarios'] = {}
    for s in ('S0_recorded', 'S1_excluded', 'S2_reclassified'):
        c, r = scenario(s); res = dict(counts=counts(c))
        char = {}; ex.cc_characterize(c, char)
        res['table1_holm'] = {d['lab']: d['p_holm'] for d in char['laboratory_descriptive']}
        res['single_lab_holm'] = {row['labs'][0]: row['p_holm'] for row in char['adjusted_single_lab']}
        res['interactions'] = [dict(pair=row['labs'], n=row.get('n'), status=row['status'], OR=row.get('effect', {}).get('OR'),
                                    OR_ci95=row.get('effect', {}).get('OR_ci95'), p_lrt=row.get('p_lrt'), p_holm=row.get('p_holm'))
                               for row in char['interaction_primary']]
        desc, adj = ce.extension(c, r, ce.ORDER)
        res['extension'] = [dict(measure=d['measure'], n0=d['nonsevere']['n'], n1=d['severe']['n'], OR=x.get('effect', {}).get('OR'),
                                 OR_ci95=x.get('effect', {}).get('OR_ci95'), p_lrt=x.get('p_lrt'), p_holm=x.get('p_holm'), status=x['status'])
                            for d, x in zip(desc, adj)]
        res['firth'] = ce.blood_flags(c, r)
        rep['scenarios'][s] = res

# ------------------------------------------------------------------ P10 (network)
if a.part == 'p10net':
    rep['bootstrap'] = 1999; rep['scenarios'] = {}
    for s in ('S1_excluded', 'S2_reclassified'):
        c, _ = scenario(s)
        r = ex.di_analyze(c, 'Pearson', 1999, data.SEED + 17001)
        mods = {'-'.join(sorted(m['systems'])): m['p_holm'] for m in r['modules']}
        eds = {'-'.join(e['edge']): dict(diff=e['difference'], p_maxT=e['p_fwer_maxT']) for e in r['edges'] if e['edge'] in (['ALT', 'GGT'], ['GGT', 'UREA'])}
        rep['scenarios'][s] = dict(counts=counts(c), n=r['n'], global_p=r['global_test']['p'], global_statistic=r['global_test']['statistic'],
                                   inflammation_liver_holm=mods['inflammation-liver'], liver_renal_holm=mods['liver-renal_metabolic'],
                                   n_modules_holm=r['n_modules_holm'], n_edges_fwer=r['n_edges_fwer'], edges=eds)


# ------------------------------------------------------------------ helpers for P6 / P4b
def context(idx, duration=False):
    C = cohort.C.iloc[idx]; cols = [np.ones(len(idx))]; names = ['intercept']
    age = C.age.to_numpy(float); cols.append((age - age.mean()) / age.std()); names.append('age')
    if duration:
        dcol = next(k for k in df.columns if '病程' in k and '__dup' not in k)
        d = np.log1p(data.numeric(df.loc[cohort.X.index[idx], dcol])[0].to_numpy(float))
        cols.append((d - d.mean()) / d.std()); names.append('log1p_duration')
    for k in ('sex', 'underlying_disease', 'drug_type'):
        v = C[k].astype(str).to_numpy(); lv, ct = np.unique(v, return_counts=True)
        order = sorted(lv, key=lambda s: (-int(ct[list(lv).index(s)]), s))
        for level in order[1:]: cols.append((v == level).astype(float)); names.append(f'{k}={level}')
    keep = []
    for j in range(len(cols)):
        if np.linalg.matrix_rank(np.column_stack([cols[k] for k in keep + [j]])) > len(keep): keep.append(j)
    return np.column_stack([cols[j] for j in keep])


def rcs3(z):
    """Restricted cubic spline with 3 knots at the 10th, 50th and 90th percentiles (Harrell):
    returns the single non-linear term (the linear term is z itself)."""
    t1, t2, t3 = np.quantile(z, [.10, .50, .90]); p = lambda u: np.maximum(u, 0) ** 3
    return (p(z - t1) - p(z - t2) * (t3 - t1) / (t3 - t2) + p(z - t3) * (t2 - t1) / (t3 - t2)) / (t3 - t1) ** 2


def pair_design(pair):
    x = cohort.X[list(pair)].to_numpy(float)
    ok = np.isfinite(x).all(axis=1) & cohort.C[list(ex.CC_CONTEXT)].notna().all(axis=1).to_numpy()
    idx = np.flatnonzero(ok); mu, sd = ex.cc_scale(cohort, pair)
    return idx, (x[idx] - mu) / sd


def compare(X0, X1, yy):
    f0, f1 = ex.cc_fit(X0, yy), ex.cc_fit(X1, yy)
    if f0['status'] != 'PASS' or f1['status'] != 'PASS': return dict(status='NOT_ESTIMABLE')
    return dict(status='PASS', **ex.cc_effect(f1, X1.shape[1] - 1), **ex.cc_lrt(f0, f1))


if a.part == 'p6':
    rows = []
    for pair in ex.CC_PAIRS:
        idx, z = pair_design(tuple(pair)); C = context(idx); yy = cohort.y[idx]
        lin = compare(np.column_stack([C, z]), np.column_stack([C, z, z[:, 0] * z[:, 1]]), yy)
        s = np.column_stack([rcs3(z[:, 0]), rcs3(z[:, 1])])
        X0 = np.column_stack([C, z[:, 0], s[:, 0], z[:, 1], s[:, 1]])
        spl = compare(X0, np.column_stack([X0, z[:, 0] * z[:, 1]]), yy)
        rows.append(dict(pair=list(pair), n=int(len(idx)), linear_reference=lin, spline_main_effects=spl))
    for key in ('linear_reference', 'spline_main_effects'):
        ok = [r for r in rows if r[key]['status'] == 'PASS']
        hol = ex.di_adjust_p([r[key]['p_lrt'] for r in ok], 'holm')
        for r, h in zip(ok, hol): r[key]['p_holm_8'] = float(h)
    rep['knots'] = '3 knots at the 10th, 50th and 90th percentiles of each standardized transformed biomarker (pair-complete sample)'
    rep['pairs'] = rows

if a.part == 'p4b':
    res = {}
    che = raw['CHE'].to_numpy(float); idx = np.flatnonzero(np.isfinite(che))
    z = np.log1p(che[idx]); z = (z - z.mean()) / z.std()
    for dur in (False, True):
        tag = 'reference' if not dur else 'with_duration'; C = context(idx, dur)
        res.setdefault(tag, {})['CHE'] = dict(n=int(len(idx)), **compare(C, np.column_stack([C, z]), cohort.y[idx]))
        for fl, col, thr in (('leukopenia', 'WBC', 3.5), ('neutropenia', 'NEUT#', 1.8)):
            v = raw[col].to_numpy(float); ii = np.flatnonzero(np.isfinite(v)); Cf = context(ii, dur)
            Xf = np.column_stack([Cf, (v[ii] < thr).astype(float)]); jf = Xf.shape[1] - 1; yy = cohort.y[ii].astype(float)
            full = ce.firth_fit(Xf, yy); red = ce.firth_fit(Xf, yy, fixed=(jf, 0.), start=full['b'])
            res[tag][fl] = dict(n=int(len(ii)), OR=float(np.exp(full['b'][jf])),
                                OR_profile_ci95=[float(np.exp(q)) for q in ce.firth_profile_ci(Xf, yy, jf, full)],
                                p=float(chi2.sf(max(0., 2 * (full['pll'] - red['pll'])), 1)))
        for pair in (('GGT', 'UREA'), ('ALT', 'UREA')):
            ii, zz = pair_design(pair); Cp = context(ii, dur)
            res[tag][f'{pair[0]}x{pair[1]}'] = dict(n=int(len(ii)), **compare(np.column_stack([Cp, zz]), np.column_stack([Cp, zz, zz[:, 0] * zz[:, 1]]), cohort.y[ii]))
    rep['models'] = res
    rep['note'] = 'Duration entered as standardized log(1 + months); route of administration not included (decision D17)'

if a.part == 'p3':
    w = raw['WBC'].to_numpy(float); q = [0, .05, .10, .25, .50, .75, .90, .95, 1]
    rep['wbc_quantiles'] = {g: dict(n=int(np.isfinite(w[cohort.y == k]).sum()), **{f'q{int(p * 100)}': float(np.nanquantile(w[cohort.y == k], p)) for p in q})
                            for k, g in ((0, 'stage_I_II'), (1, 'stage_III'))}
    rep['below_3_5'] = {g: int((w[cohort.y == k] < 3.5).sum()) for k, g in ((0, 'stage_I_II'), (1, 'stage_III'))}
    rep['note'] = 'Primary threshold 3.5 x 10^9/L (WS/T 405-2012). Alternative threshold pending the laboratory reference limit used by the hospital.'
    if a.preview_dir:
        import matplotlib
        matplotlib.use('Agg'); import matplotlib.pyplot as plt
        plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': [a.font], 'font.size': 8, 'pdf.fonttype': 42,
                             'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .6})
        fig, ax = plt.subplots(figsize=(84 / 25.4, 70 / 25.4)); rng = np.random.default_rng(42)
        for k, lab, col in ((0, 'Stage I/II', '#2C6FAC'), (1, 'Stage III', '#C0502A')):
            v = w[(cohort.y == k) & np.isfinite(w)]
            ax.boxplot(v, positions=[k], widths=.45, showfliers=False, medianprops=dict(color='black', lw=1), boxprops=dict(lw=.7), whiskerprops=dict(lw=.7), capprops=dict(lw=.7))
            ax.scatter(k + rng.uniform(-.17, .17, len(v)), v, s=5, color=col, alpha=.55, lw=0)
        ax.axhline(3.5, color='black', lw=.7, ls=(0, (3, 2)))
        ax.text(1.42, 3.5, '3.5', va='center', fontsize=8)
        ax.set_xticks([0, 1], [f'Stage I/II\n(n = {int((cohort.y == 0).sum())})', f'Stage III\n(n = {int((cohort.y == 1).sum())})'])
        ax.set_ylabel('WBC (×10$^9$/L)'); ax.set_xlim(-.6, 1.6); fig.tight_layout()
        a.preview_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(a.preview_dir / 'draft_WBC_distribution.pdf'); fig.savefig(a.preview_dir / 'draft_WBC_distribution.png', dpi=600)

a.outdir.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=float), encoding='utf-8')
print('written', out)
