"""Analyses implementing the plan agreed on 2026-12-21 (decision log D33).

Parts (each writes resolution_<part>.json):
  rule    check that the codified candidate-pair rule reproduces the eight pairs
  perm    selection-aware permutation test of the whole pipeline (selection rule + interaction
          tests), run in chunks:  --part perm --chunk K --n-perm N
  dup     sensitivity analysis excluding sheet row 39 or row 243 (identical clinical keys)
  units   distribution of each laboratory measure, for unit confirmation
  screen  laboratory abnormality screen re-specified with national reference intervals

Candidate-pair rule (reproduces the eight pairs of the manuscript exactly):
  pairs with |delta r| >= 0.30 within each cross-domain module that is significant after Holm
  correction, plus all pairs significant after maxT correction.
"""
import argparse, dataclasses, hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import chi2

ap = argparse.ArgumentParser()
ap.add_argument('--code-dir', type=Path, required=True); ap.add_argument('--file', type=Path, required=True)
ap.add_argument('--part', required=True, choices=['rule', 'perm', 'dup', 'units', 'screen'])
ap.add_argument('--outdir', type=Path, required=True)
ap.add_argument('--chunk', type=int, default=0); ap.add_argument('--n-perm', type=int, default=125)
ap.add_argument('--bootstrap', type=int, default=199)
ap.add_argument('--inference', type=Path, help='inference summary used by --part rule (default: CODE/experiment_inference_summary.json)')
a = ap.parse_args()
sys.path.insert(0, str(a.code_dir.resolve())); sys.path.insert(0, str(Path(__file__).resolve().parent))
import data, experiment as ex, clinical_extension as ce
ce.setup(a.code_dir)
cohort, raw, _ = ce.build(a.file)
SYSTEM = {k: s for k, _, s, _ in data.LAB_SPECS}
THRESH = 0.30
out = a.outdir / (f'resolution_{a.part}' + (f'_chunk{a.chunk:02d}' if a.part == 'perm' else '') + '.json')
if out.exists(): ap.error(f'{out} exists; never overwrite')
rep = dict(part=a.part, workbook_sha256=hashlib.sha256(a.file.read_bytes()).hexdigest())


def select(di):
    """Apply the candidate-pair rule to one differential-correlation result."""
    mods = [m for m in di['modules'] if m['p_holm'] < .05]
    chosen = set()
    for m in mods:
        s1, s2 = m['systems']
        for e in di['edges']:
            u, v = e['edge']
            if {SYSTEM[u], SYSTEM[v]} == {s1, s2} and abs(e['difference']) >= THRESH: chosen.add(tuple(e['edge']))
    for e in di['edges']:
        if e['p_fwer_maxT'] < .05: chosen.add(tuple(e['edge']))
    return sorted(chosen), [m['systems'] for m in mods]


def interaction_min_holm(c, pairs):
    ps = []
    for p in pairs:
        r = ex.cc_models(c, p, scale=ex.cc_scale(c, p))
        if r['status'] == 'PASS': ps.append(r['p_lrt'])
    if not ps: return 1., 0
    return float(min(ex.di_adjust_p(ps, 'holm'))), len(ps)


if a.part == 'rule':
    ref = json.loads((a.inference or a.code_dir / 'experiment_inference_summary.json').read_text(encoding='utf-8'))['analyses']['Pearson']
    pairs, mods = select(ref)
    rep.update(rule='|delta r| >= 0.30 within Holm-significant cross-domain modules, plus maxT-significant pairs',
               selected=pairs, modules=mods, manuscript_pairs=[list(p) for p in ex.CC_PAIRS],
               reproduces_manuscript=sorted(map(tuple, pairs)) == sorted(tuple(p) for p in ex.CC_PAIRS))

if a.part == 'perm':
    def pipeline(c, seed):
        di = ex.di_analyze(c, 'Pearson', a.bootstrap, seed)
        pairs, mods = select(di)
        t, k = interaction_min_holm(c, pairs)
        return dict(min_holm=t, n_tested=k, n_selected=len(pairs), n_modules=len(mods))
    res = []
    if a.chunk == 0:
        rep['observed'] = pipeline(cohort, data.SEED + 17001)
    rng = np.random.default_rng(20261221 + a.chunk)
    for i in range(a.n_perm):
        y = rng.permutation(cohort.y); st = np.where(y == 1, 3, 2)
        c = dataclasses.replace(cohort, y=y, stage=st, audit={})
        res.append(pipeline(c, data.SEED + 17001 + 1000 * a.chunk + i))
    rep.update(chunk=a.chunk, n_perm=a.n_perm, bootstrap=a.bootstrap, permutations=res)

if a.part == 'dup':
    rows = {'excl_row39': 39, 'excl_row243': 243}
    rep['scenarios'] = {}
    for name, r in rows.items():
        keep = np.flatnonzero(cohort.X.index != r - 2); c = cohort.subset(keep); rr = raw.iloc[keep]
        char = {}; ex.cc_characterize(c, char)
        it = {'-'.join(x['labs']): dict(OR=x.get('effect', {}).get('OR'), p_holm=x.get('p_holm')) for x in char['interaction_primary']}
        desc, adj = ce.extension(c, rr, ce.ORDER); che = next(x for x in adj if x['measure'] == 'CHE')
        bf = ce.blood_flags(c, rr)['all'][0]
        di = ex.di_analyze(c, 'Pearson', 1999, data.SEED + 17001)
        rep['scenarios'][name] = dict(n=int(len(c.y)), table1_holm_min=float(min(d['p_holm'] for d in char['laboratory_descriptive'])),
                                      GGT_UREA=it['GGT-UREA'], ALT_UREA=it['ALT-UREA'], CHE=dict(OR=che['effect']['OR'], p_holm=che['p_holm']),
                                      leukopenia=dict(OR=bf['OR'], p_holm=bf['p_holm_2']), global_p=di['global_test']['p'])

if a.part == 'units':
    df = data.load_table(a.file, '导出筛选结果', 0)
    rows = cohort.X.index; table = {}
    for k, col, _, _ in data.LAB_SPECS:
        v = data.numeric(df.loc[rows, data.header_text(col)])[0].dropna()
        table[k] = dict(column=col.replace('\n', ' '), n=int(len(v)), p5=float(v.quantile(.05)), median=float(v.median()), p95=float(v.quantile(.95)))
    for k in ('CHE', 'ALP', 'CRP', 'SAA', 'ALC', 'eGFR_recorded'):
        v = raw[k].dropna(); table[k] = dict(n=int(len(v)), p5=float(v.quantile(.05)), median=float(v.median()), p95=float(v.quantile(.95)))
    rep['distributions'] = table

if a.part == 'screen':
    # Adult reference intervals. Only limits verified against the cited source in this project are used;
    # the remaining WS/T 405 limits are listed as pending verification and not screened.
    RI = [  # lab, direction, male limit, female limit, source, verified
        ('ALT', 'high', 50, 40, 'WS/T 404.1-2012', True), ('ALT', 'low', 9, 7, 'WS/T 404.1-2012', True),
        ('AST', 'high', 40, 35, 'WS/T 404.1-2012', True), ('AST', 'low', 15, 13, 'WS/T 404.1-2012', True),
        ('GGT', 'high', 60, 45, 'WS/T 404.1-2012', True), ('GGT', 'low', 10, 7, 'WS/T 404.1-2012', True),
        ('ALB', 'high', 55, 55, 'WS/T 404.2-2012', True), ('ALB', 'low', 40, 40, 'WS/T 404.2-2012', True),
        ('TBIL', 'high', 23, 23, 'WS/T 404.4-2018', True),
        # WS/T 405-2012 Table 1, checked against the scanned original (internal/reference_documents/WS_T_405-2012.pdf)
        ('WBC', 'low', 3.5, 3.5, 'WS/T 405-2012', True), ('WBC', 'high', 9.5, 9.5, 'WS/T 405-2012', True),
        ('NEUT#', 'low', 1.8, 1.8, 'WS/T 405-2012', True), ('NEUT#', 'high', 6.3, 6.3, 'WS/T 405-2012', True),
        ('LYM%', 'low', 20, 20, 'WS/T 405-2012', True), ('LYM%', 'high', 50, 50, 'WS/T 405-2012', True),
        ('MONO%', 'low', 3, 3, 'WS/T 405-2012', True), ('MONO%', 'high', 10, 10, 'WS/T 405-2012', True),
        ('RBC', 'low', 4.3, 3.8, 'WS/T 405-2012', True), ('RBC', 'high', 5.8, 5.1, 'WS/T 405-2012', True),
        ('HGB', 'low', 130, 115, 'WS/T 405-2012', True), ('HGB', 'high', 175, 150, 'WS/T 405-2012', True),
        ('MCV', 'low', 82, 82, 'WS/T 405-2012', True), ('MCV', 'high', 100, 100, 'WS/T 405-2012', True),
        ('PLT', 'low', 125, 125, 'WS/T 405-2012', True), ('PLT', 'high', 350, 350, 'WS/T 405-2012', True),
        ('PA', 'low', 0.20, 0.18, 'WS/T 404.9-2026', True), ('PA', 'high', 0.43, 0.35, 'WS/T 404.9-2026', True)]  # PA recorded in g/L
    AGE_RI = {  # WS/T 404.5-2015, 20-59 and 60-79 years (60-79 limits applied from 80 years)
        ('UREA', 'high'): {('男', 0): 8.0, ('男', 1): 9.5, ('女', 0): 7.5, ('女', 1): 8.8},
        ('UREA', 'low'): {('男', 0): 3.1, ('男', 1): 3.6, ('女', 0): 2.6, ('女', 1): 3.1},
        ('CREA', 'high'): {('男', 0): 97, ('男', 1): 111, ('女', 0): 73, ('女', 1): 81},
        ('CREA', 'low'): {('男', 0): 57, ('男', 1): 57, ('女', 0): 41, ('女', 1): 41}}
    PENDING = []   # all WS/T 405 limits checked against the original (decision D36)
    NO_NATIONAL_RI = ['GLB', 'RDW-CV', 'PT', 'APTT', 'FIB', 'UA', 'GLU']   # no adult interval in WS/T 404 parts 1-10 or WS/T 405
    df = data.load_table(a.file, '导出筛选结果', 0); rows = cohort.X.index
    lab = {k: data.header_text(c) for k, c, _, _ in data.LAB_SPECS}
    val = lambda k: data.numeric(df.loc[rows, lab[k]])[0].to_numpy(float)
    sex = cohort.C['sex'].astype(str).to_numpy(); old = (cohort.C['age'].to_numpy(float) >= 60).astype(int)
    flags = {}
    for k, d, m, f, src, ok in RI:
        v = val(k); lim = np.where(sex == '男', m, f)
        flags[f'{k} {d}'] = (np.where(np.isfinite(v), (v > lim) if d == 'high' else (v < lim), np.nan), src)
    for (k, d), lims in AGE_RI.items():
        v = val(k); lim = np.array([lims[(s, o)] for s, o in zip(sex, old)])
        flags[f'{k} {d}'] = (np.where(np.isfinite(v), (v > lim) if d == 'high' else (v < lim), np.nan), 'WS/T 404.5-2015')
    rows_out = []
    for name, (fl, src) in flags.items():
        fl = fl.astype(float); y = cohort.y; ok = np.isfinite(fl)
        x0, n0, x1, n1 = int(fl[ok & (y == 0)].sum()), int((ok & (y == 0)).sum()), int(fl[ok & (y == 1)].sum()), int((ok & (y == 1)).sum())
        r = dict(flag=name, source=src, nonsevere=f'{x0}/{n0}', severe=f'{x1}/{n1}')
        if x0 + x1 == 0 or x0 + x1 == n0 + n1:
            r.update(status='no variation'); rows_out.append(r); continue
        res = ce.firth_flag(cohort, fl)
        r.update(status='PASS', OR=res['OR'], OR_profile_ci95=res['OR_profile_ci95'], p=res['p']); rows_out.append(r)
    tested = [r for r in rows_out if r['status'] == 'PASS']
    for r in tested: r['p_bonferroni'] = float(min(1., r['p'] * len(tested)))
    rep.update(n_flags_defined=len(rows_out), n_flags_tested=len(tested), flags=sorted(rows_out, key=lambda r: r.get('p', 2)),
               pending_verification=PENDING, excluded_no_national_reference_interval=NO_NATIONAL_RI,
               note='Firth penalized logistic regression adjusted for age, sex, underlying disease and medication type; Bonferroni across tested flags')

a.outdir.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=float), encoding='utf-8')
print('written', out)
