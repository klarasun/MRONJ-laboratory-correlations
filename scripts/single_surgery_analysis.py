"""Sensitivity analysis restricted to patients with a single MRONJ operation (review item L2-B2, decision D47).

The workbook records the number of MRONJ operations (column MRONJ手术次数) but not which operation the
laboratory values and the stage refer to. This script repeats the main analyses in the patients with one
operation, using the same functions as the record-level scenarios (followup_analyses.py, parts p10 and p10net).

Parts:
  main  single-biomarker comparisons, interactions, extension measures, Firth blood-cell flags
  net   differential correlation analysis (Pearson, 1,999 bootstrap replicates)

Usage:
  python single_surgery_analysis.py --code-dir CODE --file WORKBOOK --part main --outdir RESULTS
"""
import argparse, hashlib, json, platform, sys
from pathlib import Path
import numpy as np
import pandas as pd
import scipy

ap = argparse.ArgumentParser()
ap.add_argument('--code-dir', type=Path, required=True); ap.add_argument('--file', type=Path, required=True)
ap.add_argument('--part', required=True, choices=['main', 'net'])
ap.add_argument('--outdir', type=Path, required=True)
a = ap.parse_args()
out = a.outdir / f'single_surgery_{a.part}.json'
if out.exists(): ap.error(f'{out} exists; never overwrite')
sys.path.insert(0, str(a.code_dir.resolve())); sys.path.insert(0, str(Path(__file__).resolve().parent))
import data, experiment as ex, clinical_extension as ce
ce.setup(a.code_dir)
cohort, raw, _ = ce.build(a.file)
df = data.load_table(a.file, '导出筛选结果', 0)
n_ops = pd.to_numeric(df.loc[cohort.X.index, 'MRONJ手术次数'], errors='coerce').to_numpy(float)
assert np.isfinite(n_ops).all()
keep = np.flatnonzero(n_ops == 1)
c = cohort.subset(keep); r = raw.iloc[keep]
rep = dict(part=a.part, workbook_sha256=hashlib.sha256(a.file.read_bytes()).hexdigest(),
           versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__),
           operations_distribution={str(int(k)): int(v) for k, v in zip(*np.unique(n_ops, return_counts=True))},
           counts=dict(nonsevere=int((c.y == 0).sum()), severe=int((c.y == 1).sum())),
           excluded_counts=dict(nonsevere=int(((cohort.y == 0) & (n_ops > 1)).sum()), severe=int(((cohort.y == 1) & (n_ops > 1)).sum())))

if a.part == 'main':
    char = {}; ex.cc_characterize(c, char)
    rep['table1_holm'] = {d['lab']: d['p_holm'] for d in char['laboratory_descriptive']}
    rep['single_lab'] = [dict(lab=row['labs'][0], OR=row.get('effect', {}).get('OR'), OR_ci95=row.get('effect', {}).get('OR_ci95'),
                              p_lrt=row.get('p_lrt'), p_holm=row.get('p_holm')) for row in char['adjusted_single_lab']]
    rep['interactions'] = [dict(pair=row['labs'], n=row.get('n'), status=row['status'], OR=row.get('effect', {}).get('OR'),
                                OR_ci95=row.get('effect', {}).get('OR_ci95'), p_lrt=row.get('p_lrt'), p_holm=row.get('p_holm'))
                           for row in char['interaction_primary']]
    desc, adj = ce.extension(c, r, ce.ORDER)
    rep['extension'] = [dict(measure=d['measure'], n0=d['nonsevere']['n'], n1=d['severe']['n'], OR=x.get('effect', {}).get('OR'),
                             OR_ci95=x.get('effect', {}).get('OR_ci95'), p_lrt=x.get('p_lrt'), p_holm=x.get('p_holm'), status=x['status'])
                        for d, x in zip(desc, adj)]
    rep['firth'] = ce.blood_flags(c, r)

if a.part == 'net':
    res = ex.di_analyze(c, 'Pearson', 1999, data.SEED + 17001)
    mods = {'-'.join(sorted(m['systems'])): m['p_holm'] for m in res['modules']}
    eds = {'-'.join(e['edge']): dict(diff=e['difference'], p_maxT=e['p_fwer_maxT'])
           for e in res['edges'] if e['edge'] in (['ALT', 'GGT'], ['GGT', 'UREA'])}
    rep.update(bootstrap=1999, n=res['n'], global_p=res['global_test']['p'], global_statistic=res['global_test']['statistic'],
               inflammation_liver_holm=mods['inflammation-liver'], liver_renal_holm=mods['liver-renal_metabolic'],
               n_modules_holm=res['n_modules_holm'], n_edges_fwer=res['n_edges_fwer'], edges=eds)

a.outdir.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=float), encoding='utf-8')
print('written', out)
