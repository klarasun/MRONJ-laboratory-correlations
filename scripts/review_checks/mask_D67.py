"""D67: sensitivity analysis with internally inconsistent leukocyte differential fields set to missing (pre-registered)."""
import sys, json, dataclasses
from pathlib import Path
import numpy as np, pandas as pd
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
xl = pd.read_excel(f, sheet_name='导出筛选结果'); xl.index = xl.index + 2          # physical worksheet rows
cols = list(xl.columns); pick = lambda s: next(c for c in cols if c.startswith(s))
W = pd.to_numeric(xl[pick('白细胞计数')], errors='coerce'); N = pd.to_numeric(xl[pick('中性粒细胞绝对数')], errors='coerce')
Np = pd.to_numeric(xl[pick('中性粒细胞\n百分数')], errors='coerce'); L = pd.to_numeric(xl[pick('淋巴细胞绝对数')], errors='coerce')
Lp = pd.to_numeric(xl[pick('淋巴细胞百分数')], errors='coerce')
pct = [c for c in cols if '百分数' in c and '细胞' in c]; S = sum(pd.to_numeric(xl[c], errors='coerce').fillna(0) for c in pct)
bad_pct = set(xl.index[(S < 95) | (S > 105)]); bad_neut = set(xl.index[(N - W * Np / 100).abs() > 0.5])
bad_alc = set(xl.index[(L > W) | ((L - W * Lp / 100).abs() > 0.5)])
rows = sorted(bad_pct | bad_neut | bad_alc); print('flagged rows', rows)
X = cohort.X.copy(); R = raw.copy()
for r in bad_pct:
    for k in ('LYM%', 'MONO%'): X.loc[r, k] = np.nan; R.loc[r, k] = np.nan
for r in bad_neut: X.loc[r, 'NEUT#'] = np.nan; R.loc[r, 'NEUT#'] = np.nan
for r in bad_alc:
    if 'ALC' in R.columns: R.loc[r, 'ALC'] = np.nan
R['NLR'] = R['NEUT#'] / R['ALC']; R['PNI'] = R['ALB'] + 5 * R['ALC']   # derived indices recomputed from the masked inputs (as in clinical_extension.build)
c = dataclasses.replace(cohort, X=X, audit={})
out = dict(rule='D67', flagged_rows=rows, masked=dict(LYM_MONO_pct=sorted(bad_pct), NEUT_abs=sorted(bad_neut), ALC=sorted(bad_alc)))
char = {}; ex.cc_characterize(c, char)
sl = {row['labs'][0]: dict(OR=row.get('effect', {}).get('OR'), p_holm=row.get('p_holm')) for row in char['adjusted_single_lab']}
out['single_lab_min_holm'] = min(v['p_holm'] for v in sl.values()); out['single_lab_selected'] = {k: sl[k] for k in ('NEUT#', 'LYM%', 'MONO%', 'WBC', 'RDW-CV')}
di = ex.di_analyze(c, 'Pearson', 1999, data.SEED + 17001)
out['global_p_nominal_1999'] = di['global_test']['p']
out['global_statistic'] = di['global_test']['statistic']   # D77: effect estimate for the sensitivity summary
out['leukocyte_hepatic_statistic'] = next(m['statistic'] for m in di['modules'] if sorted(m['systems']) == ['inflammation', 'liver'])
out['pairs'] = {'-'.join(e['edge']): dict(diff=e['difference'], p_maxT=e['p_fwer_maxT']) for e in di['edges'] if e['edge'] in (['ALT', 'GGT'], ['GGT', 'UREA'])}
out['modules'] = {'-'.join(sorted(m['systems'])): m['p_holm'] for m in di['modules'] if m['p_holm'] < 0.2}
neut = R['NEUT#'].to_numpy(float); flag = np.where(np.isfinite(neut), (neut < 1.8).astype(float), np.nan)
out['neutropenia'] = {k: v for k, v in ce.firth_flag(c, flag).items() if k != 'context_terms'}
desc, adj = ce.extension(c, R, ce.ORDER)
out['extension'] = {x['measure']: dict(OR=x.get('effect', {}).get('OR'), p_holm=x.get('p_holm'), status=x['status']) for x in adj if x['measure'] in ('ALC', 'NLR', 'PNI', 'CHE')}
a.output.write_text(json.dumps(out, indent=1, default=float)); print(json.dumps(out, indent=1, default=float)[:2200])
