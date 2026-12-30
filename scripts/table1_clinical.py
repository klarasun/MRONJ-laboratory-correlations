"""Additional clinical characteristics for Table 1 (review item L2-C1, decision D50/D52).

Disease duration (Mann-Whitney U), MRONJ site (maxilla, mandible or both, from the site codes), recorded trigger
factor, more than one MRONJ operation, and type of last operation, by severity group. Tests follow the Table 1
rules: chi-square for tables whose expected counts are all >= 5 (Fisher for 2 x 2 tables otherwise); no test
for sparse multi-category tables. Codes are those given in the column names of the workbook sheet.

Usage: python table1_clinical.py --file WORKBOOK --output OUT.json
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu, chi2_contingency, fisher_exact

ap = argparse.ArgumentParser(); ap.add_argument('--file', type=Path, required=True); ap.add_argument('--output', type=Path, required=True)
a = ap.parse_args()
if a.output.exists(): ap.error('Output exists; choose a new path (never overwrite).')
df = pd.read_excel(a.file, sheet_name='导出筛选结果')
g = (df['MRONJ分期'] >= 3).astype(int); n0, n1 = int((g == 0).sum()), int((g == 1).sum())
out = dict(workbook_sha256=hashlib.sha256(a.file.read_bytes()).hexdigest(), n=dict(nonsevere=n0, severe=n1))
dur = df['病程（月）']
q = lambda s: f"{s.median():g} ({s.quantile(.25):g}-{s.quantile(.75):g})"
out['disease_duration_months'] = dict(nonsevere=q(dur[g == 0]), severe=q(dur[g == 1]), missing=int(dur.isna().sum()),
                                      p_mannwhitney=float(mannwhitneyu(dur[g == 0], dur[g == 1], alternative='two-sided').pvalue))
def jaw(v):
    codes = {int(x) for x in str(v).replace('、', ',').split(',')}
    up, lo = codes & {1, 2, 5}, codes & {3, 4, 6}
    return 'Both jaws' if up and lo else ('Maxilla' if up else 'Mandible')
def cat(s, labels=None):
    ct = pd.crosstab(s, g); chi = chi2_contingency(ct.values, correction=False); exp = chi[3]   # D68: no continuity correction, as for the other rows of Table 1
    if ct.shape == (2, 2): test, p = ('fisher', fisher_exact(ct.values)[1]) if (exp < 5).any() else ('chi2', chi[1])
    else: test, p = (None, None) if (exp < 5).any() else ('chi2', chi[1])
    rows = {str(labels.get(k, k) if labels else k): dict(nonsevere=int(ct.loc[k, 0]), severe=int(ct.loc[k, 1]),
            pct_nonsevere=round(100 * ct.loc[k, 0] / n0, 1), pct_severe=round(100 * ct.loc[k, 1] / n1, 1)) for k in ct.index}
    return dict(rows=rows, test=test, p=None if p is None else float(p), min_expected=float(exp.min()), missing=int(s.isna().sum()))
out['site'] = cat(df['MRONJ部位（右上1左上2左下3右下4上前5下前6）'].map(jaw))
out['trigger'] = cat(df['诱发因素（拔牙或其他）（拔牙1脱落或松动2肿痛3流脓或骨暴露4其他5）'],
                     {1: 'Tooth extraction', 2: 'Tooth loss or loosening', 3: 'Swelling and pain', 4: 'Pus discharge or bone exposure', 5: 'Other'})
out['more_than_one_operation'] = cat((df['MRONJ手术次数'] > 1).map({False: 'One', True: 'More than one'}))
out['last_operation'] = cat(df['最后一次手术术式（刮治1切除2皮瓣3）'], {1: 'Curettage', 2: 'Resection', 3: 'Resection with flap reconstruction'})
a.output.parent.mkdir(parents=True, exist_ok=True)
a.output.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8'); print('written', a.output)
