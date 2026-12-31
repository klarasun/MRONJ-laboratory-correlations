"""DPN-MRONJ M0: cohort audit and fold-local preprocessing (no model fitting).
Run: python data.py --file "path/to/original.xlsx"
No previous scripts, mapping.json, or output files are required.
Only output: m0_summary.json (aggregate counts; no patient-level records).
Dependencies: numpy, pandas, openpyxl, scikit-learn.
"""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

SEED = 42
CONTEXT = ('age', 'sex', 'underlying_disease', 'drug_type')
GROUPS = ('inflammation', 'nutrition', 'hematopoiesis', 'coagulation', 'liver', 'renal_metabolic')
MISSING = {'', 'nan', 'none', 'null', 'na', 'n/a', '-', '--', '未查', '未测', '缺失', '无数据'}



WORKBOOK_NAME = 'De-identified clinical and laboratory dataset of surgically treated MRONJ patients.xlsx'

# Prespecified direction-1 laboratory mapping, carried over as a candidate
# mapping only. No old preprocessing estimates or results are reused.
LAB_SPECS = [
    ('WBC', '白细胞计数\n*109/L', 'inflammation', False),
    ('NEUT#', '中性粒细胞绝对数\n*109/L', 'inflammation', True),
    ('LYM%', '淋巴细胞百分数', 'inflammation', False),
    ('MONO%', '单核细胞百分数', 'inflammation', False),
    ('ALB', '白蛋白', 'nutrition', False),
    ('PA', '前白蛋白', 'nutrition', False),
    ('GLB', '球蛋白', 'nutrition', False),
    ('HGB', '血红蛋白g/L', 'hematopoiesis', False),
    ('RBC', '红细胞计数*1012/L', 'hematopoiesis', False),
    ('MCV', '平均红细胞体积 fL', 'hematopoiesis', False),
    ('RDW-CV', '红细胞体积分布宽度CV', 'hematopoiesis', True),
    ('PT', 'PT\n凝血酶原时间', 'coagulation', False),
    ('APTT', 'APTT\n活化部分凝血酶原时间', 'coagulation', False),
    ('FIB', '纤维蛋白原', 'coagulation', True),
    ('PLT', '血小板计数*109/L', 'coagulation', False),
    ('ALT', '丙氨酸氨基转移酶', 'liver', True),
    ('AST', '天门冬氨酸氨基转移酶', 'liver', True),
    ('GGT', 'γ-谷氨酰基转移酶', 'liver', True),
    ('TBIL', '总胆红素', 'liver', True),
    ('CREA', '血清肌酐', 'renal_metabolic', True),
    ('UREA', '尿素', 'renal_metabolic', True),
    ('UA', '血清尿酸', 'renal_metabolic', False),
    ('GLU', '葡萄糖', 'renal_metabolic', True),
]
CONTEXT_SPECS = {
    'age': {'column': '年龄', 'type': 'continuous'},
    'sex': {'column': '性别', 'type': 'categorical'},
    'underlying_disease': {'column': '用药原因（骨质疏松1乳腺癌2前列腺癌3肺癌4肾癌5多发性骨髓瘤6其他恶性疾病7）', 'type': 'categorical'},
    'drug_type': {'column': '药物类型（双膦酸盐1地舒单抗2两者均用3）', 'type': 'categorical'},
}


def builtin_mapping(workbook, sheet='导出筛选结果', confirm=False):
    return {'workbook': str(workbook), 'sheet': sheet, 'header': 0,
            'expected_n': 286, 'patient_id': None,
            'confirm_one_row_per_patient': bool(confirm),
            'exclude_excel_rows': [], 'missing_threshold': .30,
            'laboratory': {k: {'column': c, 'group': g, 'log1p': log} for k,c,g,log in LAB_SPECS},
            'covariates': CONTEXT_SPECS,
            'outcomes': {'stage': 'MRONJ分期'}}


def find_workbook():
    roots = [Path.cwd(), Path.cwd() / 'data', Path.cwd().parent / 'data',
             Path(__file__).resolve().parent, Path(__file__).resolve().parent.parent / 'data']
    found = { (r / WORKBOOK_NAME).resolve() for r in roots if (r / WORKBOOK_NAME).is_file() }
    if not found:
        found = {p.resolve() for r in roots if r.is_dir() for p in r.glob('*.xlsx') if not p.name.startswith('~$')}
    if len(found) != 1:
        raise ValueError('Cannot uniquely locate original Excel. Specify --file "path/to/workbook.xlsx".')
    return next(iter(found))


def clean_text(v):
    if pd.isna(v):
        return None
    s = unicodedata.normalize('NFKC', str(v)).strip()
    if s.lower() in MISSING:
        return None
    return s


def category(v):
    s = clean_text(v)
    if s is not None and re.fullmatch(r'[+-]?\d+(?:\.0+)?', s):
        s = str(int(float(s)))
    return s


def parse_stage(v):
    """Strict parsing: do not infer ambiguous stages (e.g. II-III)."""
    s = clean_text(v)
    if s is None:
        return None
    s = re.sub(r'\s+', '', s).upper()
    s = re.sub(r'^(?:MRONJ)?(?:STAGE|分期)?', '', s)
    s = re.sub(r'^(?:第)', '', s)
    s = re.sub(r'(?:STAGE|期|级)$', '', s)
    if s in {'0', '0.0', '零'}:
        return 0
    if s in {'1', '1.0', 'I', '一'}:
        return 1
    if s in {'2', '2.0', 'II', '二'}:
        return 2
    if s in {'3', '3.0', 'III', '三'}:
        return 3
    return None


def numeric(series):
    s = series.map(clean_text)
    a = pd.to_numeric(s, errors='coerce').astype(float)
    a = a.where(np.isfinite(a), np.nan)
    return a, int((s.notna() & a.isna()).sum())


def header_text(v):
    # Preserve Chinese labels, internal newlines and fullwidth characters.
    return str(v).replace('\r\n', '\n').replace('\r', '\n').strip()


def load_table(path, sheet, header=0):
    # Read header cells directly to reproduce the existing __dup2 convention.
    raw = pd.read_excel(path, sheet_name=sheet, header=None, dtype=object)
    counts, names = Counter(), []
    for j, v in enumerate(raw.iloc[header]):
        name = header_text(v) if pd.notna(v) else f'__unnamed_{j}'
        counts[name] += 1
        names.append(name if counts[name] == 1 else f'{name}__dup{counts[name]}')
    if len(names) != len(set(names)):
        raise ValueError('Duplicate column aliases after header normalization.')
    df = raw.iloc[header + 1:].copy()
    df.columns = names
    df.index = df.index + 1  # Excel row numbers (1-based), local only.
    return df.dropna(how='all')


@dataclass
class Cohort:
    X: pd.DataFrame  # transformed labs; NaN retained
    C: pd.DataFrame  # raw context; age numeric, categories strings or None
    y: np.ndarray
    stage: np.ndarray
    groups: dict
    audit: dict

    def subset(self, indices):
        return Cohort(self.X.iloc[indices].copy(), self.C.iloc[indices].copy(),
                      self.y[indices].copy(), self.stage[indices].copy(), self.groups, {})


def load_cohort(workbook=None, sheet='导出筛选结果', confirm_one_row_per_patient=False):
    p = Path(workbook) if workbook is not None else find_workbook()
    m = builtin_mapping(p, sheet, confirm_one_row_per_patient)
    df = load_table(p, m['sheet'], int(m.get('header', 0)))
    n_raw = len(df)
    if m.get('expected_n') is not None and n_raw != int(m['expected_n']):
        raise ValueError(f'Expected {m["expected_n"]} rows; found {n_raw}. Check workbook/sheet.')
    excluded = set(m.get('exclude_excel_rows', []))
    if not excluded.issubset(df.index):
        raise ValueError('Configured excluded Excel rows do not exist.')
    df = df.loc[~df.index.isin(excluded)].copy()
    labs = m['laboratory']
    covs = {k: m['covariates'][k] for k in CONTEXT}
    stage_col = header_text(m['outcomes']['stage'])
    refs = [header_text(s['column']) for s in labs.values()] + [header_text(s['column']) for s in covs.values()] + [stage_col]
    if len(refs) != len(set(refs)):
        raise ValueError('Laboratory/context/outcome columns overlap.')
    absent = set(refs) - set(df.columns)
    if absent:
        raise ValueError(f'Mapping columns absent: {sorted(absent)}')
    outcome_columns = {header_text(v) for v in m['outcomes'].values()}
    if set(refs[:-1]) & outcome_columns:
        raise ValueError('Predictor overlaps clinical outcome columns.')
    pid = m.get('patient_id')
    if pid:
        pid = header_text(pid)
        if pid not in df:
            raise ValueError('Patient identifier column absent.')
        ids = df[pid].map(category)
        if ids.isna().any() or ids.duplicated().any():
            raise ValueError('Missing/repeated patient ID: current M0 requires one row per patient.')
    if any(s['group'] not in GROUPS for s in labs.values()):
        raise ValueError('Unexpected physiological group.')
    raw_stage = df[stage_col].map(clean_text)
    stages = df[stage_col].map(parse_stage)
    include = stages.isin([1, 2, 3])
    X, C, bad, invalid_negative, raw_stats = {}, {}, {}, {}, {}
    for k, spec in labs.items():
        a, bad[k] = numeric(df.loc[include, header_text(spec['column'])])
        # Negative laboratory values are physically implausible for the mapped tests.
        invalid_negative[k] = int((a < 0).sum())
        a = a.mask(a < 0)
        obs = a.dropna()
        raw_stats[k] = {str(q): float(obs.quantile(q)) if len(obs) else None for q in [0, .25, .5, .75, 1]}
        X[k] = np.log1p(a) if spec.get('log1p', False) else a
    for k, spec in covs.items():
        s = df.loc[include, header_text(spec['column'])]
        if k == 'age':
            a, bad[k] = numeric(s)
            invalid_negative[k] = int((a < 0).sum())
            C[k] = a.where(a.between(0, 120))
            bad['age_outside_0_120'] = int((a.notna() & ~a.between(0, 120)).sum())
        else:
            C[k] = s.map(category)
    X = pd.DataFrame(X, index=df.index[include])
    C = pd.DataFrame(C, index=X.index)
    stage = stages.loc[include].to_numpy(dtype=int)
    y = (stage == 3).astype(int)
    groups = {k: spec['group'] for k, spec in labs.items()}
    duplicate_predictor_rows = int(pd.concat([X, C], axis=1).duplicated(keep=False).sum())
    audit = {
        'workbook_rows': n_raw, 'configured_exclusions': len(excluded),
        'patient_id_verified_from_column': bool(pid),
        'one_row_per_patient_confirmed_by_user': bool(m.get('confirm_one_row_per_patient', False)),
        'mapping_source': 'built-in prespecified candidate mapping; no historical result files used',
        'stage_raw_counts': {str(k): int(v) for k,v in raw_stage.fillna('<MISSING>').value_counts().items()},
        'stage_counts': {str(k): int((stages == k).sum()) for k in (0,1,2,3)},
        'excluded_stage0': int((stages == 0).sum()),
        'excluded_missing_or_unrecognized_stage': int(stages.isna().sum()),
        'unknown_stage_values': {str(k): int(v) for k,v in raw_stage[stages.isna()].fillna('<MISSING>').value_counts().items()},
        'n_eligible': len(y), 'binary_counts': {'0': int((y==0).sum()), '1': int((y==1).sum())},
        'n_labs': len(labs), 'lab_group_counts': dict(Counter(groups.values())),
        'duplicate_predictor_rows_flagged_not_deleted': duplicate_predictor_rows,
        'nonnumeric_counts': bad, 'negative_values_set_missing': invalid_negative,
        'lab_raw_quantiles': raw_stats,
        'context_counts': {k: {str(a): int(b) for a,b in C[k].fillna('<MISSING>').value_counts().items()} for k in CONTEXT if k!='age'},
        'context_missing_counts': {k: int(C[k].isna().sum()) for k in CONTEXT},
        'lab_missing_by_stage': {str(k): {j: int(v) for j,v in X.iloc[np.flatnonzero(stage==k)].isna().sum().items()} for k in (1,2,3)},
        'lab_missing_by_class': {}, 'complete_case_by_class': {}, 'pairwise_observed_by_class': {},
        'measurement_timing_verified': False,
        'notes': ['Only stage, prespecified labs and four clinical context variables are read into model data.',
                  'Laboratory timing and duplicate-header choice require clinical verification; this audit cannot infer them.',
                  'No automatic removal of near-collinear labs or extreme observed values.',
                  'Missing laboratory values are retained for network likelihood; median-filled array is for predictive baselines only.']
    }
    for k in (0,1):
        z = X.iloc[np.flatnonzero(y==k)]
        mask = z.notna().to_numpy(dtype=np.int64)
        pair = mask.T @ mask
        off = pair[np.triu_indices(len(labs),1)]
        audit['lab_missing_by_class'][str(k)] = {j:int(v) for j,v in z.isna().sum().items()}
        audit['complete_case_by_class'][str(k)] = int(z.notna().all(axis=1).sum())
        audit['pairwise_observed_by_class'][str(k)] = {'minimum': int(off.min()) if off.size else None, 'median': float(np.median(off)) if off.size else None}
    audit['duplicate_lab_header_checks'] = {}
    for key, spec in labs.items():
        col = header_text(spec['column'])
        for duplicate in (c for c in df.columns if c.startswith(col + '__dup')):
            a, _ = numeric(df[col]); b, _ = numeric(df[duplicate])
            both = a.notna() & b.notna()
            audit['duplicate_lab_header_checks'][duplicate] = {
                'feature': key, 'selected_column': col,
                'n_selected': int(a.count()), 'n_duplicate': int(b.count()),
                'n_overlap': int(both.sum()),
                'n_disagree': int((~np.isclose(a[both], b[both], rtol=1e-7, atol=1e-8)).sum())}
    return Cohort(X, C, y, stage, groups, audit)


@dataclass
class FoldData:
    X: np.ndarray             # standardized lab values, NaN retained
    mask: np.ndarray          # observed laboratory cells
    X_median: np.ndarray      # baseline-only train-median imputation
    C: np.ndarray             # encoded clinical context (no intercept)
    y: np.ndarray
    stage: np.ndarray
    feature_names: tuple
    feature_groups: tuple
    context_names: tuple
    unseen_context: dict


class FoldPreprocessor:
    """Fit ONLY on a training cohort; refit in every inner and outer fold."""
    def __init__(self, missing_threshold=.30):
        if not 0 <= missing_threshold < 1:
            raise ValueError('missing_threshold must be in [0, 1).')
        self.missing_threshold = missing_threshold
        self.fitted = False

    def fit(self, train: Cohort):
        self.fitted = False
        if set(np.unique(train.y)) != {0,1}:
            raise ValueError('Both binary classes required in training data.')
        self.dropped = {}
        keep = []
        for k in train.X:
            a = train.X[k]
            sd = a.std(ddof=0)
            if a.isna().mean() > self.missing_threshold:
                self.dropped[k] = 'training_missing_rate'
            elif not np.isfinite(sd) or sd < 1e-10:
                self.dropped[k] = 'training_zero_variance'
            elif any(a.iloc[np.flatnonzero(train.y==g)].count() < 2 for g in (0,1)):
                self.dropped[k] = 'insufficient_observations_in_training_class'
            else:
                keep.append(k)
        if not keep:
            raise ValueError('No eligible training laboratory features.')
        self.feature_names = tuple(keep)
        self.feature_groups = tuple(train.groups[k] for k in keep)
        z = train.X[keep]
        self.mean = z.mean().to_numpy(float)
        self.scale = z.std(ddof=0).to_numpy(float)
        self.median_z = (z.median().to_numpy(float)-self.mean)/self.scale
        age = train.C.age.to_numpy(float)
        finite = np.isfinite(age)
        self.age_median = float(np.median(age[finite])) if finite.any() else 0.0
        age_fill = np.where(finite, age, self.age_median)
        self.age_mean = float(age_fill.mean())
        self.age_sd = float(age_fill.std())
        self.age_active = self.age_sd > 1e-10
        self.age_indicator = bool(finite.any() and not finite.all())
        self.category_levels = {}
        names = ['age'] if self.age_active else []
        if self.age_indicator:
            names.append('age_missing')
        for k in CONTEXT[1:]:
            s = train.C[k].fillna('<MISSING>')
            counts = s.value_counts().to_dict()
            ordered = sorted(counts, key=lambda a:(-counts[a], str(a)))
            ref, levels = ordered[0], tuple(ordered[1:])
            self.category_levels[k] = (ref, levels)
            names += [f'{k}={v}' for v in levels]
        self.context_names = tuple(names)
        self.fitted = True
        return self

    def transform(self, cohort: Cohort):
        if not self.fitted:
            raise RuntimeError('Fit the preprocessor on training data first.')
        z = (cohort.X[list(self.feature_names)].to_numpy(float)-self.mean)/self.scale
        mask = np.isfinite(z)
        filled = np.where(mask,z,self.median_z)
        age = cohort.C.age.to_numpy(float)
        finite = np.isfinite(age)
        cols, unseen = [], {}
        if self.age_active:
            cols.append((np.where(finite,age,self.age_median)-self.age_mean)/self.age_sd)
        if self.age_indicator:
            cols.append((~finite).astype(float))
        for k,(ref,levels) in self.category_levels.items():
            s = cohort.C[k].fillna('<MISSING>')
            unseen[k] = int((~s.isin((ref,)+levels)).sum())
            # Unseen categories have no estimable training coefficient; use reference.
            if unseen[k]:
                warnings.warn(f'{k}: {unseen[k]} unseen values mapped to training reference.', RuntimeWarning)
            cols.extend((s==v).to_numpy(float) for v in levels)
        C = np.column_stack(cols) if cols else np.empty((len(z),0), dtype=float)
        return FoldData(z,mask,filled,C,cohort.y.copy(),cohort.stage.copy(),self.feature_names,self.feature_groups,self.context_names,unseen)


def stratified_splits(y, n_splits=5, seed=SEED):
    y = np.asarray(y)
    if set(np.unique(y)) != {0,1} or min(np.bincount(y.astype(int),minlength=2)) < n_splits:
        raise ValueError(f'Insufficient minority class for {n_splits}-fold stratified CV.')
    yield from StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(np.zeros(len(y)), y)


def audit_folds(cohort, threshold, seed):
    """Smoke-test outer and inner transformations; no prediction or tuning."""
    report = []
    for f,(tr,te) in enumerate(stratified_splits(cohort.y,5,seed),1):
        train, test = cohort.subset(tr), cohort.subset(te)
        prep = FoldPreprocessor(threshold).fit(train)
        a,b = prep.transform(train),prep.transform(test)
        assert set(tr).isdisjoint(te) and len(tr)+len(te)==len(cohort.y)
        assert a.feature_names==b.feature_names and a.context_names==b.context_names
        assert np.isfinite(a.X_median).all() and np.isfinite(b.X_median).all()
        assert np.array_equal(np.isnan(b.X), ~b.mask)
        assert np.isfinite(a.C).all() and np.isfinite(b.C).all()
        inner = []
        for it,iv in stratified_splits(train.y,3,seed+f):
            inner_train, inner_val = train.subset(it),train.subset(iv)
            ip = FoldPreprocessor(threshold).fit(inner_train)
            aa,bb = ip.transform(inner_train),ip.transform(inner_val)
            assert np.isfinite(aa.X_median).all() and np.isfinite(bb.X_median).all()
            assert aa.feature_names==bb.feature_names and aa.context_names==bb.context_names
            inner.append({'n_labs':len(aa.feature_names),'dropped':ip.dropped,'validation_unseen_context':bb.unseen_context})
        report.append({'fold':f, 'train_counts':np.bincount(train.y,minlength=2).tolist(),
                       'test_counts':np.bincount(test.y,minlength=2).tolist(),
                       'train_X_shape':list(a.X.shape),'test_X_shape':list(b.X.shape),
                       'context_dimension':a.C.shape[1], 'feature_names':list(a.feature_names),
                       'group_counts':dict(Counter(a.feature_groups)), 'dropped':prep.dropped,
                       'test_unseen_context':b.unseen_context, 'inner_smoke_tests':inner})
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--file',type=Path,default=None,help='Original Excel; autodetect if omitted')
    p.add_argument('--sheet',default='导出筛选结果')
    p.add_argument('--confirm-one-row-per-patient',action='store_true',help='Confirm each row represents a distinct patient; required for CV smoke test')
    p.add_argument('--output',type=Path,default=Path('m0_summary.json'))
    p.add_argument('--seed',type=int,default=SEED)
    p.add_argument('--missing-threshold',type=float,default=None)
    args=p.parse_args()
    threshold=float(.30 if args.missing_threshold is None else args.missing_threshold)
    if not 0<=threshold<1:
        p.error('--missing-threshold must be in [0,1).')
    cohort=load_cohort(args.file,args.sheet,args.confirm_one_row_per_patient)
    report=cohort.audit
    report['preprocessing']={'seed':args.seed,'missing_threshold':threshold,'outer_folds':5,'inner_folds':3,
                             'lab_standardization':'training observed mean and population SD',
                             'network_input':'NaN retained with observed mask', 'baseline_input':'training median imputation',
                             'covariates':'training age median/standardization; training reference categorical encoding'}
    try:
        if not args.confirm_one_row_per_patient:
            raise ValueError('Patient identity unavailable. Confirm one row per patient before CV using --confirm-one-row-per-patient. Aggregate audit is still saved.')
        report['fold_checks']=audit_folds(cohort,threshold,args.seed)
        report['status']='PASS_PREPROCESSING_SMOKE_TEST'
    except ValueError as e:
        report['status']='BLOCKED_CV_OR_PREPROCESSING'
        report['blocker']=str(e)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print('Eligible:',len(cohort.y),'| Stage:',report['stage_counts'],'| Binary:',report['binary_counts'])
    print('Labs:',report['n_labs'],'| Complete cases:',report['complete_case_by_class'])
    print(report['status'],'| Summary:',args.output.resolve())
    if 'blocker' in report:
        print(report['blocker'])
        raise SystemExit(2)


if __name__=='__main__':
    main()
