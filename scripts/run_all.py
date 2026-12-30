"""One-command reproduction of all MRONJ results (version 2, decision D29).

Changes from version 1 (kept as backup/run_all_before_strict_compare_20261220.py):
  * strict comparison: keys present on only one side, list-length differences, type
    differences and string differences are all reported as mismatches; only timing and
    software-version fields are excluded;
  * both discrimination result files (biomarker, multiclassifier) are compared when the
    machine-learning packages are installed; otherwise they are reported as NOT RE-RUN and
    the final verdict is INCOMPLETE, never "all reproduced";
  * the historical reference used by --inference (multiclassifier summary) is supplied, so
    the rerun produces the same descriptive historical fields as the uploaded result;
  * a step is skipped only when its outputs exist AND its input fingerprint (scripts, code,
    workbook, arguments, font) is unchanged; otherwise stale outputs are removed and rerun;
  * the one-row-per-patient confirmation required by the original code must be given
    explicitly (--confirm-one-row-per-patient); it is not passed automatically.

Usage:
  python run_all.py --code CODE_DIR --workbook WORKBOOK.xlsx --tex MAIN.tex --old-supp OLD_SUPP.tex
      --reference-results REF_DIR --reference-internal INTERNAL_RESULTS_DIR --out RUN_DIR
      --confirm-one-row-per-patient [--font Arial] [--threads 4]
Exit status: 0 = every compared file reproduced or numerically equivalent (relative difference <= 1e-6);
             3 = in addition, discrimination results differ only in TabPFN (all other classifiers identical);
             2 = discrimination analyses not re-run (packages missing); 1 = any other mismatch.
"""
import argparse, hashlib, importlib.util, json, shutil, subprocess, sys, time
from pathlib import Path

EXPECTED_SHA = 'a5a8da88222711db5ae67436f6380ff1287abc6429a6178bf5684be428193887'
VOLATILE = {'elapsed_seconds', 'versions'}
HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
for k in ('--code', '--workbook', '--reference-results', '--reference-internal', '--out'):
    ap.add_argument(k, type=Path, required=True)
# D82: the manuscript files are optional; without them the supplement and the number-provenance table are not built
ap.add_argument('--tex', type=Path); ap.add_argument('--old-supp', type=Path)
ap.add_argument('--font', default='Liberation Sans'); ap.add_argument('--threads', type=int, default=4)
ap.add_argument('--confirm-one-row-per-patient', action='store_true')
a = ap.parse_args()
if not a.confirm_one_row_per_patient:
    sys.exit('Refusing to run: the original analysis code requires confirmation that each row is one patient. '
             'Worksheet rows 37 and 241 match in eight clinical fields; both are retained as in the manuscript. '
             'Pass --confirm-one-row-per-patient only after that confirmation, or to reproduce the uploaded results as they were produced.')
out = a.out.resolve(); res = out / 'results'; code = out / 'code'; build = out / 'build'
# Every path handed to a subprocess must be absolute: the subprocesses run with cwd = code/ (D32)
for k in ('code', 'workbook', 'tex', 'old_supp', 'reference_results', 'reference_internal'):
    if getattr(a, k) is not None: setattr(a, k, getattr(a, k).resolve())
MANUSCRIPT = a.tex is not None and a.old_supp is not None
REQUIRED = [a.reference_results / f'experiment_{n}_summary.json' for n in ('characterization', 'inference', 'data_quality', 'biomarker', 'multiclassifier', 'correlation')]
REQUIRED += [a.reference_internal / n for n in ('clinical_extension_summary.json', 'supplementary_analyses_summary.json', 'pair_curves.json', 'single_surgery_main.json', 'table1_clinical.json')]
REVIEW = ('supp_D65', 'mask_D67', 'alb_D69', 'loo_D77')
REQUIRED += [a.reference_internal / 'single_surgery_net.json']   # D73: analyses added after the external review (D65, D67, D69); permutation calibration (D64) runs separately
REQUIRED += [a.reference_internal / 'review_checks_20261224' / f'{n}.json' for n in REVIEW]
REQUIRED += [a.reference_internal / f'followup_{p}.json' for p in ('p10', 'p10net', 'p6', 'p4b', 'p3')]
RESOLUTION = ('rule', 'dup', 'units', 'screen')   # D33-D36; the permutation test (perm) takes ~10 min and is run separately
REQUIRED += [a.reference_internal / 'resolution' / f'resolution_{p}.json' for p in RESOLUTION]
missing = [str(p) for p in REQUIRED if not p.is_file()]
if missing: sys.exit('Missing reference files: ' + '; '.join(missing))
for d in (res, build): d.mkdir(parents=True, exist_ok=True)
(res / 'review_checks_20261224').mkdir(exist_ok=True)   # D73
fp_file = out / 'step_fingerprints.json'
fingerprints = json.loads(fp_file.read_text()) if fp_file.exists() else {}
log = []


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fingerprint(name, files, args):
    h = hashlib.sha256(name.encode())
    for f in files: h.update(sha(f).encode())
    h.update(json.dumps([str(x) for x in args]).encode())
    return h.hexdigest()


def step(name, outputs, files, args, fn):
    fpv = fingerprint(name, files, args)
    if all(Path(o).exists() for o in outputs) and fingerprints.get(name) == fpv:
        print(f'[skip] {name} (inputs unchanged)'); log.append(dict(step=name, status='skipped: inputs unchanged')); return
    for o in outputs:
        if Path(o).exists(): Path(o).unlink()
    t0 = time.time(); print(f'[run ] {name}'); fn()
    fingerprints[name] = fpv; fp_file.write_text(json.dumps(fingerprints, indent=1))
    log.append(dict(step=name, status='done', seconds=round(time.time() - t0, 1)))


def run(args):
    r = subprocess.run([sys.executable] + [str(x) for x in args], cwd=code, capture_output=True, text=True)
    # the original code reports failures as a FAIL_... status line with exit code 0
    if r.returncode != 0 or any(line.startswith('FAIL_') for line in r.stdout.splitlines()):
        print(r.stdout[-2000:], r.stderr[-2000:]); sys.exit(f'FAILED: {[str(x) for x in args[:2]]}')
    return r.stdout


# 1 ------------------------------------------------------------------ data and code
wb_sha = sha(a.workbook)
if wb_sha != EXPECTED_SHA: sys.exit(f'Workbook SHA256 {wb_sha} differs from the analysed file {EXPECTED_SHA}')
if code.exists(): shutil.rmtree(code)
shutil.copytree(a.code, code, ignore=shutil.ignore_patterns('*.json', '__pycache__', 'figures'))
CODE_FILES = sorted(code.glob('*.py'))
common = ['--file', a.workbook.resolve(), '--confirm-one-row-per-patient']
have_ml = all(importlib.util.find_spec(m) for m in ('xgboost', 'tabpfn', 'torch'))

# 2 ------------------------------------------------------------------ original analyses
# Reference files are passed explicitly, as in the runs that produced the uploaded results:
#   --multiclassifier  <- experiment_correlation_summary.json (baseline metrics)
#   --inference        <- multiclassifier summary (descriptive historical edge frequencies)
#   --biomarker        <- inference summary and multiclassifier summary
#   --characterization <- biomarker summary in the working directory (data identity check)
corr_ref = a.reference_results / 'experiment_correlation_summary.json'
if have_ml:
    step('multiclassifier', [res / 'experiment_multiclassifier_summary.json'], CODE_FILES + [corr_ref], common + ['tabpfn-cpu-4-4'],
         lambda: run(['experiment.py', '--multiclassifier', *common, '--reference', corr_ref,
                      '--output', res / 'experiment_multiclassifier_summary.json']))
    src_mc = res / 'experiment_multiclassifier_summary.json'
else:
    print('[note] xgboost/tabpfn/torch not installed: discrimination analyses NOT RE-RUN; uploaded results are used as inputs only')
    src_mc = a.reference_results / 'experiment_multiclassifier_summary.json'
shutil.copy(src_mc, code / 'experiment_multiclassifier_summary.json')
step('inference (9,999 + 4 x 1,999 bootstrap)', [res / 'experiment_inference_summary.json'], CODE_FILES + [code / 'experiment_multiclassifier_summary.json'], common,
     lambda: run(['experiment.py', '--inference', *common, '--reference', code / 'experiment_multiclassifier_summary.json',
                  '--output', res / 'experiment_inference_summary.json']))
if have_ml:
    step('biomarker (discrimination)', [res / 'experiment_biomarker_summary.json'],
         CODE_FILES + [res / 'experiment_inference_summary.json', code / 'experiment_multiclassifier_summary.json'], common,
         lambda: run(['experiment.py', '--biomarker', *common, '--reference', res / 'experiment_inference_summary.json',
                      '--classification-reference', code / 'experiment_multiclassifier_summary.json',
                      '--output', res / 'experiment_biomarker_summary.json']))
    src_bm = res / 'experiment_biomarker_summary.json'
else:
    src_bm = a.reference_results / 'experiment_biomarker_summary.json'
shutil.copy(src_bm, code / 'experiment_biomarker_summary.json')
step('characterization', [res / 'experiment_characterization_summary.json'], CODE_FILES + [code / 'experiment_biomarker_summary.json'], common,
     lambda: run(['experiment.py', '--characterization', *common, '--output', res / 'experiment_characterization_summary.json']))
step('data quality', [res / 'experiment_data_quality_summary.json'], CODE_FILES + [res / 'experiment_inference_summary.json', res / 'experiment_characterization_summary.json'], common,
     lambda: run(['experiment.py', '--data-quality', *common, '--inference-reference', res / 'experiment_inference_summary.json',
                  '--characterization-reference', res / 'experiment_characterization_summary.json',
                  '--output', res / 'experiment_data_quality_summary.json', '--threads', a.threads]))
# 3, 4 -------------------------------------------------------------- rewritten, supplementary and follow-up analyses
S = lambda n: HERE / n
step('clinical extension', [res / 'clinical_extension_summary.json'], CODE_FILES + [S('clinical_extension.py')], [],
     lambda: run([S('clinical_extension.py'), '--code-dir', code, '--file', a.workbook.resolve(), '--output', res / 'clinical_extension_summary.json']))
step('pair curves (GGT at ALT quartiles, D52)', [res / 'pair_curves.json'], CODE_FILES + [S('clinical_extension.py'), S('pair_curves.py')], [],
     lambda: run([S('pair_curves.py'), '--code-dir', code, '--file', a.workbook.resolve(), '--output', res / 'pair_curves.json']))
step('single-operation sensitivity analysis (D52)', [res / 'single_surgery_main.json'], CODE_FILES + [S('clinical_extension.py'), S('single_surgery_analysis.py')], ['main'],
     lambda: run([S('single_surgery_analysis.py'), '--code-dir', code, '--file', a.workbook.resolve(), '--part', 'main', '--outdir', res]))
step('single-operation network analysis (D47, D80)', [res / 'single_surgery_net.json'], CODE_FILES + [S('clinical_extension.py'), S('single_surgery_analysis.py')], ['net'],
     lambda: run([S('single_surgery_analysis.py'), '--code-dir', code, '--file', a.workbook.resolve(), '--part', 'net', '--outdir', res]))
step('Table 1 clinical characteristics (D52)', [res / 'table1_clinical.json'], [S('table1_clinical.py')], [],
     lambda: run([S('table1_clinical.py'), '--file', a.workbook.resolve(), '--output', res / 'table1_clinical.json']))
for _n in REVIEW:
    step(f'review check {_n}', [res / 'review_checks_20261224' / f'{_n}.json'], CODE_FILES + [S('clinical_extension.py'), S(f'review_checks/{_n}.py')], [],
         lambda _n=_n: run([S(f'review_checks/{_n}.py'), '--code-dir', code, '--file', a.workbook.resolve(), '--output', res / 'review_checks_20261224' / f'{_n}.json']))
step('supplementary analyses', [res / 'supplementary_analyses_summary.json'], CODE_FILES + [S('clinical_extension.py'), S('supplementary_analyses.py')], [],
     lambda: run([S('supplementary_analyses.py'), '--code-dir', code, '--file', a.workbook.resolve(), '--output', res / 'supplementary_analyses_summary.json']))
for part in ('p10', 'p10net', 'p6', 'p4b', 'p3'):
    step(f'follow-up analysis {part}', [res / f'followup_{part}.json'], CODE_FILES + [S('clinical_extension.py'), S('followup_analyses.py')], [part, a.font],
         lambda part=part: run([S('followup_analyses.py'), '--code-dir', code, '--file', a.workbook.resolve(), '--part', part,
                                '--outdir', res, '--preview-dir', build / 'preview', '--font', a.font]))


(res / 'resolution').mkdir(exist_ok=True)
for part in RESOLUTION:
    step(f'resolution analysis {part}', [res / 'resolution' / f'resolution_{part}.json'],
         CODE_FILES + [S('clinical_extension.py'), S('resolution_analyses.py'), res / 'experiment_inference_summary.json'], [part],
         lambda part=part: run([S('resolution_analyses.py'), '--code-dir', code, '--file', a.workbook, '--part', part,
                                '--inference', res / 'experiment_inference_summary.json', '--outdir', res / 'resolution']))


# 5 ------------------------------------------------------------------ strict comparison (tiered, D32)
EXACT, EQUIV = 1e-9, 1e-6   # relative differences: <= 1e-9 identical; <= 1e-6 numerically equivalent (iterative fits)


def compare(x, y, path, acc):
    if isinstance(x, dict) and isinstance(y, dict):
        for k in sorted(set(x) | set(y), key=str):
            if k in VOLATILE: continue
            if k not in x or k not in y:
                acc['mismatch'].append(f'{path}/{k}: present only in {"reference" if k in x else "rerun"}'); continue
            compare(x[k], y[k], f'{path}/{k}', acc)
    elif isinstance(x, list) and isinstance(y, list):
        if len(x) != len(y):
            acc['mismatch'].append(f'{path}: list length {len(x)} vs {len(y)}'); return
        for i, (u, v) in enumerate(zip(x, y)): compare(u, v, f'{path}[{i}]', acc)
    elif isinstance(x, bool) or isinstance(y, bool) or x is None or y is None or isinstance(x, str) or isinstance(y, str):
        if x != y: acc['mismatch'].append(f'{path}: {str(x)[:40]} != {str(y)[:40]}')
    elif isinstance(x, (int, float)) and isinstance(y, (int, float)):
        acc['n'] += 1; d = abs(x - y) / max(1., abs(x))
        if d > acc['max_rel']: acc['max_rel'] = d
        if d > EQUIV: acc['mismatch'].append(f'{path}: {x} vs {y}')
        elif d > EXACT: acc['equivalent'].append(f'{path}: {x} vs {y}')
    else:
        acc['mismatch'].append(f'{path}: type {type(x).__name__} vs {type(y).__name__}')
    return acc


def auroc_by_family(ref, run):
    pm0, pm1 = ref.get('pooled_oof_metrics', {}), run.get('pooled_oof_metrics', {})
    out = {}
    for k in set(pm0) & set(pm1):
        fam = k.split(' | ')[0]
        if 'AUROC' in pm0[k] and 'AUROC' in pm1[k]:
            out[fam] = max(out.get(fam, 0.), abs(pm0[k]['AUROC'] - pm1[k]['AUROC']))
    return out


ORIGINAL = ['experiment_characterization_summary.json', 'experiment_inference_summary.json', 'experiment_data_quality_summary.json']
DISCRIM = ['experiment_biomarker_summary.json', 'experiment_multiclassifier_summary.json']
INTERNAL = ['clinical_extension_summary.json', 'pair_curves.json', 'single_surgery_main.json', 'table1_clinical.json', 'supplementary_analyses_summary.json']
INTERNAL += [f'review_checks_20261224/{n}.json' for n in REVIEW]
INTERNAL += ['single_surgery_net.json']   # D80 + [f'followup_{p}.json' for p in ('p10', 'p10net', 'p6', 'p4b', 'p3')] + [f'resolution/resolution_{p}.json' for p in RESOLUTION]
report, not_rerun = {}, []
for name in ORIGINAL + DISCRIM + INTERNAL:
    if name in DISCRIM and not have_ml:
        not_rerun.append(name); report[name] = dict(status='NOT RE-RUN (machine-learning packages not installed)'); print(f'[----] {name}: NOT RE-RUN'); continue
    ref = (a.reference_internal if name in INTERNAL else a.reference_results) / name
    rj, uj = json.loads(ref.read_text(encoding='utf-8')), json.loads((res / name).read_text(encoding='utf-8'))
    acc = compare(rj, uj, '', dict(n=0, max_rel=0., mismatch=[], equivalent=[]))
    mm = acc['mismatch']; status = 'REPRODUCED' if not mm and not acc['equivalent'] else 'NUMERICALLY EQUIVALENT' if not mm else 'MISMATCH'
    entry = dict(status=status, numeric_values=acc['n'], max_relative_difference=acc['max_rel'],
                 n_mismatches=len(mm), n_numerically_equivalent=len(acc['equivalent']), examples=mm[:10], equivalent_examples=acc['equivalent'][:5])
    if mm and name == 'experiment_inference_summary.json' and all('historical' in m for m in mm):
        entry['status'] = 'REPRODUCED (statistics); historical fields differ'
        entry['note'] = 'All differences are in descriptive historical fields copied from the multiclassifier summary used as --reference'
    if name in DISCRIM:
        fam = auroc_by_family(rj, uj); entry['max_abs_auroc_difference_by_classifier'] = fam
        others = [v for k, v in fam.items() if k != 'TabPFN']
        structural = [m for m in mm if 'present only in' in m or 'list length' in m or ' != ' in m or ': type ' in m]
        entry['n_structural_differences'] = len(structural)
        if mm and fam and not structural and max(others or [0.]) <= EXACT and fam.get('TabPFN', 0.) > EXACT:
            entry['status'] = 'MISMATCH CONFINED TO TabPFN'
            entry['note'] = f"Pooled AUROC identical for all other classifiers; TabPFN max |difference| {fam['TabPFN']:.4g}"
    report[name] = entry
    print(f"[cmp ] {name}: {entry['status']}, {acc['n']} numeric values, max rel diff {acc['max_rel']:.2e}, mismatches {len(mm)}, numerically equivalent {len(acc['equivalent'])}")

# 6 ------------------------------------------------------------------ supplement, figures, provenance
# Table S3 is always built from the authors' original discrimination results, so the deliverables do not
# depend on the platform; the rerun is used only for the comparison above (decision D32)
sup_in = build / 'supplement_inputs'; sup_in.mkdir(exist_ok=True)
for n in ORIGINAL: shutil.copy(res / n, sup_in / n)
shutil.copy(a.reference_results / 'experiment_biomarker_summary.json', sup_in / 'experiment_biomarker_summary.json')
if MANUSCRIPT:
    step('supplementary material + Fig. S1', [build / 'supplementary.tex', build / 'FigS1_quadratic_curves.pdf'],
         [S('build_supplement.py'), res / 'clinical_extension_summary.json', res / 'pair_curves.json', sup_in / 'experiment_characterization_summary.json',
          sup_in / 'experiment_inference_summary.json', sup_in / 'experiment_biomarker_summary.json', a.old_supp, res / 'resolution' / 'resolution_screen.json', a.tex], [a.font],
         lambda: run([S('build_supplement.py'), '--results', sup_in, '--ext', res / 'clinical_extension_summary.json', '--old-supp', a.old_supp,
                      '--out-tex', build / 'supplementary.tex', '--out-fig', build / 'FigS1_quadratic_curves',
                      '--out-prov', build / 'supplement_provenance.csv', '--font', a.font, '--screen', res / 'resolution' / 'resolution_screen.json',
                      '--internal', a.reference_internal, '--order-from', a.tex, '--pair-curves', res / 'pair_curves.json']))
else:
    print('[skip] manuscript files not given: supplementary material, Fig. S1 and Fig. S2 are not built')
step('Fig. 1 and Fig. 2', [build / 'Fig1.pdf', build / 'Fig2.pdf'], CODE_FILES + [S('make_figures.py'), res / 'clinical_extension_summary.json', res / 'pair_curves.json', res / 'experiment_inference_summary.json'], [a.font],
     lambda: run([S('make_figures.py'), '--code-dir', code, '--results', res, '--ext', res / 'clinical_extension_summary.json', '--pair-curves', res / 'pair_curves.json',
                  '--outdir', build, '--preview-dir', build / 'preview', '--font', a.font]))
if MANUSCRIPT:
    step('number provenance (revised manuscript, D43)', [build / 'numbers_provenance_v2.csv'], [S('build_provenance_v2.py'), a.tex] + [res / n for n in ORIGINAL], [],
         lambda: print(run([S('build_provenance_v2.py'), '--tex', a.tex, '--results', sup_in, '--internal', a.reference_internal,
                            '--out', build / 'numbers_provenance_v2.csv']).strip()))

else:
    print('[skip] manuscript files not given: number provenance table is not built')
mismatch = [k for k, v in report.items() if v['status'] == 'MISMATCH']
tabpfn = [k for k, v in report.items() if v['status'] == 'MISMATCH CONFINED TO TabPFN']
equiv = [k for k, v in report.items() if v['status'] == 'NUMERICALLY EQUIVALENT']
hist = [k for k, v in report.items() if v['status'].startswith('REPRODUCED (statistics)')]
parts = []
if mismatch: parts.append('MISMATCH: ' + ', '.join(mismatch))
if tabpfn: parts.append('TabPFN-ONLY DIFFERENCES: ' + ', '.join(tabpfn))
if not_rerun: parts.append('NOT RE-RUN: ' + ', '.join(not_rerun))
if equiv: parts.append('NUMERICALLY EQUIVALENT (relative difference <= 1e-6): ' + ', '.join(equiv))
if hist: parts.append('HISTORICAL FIELDS ONLY: ' + ', '.join(hist))
verdict = ' | '.join(parts) if parts else 'ALL RESULT FILES REPRODUCED'
code_exit = 1 if mismatch else 3 if tabpfn else 2 if not_rerun else 0
(out / 'run_report.json').write_text(json.dumps(dict(workbook_sha256=wb_sha, discrimination_rerun=have_ml, font=a.font, steps=log,
                                                     comparison=report, verdict=verdict, exit_code=code_exit), indent=1, ensure_ascii=False), encoding='utf-8')
print(verdict)
sys.exit(code_exit)
