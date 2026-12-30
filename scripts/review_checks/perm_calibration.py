"""Permutation calibration of the differential correlation analysis (D64), runnable on any computer.

Severity labels are permuted with the seeds of resolution_analyses.py (chunks 0-2: 70, 75 and 75 permutations)
and chunks 3-12 (78 permutations each), 1,000 permutations in total. Each permutation repeats the differential
correlation analysis with 999 bootstrap replicates; the global statistic, the 15 cross-domain statistics and the
253 standardized pair statistics |d|/SE are saved. Run the chunks in any order, then run stepdown.py.

Usage:
  python perm_calibration.py --code-dir CODE --file WORKBOOK --outdir OUT --observed
  python perm_calibration.py --code-dir CODE --file WORKBOOK --outdir OUT --chunks 0 12
Runtime: about 2-3 s per permutation (about 35-50 min for all 13 chunks on one core).
"""
import argparse, dataclasses, json, sys, time
from pathlib import Path
import numpy as np
SIZES = {0: 70, 1: 75, 2: 75, **{c: 78 for c in range(3, 13)}}
ap = argparse.ArgumentParser()
ap.add_argument('--code-dir', type=Path, required=True); ap.add_argument('--file', type=Path, required=True)
ap.add_argument('--outdir', type=Path, required=True); ap.add_argument('--observed', action='store_true')
ap.add_argument('--chunks', type=int, nargs=2, metavar=('FIRST', 'LAST'))
ap.add_argument('--limit', type=int, help='only the first N permutations of each chunk (for testing)')
a = ap.parse_args()
sys.path.insert(0, str(a.code_dir.resolve())); sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import data, experiment as ex, clinical_extension as ce
ce.setup(a.code_dir)
cohort, raw, _ = ce.build(a.file)
a.outdir.mkdir(parents=True, exist_ok=True)
def stats(di):
    return dict(g=di['global_test']['statistic'],
                m={'-'.join(sorted(m['systems'])): m['statistic'] for m in di['modules']},
                e={'-'.join(e['edge']): abs(e['difference']) / e['bootstrap_se'] for e in di['edges']})
if a.observed:
    out = a.outdir / 'perm_observed.json'
    if out.exists(): ap.error(f'{out} exists; never overwrite')
    out.write_text(json.dumps(stats(ex.di_analyze(cohort, 'Pearson', 999, data.SEED + 17001)))); print('written', out)
if a.chunks:
    for chunk in range(a.chunks[0], a.chunks[1] + 1):
        n = SIZES[chunk] if a.limit is None else min(a.limit, SIZES[chunk])
        out = a.outdir / f'perm_stats_c{chunk:02d}.json' if a.limit is None else a.outdir / f'perm_stats_c{chunk:02d}_first{n}.json'
        if out.exists(): print('skip existing', out); continue
        rng = np.random.default_rng(20261221 + chunk); res = []; t0 = time.time()
        for i in range(n):
            y = rng.permutation(cohort.y)
            c = dataclasses.replace(cohort, y=y, stage=np.where(y == 1, 3, 2), audit={})
            di = ex.di_analyze(c, 'Pearson', 999, data.SEED + 17001 + 1000 * chunk + i)
            s = stats(di); s.update(chunk=chunk, i=i, global_p=di['global_test']['p']); res.append(s)
        out.write_text(json.dumps(res)); print(f'chunk {chunk}: {n} permutations, {time.time() - t0:.0f} s ->', out)
