"""Permutation-calibrated P values (D64): global test, and Westfall-Young step-down maxT within the 15 cross-domain
groups and within the 253 pairs. P = (1 + count)/(1 + number of permutations).

Usage: python stepdown.py --indir OUT --output calibration.json [--reference REF.json]   (reads perm_observed.json and perm_stats_c*.json)
"""
import argparse, glob, json
from pathlib import Path
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('--indir', type=Path, required=True); ap.add_argument('--output', type=Path, required=True)
ap.add_argument('--reference', type=Path, help='reference calibration JSON to compare with (reference/internal_results/review_checks_20261224/calibration_D64_full.json)')
a = ap.parse_args()
if a.output.exists(): ap.error('Output exists; never overwrite')
obs = json.loads((a.indir / 'perm_observed.json').read_text())
P = []
for f in sorted(glob.glob(str(a.indir / 'perm_stats_c*.json'))): P += json.loads(Path(f).read_text())
keys = {(p['chunk'], p['i']) for p in P}; assert len(keys) == len(P), 'duplicate permutations'
def stepdown(obs_d, perm_list):
    ks = sorted(obs_d, key=lambda k: -obs_d[k]); S = np.array([obs_d[k] for k in ks]); M = np.array([[p[k] for k in ks] for p in perm_list])
    tail = np.maximum.accumulate(M[:, ::-1], axis=1)[:, ::-1]
    return dict(zip(ks, np.maximum.accumulate((1 + (tail >= S).sum(axis=0)) / (1 + len(perm_list))).tolist()))
B = len(P); pairs = stepdown(obs['e'], [p['e'] for p in P])
res = dict(B=B, global_p=(1 + sum(p['g'] >= obs['g'] for p in P)) / (1 + B), domains=stepdown(obs['m'], [p['m'] for p in P]),
           pairs={k: v for k, v in sorted(pairs.items(), key=lambda kv: kv[1])[:20]})
a.output.write_text(json.dumps(res, indent=1)); print('permutations', B, '| global P', round(res['global_p'], 4), '->', a.output)
if a.reference:
    ref = json.loads(a.reference.read_text())
    diffs = [abs(res['global_p'] - ref['global_p'])] + [abs(res['domains'][k] - ref['domains'][k]) for k in ref['domains']] + \
            [abs(res['pairs'][k] - ref['pairs'][k]) for k in ref['pairs'] if k in res['pairs']]
    same = res['B'] == ref.get('B', res['B']) and max(diffs) == 0 and set(ref['pairs']) == set(res['pairs'])
    print('comparison with reference:', 'IDENTICAL' if same else f'DIFFERENT (max |P difference| = {max(diffs):.4g})')
