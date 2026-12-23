"""Read the projection test (run_periods.py --axes --tag v1, job 3836807): one row per net and planted router.
Agents: ABC's P(back, directly) and P(on, directly) after the fourth reward, intact and with the period axis set
(kept, outside the planes, inside) to the other period's level, its own, and anti; 5 matched axes set to the other
period's; the context swap's mirror. AB's P(other goal, directly) and P(stall). Observers: ABC's P(back) and P(on),
AB's P(on), from the next-reward head right after the fourth reward. A switch: other - own >= 0.41 (half the planted
routers' +0.82), |anti - own| < 0.1, and beyond every matched axis.
Usage: python sbatch/read_axes_v1.py [out.json]"""
import json, sys
from pathlib import Path
import numpy as np

R = Path('/ceph/behrens/adam_harris/Taskspace_abstraction_RNNs/data/results')
HALF = 0.41


def row(f):
    z = dict(np.load(f, allow_pickle=True))
    watcher = 'axes_intact_accuracy' in z
    back, on = (0, 1) if watcher else (1, 2)                # columns: observers P back, P on; agents back / on directly
    g = lambda k, P, c: float(z[f'axes_{k}_rule'][P][c]) if f'axes_{k}_rule' in z else np.nan
    out = {'watcher': watcher, 'share_outside': float(z['share_outside']),
           'n': [int(z['axes_intact_rule'][0][-1]), int(z['axes_intact_rule'][1][-1])]}
    for k in ['intact'] + [f'{a}_{m}' for a in ('kept', 'outside', 'inside') for m in ('other', 'own', 'anti')] + ['kept_flip']:
        out[k] = [g(k, 1, back), g(k, 1, on), g(k, 0, on)]       # ABC back, ABC on, AB on (= back in AB)
        if not watcher:
            out[k].append(g(k, 0, 3))                             # AB stall
    matched = [g(f'matched{j}_other', 1, back) for j in range(5)]
    out['matched_other_abc_back'] = matched
    verdict = {}
    for a in ('kept', 'outside'):
        rise = out[f'{a}_other'][0] - out[f'{a}_own'][0]
        anti = abs(out[f'{a}_anti'][0] - out[f'{a}_own'][0])
        beyond = out[f'{a}_other'][0] > np.nanmax(matched)
        verdict[a] = {'rise': round(rise, 3), 'anti-own': round(anti, 3), 'beyond matched': bool(beyond),
                      'switch': bool(rise >= HALF and anti < 0.1 and beyond)}
    out['verdict'] = verdict
    if not watcher:
        out['known_intact'] = np.round(z['axes_intact_known'], 3).tolist()
        out['known_kept_other'] = np.round(z['axes_kept_other_known'], 3).tolist()
    return out


rows = {f.name[len('periods_axes_'):-len('_v1.npz')]: row(f) for f in sorted(R.glob('periods_axes_*_v1.npz'))}
f2 = lambda v: ' — ' if v is None or np.isnan(v) else f'{v:.2f}'
print(f"{'net':40s} out | ABC back: intact own other anti | outside: own other anti | inside other | matched max | flip || AB on: intact other | switch kept/outside")
for name, r in rows.items():
    k = lambda key, i=0: f2(r[key][i])
    print(f"{name:40s} {r['share_outside']:.2f} | {k('intact')} {k('kept_own')} {k('kept_other')} {k('kept_anti')} | "
          f"{k('outside_own')} {k('outside_other')} {k('outside_anti')} | {k('inside_other')} | {f2(np.nanmax(r['matched_other_abc_back']))} | "
          f"{k('kept_flip')} || {k('intact', 2)} {k('kept_other', 2)} | {r['verdict']['kept']['switch']}/{r['verdict']['outside']['switch']}")
if len(sys.argv) > 1:
    json.dump(rows, open(sys.argv[1], 'w'), indent=1)
