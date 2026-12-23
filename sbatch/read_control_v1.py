"""Read the control stage (run_periods.py --control --tag v1, job 3836954): one row per net and planted router.
    units     candidate control units (tuned, steady, goal gain < 0.01); median goal gain trained / twin; the top 5%
              of units' share of the squared period coefficients, trained / twin / a random direction
    lasting   the period decoded once the inputs and contents are out (balanced accuracy), whole and outside the
              planes, trained / twin
    course    the whole axis around t*, ABC at offsets -1, +1, +10, +30 (0 = AB's level from reward 3, 1 = ABC's)
    flows     at ABC's reward steps, now<-next and now<-next+1, recorded and with the whole axis set to AB's level;
              the switch fraction of now<-next toward AB's recorded value
    swaps     ABC's P(back, directly) after the fourth reward: intact, the 10 of largest |beta| set to AB's mean,
              own, anti; the candidates' the same
    chain     ABC's decoders on AB's held-out steps, legs 6-11, mean over thirds: next+1 reading AB's goal just
              reached (AB's next), now reading AB's now; trained / twin
Usage: python sbatch/read_control_v1.py [out.json]"""
import json, sys
from pathlib import Path
import numpy as np

R = Path('/ceph/behrens/adam_harris/Taskspace_abstraction_RNNs/data/results')
f2 = lambda v: ' — ' if v is None or (isinstance(v, float) and np.isnan(v)) else f'{v:.2f}'


def row(f):
    z = dict(np.load(f, allow_pickle=True))
    out = {'candidates': int(len(z['candidates'])), 'gain': float(np.median(z['gain'])),
           'gain_twin': float(np.median(z['gain_untrained'])) if 'gain_untrained' in z else np.nan,
           'conc': [float(v) for v in z['concentration'][0]],
           'on_off': int(len(z['on_off'])) if 'on_off' in z else None}
    for which in ('trained', 'untrained'):
        for part in ('whole', 'outside'):
            k = f'residual_{which}_{part}'
            out[k] = float(z[k][0]) if k in z else np.nan
        k = f'course_{which}_whole_3'
        out[f'course_{which}'] = [float(v) for v in z[k][0][[9, 11, 20, 40]]] if k in z else None
        k = f'chain_{which}_3_2'
        if k in z:
            c = z[k][1]                                        # legs 6-11: (thirds, ABC ranks, AB goals + none)
            out[f'chain_{which}'] = [float(np.nanmean(c[:, 2, 1])), float(np.nanmean(c[:, 0, 0]))]
    if 'flow_names' in z:
        names = [str(n) for n in z['flow_names']]
        i, j = names.index('now<-next'), names.index('now<-next+1')
        rec3, set3, rec2 = z['flows_3_recorded'], z['flows_3_whole_other'], z['flows_2_recorded']
        out['flows'] = [float(rec3[i]), float(set3[i]), float(rec3[j]), float(set3[j]), float(rec2[i]), float(rec2[j])]
        span = rec2[i] - rec3[i]
        out['switch'] = float((set3[i] - rec3[i]) / span) if abs(span) > 1e-3 else np.nan
    for s in ('top10', 'candidates'):
        if f'swap_{s}_top_other_rule' in z:
            out[f'swap_{s}'] = [float(z[f'swap_{s}_top_{m}_rule'][1][1]) for m in ('other', 'own', 'anti')]
    if 'swap_intact_rule' in z:
        out['swap_intact'] = float(z['swap_intact_rule'][1][1])
    return out


rows = {f.name[len('periods_control_'):-len('_v1.npz')]: row(f) for f in sorted(R.glob('periods_control_*_v1.npz'))}
print(f"{'net':38s} cand | gain tr/tw | top5% tr/tw/rnd | lasting whole tr/tw, outside tr/tw | course ABC -1,+1,+10,+30 | "
      f"flows ABC now<-next rec->set, now<-next+1 rec->set; AB rec | switch | swap top10 other/own/anti; cand | chain tr/tw")
for name, r in rows.items():
    fl = r.get('flows')
    print(f"{name:38s} {r['candidates']:4d} | {f2(r['gain'])}/{f2(r['gain_twin'])} | {'/'.join(f2(v) for v in r['conc'])} | "
          f"{f2(r['residual_trained_whole'])}/{f2(r['residual_untrained_whole'])}, {f2(r['residual_trained_outside'])}/{f2(r['residual_untrained_outside'])} | "
          f"{','.join(f2(v) for v in r['course_trained']) if r.get('course_trained') else '—'} | "
          f"{(f'{f2(fl[0])}->{f2(fl[1])}, {f2(fl[2])}->{f2(fl[3])}; {f2(fl[4])},{f2(fl[5])}') if fl else '—'} | {f2(r.get('switch', np.nan))} | "
          f"{'/'.join(f2(v) for v in r['swap_top10']) if 'swap_top10' in r else '—'}; {'/'.join(f2(v) for v in r['swap_candidates']) if 'swap_candidates' in r else '—'} | "
          f"{'/'.join(f2(v) for v in r['chain_trained']) if r.get('chain_trained') else '—'} vs {'/'.join(f2(v) for v in r['chain_untrained']) if r.get('chain_untrained') else '—'}")
if len(sys.argv) > 1:
    json.dump(rows, open(sys.argv[1], 'w'), indent=1)
