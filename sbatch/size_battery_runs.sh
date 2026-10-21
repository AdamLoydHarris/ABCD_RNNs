#!/bin/bash
# Write the battery runs file for the size / curriculum nets (C4, GRU, 64 / 256 / 512 units and the S3-pretrained
# ones): one line per stage whose result does not exist yet, for every net with its four recordings. The
# stages and tags are the ones the 15 ABC/AB nets had and the size-trend collector reads. Prints the path and
# the number of lines. Usage: size_battery_runs.sh <runs file>
# Submission (2026-10-21): stage A first; mechanism, gating, lag code and goal progress after it (--dependency=afterok,
# the gating summary reads stage A's units); --event and --structure need 60 GB (killed at 16 GB); the ablation
# (--structure --ablation; --ablation alone runs stage A) after the structure job. size_round3.sh does this.
R=/ceph/behrens/adam_harris/Taskspace_abstraction_RNNs
out=${1:?runs file}
: > $out
for d in $(ls -d $R/trained_models/*_C4_*_h64_* $R/trained_models/*_C4_*_h256_* $R/trained_models/*_C4_*_h512_* $R/trained_models/*_C4_*_initS3 2>/dev/null | sort -u); do
  run=$(basename $d)
  for f in _slip _slip_train _slip_untrained _slip_train_untrained; do [ -f $R/data/rollouts/${run}${f}.npz ] || continue 2; done
  res=$R/data/results
  [ -f $res/periods_${run}_v2.json ]                    || echo "run_periods trained_models/$run --tag v2" >> $out
  [ -f $res/periods_mechanism_${run}_v2.json ]          || echo "run_periods trained_models/$run --mechanism --tag v2" >> $out
  [ -f $res/periods_event_${run}_v3.json ]              || echo "run_periods trained_models/$run --event --tag v3" >> $out
  [ -f $res/periods_gating_${run}_v3.json ]             || echo "run_periods trained_models/$run --gating --tag v3" >> $out
  [ -f $res/periods_structure_${run}_v2.json ]          || echo "run_periods trained_models/$run --structure --tag v2" >> $out
  [ -f $res/periods_structure_ablation_${run}_v1.json ] || echo "run_periods trained_models/$run --structure --ablation --tag v1" >> $out
  [ -f $res/lag_code_${run}_slip_P3_v1.json ]           || echo "run_lag_code data/rollouts/${run}_slip.npz --tag v1" >> $out
  [ -f $res/lag_code_${run}_slip_train_P3_v1.json ]     || echo "run_lag_code data/rollouts/${run}_slip_train.npz --tag v1" >> $out
  [ -f $res/goal_progress_${run}_slip_P3_v3.json ]      || echo "run_goal_progress data/rollouts/${run}_slip.npz --tag v3" >> $out
done
echo "$out: $(grep -c . $out) lines"
