#!/bin/bash
# The existing ABC/AB battery on the 7 passing leaky C4 nets (control-unit plan, 2026-10-26), with the stages and tags
# the other 31 C4 nets had: stage A v2; mechanism v2 and gating v3 after it (the gating summary reads stage A's
# units); event v3 and structure v2 at 60 GB (killed at 16 GB before); the ablation after structure
# (--structure --ablation; --ablation alone runs stage A). One line per stage whose result does not exist yet.
# Arrays throttled (light %8, heavy %4), cpu partition, enc1-node3 excluded. After size_round3.sh.
R=/ceph/behrens/adam_harris/Taskspace_abstraction_RNNs
cd $R
NETS="dagger_C4_leaky_Lnew_s2_bptt64 dagger_C4_leaky_Lnew_s3_bptt64 dagger_C4_leaky_L35_s2_bptt64 dagger_C4_leaky_L35_s3_bptt64
      window_C4_leaky_Lnew_s2 window_C4_leaky_Lnew_s3 stateful_C4_leaky_Lnew_s3_bptt64"
res=$R/data/results; pre=sbatch/runs_leaky_battery
: > ${pre}_A.txt; : > ${pre}_after_A.txt; : > ${pre}_heavy.txt; : > ${pre}_ablation.txt
for run in $NETS; do
  [ -f $res/periods_${run}_v2.json ]                    || echo "run_periods trained_models/$run --tag v2" >> ${pre}_A.txt
  [ -f $res/periods_mechanism_${run}_v2.json ]          || echo "run_periods trained_models/$run --mechanism --tag v2" >> ${pre}_after_A.txt
  [ -f $res/periods_gating_${run}_v3.json ]             || echo "run_periods trained_models/$run --gating --tag v3" >> ${pre}_after_A.txt
  [ -f $res/periods_event_${run}_v3.json ]              || echo "run_periods trained_models/$run --event --tag v3" >> ${pre}_heavy.txt
  [ -f $res/periods_structure_${run}_v2.json ]          || echo "run_periods trained_models/$run --structure --tag v2" >> ${pre}_heavy.txt
  [ -f $res/periods_structure_ablation_${run}_v1.json ] || echo "run_periods trained_models/$run --structure --ablation --tag v1" >> ${pre}_ablation.txt
done
submit () {   # memory, throttle, dependency ('' or afterok:<job>), runs file -> job id
  n=$(grep -c . $4); [ "$n" -gt 0 ] || return 0
  sbatch --parsable --array=0-$((n-1))%$2 --job-name=leakybat --mem=$1 --time=0-08:00 --exclude=enc1-node3 ${3:+--dependency=$3} sbatch/train_array.sbatch $4
}
a=$(submit 16G 8 '' ${pre}_A.txt); echo "stage A job ${a:-none}"
b=$(submit 16G 8 ${a:+afterok:$a} ${pre}_after_A.txt); echo "mechanism + gating job ${b:-none}"
h=$(submit 60G 4 '' ${pre}_heavy.txt); echo "event + structure job ${h:-none}"
s=$(submit 16G 8 ${h:+afterok:$h} ${pre}_ablation.txt); echo "ablation job ${s:-none}"
echo "LEAKY_BATTERY_SUBMITTED $(date +%H:%M)"
