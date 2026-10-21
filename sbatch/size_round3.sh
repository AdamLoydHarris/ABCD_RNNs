#!/bin/bash
# Round 3, hands-off: keep the 512-unit DAgger pair training (resubmit when its tasks leave the queue), then
# record both nets and submit their battery in four arrays: stage A (16 GB); mechanism, gating, lag code and
# goal progress after it (16 GB, afterok); event and structure (60 GB); the ablation after structure (afterok).
# Only one watcher per wave may run (two would resubmit the same tasks twice).
R=/ceph/behrens/adam_harris/Taskspace_abstraction_RNNs
P=/nfs/nhome/live/aharris/.conda/envs/maze_ephys/bin/python
cd $R; export PYTHONPATH=src
done_training () { [ -f trained_models/dagger_C4_gru_Lnew_s2_h512_bptt64/model.pt ] && [ -f trained_models/dagger_C4_gru_Lnew_s3_h512_bptt64/model.pt ]; }
until done_training; do
  if [ "$(squeue -u aharris -h -n w10sizes | wc -l)" -eq 0 ]; then
    idx=$($P -m taskspace_rnns.make_runs --unfinished sbatch/runs_wave10_C4_sizes.txt | tail -1) || { echo "make_runs failed at $(date +%H:%M)"; sleep 600; continue; }
    if [ -n "$idx" ]; then
      echo "wave 10: resubmitting tasks $idx at $(date +%H:%M)"
      sbatch --array=$idx --job-name=w10sizes --time=0-12:00 --exclude=enc1-node3 sbatch/train_array.sbatch sbatch/runs_wave10_C4_sizes.txt
      sleep 120
    fi
  fi
  sleep 600
done
echo "512-unit DAgger pair finished at $(date +%H:%M)"
bash sbatch/record_size_nets.sh
bash sbatch/size_battery_runs.sh sbatch/runs_size_battery_r3.txt
submit () {   # name, memory, dependency ('' or afterok:<job>), runs file -> job id
  n=$(grep -c . $4); [ "$n" -gt 0 ] || return 0
  sbatch --parsable --array=0-$((n-1)) --job-name=sizebat --mem=$2 --time=0-08:00 --exclude=enc1-node3 ${3:+--dependency=$3} sbatch/train_array.sbatch $4
}
grep ' --tag v2$' sbatch/runs_size_battery_r3.txt | grep -v -- '--mechanism\|--structure' > sbatch/runs_size_battery_r3_A.txt
grep -- '--mechanism\|--gating\|run_lag_code\|run_goal_progress' sbatch/runs_size_battery_r3.txt > sbatch/runs_size_battery_r3_after_A.txt
grep -- '--event\|--structure --tag' sbatch/runs_size_battery_r3.txt > sbatch/runs_size_battery_r3_heavy.txt
grep -- '--structure --ablation' sbatch/runs_size_battery_r3.txt > sbatch/runs_size_battery_r3_ablation.txt
a=$(submit sizebat 16G '' sbatch/runs_size_battery_r3_A.txt); echo "stage A job ${a:-none}"
submit sizebat 16G ${a:+afterok:$a} sbatch/runs_size_battery_r3_after_A.txt
h=$(submit sizebat 60G '' sbatch/runs_size_battery_r3_heavy.txt); echo "heavy job ${h:-none}"
submit sizebat 16G ${h:+afterok:$h} sbatch/runs_size_battery_r3_ablation.txt
echo "ROUND3_SUBMITTED $(date +%H:%M)"
