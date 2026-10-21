#!/bin/bash
# Resubmit each wave's unfinished tasks once its running tasks have left the queue (timed out or finished).
# Only one watcher per wave may run (size_round3.sh watches wave 10 while the 512-unit pair trains).
R=/ceph/behrens/adam_harris/Taskspace_abstraction_RNNs
P=/nfs/nhome/live/aharris/.conda/envs/maze_ephys/bin/python
cd $R; export PYTHONPATH=src
resubmit () {   # name, runs file
  until [ "$(squeue -u aharris -h -n $1 | wc -l)" -eq 0 ]; do sleep 120; done
  idx=$($P -m taskspace_rnns.make_runs --unfinished $2 | tail -1) || { echo "$1: make_runs failed at $(date +%H:%M)"; return 1; }
  if [ -z "$idx" ]; then echo "$1: nothing unfinished at $(date +%H:%M)"; return; fi
  echo "$1: unfinished tasks $idx at $(date +%H:%M)"
  sbatch --array=$idx --job-name=$1 --time=0-12:00 --exclude=enc1-node3 sbatch/train_array.sbatch $2
}
resubmit w10sizes sbatch/runs_wave10_C4_sizes.txt
resubmit w12fromS3 sbatch/runs_wave12_C4_from_S3.txt
echo "RESUBMIT_DONE $(date +%H:%M)"
