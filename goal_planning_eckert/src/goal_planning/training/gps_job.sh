#!/bin/bash
#$ -N gps_job 			# job name
#$ -cwd				# run from current working dir
#$ -l h_rt=00:02:00		# wallclock runtime, hh:mm:ss
#$ -o logs/gps_job$JOB_ID.out 	# output file
#$ -e logs/gps_job$JOB_ID.err 	# error file
#$ -pe smp 1 			# num of requested cores
#$ -M a.eckert@ucl.ac.uk 	# email for exit code updates
#$ -m ae			# when to email a=abort (failure) e=end (completed)
# -l gpu=1			# for requesting GPU (add $ when needed)

# load miniconda
source ~/miniconda3/etc/profile.d/conda.sh

# run job 
conda run -p ~/Scratch/conda_envs/gps_env python training_model.py
