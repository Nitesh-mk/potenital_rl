#!/bin/bash
# one shard of the hide study, in order of priority
s=$1; cd /root/impl/ablation_v3
python3 ab_run.py ablate $s 2 neighbour,route_landmarks,own_uncertainty,goal_progress,in_swarm_flag
python3 ab_run.py dropset $s 2 drop7
python3 ab_run.py ablate $s 2 swarm_alignment sub
python3 ab_run.py dropset $s 2 drop6
python3 ab_run.py ablate $s 2 swarm_time_size
echo "queue $s finished"
