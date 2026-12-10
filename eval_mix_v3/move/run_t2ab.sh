#!/bin/bash
cd /root/impl/move
s=$1
python ev_move.py $s 2 t2a "$(cat specs_t2a.txt)" "2141,2027,2180" per_robot > t2a_$s.log 2>&1
python ev_move.py $s 2 t2b "$(cat specs_t2b.txt)" "2141,2027,2180" per_robot > t2b_$s.log 2>&1
