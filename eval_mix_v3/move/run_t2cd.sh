#!/bin/bash
cd /root/impl/move
s=$1
MAPS="2004,2006,2019,2029,2051,2082,2095,2009,2024,2033,2046,2067,2071,2073,2078"
python ev_move.py $s 2 t2c "$(cat specs_t2c.txt)" "$MAPS" per_robot > t2c_$s.log 2>&1
python ev_move.py $s 2 t2d "$(cat specs_t2d.txt)" "$MAPS" per_robot > t2d_$s.log 2>&1
