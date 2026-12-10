@echo off
REM ---------------------------------------------------------------------------
REM Check of the per-candidate action (2026-11-26), about 3 to 4 hours, 2 runs.
REM This folder holds its own copy of the code. The repo one folder up and the
REM earlier runs are not touched.
REM Action: every second a robot answers accept or reject for
REM   - its own swarm (reject = leave and fly solo), and
REM   - each outside group within sensing range, the 8 nearest at most.
REM   A join or merge needs a yes from every robot of either group that is
REM   within range of the other group.
REM Inputs per answer: the 16 usual inputs + 4 about the group the robot would
REM   be in (turn it would accept, group size, own swarm or outside, ahead).
REM Starts from the trained two-action policy ..\models_mix_v3_A (best
REM   checkpoint) with zero weights on the 4 new inputs, so it begins at the
REM   level of that policy.
REM Maps: mix v3f = v3 with fork maps raised from 4.5% to 23% (as the
REM   five-choice check). 20 robots, 1.3M agent-steps, seeds 95 and 96.
REM Ten evaluation maps of this mix, cost (lower is better): solo 412,
REM   heuristic 186, two-action policy 182, this policy at the start 180,
REM   five-choice check at its best 180.
REM   In the log the score is minus the cost, so better than -180 is a gain.
REM Best and latest checkpoints are saved as it goes: models_cand_check_A / _B
REM Logs: train_cand_check_A.log / _B.log
REM To stop: close the windows "cand_check_A" and "cand_check_B".
REM ---------------------------------------------------------------------------
cd /d "%~dp0"
set PY=C:\Users\nites\.julia\conda\3\x86_64\python.exe
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
set COMMON=--train --timesteps 1300000 --n-envs 6 --n-steps 160 --batch-size 256 --n-epochs 4 --lr 3e-4 --critic-lr 3e-4 --clip-range 0.2 --target-kl 0.01 --mask-irrelevant --lr-decay 0.5 --device cpu --dt 1.0 --sense-radius 50 --max-uncertainty 800 --w-cov 0.8 --controller interactive_pg --w-info 0.3 --action-hold none --layout-mode mixed --map-mix v3f --n-robots 20 --landmark-spacing 320 --reward-mode phys --c-time 0.4 --c-cov 0.0015873 --c-switch 0.2 --fixed-horizon --max-steps 700 --ent-start 0.003 --ent-end 0.001 --gamma 0.999 --lam 0.995 --progress-coef 0 --switch-penalty 0.2 --cov-credit own --cov-reward-scale 2 --goal-bonus 0 --switch-on-real-change --mlp-only --eval-every 10 --eval-steps 700 --eval-noise-seeds 1 --eval-map-seeds 507 512 509 501 506 508 513 510 500 519 --stop-cov-at-arrival --eval-train-reward --time-penalty 4.8 --consistent-ekf --critic set --bootstrap-trunc --best-smooth 3 --actor-vec v3c --xcov-ekf --no-coop-bias --no-hold --fix-swarm-labels --no-baselines --resume-dir ..\models_mix_v3_A --resume-which best
start "cand_check_A" /min cmd /c "%PY% train_hybrid_v2.py %COMMON% --seed 95 --model-dir ./models_cand_check_A > train_cand_check_A.log 2> train_cand_check_A.err.log"
start "cand_check_B" /min cmd /c "%PY% train_hybrid_v2.py %COMMON% --seed 96 --model-dir ./models_cand_check_B > train_cand_check_B.log 2> train_cand_check_B.err.log"
echo Started 2 runs of the per-candidate check. They run minimized; about 3 to 4 hours.
timeout /t 8
