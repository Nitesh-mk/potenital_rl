@echo off
REM ---------------------------------------------------------------------------
REM Per-candidate action, second check: start with the gate CLOSED (2026-11-26).
REM About 3 to 4 hours, 2 runs. Same code copy in this folder, same settings as
REM run_cand_check.bat; only the starting policy differs.
REM Start: .\models_cand_start30 = the two-action policy ..\models_mix_v3_A with
REM   the four new inputs fitted so that an OUTSIDE group that asks for a turn
REM   above 30 degrees is answered "no" (sampled "yes" 0.4 times as often as
REM   the two-action policy would cooperate). Answers about the own swarm and
REM   about groups within 30 degrees are unchanged. Critic of models_mix_v3_A.
REM   On the 98 test maps this start gives: fork +1% (two-action +11.5%),
REM   any direction -2.5% (two-action -25.6%), whole mix -4.7% (-14.0%).
REM Training has to learn where a "yes" pays (crossing traffic) while keeping
REM   the forks closed.
REM Maps: mix v3f (fork maps 23%). 20 robots, 1.3M agent-steps, seeds 97, 98.
REM Ten evaluation maps of this mix, cost (lower is better): solo 412,
REM   heuristic 186, this start 183, two-action policy 182, open start 180.
REM   In the log the score is minus the cost. These ten maps hold one fork, so
REM   the log mostly shows the gate opening; the fork is checked afterwards on
REM   the test maps.
REM Outputs: models_cand_gate30_A / _B, train_cand_gate30_A.log / _B.log
REM To stop: close the windows "cand_gate30_A" and "cand_gate30_B".
REM ---------------------------------------------------------------------------
cd /d "%~dp0"
set PY=C:\Users\nites\.julia\conda\3\x86_64\python.exe
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
set COMMON=--train --timesteps 1300000 --n-envs 6 --n-steps 160 --batch-size 256 --n-epochs 4 --lr 3e-4 --critic-lr 3e-4 --clip-range 0.2 --target-kl 0.01 --mask-irrelevant --lr-decay 0.5 --device cpu --dt 1.0 --sense-radius 50 --max-uncertainty 800 --w-cov 0.8 --controller interactive_pg --w-info 0.3 --action-hold none --layout-mode mixed --map-mix v3f --n-robots 20 --landmark-spacing 320 --reward-mode phys --c-time 0.4 --c-cov 0.0015873 --c-switch 0.2 --fixed-horizon --max-steps 700 --ent-start 0.003 --ent-end 0.001 --gamma 0.999 --lam 0.995 --progress-coef 0 --switch-penalty 0.2 --cov-credit own --cov-reward-scale 2 --goal-bonus 0 --switch-on-real-change --mlp-only --eval-every 10 --eval-steps 700 --eval-noise-seeds 1 --eval-map-seeds 507 512 509 501 506 508 513 510 500 519 --stop-cov-at-arrival --eval-train-reward --time-penalty 4.8 --consistent-ekf --critic set --bootstrap-trunc --best-smooth 3 --actor-vec v3c --xcov-ekf --no-coop-bias --no-hold --fix-swarm-labels --no-baselines --resume-dir .\models_cand_start30 --resume-which best
start "cand_gate30_A" /min cmd /c "%PY% train_hybrid_v2.py %COMMON% --seed 97 --model-dir ./models_cand_gate30_A > train_cand_gate30_A.log 2> train_cand_gate30_A.err.log"
start "cand_gate30_B" /min cmd /c "%PY% train_hybrid_v2.py %COMMON% --seed 98 --model-dir ./models_cand_gate30_B > train_cand_gate30_B.log 2> train_cand_gate30_B.err.log"
echo Started 2 runs with the closed-gate start. They run minimized; about 3 to 4 hours.
timeout /t 8
