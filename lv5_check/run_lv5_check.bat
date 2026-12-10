@echo off
REM ---------------------------------------------------------------------------
REM Quick check of the 5-valued action (2026-11-19), about 4 to 5 hours.
REM This folder holds its own copy of the code. The repo one folder up and the
REM 9-input runs are not touched.
REM Action: 0 any (the old cooperate), 1 solo, 2 / 3 / 4 = accept a course change
REM   of at most 46 / 30 / 18 degrees. A robot whose limit is exceeded leaves its
REM   swarm and regroups with robots heading its way.
REM Starts from the trained 16-input policy ..\models_mix_v3_A (best checkpoint):
REM   solo probability kept, cooperate probability shared 0.4 any, 0.2 per limit.
REM Maps: mix v3f = v3 with fork maps raised from 4.5% to 23%.
REM 1.3M agent-steps, one seed. Same reward, critic and settings as the v3 runs.
REM Ten evaluation maps of this mix, cost (lower is better): solo 412,
REM   heuristic 186, the starting policy with two actions 182.
REM   In the log the score is minus the cost, so better than -182 is a gain.
REM Best and latest checkpoints are saved as it goes: models_lv5_check_A
REM Log: train_lv5_check_A.log    To stop it: close the window "lv5_check_A".
REM ---------------------------------------------------------------------------
cd /d "%~dp0"
set PY=C:\Users\nites\.julia\conda\3\x86_64\python.exe
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
if not defined WANDB_API_KEY if not exist "%USERPROFILE%\_netrc" if not exist "%USERPROFILE%\.netrc" set WANDB_MODE=offline
set COMMON=--train --timesteps 1300000 --n-envs 6 --n-steps 160 --batch-size 256 --n-epochs 4 --lr 3e-4 --critic-lr 3e-4 --clip-range 0.2 --target-kl 0.01 --mask-irrelevant --lr-decay 0.5 --device cpu --dt 1.0 --sense-radius 50 --max-uncertainty 800 --w-cov 0.8 --controller interactive_pg --w-info 0.3 --action-hold none --layout-mode mixed --map-mix v3f --n-robots 20 --landmark-spacing 320 --reward-mode phys --c-time 0.4 --c-cov 0.0015873 --c-switch 0.2 --fixed-horizon --max-steps 700 --ent-start 0.003 --ent-end 0.001 --gamma 0.999 --lam 0.995 --progress-coef 0 --switch-penalty 0.2 --cov-credit own --cov-reward-scale 2 --goal-bonus 0 --switch-on-real-change --mlp-only --eval-every 10 --eval-steps 700 --eval-noise-seeds 1 --eval-map-seeds 507 512 509 501 506 508 513 510 500 519 --stop-cov-at-arrival --eval-train-reward --time-penalty 4.8 --consistent-ekf --critic set --bootstrap-trunc --best-smooth 3 --actor-vec v3lv5 --xcov-ekf --no-coop-bias --no-hold --fix-swarm-labels --wandb --wandb-project swarm-mappo --no-baselines --resume-dir ..\models_mix_v3_A --resume-which best
start "lv5_check_A" /min cmd /c "%PY% train_hybrid_v2.py %COMMON% --seed 91 --wandb-name lv5_check_A --model-dir ./models_lv5_check_A > train_lv5_check_A.log 2> train_lv5_check_A.err.log"
echo Started the 5-action check. It runs minimized; about 4 to 5 hours.
timeout /t 8
