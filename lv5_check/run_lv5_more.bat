@echo off
REM ---------------------------------------------------------------------------
REM More training for the 5-action model (2026-11-19), about 2 hours 15 minutes.
REM Continues the check run models_lv5_check_A on the NORMAL map mix v3
REM (forks back to 4.5%), to see whether the crossing-traffic maps recover
REM while the fork gain is kept. Same code copy in this folder, same settings,
REM 1.0M agent-steps each, two runs side by side. No W&B logging (the saved login was refused).
REM   lv5_more_A   seed 93, continues the latest checkpoint (1.31M steps)
REM   lv5_more_B   seed 94, continues the best checkpoint (about 629k steps)
REM Ten evaluation maps of mix v3, cost (lower is better): solo 341,
REM   heuristic 218, the two-action policy this started from 194.
REM   In the log the score is minus the cost.
REM Logs: train_lv5_more_*.log   To stop: close the windows "lv5_more_A/B".
REM ---------------------------------------------------------------------------
cd /d "%~dp0"
set PY=C:\Users\nites\.julia\conda\3\x86_64\python.exe
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
if not defined WANDB_API_KEY if not exist "%USERPROFILE%\_netrc" if not exist "%USERPROFILE%\.netrc" set WANDB_MODE=offline
set COMMON=--train --timesteps 1000000 --n-envs 6 --n-steps 160 --batch-size 256 --n-epochs 4 --lr 3e-4 --critic-lr 3e-4 --clip-range 0.2 --target-kl 0.01 --mask-irrelevant --lr-decay 0.5 --device cpu --dt 1.0 --sense-radius 50 --max-uncertainty 800 --w-cov 0.8 --controller interactive_pg --w-info 0.3 --action-hold none --layout-mode mixed --map-mix v3 --n-robots 20 --landmark-spacing 320 --reward-mode phys --c-time 0.4 --c-cov 0.0015873 --c-switch 0.2 --fixed-horizon --max-steps 700 --ent-start 0.003 --ent-end 0.001 --gamma 0.999 --lam 0.995 --progress-coef 0 --switch-penalty 0.2 --cov-credit own --cov-reward-scale 2 --goal-bonus 0 --switch-on-real-change --mlp-only --eval-every 10 --eval-steps 700 --eval-noise-seeds 1 --eval-map-seeds 507 512 509 501 506 508 513 510 500 519 --stop-cov-at-arrival --eval-train-reward --time-penalty 4.8 --consistent-ekf --critic set --bootstrap-trunc --best-smooth 3 --actor-vec v3lv5 --xcov-ekf --no-coop-bias --no-hold --fix-swarm-labels --no-baselines
start "lv5_more_A" /min cmd /c "%PY% train_hybrid_v2.py %COMMON% --resume-dir .\models_lv5_check_A --resume-which latest --seed 93 --model-dir ./models_lv5_more_A > train_lv5_more_A.log 2> train_lv5_more_A.err.log"
start "lv5_more_B" /min cmd /c "%PY% train_hybrid_v2.py %COMMON% --resume-dir .\models_lv5_check_A --resume-which best --seed 94 --model-dir ./models_lv5_more_B > train_lv5_more_B.log 2> train_lv5_more_B.err.log"
echo Started 2 runs of the 5-action model. They run minimized; about 2 hours 15 minutes.
timeout /t 8
