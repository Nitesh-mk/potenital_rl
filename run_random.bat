@echo off
REM ---------------------------------------------------------------------------
REM Random-route runs (2026-10-20). random_encounter layout, 12 robots, landmark
REM spacing drawn per episode from 320-800 m (sparse is where swarming matters:
REM at 640 m solo scores -327 vs heuristic -287 / tuned heuristic -272 phys_4x).
REM All: fixed EKF, set critic, time-limit bootstrap, best = mean of last 3 evals.
REM   R1 : v16's 12 actor inputs, v16 reward
REM   R2 : v3 16 actor inputs (route features), v16 reward
REM   R3 : v3 inputs, per-robot phys reward (4x covariance weight)
REM 3M agent-steps each, ~4-5 h. Logs: train_rr_*.log. W&B: swarm-mappo/rr_*
REM ---------------------------------------------------------------------------
cd /d "%~dp0"
set PY=C:\Users\nites\.julia\conda\3\x86_64\python.exe
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
set COMMON=--train --timesteps 3000000 --n-envs 6 --n-steps 160 --batch-size 256 --n-epochs 4 --lr 5e-5 --lr-decay 0.5 --device cpu --dt 1.0 --sense-radius 50 --max-uncertainty 800 --w-cov 0.8 --controller interactive_pg --w-info 0.3 --action-hold none --layout-mode random_encounter --landmark-spacing 320 --landmark-spacing-range 320 800 --reward-mode evalmatch --fixed-horizon --max-steps 600 --ent-start 0.003 --ent-end 0.001 --gamma 0.999 --lam 0.995 --progress-coef 0 --switch-penalty 0.2 --cov-credit own --cov-reward-scale 2 --goal-bonus 0 --switch-on-real-change --mlp-only --clip-range 0.1 --eval-every 6 --eval-steps 600 --eval-noise-seeds 2 --eval-map-seeds 500 501 502 503 504 505 --stop-cov-at-arrival --eval-train-reward --time-penalty 4.8 --consistent-ekf --critic set --bootstrap-trunc --best-smooth 3 --wandb --wandb-project swarm-mappo

start "rr_R1" /min cmd /c "%PY% train_hybrid_v2.py %COMMON% --actor-vec full --wandb-name rr_R1 --model-dir ./models_rr_R1 > train_rr_R1.log 2> train_rr_R1.err.log"
start "rr_R2" /min cmd /c "%PY% train_hybrid_v2.py %COMMON% --actor-vec v3 --wandb-name rr_R2 --model-dir ./models_rr_R2 > train_rr_R2.log 2> train_rr_R2.err.log"
start "rr_R3" /min cmd /c "%PY% train_hybrid_v2.py %COMMON% --actor-vec v3 --reward-mode phys --c-time 0.4 --c-cov 0.0015873 --c-switch 0.2 --wandb-name rr_R3 --model-dir ./models_rr_R3 > train_rr_R3.log 2> train_rr_R3.err.log"
echo Started 3 runs. The first ~5 min is the one-off baseline evaluation.
