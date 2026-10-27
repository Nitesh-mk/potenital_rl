@echo off
REM ---------------------------------------------------------------------------
REM Ablation on the conic layout (2026-10-19). All four runs use the fixed
REM (consistent) EKF and v16's exact recipe otherwise.
REM   A0 : v16 critic (144-D rolled MLP) + v16 actor inputs + v16 reward
REM   A  : + egocentric set/attention critic
REM   B  : + v3 actor inputs (route features, team/map-size independent)
REM   C  : + per-robot "phys" reward, 4x covariance weight, no goal term
REM Each run: 2M agent-steps, ~2-3 h on this PC. Logs: train_abl_*.log
REM Compare runs on eval/phys_score_4x, eval/phys_score_1x,
REM eval/mean_arrival_step, eval/rms_err_pre_arrival (W&B project swarm-mappo).
REM ---------------------------------------------------------------------------
cd /d "%~dp0"
set PY=C:\Users\nites\.julia\conda\3\x86_64\python.exe
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
set COMMON=--train --timesteps 2000000 --n-envs 6 --n-steps 160 --batch-size 256 --n-epochs 4 --lr 5e-5 --lr-decay 0.5 --device cpu --dt 1.0 --sense-radius 50 --max-uncertainty 800 --w-cov 0.8 --controller interactive_pg --w-info 0.3 --action-hold none --layout-mode conic --landmark-spacing 320 --reward-mode evalmatch --fixed-horizon --max-steps 600 --ent-start 0.003 --ent-end 0.001 --gamma 0.999 --lam 0.995 --progress-coef 0 --switch-penalty 0.2 --cov-credit own --cov-reward-scale 2 --goal-bonus 0 --switch-on-real-change --mlp-only --clip-range 0.1 --eval-every 6 --eval-steps 600 --eval-noise-seeds 1 --eval-map-seeds 43 77 101 202 --stop-cov-at-arrival --eval-train-reward --time-penalty 4.8 --consistent-ekf --wandb --wandb-project swarm-mappo

start "abl_A0" /min cmd /c "%PY% train_hybrid_v2.py %COMMON% --critic rolled --wandb-name abl_A0 --model-dir ./models_abl_A0 > train_abl_A0.log 2> train_abl_A0.err.log"
start "abl_A"  /min cmd /c "%PY% train_hybrid_v2.py %COMMON% --critic set --wandb-name abl_A --model-dir ./models_abl_A > train_abl_A.log 2> train_abl_A.err.log"
start "abl_B"  /min cmd /c "%PY% train_hybrid_v2.py %COMMON% --critic set --actor-vec v3 --wandb-name abl_B --model-dir ./models_abl_B > train_abl_B.log 2> train_abl_B.err.log"
start "abl_C"  /min cmd /c "%PY% train_hybrid_v2.py %COMMON% --critic set --actor-vec v3 --reward-mode phys --c-time 0.4 --c-cov 0.0015873 --c-switch 0.2 --wandb-name abl_C --model-dir ./models_abl_C > train_abl_C.log 2> train_abl_C.err.log"
echo Started 4 runs (minimized windows). Tail the train_abl_*.log files to follow progress.
