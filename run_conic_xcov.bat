@echo off
REM ---------------------------------------------------------------------------
REM Conic training from scratch with the CORRECTED swarm filter (2026-11-16)
REM   --xcov-ekf      the simulator keeps the cross-covariance between robots, so
REM                   joins, splits and merges never stack correlated errors as
REM                   independent; tr(P) is now honest inside swarms
REM   --no-coop-bias  the actor starts at P(cooperate) = 0.5 (the old output bias
REM                   favoured cooperating)
REM   reward          phys: 0.4 per second + tr(P)/630 per second (same as mix_B)
REM   maps            conic, 20 robots, landmark spacing drawn per episode 320-1000 m
REM   conic_xcov_A    seed 51, from scratch
REM   conic_xcov_B    seed 52, from scratch
REM Eval maps 77 202 43 101 301 303 (landmarks about 345/423/628/780/885/984 m).
REM 4M agent-steps each, roughly 3-5 h with both running. Best checkpoints are
REM saved as it goes, so it is safe to stop early. Logs: train_conic_xcov_*.log
REM ---------------------------------------------------------------------------
cd /d "%~dp0"
set PY=C:\Users\nites\.julia\conda\3\x86_64\python.exe
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
REM No W&B key in the environment and no saved login: log offline instead of
REM waiting for a login prompt. Upload later with "wandb sync wandb\offline-run-*".
if not defined WANDB_API_KEY if not exist "%USERPROFILE%\_netrc" if not exist "%USERPROFILE%\.netrc" set WANDB_MODE=offline
set COMMON=--train --timesteps 4000000 --n-envs 6 --n-steps 160 --batch-size 256 --n-epochs 4 --lr 3e-4 --critic-lr 3e-4 --clip-range 0.2 --target-kl 0.01 --mask-irrelevant --lr-decay 0.5 --device cpu --dt 1.0 --sense-radius 50 --max-uncertainty 800 --w-cov 0.8 --controller interactive_pg --w-info 0.3 --action-hold none --layout-mode conic --n-robots 20 --landmark-spacing 320 --landmark-spacing-range 320 1000 --reward-mode phys --c-time 0.4 --c-cov 0.0015873 --c-switch 0.2 --fixed-horizon --max-steps 700 --ent-start 0.003 --ent-end 0.001 --gamma 0.999 --lam 0.995 --progress-coef 0 --switch-penalty 0.2 --cov-credit own --cov-reward-scale 2 --goal-bonus 0 --switch-on-real-change --mlp-only --eval-every 10 --eval-steps 700 --eval-noise-seeds 1 --eval-map-seeds 77 202 43 101 301 303 --stop-cov-at-arrival --eval-train-reward --time-penalty 4.8 --consistent-ekf --critic set --bootstrap-trunc --best-smooth 3 --actor-vec v3 --xcov-ekf --no-coop-bias --wandb --wandb-project swarm-mappo
start "conic_xcov_A" /min cmd /c "%PY% train_hybrid_v2.py %COMMON% --seed 51 --wandb-name conic_xcov_A --model-dir ./models_conic_xcov_A > train_conic_xcov_A.log 2> train_conic_xcov_A.err.log"
start "conic_xcov_B" /min cmd /c "%PY% train_hybrid_v2.py %COMMON% --seed 52 --wandb-name conic_xcov_B --model-dir ./models_conic_xcov_B > train_conic_xcov_B.log 2> train_conic_xcov_B.err.log"
echo Started 2 runs. The first few minutes are the one-off baseline evaluation.
