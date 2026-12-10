@echo off
REM ---------------------------------------------------------------------------
REM Conic training from scratch WITHOUT the 30 s hold (2026-11-17)
REM Same settings as run_conic_xcov.bat: corrected filter, no cooperation bias,
REM phys reward with tr(P), conic maps, same eval maps. Two switches added:
REM   --no-hold           no 30 s cooldown after a join, merge or leave, so the
REM                       policy can change its decision every second. The
REM                       arrival release, solo for the last 10 m, is kept.
REM   --fix-swarm-labels  fixes a membership bug: solo robot k used label k, the
REM                       same as swarm id k, so it was counted inside that swarm.
REM                       Without the hold nobody could leave a swarm at all.
REM   conic_nohold_A      seed 61, from scratch
REM   conic_nohold_B      seed 62, from scratch
REM Reference costs on the eval maps without the hold, lower is better:
REM solo 511, always-cooperate 349, heuristic 175. With the hold the heuristic
REM scores 204, so this run has a stronger heuristic to beat.
REM 4M agent-steps each. Logs: train_conic_nohold_*.log
REM ---------------------------------------------------------------------------
cd /d "%~dp0"
set PY=C:\Users\nites\.julia\conda\3\x86_64\python.exe
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
REM No W&B key in the environment and no saved login: log offline instead of
REM waiting for a login prompt. Upload later with "wandb sync wandb\offline-run-*".
if not defined WANDB_API_KEY if not exist "%USERPROFILE%\_netrc" if not exist "%USERPROFILE%\.netrc" set WANDB_MODE=offline
set COMMON=--train --timesteps 4000000 --n-envs 6 --n-steps 160 --batch-size 256 --n-epochs 4 --lr 3e-4 --critic-lr 3e-4 --clip-range 0.2 --target-kl 0.01 --mask-irrelevant --lr-decay 0.5 --device cpu --dt 1.0 --sense-radius 50 --max-uncertainty 800 --w-cov 0.8 --controller interactive_pg --w-info 0.3 --action-hold none --layout-mode conic --n-robots 20 --landmark-spacing 320 --landmark-spacing-range 320 1000 --reward-mode phys --c-time 0.4 --c-cov 0.0015873 --c-switch 0.2 --fixed-horizon --max-steps 700 --ent-start 0.003 --ent-end 0.001 --gamma 0.999 --lam 0.995 --progress-coef 0 --switch-penalty 0.2 --cov-credit own --cov-reward-scale 2 --goal-bonus 0 --switch-on-real-change --mlp-only --eval-every 10 --eval-steps 700 --eval-noise-seeds 1 --eval-map-seeds 77 202 43 101 301 303 --stop-cov-at-arrival --eval-train-reward --time-penalty 4.8 --consistent-ekf --critic set --bootstrap-trunc --best-smooth 3 --actor-vec v3 --xcov-ekf --no-coop-bias --no-hold --fix-swarm-labels --wandb --wandb-project swarm-mappo
start "conic_nohold_A" /min cmd /c "%PY% train_hybrid_v2.py %COMMON% --seed 61 --wandb-name conic_nohold_A --model-dir ./models_conic_nohold_A > train_conic_nohold_A.log 2> train_conic_nohold_A.err.log"
start "conic_nohold_B" /min cmd /c "%PY% train_hybrid_v2.py %COMMON% --seed 62 --wandb-name conic_nohold_B --model-dir ./models_conic_nohold_B > train_conic_nohold_B.log 2> train_conic_nohold_B.err.log"
echo Started 2 runs. The first ~10 minutes are the one-off baseline evaluation.
