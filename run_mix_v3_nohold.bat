@echo off
REM ---------------------------------------------------------------------------
REM One policy for all designed maps, from scratch (2026-11-18)
REM Same recipe as run_conic_nohold.bat: no 30 s hold, corrected filter, label fix,
REM no cooperation bias, phys reward with tr(P). Only the maps are different:
REM   --layout-mode mixed --map-mix v3   every episode draws one map type
REM       40 pct hub maps        4-6 hubs, every robot travels from one hub to another
REM       20 pct any direction   random starts and goals
REM       15 pct east-west lanes
REM       10 pct one depot       the conic map
REM       15 pct convoy maps     fork, merge, crossing depots, shallow crossing
REM   mix_v3_A   seed 71, from scratch
REM   mix_v3_B   seed 72, from scratch
REM Eval maps: hubs 507 512 509, any direction 501 506, east-west 508 513,
REM one depot 510, crossing depots 500, fork 519.
REM Reference costs on these 10 maps, lower is better: solo 341,
REM always-cooperate 521, heuristic 218.
REM 5M agent-steps each, about 20 hours for both side by side on this PC (the
REM conic no-hold runs took 15.4 hours for 4M). Best checkpoints are saved as it
REM goes, so it is safe to stop early. Logs: train_mix_v3_*.log
REM ---------------------------------------------------------------------------
cd /d "%~dp0"
set PY=C:\Users\nites\.julia\conda\3\x86_64\python.exe
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
REM No W&B key in the environment and no saved login: log offline instead of
REM waiting for a login prompt. Upload later with "wandb sync wandb\offline-run-*".
if not defined WANDB_API_KEY if not exist "%USERPROFILE%\_netrc" if not exist "%USERPROFILE%\.netrc" set WANDB_MODE=offline
set COMMON=--train --timesteps 5000000 --n-envs 6 --n-steps 160 --batch-size 256 --n-epochs 4 --lr 3e-4 --critic-lr 3e-4 --clip-range 0.2 --target-kl 0.01 --mask-irrelevant --lr-decay 0.5 --device cpu --dt 1.0 --sense-radius 50 --max-uncertainty 800 --w-cov 0.8 --controller interactive_pg --w-info 0.3 --action-hold none --layout-mode mixed --map-mix v3 --n-robots 20 --landmark-spacing 320 --reward-mode phys --c-time 0.4 --c-cov 0.0015873 --c-switch 0.2 --fixed-horizon --max-steps 700 --ent-start 0.003 --ent-end 0.001 --gamma 0.999 --lam 0.995 --progress-coef 0 --switch-penalty 0.2 --cov-credit own --cov-reward-scale 2 --goal-bonus 0 --switch-on-real-change --mlp-only --eval-every 10 --eval-steps 700 --eval-noise-seeds 1 --eval-map-seeds 507 512 509 501 506 508 513 510 500 519 --stop-cov-at-arrival --eval-train-reward --time-penalty 4.8 --consistent-ekf --critic set --bootstrap-trunc --best-smooth 3 --actor-vec v3 --xcov-ekf --no-coop-bias --no-hold --fix-swarm-labels --wandb --wandb-project swarm-mappo
start "mix_v3_A" /min cmd /c "%PY% train_hybrid_v2.py %COMMON% --seed 71 --wandb-name mix_v3_A --model-dir ./models_mix_v3_A > train_mix_v3_A.log 2> train_mix_v3_A.err.log"
start "mix_v3_B" /min cmd /c "%PY% train_hybrid_v2.py %COMMON% --seed 72 --wandb-name mix_v3_B --model-dir ./models_mix_v3_B > train_mix_v3_B.log 2> train_mix_v3_B.err.log"
echo Started 2 runs. The first 20 to 35 minutes are the one-off baseline evaluation.
