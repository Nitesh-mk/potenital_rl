@echo off
REM ---------------------------------------------------------------------------
REM Mixed-map training with the 9-input actor, from scratch (2026-11-18)
REM Same as run_mix_v3_nohold.bat: map mix v3, no hold, same reward, same critic.
REM Only the actor's inputs change:  --actor-vec v3k9
REM   kept (9):    neighbour is ahead, neighbour's goal agrees, in-a-swarm flag,
REM                swarm's goals agree, robots nearby, share of trip done,
REM                swarm heading toward my goal, distance to next landmark,
REM                longest landmark-free stretch
REM   removed (7): own uncertainty, distance to goal, heading toward goal,
REM                time in swarm, arrived, swarm size, landmarks left on route
REM   mix_v3_k9_A   seed 81, from scratch
REM   mix_v3_k9_B   seed 82, from scratch
REM Same ten evaluation maps. Reference costs, lower is better: solo 341,
REM heuristic 218; the 16-input runs reached 194 and 203 at their best checkpoint.
REM 5M agent-steps each, about 11.5 hours for both side by side on this PC.
REM Best checkpoints are saved as it goes, so it is safe to stop early.
REM Logs: train_mix_v3_k9_*.log
REM ---------------------------------------------------------------------------
cd /d "%~dp0"
set PY=C:\Users\nites\.julia\conda\3\x86_64\python.exe
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
REM No W&B key in the environment and no saved login: log offline instead of
REM waiting for a login prompt. Upload later with "wandb sync wandb\offline-run-*".
if not defined WANDB_API_KEY if not exist "%USERPROFILE%\_netrc" if not exist "%USERPROFILE%\.netrc" set WANDB_MODE=offline
set COMMON=--train --timesteps 5000000 --n-envs 6 --n-steps 160 --batch-size 256 --n-epochs 4 --lr 3e-4 --critic-lr 3e-4 --clip-range 0.2 --target-kl 0.01 --mask-irrelevant --lr-decay 0.5 --device cpu --dt 1.0 --sense-radius 50 --max-uncertainty 800 --w-cov 0.8 --controller interactive_pg --w-info 0.3 --action-hold none --layout-mode mixed --map-mix v3 --n-robots 20 --landmark-spacing 320 --reward-mode phys --c-time 0.4 --c-cov 0.0015873 --c-switch 0.2 --fixed-horizon --max-steps 700 --ent-start 0.003 --ent-end 0.001 --gamma 0.999 --lam 0.995 --progress-coef 0 --switch-penalty 0.2 --cov-credit own --cov-reward-scale 2 --goal-bonus 0 --switch-on-real-change --mlp-only --eval-every 10 --eval-steps 700 --eval-noise-seeds 1 --eval-map-seeds 507 512 509 501 506 508 513 510 500 519 --stop-cov-at-arrival --eval-train-reward --time-penalty 4.8 --consistent-ekf --critic set --bootstrap-trunc --best-smooth 3 --actor-vec v3k9 --xcov-ekf --no-coop-bias --no-hold --fix-swarm-labels --wandb --wandb-project swarm-mappo
start "mix_v3_k9_A" /min cmd /c "%PY% train_hybrid_v2.py %COMMON% --seed 81 --wandb-name mix_v3_k9_A --model-dir ./models_mix_v3_k9_A > train_mix_v3_k9_A.log 2> train_mix_v3_k9_A.err.log"
start "mix_v3_k9_B" /min cmd /c "%PY% train_hybrid_v2.py %COMMON% --seed 82 --wandb-name mix_v3_k9_B --model-dir ./models_mix_v3_k9_B > train_mix_v3_k9_B.log 2> train_mix_v3_k9_B.err.log"
echo Started 2 runs. The first 15 to 20 minutes are the one-off baseline evaluation.
