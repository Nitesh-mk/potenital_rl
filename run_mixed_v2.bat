@echo off
REM ---------------------------------------------------------------------------
REM Retraining on the map families picked by the map scan (2026-11-13): --map-mix v2
REM   35%% east-west random encounters, landmarks 800-1200 m
REM   35%% big flows maps (1.2-1.5x arena), landmarks 900-1300 m (reward x0.18 so
REM        these long trips do not dominate the gradient)
REM   30%% conic (one depot), landmarks 500-1000 m
REM   On these maps swarming saves 17-59%% of the always-solo cost (true error), and
REM   the strict heuristic (0.95/0.70) is right at 800 m east-west and 1000 m conic
REM   but too strict at 1200 m east-west, ~600 m conic and on sparse flows.
REM Reward: --reward-mode phys_true = phys reward with the TRUE squared position
REM   error instead of tr(P). Training-only (the policy's inputs are unchanged); it
REM   removes the reward for filter overconfidence after swarm splits/merges/re-joins.
REM   mix_v2_A : warm start from models_mix_B   (seed 45)
REM   mix_v2_B : from scratch                    (seed 46)
REM Eval maps (v2 draws): 502/503 east-west 820/1200 m, 540/501 flows 900/1210 m,
REM   510/500 conic 510/950 m. 4M agent-steps each, roughly 4-6 h with both running.
REM W&B: set WANDB_API_KEY (or run "wandb login") first, or delete --wandb below.
REM ---------------------------------------------------------------------------
cd /d "%~dp0"
set PY=C:\Users\nites\.julia\conda\3\x86_64\python.exe
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
set COMMON=--train --timesteps 4000000 --n-envs 6 --n-steps 160 --batch-size 256 --n-epochs 4 --lr 3e-4 --critic-lr 3e-4 --clip-range 0.2 --target-kl 0.01 --mask-irrelevant --lr-decay 0.5 --device cpu --dt 1.0 --sense-radius 50 --max-uncertainty 800 --w-cov 0.8 --controller interactive_pg --w-info 0.3 --action-hold none --layout-mode mixed --map-mix v2 --n-robots 20 --landmark-spacing 320 --reward-mode phys_true --c-time 0.4 --c-cov 0.0015873 --c-switch 0.2 --fixed-horizon --max-steps 1700 --ent-start 0.003 --ent-end 0.001 --gamma 0.999 --lam 0.995 --progress-coef 0 --switch-penalty 0.2 --cov-credit own --cov-reward-scale 2 --goal-bonus 0 --switch-on-real-change --mlp-only --eval-every 10 --eval-steps 1700 --eval-noise-seeds 1 --eval-map-seeds 502 503 540 501 510 500 --stop-cov-at-arrival --eval-train-reward --time-penalty 4.8 --consistent-ekf --critic set --bootstrap-trunc --best-smooth 3 --actor-vec v3 --wandb --wandb-project swarm-mappo
start "mix_v2_A" /min cmd /c "%PY% train_hybrid_v2.py %COMMON% --seed 45 --resume-dir ./models_mix_B --wandb-name mix_v2_A --model-dir ./models_mix_v2_A > train_mix_v2_A.log 2> train_mix_v2_A.err.log"
start "mix_v2_B" /min cmd /c "%PY% train_hybrid_v2.py %COMMON% --seed 46 --wandb-name mix_v2_B --model-dir ./models_mix_v2_B > train_mix_v2_B.log 2> train_mix_v2_B.err.log"
echo Started 2 runs. The first few minutes are the one-off baseline evaluation.
