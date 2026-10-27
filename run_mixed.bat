@echo off
REM ---------------------------------------------------------------------------
REM Mixed-map training (2026-10-23). One policy for all map types:
REM   every episode is drawn from the seed as one of
REM     35%% east-west random encounters (landmarks 320-1200 m)
REM     35%% any-direction (0.71x arena, landmarks 320-1200 m)
REM     30%% big "flows" map (1.0-1.5x, landmarks 450-1200 m, trips 1.5-4.5 km)
REM   20 robots, fixed EKF, set critic, v3 inputs, phys reward 4x cov,
REM   fixes 1+2, time-limit bootstrap. Same recipe as rrf_R3 otherwise.
REM   mix_A : trained from scratch            (seed 43)
REM   mix_B : warm start from models_rrf_R3   (seed 44)
REM Eval maps 502/503 east-west, 501/512 any-direction, 500/510 flows.
REM 4M agent-steps each, roughly 4-5 h with both running. Best checkpoints are
REM saved as it goes, so it is safe to stop early. W&B: swarm-mappo/mix_*
REM ---------------------------------------------------------------------------
cd /d "%~dp0"
set PY=C:\Users\nites\.julia\conda\3\x86_64\python.exe
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
set COMMON=--train --timesteps 4000000 --n-envs 6 --n-steps 160 --batch-size 256 --n-epochs 4 --lr 3e-4 --critic-lr 3e-4 --clip-range 0.2 --target-kl 0.01 --mask-irrelevant --lr-decay 0.5 --device cpu --dt 1.0 --sense-radius 50 --max-uncertainty 800 --w-cov 0.8 --controller interactive_pg --w-info 0.3 --action-hold none --layout-mode mixed --n-robots 20 --landmark-spacing 320 --reward-mode phys --c-time 0.4 --c-cov 0.0015873 --c-switch 0.2 --fixed-horizon --max-steps 1700 --ent-start 0.003 --ent-end 0.001 --gamma 0.999 --lam 0.995 --progress-coef 0 --switch-penalty 0.2 --cov-credit own --cov-reward-scale 2 --goal-bonus 0 --switch-on-real-change --mlp-only --eval-every 10 --eval-steps 1700 --eval-noise-seeds 1 --eval-map-seeds 502 503 501 512 500 510 --stop-cov-at-arrival --eval-train-reward --time-penalty 4.8 --consistent-ekf --critic set --bootstrap-trunc --best-smooth 3 --actor-vec v3 --wandb --wandb-project swarm-mappo

start "mix_A" /min cmd /c "%PY% train_hybrid_v2.py %COMMON% --seed 43 --wandb-name mix_A --model-dir ./models_mix_A > train_mix_A.log 2> train_mix_A.err.log"
start "mix_B" /min cmd /c "%PY% train_hybrid_v2.py %COMMON% --seed 44 --resume-dir ./models_rrf_R3 --wandb-name mix_B --model-dir ./models_mix_B > train_mix_B.log 2> train_mix_B.err.log"
echo Started 2 runs. The first few minutes are the one-off baseline evaluation.
