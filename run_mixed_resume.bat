@echo off
REM ---------------------------------------------------------------------------
REM Continue mix_A / mix_B after the laptop restart (stopped ~10:00 UTC, 23 Oct).
REM Loads each run's latest checkpoint, continues the step count (so lr and
REM entropy schedules carry on), and keeps the old best checkpoint unless a new
REM eval beats it. Copies of the checkpoints before this: models_mix_*_pre_restart
REM W&B: swarm-mappo/mix_A_r2, mix_B_r2 (x-axis train/timesteps lines up).
REM ---------------------------------------------------------------------------
cd /d "%~dp0"
set PY=C:\Users\nites\.julia\conda\3\x86_64\python.exe
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
set COMMON=--train --timesteps 4000000 --n-envs 6 --n-steps 160 --batch-size 256 --n-epochs 4 --lr 3e-4 --critic-lr 3e-4 --clip-range 0.2 --target-kl 0.01 --mask-irrelevant --lr-decay 0.5 --device cpu --dt 1.0 --sense-radius 50 --max-uncertainty 800 --w-cov 0.8 --controller interactive_pg --w-info 0.3 --action-hold none --layout-mode mixed --n-robots 20 --landmark-spacing 320 --reward-mode phys --c-time 0.4 --c-cov 0.0015873 --c-switch 0.2 --fixed-horizon --max-steps 1700 --ent-start 0.003 --ent-end 0.001 --gamma 0.999 --lam 0.995 --progress-coef 0 --switch-penalty 0.2 --cov-credit own --cov-reward-scale 2 --goal-bonus 0 --switch-on-real-change --mlp-only --eval-every 10 --eval-steps 1700 --eval-noise-seeds 1 --eval-map-seeds 502 503 501 512 500 510 --stop-cov-at-arrival --eval-train-reward --time-penalty 4.8 --consistent-ekf --critic set --bootstrap-trunc --best-smooth 3 --actor-vec v3 --no-baselines --resume-which latest --wandb --wandb-project swarm-mappo

start "mix_A" /min cmd /c "%PY% train_hybrid_v2.py %COMMON% --seed 143 --resume-dir ./models_mix_A --start-step 2058869 --best-init -429.9 --wandb-name mix_A_r2 --model-dir ./models_mix_A > train_mix_A.log 2> train_mix_A.err.log"
start "mix_B" /min cmd /c "%PY% train_hybrid_v2.py %COMMON% --seed 144 --resume-dir ./models_mix_B --start-step 2005979 --best-init -419.5 --wandb-name mix_B_r2 --model-dir ./models_mix_B > train_mix_B.log 2> train_mix_B.err.log"
echo Resumed 2 runs. The first log lines should say "resumed from ... (latest checkpoint)".
