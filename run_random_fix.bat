@echo off
REM ---------------------------------------------------------------------------
REM Random-route runs with fix 1 + fix 2 (2026-10-20). Same setup as R1/R3:
REM random_encounter, 12 robots, landmark spacing U(320,800) m, fixed EKF,
REM set critic, time-limit bootstrap, best = mean of last 3 evals.
REM   Fix 1: actor+critic lr 3e-4 (was 5e-5), clip 0.2 (was 0.1),
REM          PPO epochs stop early once KL > 1.5 x 0.01
REM   Fix 2: actor loss + entropy bonus only on steps where the join/solo
REM          choice can matter (neighbour in sense range, or in a swarm)
REM   R1f : v16's 12 actor inputs, v16 reward        (compare with rr_R1)
REM   R3f : v3 16 actor inputs, phys reward 4x cov   (compare with rr_R3)
REM 3M agent-steps each. Logs: train_rrf_*.log. W&B: swarm-mappo/rrf_*
REM Watch train/entropy_relevant (should fall well below 0.69),
REM train/approx_kl (~0.003-0.015), train/kl_early_stop, eval/phys_score_4x.
REM ---------------------------------------------------------------------------
cd /d "%~dp0"
set PY=C:\Users\nites\.julia\conda\3\x86_64\python.exe
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
set COMMON=--train --timesteps 3000000 --n-envs 6 --n-steps 160 --batch-size 256 --n-epochs 4 --lr 3e-4 --critic-lr 3e-4 --clip-range 0.2 --target-kl 0.01 --mask-irrelevant --lr-decay 0.5 --device cpu --dt 1.0 --sense-radius 50 --max-uncertainty 800 --w-cov 0.8 --controller interactive_pg --w-info 0.3 --action-hold none --layout-mode random_encounter --landmark-spacing 320 --landmark-spacing-range 320 800 --reward-mode evalmatch --fixed-horizon --max-steps 600 --ent-start 0.003 --ent-end 0.001 --gamma 0.999 --lam 0.995 --progress-coef 0 --switch-penalty 0.2 --cov-credit own --cov-reward-scale 2 --goal-bonus 0 --switch-on-real-change --mlp-only --eval-every 6 --eval-steps 600 --eval-noise-seeds 2 --eval-map-seeds 500 501 502 503 504 505 --stop-cov-at-arrival --eval-train-reward --time-penalty 4.8 --consistent-ekf --critic set --bootstrap-trunc --best-smooth 3 --wandb --wandb-project swarm-mappo

start "rrf_R1" /min cmd /c "%PY% train_hybrid_v2.py %COMMON% --actor-vec full --wandb-name rrf_R1 --model-dir ./models_rrf_R1 > train_rrf_R1.log 2> train_rrf_R1.err.log"
start "rrf_R3" /min cmd /c "%PY% train_hybrid_v2.py %COMMON% --actor-vec v3 --reward-mode phys --c-time 0.4 --c-cov 0.0015873 --c-switch 0.2 --wandb-name rrf_R3 --model-dir ./models_rrf_R3 > train_rrf_R3.log 2> train_rrf_R3.err.log"
echo Started 2 runs. The first ~5 min is the one-off baseline evaluation.
