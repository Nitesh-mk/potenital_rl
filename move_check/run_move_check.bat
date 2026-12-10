@echo off
REM ---------------------------------------------------------------------------
REM Individual moves (2026-12-01). About 3 to 4 hours, 2 runs.
REM New rule: groups never merge as a whole. Each second a robot answers yes or
REM   no for its own swarm (no = leave) and for each group in range (yes = it
REM   may move there by itself). Nobody else has to agree to its move.
REM Actor: per-candidate network (--actor-vec v3m). For each group it sees the
REM   16 usual inputs plus 5 numbers about that group: how well its goals agree
REM   with mine, its size, outside or own, whether it is ahead, whether it is
REM   bigger than my own group.
REM Start: .\models_move_start = the two-action policy ..\models_mix_v3_A (its
REM   alone/cooperate answers unchanged) with the hand-made ranking of test 1:
REM   a robot in a group of 3 or more does not move to a group whose goals are
REM   clearly off its own (refused groups are still tried at a low rate). Critic
REM   of models_mix_v3_A.
REM   On the 98 test maps the ranking gives: fork +1.0% against the heuristic
REM   (two-action policy +11.5%), whole mix -13.2% (-14.0%).
REM Question: does training keep the forks apart? The closed-gate run under
REM   the old rule started at fork +1% and ended at +4% and +8%.
REM Maps: mix v3f (fork maps 23%), 20 robots, 1.3M agent-steps, seeds 99, 100.
REM   Everything else as run_cand_gate30.bat. No W&B.
REM In the log the evaluation score is minus the cost on ten maps (heuristic
REM   about 186). Forks are checked afterwards on the test maps.
REM Outputs: models_move_A / _B, train_move_A.log / _B.log
REM To stop: close the windows "move_A" and "move_B".
REM ---------------------------------------------------------------------------
cd /d "%~dp0"
set PY=C:\Users\nites\.julia\conda\3\x86_64\python.exe
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
set COMMON=--train --timesteps 1300000 --n-envs 6 --n-steps 160 --batch-size 256 --n-epochs 4 --lr 3e-4 --critic-lr 3e-4 --clip-range 0.2 --target-kl 0.01 --mask-irrelevant --lr-decay 0.5 --device cpu --dt 1.0 --sense-radius 50 --max-uncertainty 800 --w-cov 0.8 --controller interactive_pg --w-info 0.3 --action-hold none --layout-mode mixed --map-mix v3f --n-robots 20 --landmark-spacing 320 --reward-mode phys --c-time 0.4 --c-cov 0.0015873 --c-switch 0.2 --fixed-horizon --max-steps 700 --ent-start 0.003 --ent-end 0.001 --gamma 0.999 --lam 0.995 --progress-coef 0 --switch-penalty 0.2 --cov-credit own --cov-reward-scale 2 --goal-bonus 0 --switch-on-real-change --mlp-only --eval-every 10 --eval-steps 700 --eval-noise-seeds 1 --eval-map-seeds 507 512 509 501 506 508 513 510 500 519 --stop-cov-at-arrival --eval-train-reward --time-penalty 4.8 --consistent-ekf --critic set --bootstrap-trunc --best-smooth 3 --actor-vec v3m --xcov-ekf --no-coop-bias --no-hold --fix-swarm-labels --no-baselines --resume-dir .\models_move_start --resume-which best
start "move_A" /min cmd /c "%PY% train_hybrid_v2.py %COMMON% --seed 99 --model-dir ./models_move_A > train_move_A.log 2> train_move_A.err.log"
start "move_B" /min cmd /c "%PY% train_hybrid_v2.py %COMMON% --seed 100 --model-dir ./models_move_B > train_move_B.log 2> train_move_B.err.log"
echo Started 2 runs with individual moves. They run minimized; about 3 to 4 hours.
timeout /t 8
