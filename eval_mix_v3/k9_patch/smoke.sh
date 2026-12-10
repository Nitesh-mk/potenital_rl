#!/bin/bash
# short end-to-end training run with the 9-input actor (the PC command, shortened; 2 evaluation maps)
cd /root/work/pgrl_k9
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 WANDB_MODE=disabled
C="--train --timesteps 30000 --n-envs 6 --n-steps 160 --batch-size 256 --n-epochs 4 --lr 3e-4 --critic-lr 3e-4 --clip-range 0.2 --target-kl 0.01 --mask-irrelevant --lr-decay 0.5 --device cpu --dt 1.0 --sense-radius 50 --max-uncertainty 800 --w-cov 0.8 --controller interactive_pg --w-info 0.3 --action-hold none --layout-mode mixed --map-mix v3 --n-robots 20 --landmark-spacing 320 --reward-mode phys --c-time 0.4 --c-cov 0.0015873 --c-switch 0.2 --fixed-horizon --max-steps 700 --ent-start 0.003 --ent-end 0.001 --gamma 0.999 --lam 0.995 --progress-coef 0 --switch-penalty 0.2 --cov-credit own --cov-reward-scale 2 --goal-bonus 0 --switch-on-real-change --mlp-only --eval-every 2 --eval-steps 700 --eval-noise-seeds 1 --eval-map-seeds 507 519 --stop-cov-at-arrival --eval-train-reward --time-penalty 4.8 --consistent-ekf --critic set --bootstrap-trunc --best-smooth 3 --actor-vec v3k9 --xcov-ekf --no-coop-bias --no-hold --fix-swarm-labels"
SECONDS=0
python3 train_hybrid_v2.py $C --seed 81 --model-dir /root/impl/k9/smoke/m > /root/impl/k9/smoke/train.log 2> /root/impl/k9/smoke/train.err
echo "exit $? after $SECONDS s" > /root/impl/k9/smoke/status
