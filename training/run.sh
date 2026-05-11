python -m training.train \
  --gym-id "Pendulum-v1" \
  --save-dir "pendulum" \
  --num-envs 4 \
  --num-analysis-envs 16 \
  --num-steps 256 \
  --total-timesteps 1000000\
  --save-policy-frequency 10 \
  --batch-calc-frequency 10 \
  --save-gradients True \
  --gamma 0.99 \
  --gae-lambda 0.95 \
  --update-epochs 5 \
  --num-minibatches 4 \
  --ent-coef 0.01 \
  --wandb \
  --wandb-project-name "ppo-pendulum" \
  --wandb-entity "teerthaaparakh"


python -m training.train \
  --gym-id "Pendulum-v1" \
  --save-dir "pendulum" \
  --num-envs 16 \
  --num-analysis-envs 64 \
  --num-steps 64 \
  --total-timesteps 1000000\
  --save-policy-frequency 10 \
  --batch-calc-frequency 10 \
  --save-gradients True \
  --gamma 0.99 \
  --gae-lambda 0.95 \
  --update-epochs 5 \
  --num-minibatches 4 \
  --ent-coef 0.01 \
  --wandb \
  --wandb-project-name "ppo-pendulum" \
  --wandb-entity "teerthaaparakh"




