python -m analysis.gradient_correlation.main \
  --gym-id "Pendulum-v1" \
  --data-dir "pendulum" \
  --minibatch-size 256 \
  --gae-lambda 0.95 \
  --num-envs 4 \
  --num-steps 256
