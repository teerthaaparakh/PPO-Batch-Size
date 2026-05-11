python -m analysis.lag_correlation.main \
  --gym-id "Pendulum-v1" \
  --data-dir "pendulum" \
  --num-envs 4 \
  --num-steps 256 \
  --minibatch-size 256 \
  --gae-lambda 0.95 \
  --lags "1,5,10,20" \
  --max-policies 20 \
  --num-across-samples 20000
