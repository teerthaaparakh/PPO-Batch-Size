python -m analysis.gradient_directional_similarity.main \
  --gym-id "Pendulum-v1" \
  --data-dir "pendulum" \
  --num-envs 4 \
  --num-steps 256 \
  --minibatch-size 256 \
  --gae-lambda 0.95 \
  --global-step "450560"


python -m analysis.gradient_directional_similarity.main \
  --gym-id "Pendulum-v1" \
  --data-dir "pendulum" \
  --num-envs 16 \
  --num-steps 64 \
  --minibatch-size 256 \
  --gae-lambda 0.95 \
  --global-step "450560"

python -m analysis.gradient_directional_similarity.plot_heatmaps