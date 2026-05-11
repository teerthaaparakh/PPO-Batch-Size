python -m analysis.adv_lam_directional_similarity.main \
  --gym-id "Pendulum-v1" \
  --data-dir "pendulum" \
  --num-envs 4 \
  --num-steps 256 \
  --minibatch-size 256 \
  --gae-lambda 0.95 \
  --global-step "450560"
