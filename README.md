# Effect of Parallel Environments and Rollout Steps in PPO

This repo explores batch size in PPO — specifically, what happens when we increase the number of parallel environments versus the number of rollout steps, while keeping the total samples per update fixed.

---

## Quick Start

Each analysis has a `run.sh`. To run any analysis:

```bash
bash analysis/<folder>/run.sh
```

To re-run training and collect new data:

```bash
bash training/run.sh
```

---

## Data

Pre-collected batch data and policy checkpoints for Pendulum-v1 are already included in the `pendulum/` folder. No gradients are stored — they are recomputed on the fly during analysis.

```
pendulum/
  4-256-256-0.95/       # num_envs=4, num_steps=256, minibatch=256, lambda=0.95
    batch_data/         # rollout data (obs, actions, rewards, dones, values, advantages)
    policies/           # policy checkpoints
  16-64-256-0.95/       # num_envs=16, num_steps=64, minibatch=256, lambda=0.95
    batch_data/
    policies/
```

---

## Training

`training/run.sh` runs PPO on Pendulum-v1 and periodically saves:
- **Batch data** — rollout tensors, advantages, returns, per-sample gradients
- **Policy checkpoints** — model weights at each save step

The key arguments:

| Argument | Description |
|---|---|
| `--num-envs` | Environments used for PPO backprop |
| `--num-analysis-envs` | Extra environments for gradient analysis only |
| `--total-num-envs` | `num_envs + num_analysis_envs` |
| `--save-policy-frequency` | Save every N updates |
| `--gae-lambda` | Lambda for GAE advantage computation |

`total_num_envs` must be a multiple of `num_envs`. The saved batch data contains rollouts from all `total_num_envs` environments, but only the first `num_envs` are used for the PPO update.

---

## Citation

```bibtex
@inproceedings{
parakh2026effect,
title={Effect of Parallel Environments and Rollout Steps in {PPO}},
author={Teerthaa Parakh},
booktitle={The Blogpost Track at ICLR 2026},
year={2026},
url={https://openreview.net/forum?id=mYMbHft8pU}
}
```
