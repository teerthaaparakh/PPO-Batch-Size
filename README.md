# PPO Continuous

This repo's `ppo_continuous.py` runs PPO with a split between:

- training environments used for PPO backprop
- extra analysis environments used only to collect more trajectories for gradient analysis

## Environment Counts

The main arguments are:

- `num_envs`: number of environments used for PPO optimization
- `num_analysis_envs`: additional environments stepped only for analysis
- `total_num_envs`: total environments stepped in parallel

By default:

```text
total_num_envs = num_envs + num_analysis_envs
```

If `total_num_envs` is passed explicitly, then:

```text
num_analysis_envs = total_num_envs - num_envs
```

### What Each One Does

`num_envs`

- Defines the PPO training batch size:
```text
batch_size = num_envs * num_steps
```
- Only the first `num_envs` environments are used for:
  - `b_obs`
  - `b_actions`
  - `b_advantages`
  - `b_returns`
  - `b_values`
- Those tensors are what go into the PPO loss and optimizer step.

`num_analysis_envs`

- Adds extra environments that are stepped during rollout collection.
- These environments do not contribute to PPO backprop.
- They are kept in the full rollout buffer so their per-sample gradients can be analyzed later.

`total_num_envs`

- Controls how many environments are actually created and stepped.
- The rollout buffers in `ppo_continuous.py` are shaped using `total_num_envs`.
- This means the saved full batch contains both:
  - training environments
  - analysis-only environments

## Buffer Behavior

`ppo_continuous.py` stores rollout tensors with shape:

```text
[num_steps, total_num_envs, ...]
```

That includes:

- `obs`
- `actions`
- `logprobs`
- `rewards`
- `dones`
- `values`

After the rollout:

- advantages and returns are computed for all `total_num_envs`
- PPO training slices only the first `num_envs`

Conceptually:

```python
train_env_slice = slice(0, num_envs)
```

So the code collects more data than it uses for optimization, which is intentional in this setup.

## Full Batch Saving

When `--save-full-batch True`, the code periodically saves a batch dump under:

```text
<save_dir>/<run_name>/batch_data/
```

This dump contains:

- rollout tensors
- advantages
- returns
- value predictions
- metadata
- per-sample policy gradients for each `(time step, env)` pair

The save frequency is controlled by:

- `batch_calc_frequency`

Meaning:

- `1` = save every PPO update
- `5` = save every 5 PPO updates

Policy checkpoints are saved into:

```text
<save_dir>/<run_name>/policies/
```

in the same conditional block as full-batch saving.

## Logging

The code logs with TensorBoard through:

- `SummaryWriter("runs/<run_name>")`

Metrics such as these are written with `writer.add_scalar(...)`:

- `charts/episodic_return`
- `charts/episodic_length`
- `charts/learning_rate`
- `losses/value_loss`
- `losses/policy_loss`
- `losses/approx_kl`
- `charts/SPS`

### Weights & Biases

W&B is enabled only when:

```text
--track True
```

When enabled, the code calls:

```python
wandb.init(..., sync_tensorboard=True)
```

This means:

- metrics are written to TensorBoard by `SummaryWriter`
- W&B syncs those TensorBoard logs automatically

The code currently does not call `wandb.log(...)` directly. If W&B is not showing metrics, check:

- `--track` is actually enabled
- W&B login is configured
- the run is writing TensorBoard logs under `runs/<run_name>`

## Note on `global_step`

In this codebase, `global_step` is primarily a logging/progress counter.

It is used for:

- TensorBoard x-axis
- W&B synced step values
- saved checkpoint filenames
- saved batch dump metadata

It is not used in the PPO loss calculation itself.

If you want `global_step` to represent training progress only, it should increase by `num_envs`.
If you want it to represent total environment interaction volume, it should increase by `total_num_envs`.
