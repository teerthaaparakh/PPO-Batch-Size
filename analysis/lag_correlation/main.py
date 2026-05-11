import os
import torch
import numpy as np
import gymnasium as gym
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from training.envs import make_env
from analysis.lag_correlation.config import get_config
from analysis.lag_correlation.load_utils import list_batch_files, read_batch_file, load_policy
from analysis.lag_correlation.grad_utils import (
    normalize_advantages_batch_wise,
    calc_per_sample_gradients,
    separate_trajectories,
    global_mean,
)
from analysis.lag_correlation.corr_utils import (
    calc_within_corr,
    calc_across_corr,
    calc_across_corr_sampled,
)
from analysis.lag_correlation.plot_utils import plot_mean_ci


def parse_args(args, parser):
    all_args = parser.parse_known_args(args)[0]
    return all_args


def calc_mean_std_ci(values_by_policy: np.ndarray):
    mean = np.nanmean(values_by_policy, axis=0)
    if values_by_policy.shape[0] <= 1:
        return mean, np.zeros_like(mean)
    std = np.nanstd(values_by_policy, axis=0, ddof=1)
    sem = std / np.sqrt(values_by_policy.shape[0])
    ci = 1.96 * sem
    return mean, ci


def get_trajectories(all_args, batch_data, batch_file_path, device):
    """
    Returns trajectories either from saved gradients or by recomputing them.

    If use_precomputed_gradients=True:
        loads per_sample_gradients directly from batch_data

    If use_precomputed_gradients=False:
        - recomputes GAE advantages with normalization
        - loads the corresponding policy checkpoint
        - recomputes per-sample gradients
    """
    if all_args.use_precomputed_gradients:
        per_sample_grads = batch_data["per_sample_gradients"]
    else:
        # derive policy file path from batch file path
        # batch: .../batch_data/fb_global_XXXXXX.pt
        # policy: .../policies/global_XXXXXX.pt
        step_str = os.path.basename(batch_file_path).replace("fb_global_", "").replace(".pt", "")
        policy_dir = os.path.join(os.path.dirname(os.path.dirname(batch_file_path)), "policies")

        envs = gym.vector.SyncVectorEnv(
            [make_env(all_args.gym_id, all_args.seed + i) for i in range(all_args.num_envs)]
        )
        agent = load_policy(policy_dir, step_str, envs, device=device)
        param_refs = [p for p in agent.parameters() if p.requires_grad]

        advantages = batch_data["advantages"].to(torch.float32)  # load saved advantages
        normalized_advantages = normalize_advantages_batch_wise(advantages, batch_size=all_args.num_envs)

        per_sample_grads = calc_per_sample_gradients(
            agent,
            batch_data["obs"].to(device),
            batch_data["actions"].to(device),
            normalized_advantages.to(device),
            param_refs,
        )

    trajectories = separate_trajectories(batch_data["dones"], per_sample_grads)
    return trajectories


def main(args):
    parser = get_config()
    all_args = parse_args(args, parser)
    torch.manual_seed(all_args.seed)
    np.random.seed(all_args.seed)
    rng = np.random.default_rng(all_args.seed)
    device = torch.device("cuda" if all_args.cuda and torch.cuda.is_available() else "cpu")

    dir_path = os.path.dirname(os.path.abspath(__file__))

    # --- Load precomputed correlation matrices and plot ---
    if all_args.load_corr_data:
        corr_data_path = os.path.join(
            dir_path, "corr_data",
            f"{all_args.num_envs}-{all_args.num_steps}-{all_args.minibatch_size}-{all_args.gae_lambda}.pt"
        )
        data = torch.load(corr_data_path, weights_only=False)
        within_arr, across_arr, lags = data["within"], data["across"], data["lags"]
        within_mean, within_ci = calc_mean_std_ci(within_arr)
        across_mean, across_ci = calc_mean_std_ci(across_arr)
        plot_mean_ci(all_args, lags, within_mean, within_ci, across_mean, across_ci)
        return

    # --- Compute from scratch ---
    batch_dir = os.path.join(
        dir_path, "..", "..",
        all_args.data_dir,
        f"{all_args.num_envs}-{all_args.num_steps}-{all_args.minibatch_size}-{all_args.gae_lambda}",
        "batch_data",
    )

    batch_files = list_batch_files(batch_dir)
    if all_args.step_stride > 1:
        batch_files = batch_files[::all_args.step_stride]
    if all_args.max_policies > 0:
        batch_files = batch_files[:all_args.max_policies]
    

    if not batch_files:
        raise RuntimeError(f"No batch files found in {batch_dir}")

    lags = sorted(set(int(x.strip()) for x in all_args.lags.split(",") if x.strip()))

    print(f"Using {len(batch_files)} policy checkpoints from: {batch_dir}")
    print(f"Lags: {lags}")
    print(f"Gradient source: {'precomputed (saved)' if all_args.use_precomputed_gradients else 'recomputed (normalized advantages)'}")

    within_traj_corr_matrix = []
    across_traj_corr_matrix = []

    for file_path in batch_files:
        step = os.path.basename(file_path).replace("fb_global_", "").replace(".pt", "")
        batch_data = read_batch_file(file_path)

        trajectories = get_trajectories(all_args, batch_data, file_path, device)
        g_bar = global_mean(trajectories)

        print(f"\nstep={step} | trajectories={len(trajectories)}")

        within_vals = []
        across_vals = []

        for lag in lags:
            within_corr = calc_within_corr(trajectories, g_bar, lag)
            if all_args.num_across_samples > 0:
                across_corr = calc_across_corr_sampled(
                    trajectories, g_bar, lag, all_args.num_across_samples, rng
                )
            else:
                across_corr = calc_across_corr(trajectories, g_bar, lag)

            within_vals.append(within_corr)
            across_vals.append(across_corr)
            # import pdb; pdb.set_trace()
            # print(f"  lag={lag:>2} | within={within_corr:.4f} | across={across_corr:.4f}")

        within_traj_corr_matrix.append(within_vals)
        across_traj_corr_matrix.append(across_vals)

    within_arr = np.array(within_traj_corr_matrix, dtype=np.float64)
    across_arr = np.array(across_traj_corr_matrix, dtype=np.float64)

    # Save computed matrices for future use with --load-corr-data
    save_dir = os.path.join(dir_path, "corr_data")
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(
        save_dir,
        f"{all_args.num_envs}-{all_args.num_steps}-{all_args.minibatch_size}-{all_args.gae_lambda}.pt"
    )
    torch.save({"within": within_arr, "across": across_arr, "lags": lags}, save_path)
    print(f"\nSaved correlation matrices to: {save_path}")

    within_mean, within_ci = calc_mean_std_ci(within_arr)
    across_mean, across_ci = calc_mean_std_ci(across_arr)
    plot_mean_ci(all_args, lags, within_mean, within_ci, across_mean, across_ci)


if __name__ == "__main__":
    import sys
    main(sys.argv[1:])
