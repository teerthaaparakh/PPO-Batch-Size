import argparse
import os
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch
from analysis.lag_correlation_original.config import get_config
from analysis.lag_correlation_original.corr_utils import calc_within_corr, calc_across_corr, calc_across_corr_sampled
from analysis.lag_correlation_original.plot_utils import plot_mean_ci


def parse_args(args, parser):
    all_args = parser.parse_known_args(args)[0]
    return all_args

def list_batch_files(batch_dir: str) -> List[str]:
    files = []
    for file_name in os.listdir(batch_dir):
        if file_name.startswith("fb_global_") and file_name.endswith(".pt"):
            files.append(os.path.join(batch_dir, file_name))
    files.sort()
    return files


def separate_trajectories(batch_data: Dict) -> List[List[torch.Tensor]]:
    dones = batch_data["dones"]  # [T+1, E]
    per_step_gradients = batch_data["per_sample_gradients"]  # [T, E, D]

    num_steps, num_envs = dones.shape[0] - 1, dones.shape[1]
    trajectories: List[List[torch.Tensor]] = []

    for env_id in range(num_envs):
        grad_list: List[torch.Tensor] = []
        for step_num in range(num_steps):
            g = per_step_gradients[step_num][env_id].reshape(-1).to(torch.float32)
            grad_list.append(g)
            if dones[step_num + 1, env_id]:
                trajectories.append(grad_list)
                grad_list = []
        if len(grad_list) > 0:
            trajectories.append(grad_list)

    return trajectories


def global_mean_and_scale(trajectories: List[List[torch.Tensor]], eps: float = 1e-8) -> Tuple[torch.Tensor, float]:
    grads = []
    for traj in trajectories:
        grads.extend(traj)
    all_grads = torch.stack(grads, dim=0)  # [N, D]
    g_bar = all_grads.mean(dim=0)
    centered = all_grads - g_bar
    return g_bar


def calc_mean_std_ci(values_by_policy: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    # values_by_policy shape: [P, K]
    mean = np.nanmean(values_by_policy, axis=0)
    if values_by_policy.shape[0] <= 1:
        return mean, np.zeros_like(mean)
    std = np.nanstd(values_by_policy, axis=0, ddof=1)
    sem = std / np.sqrt(values_by_policy.shape[0])
    # calculating 95% ci
    ci = 1.96 * sem
    return mean, ci


def main(args):
    parser = get_config()
    all_args = parse_args(args, parser)
    torch.manual_seed(all_args.seed)
    np.random.seed(all_args.seed)
    rng = np.random.default_rng(all_args.seed)

    dir_path = os.path.dirname(os.path.abspath(__file__))

    if all_args.load_corr_data:
        # load the matrix data
        data = torch.load(os.path.join(dir_path, "corr_data", f"{all_args.num_envs}-{all_args.num_steps}-{all_args.minibatch_size}-{all_args.gae_lambda}.pt"), weights_only=False)
        within_arr, across_arr, lags = data["within"], data["across"], data["lags"]

        within_mean, within_ci = calc_mean_std_ci(within_arr)
        across_mean, across_ci = calc_mean_std_ci(across_arr)

        plot_mean_ci(all_args, lags, within_mean, within_ci, across_mean, across_ci)
        return

    batch_dir = os.path.join(
        dir_path,
        "..", "..",
        all_args.data_dir,
        f"{all_args.num_envs}-{all_args.num_steps}-{all_args.minibatch_size}-{all_args.gae_lambda}",
        "batch_data"
    )

    batch_files = list_batch_files(batch_dir)

    if all_args.step_stride > 1:
        batch_files = batch_files[:: all_args.step_stride]
    if all_args.max_policies > 0:
        batch_files = batch_files[: all_args.max_policies]

    if not batch_files:
        raise RuntimeError(f"No batch files found in {batch_dir}")

    lags = [int(x.strip()) for x in all_args.lags.split(",") if x.strip()]
    lags = sorted(set(lags))


    # if we saved let us say 100 policy checkpoints, then 
    # we compute the lag correlation for within trajectory 
    # and across trajectory for each of the lag values in lags list
    within_traj_corr_matrix = []
    across_traj_corr_matrix = []

    if all_args.num_across_samples > 0:
        print(f"Across estimator: sampled ({all_args.num_across_samples} pairs / lag)")
    else:
        print("Across estimator: exhaustive (may be slow)")

    for file_path in batch_files:
        step = os.path.basename(file_path).replace("fb_global_", "").replace(".pt", "")
        batch_data = torch.load(file_path)
        trajectories = separate_trajectories(batch_data)
        g_bar = global_mean_and_scale(trajectories)

        within_vals = []
        across_vals = []

        for lag in lags:
            within_corr = calc_within_corr(trajectories, g_bar, lag)
            if all_args.num_across_samples > 0:
                # total 181720 pairs possible
                # 20000 pairs seem reasonable
                across_corr = calc_across_corr_sampled(trajectories, g_bar, lag, all_args.num_across_samples, rng)
            else:
                across_corr = calc_across_corr(trajectories, g_bar, lag)
            within_vals.append(within_corr)
            across_vals.append(across_corr)

        within_traj_corr_matrix.append(within_vals)
        across_traj_corr_matrix.append(across_vals)


    within_arr = np.array(within_traj_corr_matrix, dtype=np.float64)
    across_arr = np.array(across_traj_corr_matrix, dtype=np.float64)

    #save the matrix data
    save_path = os.path.join(dir_path, "corr_data")
    os.makedirs(save_path, exist_ok=True)
    torch.save({"within": within_arr, "across": across_arr, "lags": lags}, 
        os.path.join(save_path, 
            f"{all_args.num_envs}-{all_args.num_steps}-{all_args.minibatch_size}-{all_args.gae_lambda}.pt"))


    within_mean, within_ci = calc_mean_std_ci(within_arr)
    across_mean, across_ci = calc_mean_std_ci(across_arr)

    plot_mean_ci(all_args, lags, within_mean, within_ci, across_mean, across_ci)


if __name__ == "__main__":
    import sys
    main(sys.argv[1:])