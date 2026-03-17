import argparse
import os
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder_name", type=str, default="pendulum")
    parser.add_argument("--num_envs", type=int, default=4)
    parser.add_argument("--num_steps", type=int, default=256)
    parser.add_argument("--minibatch_size", type=int, default=256)
    parser.add_argument("--gae_lambda", type=float, default=0.95)
    parser.add_argument(
        "--lags",
        type=str,
        default="1,5,10,20",
        help="Comma-separated lag values, e.g. 1,5,10,20",
    )
    parser.add_argument("--step_stride", type=int, default=1, help="Use every n-th policy checkpoint")
    parser.add_argument("--max_policies", type=int, default=20, help="0 means use all available")
    parser.add_argument("--save_path", type=str, default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--across_samples_per_k",
        type=int,
        default=20000,
        help="Number of sampled across pairs per lag. Set 0 for exhaustive (slow).",
    )
    return parser.parse_args()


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
    denom = centered.pow(2).sum(dim=1).mean().item() + eps
    return g_bar, denom


def rho_hat_within(trajectories: List[List[torch.Tensor]], g_bar: torch.Tensor, denom: float, k: int) -> Tuple[float, int]:
    dots = []
    for traj in trajectories:
        if len(traj) <= k:
            continue
        for t in range(len(traj) - k):
            gi = traj[t] - g_bar
            gj = traj[t + k] - g_bar
            dots.append(torch.dot(gi, gj).item())

    if not dots:
        return float("nan"), 0
    return float(np.mean(dots) / denom), len(dots)


def rho_hat_across(trajectories: List[List[torch.Tensor]], g_bar: torch.Tensor, denom: float, k: int) -> Tuple[float, int]:
    dots = []
    num_trajs = len(trajectories)

    for i in range(num_trajs):
        for j in range(num_trajs):
            if i == j:
                continue
            max_t = min(len(trajectories[i]), len(trajectories[j]) - k)
            if max_t <= 0:
                continue
            for t in range(max_t):
                gi = trajectories[i][t] - g_bar
                gj = trajectories[j][t + k] - g_bar
                dots.append(torch.dot(gi, gj).item())

    if not dots:
        return float("nan"), 0
    return float(np.mean(dots) / denom), len(dots)


def rho_hat_across_sampled(
    trajectories: List[List[torch.Tensor]],
    g_bar: torch.Tensor,
    denom: float,
    k: int,
    num_samples: int,
    rng: np.random.Generator,
) -> Tuple[float, int]:
    num_trajs = len(trajectories)
    weighted_pairs = []
    weights = []

    for i in range(num_trajs):
        for j in range(num_trajs):
            if i == j:
                continue
            max_t = min(len(trajectories[i]), len(trajectories[j]) - k)
            if max_t > 0:
                weighted_pairs.append((i, j, max_t))
                weights.append(max_t)

    if not weighted_pairs:
        return float("nan"), 0

    probs = np.array(weights, dtype=np.float64)
    probs /= probs.sum()

    dots = []
    pair_idx_samples = rng.choice(len(weighted_pairs), size=num_samples, replace=True, p=probs)
    for pair_idx in pair_idx_samples:
        i, j, max_t = weighted_pairs[pair_idx]
        t = int(rng.integers(0, max_t))
        gi = trajectories[i][t] - g_bar
        gj = trajectories[j][t + k] - g_bar
        dots.append(torch.dot(gi, gj).item())

    return float(np.mean(dots) / denom), len(dots)


def summarize_across_policies(values_by_policy: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    # values_by_policy shape: [P, K]
    mean = np.nanmean(values_by_policy, axis=0)
    if values_by_policy.shape[0] <= 1:
        return mean, np.zeros_like(mean)
    std = np.nanstd(values_by_policy, axis=0, ddof=1)
    sem = std / np.sqrt(values_by_policy.shape[0])
    ci95 = 1.96 * sem
    return mean, ci95


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    dir_path = os.path.dirname(os.path.abspath(__file__))
    run_dir = os.path.join(
        dir_path,
        "..",
        args.folder_name,
        f"{args.num_envs}-{args.num_steps}-{args.minibatch_size}-{args.gae_lambda}",
    )
    batch_dir = os.path.join(run_dir, "batch_data")

    batch_files = list_batch_files(batch_dir)
    if args.step_stride > 1:
        batch_files = batch_files[:: args.step_stride]
    if args.max_policies > 0:
        batch_files = batch_files[: args.max_policies]

    if not batch_files:
        raise RuntimeError(f"No batch files found in {batch_dir}")

    lags = [int(x.strip()) for x in args.lags.split(",") if x.strip()]
    lags = sorted(set(lags))
    within_matrix = []
    across_matrix = []

    print(f"Using {len(batch_files)} policies from: {batch_dir}")
    print(f"Lags: {lags}")
    if args.across_samples_per_k > 0:
        print(f"Across estimator: sampled ({args.across_samples_per_k} pairs / lag)")
    else:
        print("Across estimator: exhaustive (may be slow)")

    for file_path in batch_files:
        step = os.path.basename(file_path).replace("fb_global_", "").replace(".pt", "")
        batch_data = torch.load(file_path)
        trajectories = separate_trajectories(batch_data)
        g_bar, denom = global_mean_and_scale(trajectories)

        print(f"\nstep={step} | trajectories={len(trajectories)} | denom={denom:.6f}")

        within_vals = []
        across_vals = []

        for k in lags:
            rho_w, n_w = rho_hat_within(trajectories, g_bar, denom, k)
            if args.across_samples_per_k > 0:
                rho_a, n_a = rho_hat_across_sampled(
                    trajectories,
                    g_bar,
                    denom,
                    k,
                    num_samples=args.across_samples_per_k,
                    rng=rng,
                )
            else:
                rho_a, n_a = rho_hat_across(trajectories, g_bar, denom, k)
            within_vals.append(rho_w)
            across_vals.append(rho_a)
            print(f"  k={k:>2} | N_within={n_w} | N_across={n_a}")

        within_matrix.append(within_vals)
        across_matrix.append(across_vals)

    within_arr = np.array(within_matrix, dtype=np.float64)
    across_arr = np.array(across_matrix, dtype=np.float64)

    within_mean, within_ci = summarize_across_policies(within_arr)
    across_mean, across_ci = summarize_across_policies(across_arr)

    label_fs = 16
    tick_fs = 14
    title_fs = 18
    legend_fs = 13

    plt.figure(figsize=(9, 5.5))
    x = np.array(lags)
    palette = sns.color_palette("deep")
    within_color = palette[0]
    across_color = palette[3]

    plt.plot(
        x,
        within_mean,
        color=within_color,
        marker="o",
        label="Within (autocorrelation)",
    )
    plt.fill_between(
        x,
        within_mean - within_ci,
        within_mean + within_ci,
        color=within_color,
        alpha=0.2,
    )

    plt.plot(
        x,
        across_mean,
        color=across_color,
        marker="o",
        label="Across (cross-correlation)",
    )
    plt.fill_between(
        x,
        across_mean - across_ci,
        across_mean + across_ci,
        color=across_color,
        alpha=0.2,
    )

    plt.axhline(0.0, linestyle="--", color="black", linewidth=1)
    plt.xlabel("Lag k", fontsize=label_fs)
    plt.ylabel("Estimated Correlation", fontsize=label_fs)
    plt.xticks(x, fontsize=tick_fs)
    plt.yticks(fontsize=tick_fs)
    plt.title(
        f"Estimated Lag Correlations",
        fontsize=title_fs,
    )
    plt.legend(fontsize=legend_fs)
    plt.tight_layout()

    if args.save_path:
        os.makedirs(os.path.dirname(args.save_path), exist_ok=True)
        plt.savefig(args.save_path, dpi=200)
        print(f"Saved figure to: {args.save_path}")
    else:
        plt.show()

    # Print table for copy into paper draft
    print("\nlag,within_mean,within_ci95,across_mean,across_ci95")
    for idx, k in enumerate(lags):
        print(
            f"{k},"
            f"{within_mean[idx]:.8f},{within_ci[idx]:.8f},"
            f"{across_mean[idx]:.8f},{across_ci[idx]:.8f}"
        )


if __name__ == "__main__":
    main()

