#read .pt file

import torch
import os
# KMP_DUPLICATE_LIB_OK=TRUE
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import pdb
import argparse
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
import random
import seaborn as sns

def parse_args():
    # fmt: off
    parser = argparse.ArgumentParser()
    parser.add_argument("--gym-id", type=str, default="FrozenLake-v1",
        help="the id of the gym environment")
    parser.add_argument("--folder_name", type=str, default="frozen_lake",
        help="the folder name where batch data is stored")
    parser.add_argument("--num_envs", type=int, default=16)
    parser.add_argument("--num-steps", type=int, default=8)
    parser.add_argument("--minibatch_size", type=int, default=32)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42, help="seed of the experiment")
    parser.add_argument("--cuda", action="store_true", default=False, help="by default, we use the cpu. this flag will use the gpu if available")
    
    args = parser.parse_args()
    return args

def read_batch_data(folder_path, file_num = None):
    """
    Reads a batch of data from a .pt file.

    Args:
        folder_path (str): The path to the folder containing .pt with name "fb_global_<number>.pt files.
    Returns:
        data (dict): The data loaded from the .pt file.
    """
    data = {}
    if file_num is not None:
        file_name = f"fb_global_{file_num}.pt"
        file_path = os.path.join(folder_path, file_name)
        data[file_num] = torch.load(file_path)
        return data

    # read all .pt files in the folder and save them in dict data with key as the number in the file name
    data = {}
    # Loop through all files in the folder
  
    for file_name in os.listdir(folder_path):
        if file_name.endswith(".pt") and file_name.startswith("fb_global_"):
            # Extract the number from the file name
            number = file_name[len("fb_global_"):-len(".pt")]
            # Load the .pt file
            file_path = os.path.join(folder_path, file_name)
            data[number] = torch.load(file_path)
    
    return data




def separate_trajectories(batch_data):
    """
    batch_data: dict with keys 'dones', 'observations', 'actions', etc.
    returns: list of trajectories, each as a dict with keys 'observations', 'actions', etc.
    """
    # import pdb ; pdb.set_trace()
    dones = batch_data['dones']  # [T+1, E]
    per_step_gradients = batch_data['per_sample_gradients']  # [T, E, ...]
    
    num_steps, num_envs = dones.shape[0] - 1, dones.shape[1]
    trajectories = []
    for env_id in range(num_envs):
        grad_list = []
        for step_num in range(num_steps):
            if dones[step_num+1, env_id]:
                grad_list.append(per_step_gradients[step_num][env_id])
                trajectories.append(grad_list)
                grad_list = []
            else:
                grad_list.append(per_step_gradients[step_num][env_id])
        if step_num == num_steps - 1 and len(grad_list) > 0:
            trajectories.append(grad_list)

    return trajectories

def batch_mean_gradient(trajectories):
    all_grads = []
    for traj in trajectories:
        all_grads.extend(traj)
    return torch.stack(all_grads, dim=0).mean(dim=0)


def gradient_variance_scalar(trajectories, g_bar, eps=1e-8):
    vals = []

    for traj in trajectories:
        for g in traj:
            gi = g - g_bar
            vals.append(torch.dot(gi, gi).item())

    if len(vals) == 0:
        return 1.0

    return float(np.mean(vals)) + eps

def autocorr_within_traj(
    trajectories,
    g_bar,
    k_steps=1,
    var_scalar=None,
    eps=1e-8,
):

    if var_scalar is None:
        var_scalar = gradient_variance_scalar(trajectories, g_bar)

    vals = []

    for traj in trajectories:

        if len(traj) <= k_steps:
            continue

        for t in range(len(traj) - k_steps):

            gi = traj[t] - g_bar
            gj = traj[t + k_steps] - g_bar

            num = torch.dot(gi, gj).item()

            vals.append(num / var_scalar)

    return vals

def autocorr_across_traj(
    trajectories,
    g_bar,
    k_steps=1,
    num_samples=1000,
    var_scalar=None,
    eps=1e-8,
):

    if var_scalar is None:
        var_scalar = gradient_variance_scalar(trajectories, g_bar)

    vals = []

    num_trajs = len(trajectories)

    if num_trajs < 2:
        return vals

    valid_pairs = []

    for i in range(num_trajs):
        for j in range(num_trajs):

            if i == j:
                continue

            max_t = min(
                len(trajectories[i]),
                len(trajectories[j]) - k_steps,
            )

            if max_t > 0:
                valid_pairs.append((i, j, max_t))

    if not valid_pairs:
        return vals

    for _ in range(num_samples):

        i, j, max_t = random.choice(valid_pairs)

        t = random.randrange(max_t)

        gi = trajectories[i][t] - g_bar
        gj = trajectories[j][t + k_steps] - g_bar

        num = torch.dot(gi, gj).item()

        vals.append(num / var_scalar)

    return vals





def expectation(values):
    if len(values) == 0:
        return float("nan")
    return float(np.mean(values))

def expectation_abs(values):
    if len(values) == 0:
        return float("nan")
    return float(np.mean(np.abs(values)))



def plot_distributions(within, across, shuffled=None):
    # sns.set_palette(sns.color_palette("RdBu"))
    # colors = ['#403369','#B4DAE5','#F0D77B']
    plt.figure(figsize=(8, 5))

    plt.hist(within, bins=50, alpha=0.9, label="Within trajectory", color='#403369')
    plt.hist(across, bins=50, alpha=0.8, label="Across trajectories", color=sns.color_palette("hot")[4])

    if shuffled is not None:
        plt.hist(shuffled, bins=50, alpha=0.6, label="Shuffled within", density=True)

    plt.axvline(0, color="black", linestyle="--", linewidth=1)
    plt.xlabel("Correlation")
    plt.ylabel("Density")
    plt.legend()
    plt.title("Gradient correlation distributions")
    plt.tight_layout()
    plt.show()


def plot_distributions_grid(results, global_step):
    """
    results: dict[k] -> (within, across)
    global_step: str or int
    """

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes = axes.flatten()

    within_color = "#403369"
    across_color = sns.color_palette('tab20')[2]#sns.color_palette("hot")[4]

    for ax, (k, (within, across)) in zip(axes, results.items()):
        ax.hist(
            within,
            bins=50,
            alpha=0.9,
            density=True,
            label="Within trajectory",
            color=within_color
        )
        ax.hist(
            across,
            bins=50,
            alpha=0.6,
            density=True,
            label="Across trajectories",
            color=across_color
        )

        ax.axvline(0, color="black", linestyle="--", linewidth=1)

        # Subplot title / caption
        ax.set_title(f"Lag k = {k}", fontsize=14)
        ax.set_ylim(0, 1200)
        ax.set_xlabel("Correlation", fontsize=14)
        ax.set_ylabel("Density", fontsize=14)
        ax.tick_params(axis="both", labelsize=12)

    # Shared legend
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper right",
        fontsize=14,
        frameon=False
    )

    # Global figure title
    fig.suptitle(
        f"Gradient correlation distributions \n (global step = {global_step})",
        fontsize=16,
        y=0.98
    )

    plt.tight_layout(rect=[0, 0, 0.95, 0.95])
    plt.show()


def compute_results_for_config(
    dir_path,
    folder_name,
    num_envs,
    num_steps,
    minibatch_size,
    gae_lambda,
    global_step,
    ks,
):

    folder_path_batch_data = os.path.join(
        dir_path,
        "..",
        f"{folder_name}",
        f"{num_envs}-{num_steps}-{minibatch_size}-{gae_lambda}",
        "batch_data",
    )

    data = read_batch_data(folder_path_batch_data, global_step)

    trajectories = separate_trajectories(data[global_step])

    g_bar = batch_mean_gradient(trajectories)
    var_scalar = gradient_variance_scalar(trajectories, g_bar)

    results = {}

    for k in ks:

        within = autocorr_within_traj(
            trajectories,
            g_bar,
            k_steps=k,
            var_scalar=var_scalar,
        )

        across = autocorr_across_traj(
            trajectories,
            g_bar,
            k_steps=k,
            num_samples=len(within),
            var_scalar=var_scalar,
        )

        results[k] = (within, across)

    return results


def plot_config_comparison(config_results, global_step, ks):
    config_items = list(config_results.items())
    n_rows = len(config_items)
    n_cols = len(ks)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4.5 * n_cols, 3.8 * n_rows))
    if n_rows == 1 and n_cols == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = np.array([axes])
    elif n_cols == 1:
        axes = np.array([[ax] for ax in axes])

    within_color = "#403369"
    across_color = sns.color_palette("tab20")[2]

    for row_idx, (config_name, results) in enumerate(config_items):
        for col_idx, k in enumerate(ks):
            ax = axes[row_idx, col_idx]
            within, across = results[k]
            ax.hist(
                within,
                bins=50,
                alpha=0.85,
                density=True,
                label="Within trajectory",
                color=within_color,
            )
            ax.hist(
                across,
                bins=50,
                alpha=0.6,
                density=True,
                label="Across trajectories",
                color=across_color,
            )
            ax.axvline(0, color="black", linestyle="--", linewidth=1)
            ax.set_title(f"{config_name} | k={k}", fontsize=12)
            ax.set_xlabel("Correlation", fontsize=11)
            ax.set_ylabel("Density", fontsize=11)
            ax.tick_params(axis="both", labelsize=10)
          

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", fontsize=11, frameon=False)
    fig.suptitle(
        f"Gradient correlation comparison across rollout settings\n(global step = {global_step})",
        fontsize=15,
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 0.94, 0.95])
    plt.show()


if __name__ == "__main__":
    args = parse_args()
    args.gym_id = "Pendulum-v1"
    args.folder_name = "pendulum"
    args.minibatch_size = 256
    args.gae_lambda = 0.95

    dir_path = os.path.dirname(os.path.abspath(__file__))
    # 399360, 737280, 450560
    global_step = "450560"
    ks = [1, 5, 10, 20]

    configs = [
        ("num_envs=4, num_steps=256", 4, 256),
        ("num_envs=16, num_steps=64", 16, 64),
    ]

    config_results = {}
    for config_name, num_envs, num_steps in configs:
        results = compute_results_for_config(
            dir_path=dir_path,
            folder_name=args.folder_name,
            num_envs=num_envs,
            num_steps=num_steps,
            minibatch_size=args.minibatch_size,
            gae_lambda=args.gae_lambda,
            global_step=global_step,
            ks=ks,
        )
        config_results[config_name] = results

        print(f"\n=== {config_name}, global_step={global_step} ===")
        for k in ks:
            within, across = results[k]
            combined = within + across
            print(len(within), len(across), len(combined))
            print(
                f"k={k}: E_within={expectation(within):.6f}, "
                f"E_across={expectation(across):.6f}, "
                f"E|within|={expectation_abs(within):.6f}, "
                f"E|across|={expectation_abs(across):.6f}, "
                f"E_combined={expectation(combined):.6f}, "
                f"E|combined|={expectation_abs(combined):.6f}"
            )

    plot_config_comparison(config_results, int(global_step), ks)





    
