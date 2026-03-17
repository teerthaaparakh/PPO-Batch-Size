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

def cosine_sim(a, b, eps=1e-8):
    return torch.dot(a, b) / (a.norm() * b.norm() + eps)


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

def within_traj_cosines(trajectories, k_steps=1):
    print(len(trajectories), "trajectories found.")
    sims = []
    
    for traj in trajectories:
        for t in range(len(traj) - k_steps):
            sims.append(
                cosine_sim(traj[t], traj[t + k_steps]).item()
            )
    return sims



def across_traj_cosines(trajectories, num_samples=1000):
    """
    Randomly sample gradient pairs from different trajectories.
    """
    sims = []

    # Pre-collect gradients by trajectory
    traj_grads = [
        [(traj_id, g) for g in traj]
        for traj_id, traj in enumerate(trajectories)
    ]

    num_trajs = len(traj_grads)

    for _ in range(num_samples):
        # choose two DIFFERENT trajectories
        i, j = random.sample(range(num_trajs), 2)

        g1 = random.choice(traj_grads[i])[1]
        g2 = random.choice(traj_grads[j])[1]

        sims.append(cosine_sim(g1, g2).item())

    return sims

def plot_distributions(within, across, shuffled=None):
    # sns.set_palette(sns.color_palette("RdBu"))
    # colors = ['#403369','#B4DAE5','#F0D77B']
    plt.figure(figsize=(8, 5))

    plt.hist(within, bins=50, alpha=0.9, label="Within trajectory", color='#403369')
    plt.hist(across, bins=50, alpha=0.8, label="Across trajectories", color=sns.color_palette("hot")[4])

    if shuffled is not None:
        plt.hist(shuffled, bins=50, alpha=0.6, label="Shuffled within", density=True)

    plt.axvline(0, color="black", linestyle="--", linewidth=1)
    plt.xlabel("Cosine similarity")
    plt.ylabel("Density")
    plt.legend()
    plt.title("Gradient cosine similarity distributions")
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
            label="Within trajectory",
            color=within_color
        )
        ax.hist(
            across,
            bins=50,
            alpha=0.6,
            label="Across trajectories",
            color=across_color
        )

        ax.axvline(0, color="black", linestyle="--", linewidth=1)

        # Subplot title / caption
        ax.set_title(f"Lag k = {k}", fontsize=14)
        ax.set_ylim(0, 1200)
        ax.set_xlabel("Cosine similarity", fontsize=14)
        ax.set_ylabel("Count", fontsize=14)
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
        f"Gradient cosine similarity distributions \n (global step = {global_step})",
        fontsize=16,
        y=0.98
    )

    plt.tight_layout(rect=[0, 0, 0.95, 0.95])
    plt.show()

if __name__ == "__main__":
    args = parse_args()
    args.gym_id = "Pendulum-v1"
    args.folder_name = "pendulum"
    args.num_envs = 4
    args.num_steps = 256
    args.minibatch_size = 256
    args.gae_lambda = 0.95

    dir_path = os.path.dirname(os.path.abspath(__file__))
    #399360, 737280
    # global_step = "399360"
    # folder_path_batch_data = os.path.join(dir_path, "..", f"{args.folder_name}", f"{args.num_envs}-{args.num_steps}-{args.minibatch_size}-{args.gae_lambda}", "batch_data")
    # data = read_batch_data(folder_path_batch_data, global_step)
    
    # trajectories = separate_trajectories(data[global_step])
    # within_1 = within_traj_cosines(trajectories, k_steps=1)
    # across_1 = across_traj_cosines(trajectories, num_samples=4000)
    # # shuffled = shuffled_within_traj_cosines(trajectories)
    # plot_distributions(within_1, across_1)



    # within_3 = within_traj_cosines(trajectories, k_steps=3)
    # across_3 = across_traj_cosines(trajectories, num_samples=4000)
    # plot_distributions(within_3, across_3)


    # within_5 = within_traj_cosines(trajectories, k_steps=5)
    # across_5 = across_traj_cosines(trajectories, num_samples=4000)
    # plot_distributions(within_5, across_5)

    
    # within_7 = within_traj_cosines(trajectories, k_steps=7)
    # across_7 = across_traj_cosines(trajectories, num_samples=4000)
    # plot_distributions(within_7, across_7)

    global_step = "450560"
    folder_path_batch_data = os.path.join(dir_path, "..", f"{args.folder_name}", f"{args.num_envs}-{args.num_steps}-{args.minibatch_size}-{args.gae_lambda}", "batch_data")
    data = read_batch_data(folder_path_batch_data, global_step)
    
    trajectories = separate_trajectories(data[global_step])



    ks = [1,5,10,30]

    results = {}
    for k in ks:
        within = within_traj_cosines(trajectories, k_steps=k)
        across = across_traj_cosines(trajectories, num_samples=4000)
        results[k] = (within, across)

    plot_distributions_grid(results, int(global_step))





    # global_step = "737280"
    # folder_path_batch_data = os.path.join(dir_path, "..", f"{args.folder_name}", f"{args.num_envs}-{args.num_steps}-{args.minibatch_size}-{args.gae_lambda}", "batch_data")
    # data = read_batch_data(folder_path_batch_data, global_step)
    
    # trajectories = separate_trajectories(data[global_step])



    # ks = [1, 5, 10, 50]

    # results = {}
    # for k in ks:
    #     within = within_traj_cosines(trajectories, k_steps=k)
    #     across = across_traj_cosines(trajectories, num_samples=4000)
    #     results[k] = (within, across)

    # plot_distributions_grid(results, int(global_step))








    # within_1 = within_traj_cosines(trajectories, k_steps=1)
    # across_1 = across_traj_cosines(trajectories, num_samples=4000)
    # # shuffled = shuffled_within_traj_cosines(trajectories)
    # plot_distributions(within_1, across_1)



    # within_3 = within_traj_cosines(trajectories, k_steps=3)
    # across_3 = across_traj_cosines(trajectories, num_samples=4000)
    # plot_distributions(within_3, across_3)


    # within_5 = within_traj_cosines(trajectories, k_steps=5)
    # across_5 = across_traj_cosines(trajectories, num_samples=4000)
    # plot_distributions(within_5, across_5)

    
    # within_50 = within_traj_cosines(trajectories, k_steps=50)
    # across_50 = across_traj_cosines(trajectories, num_samples=4000)
    # plot_distributions(within_50, across_50)


    
    

    # for traj_id, grad_traj in enumerate(trajectories):
    #     adjacent_sims, first_sims = traj_cosine_sim(grad_traj)
    #     cross_first_sim = cross_traj_cosine_sim(trajectories[0], grad_traj)
    #     plot_cosine_sims(cross_first_sim, first_sims)



    # for batch_key, batch_data in data.items():
    #     if batch_key == "122880":
    #         trajectories = separate_trajectories(batch_data)
    #         for traj_id, grad_traj in enumerate(trajectories):
    #             adjacent_sims, first_sims = traj_cosine_sim(grad_traj)
    #             cross_first_sim = cross_traj_cosine_sim(trajectories[0], grad_traj)
    #             plot_cosine_sims(first_sims, cross_first_sim)



# def traj_cosine_sim(grad_traj):
#     adjacent_cosine_sims = []
#     for i in range(len(grad_traj) - 1):
#         sim = cosine_sim(grad_traj[i].flatten(), grad_traj[i+1].flatten())
#         adjacent_cosine_sims.append(sim.item())

#     first_cosine_sim = []
#     for i in range(1, len(grad_traj)):
#         sim = cosine_sim(grad_traj[0].flatten(), grad_traj[i].flatten())
#         first_cosine_sim.append(sim.item())

#     return adjacent_cosine_sims, first_cosine_sim

# def cross_traj_cosine_sim(grad_traj1, grad_traj2):
#     first_cosine_sim = []
#     for i in range(len(grad_traj2)):
#         sim = cosine_sim(grad_traj1[0].flatten(), grad_traj2[i].flatten())
#         first_cosine_sim.append(sim.item())
#     return first_cosine_sim


# def plot_cosine_sims(adjacent_sims, first_sims):
#     plt.figure(figsize=(12, 6))

#     plt.subplot(1, 2, 1)
#     plt.plot(adjacent_sims, marker='o')
#     plt.title('Cosine Similarity Between Adjacent Gradients')
#     plt.xlabel('Step')
#     plt.ylabel('Cosine Similarity')

#     plt.subplot(1, 2, 2)
#     plt.plot(first_sims, marker='o', color='orange')
#     plt.title('Cosine Similarity With First Gradient')
#     plt.xlabel('Step')
#     plt.ylabel('Cosine Similarity')

#     plt.tight_layout()
#     plt.show()

# def collect_all_gradients(trajectories):
#     """
#     Returns a list of (traj_id, step_id, grad_tensor)
#     """
#     all_grads = []
#     for traj_id, traj in enumerate(trajectories):
#         for step_id, g in enumerate(traj):
#             all_grads.append((traj_id, step_id, g))
#     return all_grads


# def shuffled_within_traj_cosines(trajectories):
#     sims = []
#     for traj in trajectories:
#         if len(traj) < 2:
#             continue
#         shuffled = traj.copy()
#         random.shuffle(shuffled)
#         for t in range(len(shuffled) - 1):
#             sims.append(
#                 cosine_sim(shuffled[t], shuffled[t + 1]).item()
#             )
#     return sims
   

