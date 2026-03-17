#read .pt file

import torch
import os
# KMP_DUPLICATE_LIB_OK=TRUE
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import argparse
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
from ppo_continuous import Agent
import gymnasium as gym
from matplotlib.colors import TwoSlopeNorm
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


def per_sample_gradients(per_sample_gradients):
    """
    Returns list of (env_id, grad_tensor) for every (t,e)
    """
    per_step = per_sample_gradients  # [T][E][D]
    T = len(per_step)
    E = len(per_step[0])

    grads = []
    for e in range(E):
        for t in range(T):
            grads.append((e, per_step[t][e]))

    return grads

def split_samples_into_batches(samples, batch_size):
    """
    samples: list of (env_id, grad)
    """
    batches = defaultdict(list)
    for env_id, g in samples:
        batch_id = env_id // batch_size
        batches[batch_id].append(g)
    return [batches[k] for k in sorted(batches.keys())]

def batch_mean_gradient(batch):
    return torch.stack(batch, dim=0).mean(dim=0)

def cosine_to_reference(ref_grad, batch):
    return [
        cosine_sim(ref_grad, g).item()
        for g in batch
    ]




def make_env(gym_id,seed):
    def thunk():
        env = gym.make(gym_id)
        env = gym.wrappers.RecordEpisodeStatistics(env)

        env = gym.wrappers.ClipAction(env)  # always recommended for continuous actions

        # Optional: Obs normalization + clipping
        env = gym.wrappers.NormalizeObservation(env)
        env = gym.wrappers.TransformObservation(
            env,
            lambda obs: np.clip(obs, -10, 10),
            observation_space=env.observation_space,
        )

        # Optional: Reward normalization + clipping
        env = gym.wrappers.NormalizeReward(env)
        env = gym.wrappers.TransformReward(env, lambda r: np.clip(r, -10, 10))

        env.reset(seed=seed)
        env.action_space.seed(seed)
        env.observation_space.seed(seed)
        return env

    return thunk

def load_policy(folder_path, file_num, envs, device="cpu"):
    """
    Loads a saved policy from a .pt file.

    Args:
        folder_path (str): The path to the folder containing policy .pt files.
        file_num (str): The identifier number of the policy file to load.
    Returns:
        policy (torch.nn.Module): The loaded policy model.
    """
    file_name = f"global_{file_num}.pt"
    file_path = os.path.join(folder_path, file_name)

    agent = Agent(envs)  # initialize agent
    checkpoint = torch.load(file_path, map_location=device)
    agent.load_state_dict(checkpoint["model_state_dict"])
    agent.to(device).eval()
    return agent


def compute_gae_from_saved(
    rewards,        # [T, E]
    values,         # [T+1, E]
    dones,          # [T+1, E]
    gamma,
    lam,
):
    T, E = rewards.shape
    advantages = torch.zeros((T, E), device=rewards.device)
    lastgaelam = torch.zeros(E, device=rewards.device)

    for t in reversed(range(T)):
        nextnonterminal = 1.0 - dones[t + 1]
        nextvalues = values[t + 1]

        delta = rewards[t] + gamma * nextvalues * nextnonterminal - values[t]
        lastgaelam = delta + gamma * lam * nextnonterminal * lastgaelam
        advantages[t] = lastgaelam

    returns = advantages + values[:-1]
    return advantages, returns


def normalize_advantages_batch_wise(advantages, batch_size, eps=1e-8):
    """
    advantages: Tensor of shape [T, E]
    Normalizes over the full batch (all time steps and envs)
    """
    # flat = advantages.reshape(-1)
    # mean = flat.mean()
    # std = flat.std(unbiased=False)
    # normalized_advantages = (advantages - mean) / (std + eps)
    # return normalized_advantages


    num_batches = advantages.shape[1] // batch_size
    normalized_advantages = torch.zeros_like(advantages)
    for i in range(num_batches):
        batch_advantages = advantages[:, i*batch_size:(i+1)*batch_size]
        
        flat = batch_advantages.reshape(-1)
        mean = flat.mean()
        std = flat.std(unbiased=False)
        print(mean.item(), std.item())
        normalized_advantages[:, i*batch_size:(i+1)*batch_size] = (batch_advantages - mean) / (std + eps)
    return normalized_advantages


def per_sample_gradients_with_adv(agent, obs, actions, advantages, param_refs):

    T, E = advantages.shape
    per_sample_grads = [[None for _ in range(E)] for _ in range(T)]
    
    

    for t in range(T):
        for e in range(E):
            agent.zero_grad()

            obs_te = obs[t, e].unsqueeze(0)
            act_te = actions[t, e].unsqueeze(0)
            adv_te = advantages[t, e]

            _, logprob, _, _ = agent.get_action_and_value(obs_te, act_te)
            loss = -(logprob * adv_te)

            grads = torch.autograd.grad(
                        loss,
                        param_refs,
                        retain_graph=True,
                        allow_unused=True,
                    )

            # flatten into a single vector (for cosine similarity etc.)
            flat_grad = torch.cat([
                g.flatten() if g is not None else torch.zeros_like(p.flatten())
                for g, p in zip(grads, param_refs)
            ])

            per_sample_grads[t][e] = flat_grad.detach().cpu()

    return per_sample_grads

from matplotlib.gridspec import GridSpec

def plot_batch_cosine_heatmaps(cosine_16x64, cosine_4x256):
    sns.set_theme(style="white")

    fig = plt.figure(figsize=(13, 8))
    gs = GridSpec(
        1, 3,
        width_ratios=[1, 1, 0.04],
        wspace=0.25
    )

    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    cax = fig.add_subplot(gs[0, 2])

    cmap = sns.color_palette("RdBu", as_cmap=True)
    norm = TwoSlopeNorm(vmin=-1, vcenter=0.0, vmax=1)

    heatmaps = [
        (ax1, cosine_16x64, "num_envs = 16, num_steps = 64"),
        (ax2, cosine_4x256, "num_envs = 4, num_steps = 256"),
    ]

    for ax, mat, title in heatmaps:
        im = ax.imshow(mat, cmap=cmap, norm=norm)

        num_batches = mat.shape[0]
        ax.set_xticks(range(num_batches))
        ax.set_yticks(range(num_batches))

        ax.xaxis.tick_top()
        ax.xaxis.set_label_position("top")

        ax.set_xticklabels(range(num_batches), fontsize=12)
        ax.set_yticklabels(range(num_batches), fontsize=12)

        ax.set_xlabel("Batch index", fontsize=14)
        ax.set_ylabel("Batch index", fontsize=14)
        ax.set_title(title, fontsize=15, pad=18)

        # Ensure y-ticks are visible
        ax.tick_params(axis="y", left=True, labelleft=True)
        ax.spines["left"].set_visible(True)

    
    

    fig.suptitle(
        "Cosine similarity matrix between batch mean gradients",
        fontsize=18,
        y=0.98,
    )

    fig.subplots_adjust(
        left=0.07,
        right=0.93,
        top=0.85,
        bottom=0.12
    )
    # Colorbar
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Cosine similarity", fontsize=14)
    cbar.ax.tick_params(labelsize=12)

    # Match colorbar height to heatmaps
    # cax.set_position(ax2.get_position())

    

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
    #399360, 737280, 450560
    global_step = "450560"
    folder_path_batch_data = os.path.join(dir_path, "..", f"{args.folder_name}", f"{args.num_envs}-{args.num_steps}-{args.minibatch_size}-{args.gae_lambda}", "batch_data")
    data = read_batch_data(folder_path_batch_data, global_step)
  
    
    gamma = 0.99
    lam = 0.95
    new_advantages = compute_gae_from_saved(
        data[global_step]["rewards"].to(torch.float32),
        data[global_step]["values"].to(torch.float32),
        data[global_step]["dones"].to(torch.float32),
        gamma=gamma,
        lam=lam,
    )[0]
    new_advantages_normalized = normalize_advantages_batch_wise(new_advantages, batch_size=args.num_envs)


    device = torch.device("cuda" if args.cuda and torch.cuda.is_available() else "cpu")
    
    # env setup
    envs = gym.vector.SyncVectorEnv(
        [make_env(args.gym_id, args.seed + i) for i in range(args.num_envs)]
    )

    folder_path_policy = os.path.join(dir_path, "..", f"{args.folder_name}", f"{args.num_envs}-{args.num_steps}-{args.minibatch_size}-{args.gae_lambda}", "policies")
    actor_policy = load_policy(folder_path_policy, global_step, envs, device=device)


    param_refs = []
    for name, param in actor_policy.named_parameters():
        if param.requires_grad:
            param_refs.append(param)

    new_grads_normalized = per_sample_gradients_with_adv(
        actor_policy,
        data[global_step]["obs"].to(device),
        data[global_step]["actions"].to(device),
        new_advantages_normalized.to(device), param_refs
    )


    samples_normalized = per_sample_gradients(new_grads_normalized)
    batches_normalized = split_samples_into_batches(samples_normalized, batch_size=args.num_envs)
    # ref_mean_normalized = batch_mean_gradient(batches_normalized[0])

    cosine_sim_matrix_4x256 = np.zeros((len(batches_normalized), len(batches_normalized)))
    for i, batch_i in enumerate(batches_normalized):
        for j, batch_j in enumerate(batches_normalized):
            sim = cosine_sim(
                batch_mean_gradient(batch_i),
                batch_mean_gradient(batch_j)
            ).item()
            cosine_sim_matrix_4x256[i, j] = sim   

    

    args.num_envs = 16
    args.num_steps = 64
    folder_path_batch_data = os.path.join(dir_path, "..", f"{args.folder_name}", f"{args.num_envs}-{args.num_steps}-{args.minibatch_size}-{args.gae_lambda}", "batch_data")
    data = read_batch_data(folder_path_batch_data, global_step)
  
    
    gamma = 0.99
    lam = 0.95
    new_advantages = compute_gae_from_saved(
        data[global_step]["rewards"].to(torch.float32),
        data[global_step]["values"].to(torch.float32),
        data[global_step]["dones"].to(torch.float32),
        gamma=gamma,
        lam=lam,
    )[0]
    new_advantages_normalized = normalize_advantages_batch_wise(new_advantages, batch_size=args.num_envs)


    device = torch.device("cuda" if args.cuda and torch.cuda.is_available() else "cpu")
    
    # env setup
    envs = gym.vector.SyncVectorEnv(
        [make_env(args.gym_id, args.seed + i) for i in range(args.num_envs)]
    )

    folder_path_policy = os.path.join(dir_path, "..", f"{args.folder_name}", f"{args.num_envs}-{args.num_steps}-{args.minibatch_size}-{args.gae_lambda}", "policies")
    actor_policy = load_policy(folder_path_policy, global_step, envs, device=device)


    param_refs = []
    for name, param in actor_policy.named_parameters():
        if param.requires_grad:
            param_refs.append(param)

    new_grads_normalized = per_sample_gradients_with_adv(
        actor_policy,
        data[global_step]["obs"].to(device),
        data[global_step]["actions"].to(device),
        new_advantages_normalized.to(device), param_refs
    )


    samples_normalized = per_sample_gradients(new_grads_normalized)
    batches_normalized = split_samples_into_batches(samples_normalized, batch_size=args.num_envs)
    # ref_mean_normalized = batch_mean_gradient(batches_normalized[0])

    cosine_sim_matrix_16x64 = np.zeros((len(batches_normalized), len(batches_normalized)))
    for i, batch_i in enumerate(batches_normalized):
        for j, batch_j in enumerate(batches_normalized):
            sim = cosine_sim(
                batch_mean_gradient(batch_i),
                batch_mean_gradient(batch_j)
            ).item()
            cosine_sim_matrix_16x64[i, j] = sim 



    plot_batch_cosine_heatmaps(
        cosine_sim_matrix_16x64,
        cosine_sim_matrix_4x256,
    )

    # norm = TwoSlopeNorm(vmin=-1, vcenter=0.0, vmax=1)

    # plt.figure(figsize=(6, 5))
    # plt.imshow(
    #     cosine_sim_matrix,
    #     cmap="RdBu_r",   # red = negative, blue = positive
    #     norm=norm
    # )
    # plt.colorbar(label="Cosine similarity")
    # plt.title(
    #     f"Cosine similarity between batch mean gradients\n"
    #     f"num_envs {args.num_envs}, num_steps {args.num_steps}, step {global_step}"
    # )
    # plt.xlabel("Batch index")
    # plt.ylabel("Batch index")
    # plt.tight_layout()
    # plt.show()
    # plot heatmap
    # plt.figure(figsize=(6, 5))
    # plt.imshow(cosine_sim_matrix, cmap="viridis", vmin=-1, vmax=1)
    # plt.colorbar(label="Cosine Similarity")
    # plt.title( f"Cosine Similarity Between Batch Mean Gradients \n num_envs {args.num_envs}, num_steps {args.num_steps}, step {global_step}")
    # plt.xlabel("Batch Index")   
    # plt.ylabel("Batch Index")
    # plt.tight_layout()
    # plt.show()

    # print(cosine_sim(ref_mean, ref_mean_normalized).item())

    # plt.figure(figsize=(8, 5))

    # for i, batch in enumerate(batches_normalized[4:5]):
    #     sims = cosine_to_reference(ref_mean_normalized, batch)
    #     plt.hist(sims, bins=40, alpha=0.5, label=f"Batch {i}")

    # plt.axvline(0, color="black", linestyle="--")
    # plt.xlabel("Cosine similarity to reference mean")
    # plt.ylabel("Density")
    # plt.legend()
    # plt.title(f"Per-sample gradient for num_envs {args.num_envs}, num_steps {args.num_steps}")
    # plt.tight_layout()
    # plt.show()




    # plt.figure(figsize=(8, 5))
    # for i, batch in enumerate(batches):
    #     cosine_sims = cosine_to_reference(ref_mean, batch)
    #     plt.plot(
    #         cosine_sims,
    #         label=f"Batch {i}",
    #         alpha=0.7,
    #     )
    # plt.xlabel("Sample index")
    # plt.ylabel("Cosine similarity to Batch 0 mean gradient")
    # plt.title("Per-sample gradient cosine similarities to reference mean")
    # plt.legend()
    # plt.tight_layout()
    # plt.show()