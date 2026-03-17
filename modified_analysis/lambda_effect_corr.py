import os
import sys

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
from matplotlib.colors import TwoSlopeNorm
import torch
import argparse
from ppo_continuous import Agent
import gymnasium as gym
import numpy as np
import random
from matplotlib import pyplot as plt
from collections import defaultdict
import seaborn as sns
from matplotlib.gridspec import GridSpec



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









def corr(a, b, eps=1e-8):
    return torch.dot(a, b) / (a.norm() * b.norm() + eps)


def pearson_corr_with_batch_mean(a, b, g_bar, eps=1e-8):
    a_centered = a - g_bar
    b_centered = b - g_bar
    return corr(a_centered, b_centered, eps=eps)


# Backward-compatible alias used throughout this file.
def pearson_corr(a, b, g_bar, eps=1e-8):
    return pearson_corr_with_batch_mean(a, b, g_bar, eps=eps)


def separate_trajectories(batch_data, new_grads):
    """
    batch_data: dict with keys 'dones', 'observations', 'actions', etc.
    returns: list of trajectories, each as a dict with keys 'observations', 'actions', etc.
    """
    # import pdb ; pdb.set_trace()
    dones = batch_data['dones']  # [T+1, E]
    
    num_steps, num_envs = dones.shape[0] - 1, dones.shape[1]
    trajectories = []
    for env_id in range(num_envs):
        grad_list = []
        for step_num in range(num_steps):
            if dones[step_num+1, env_id]:
                grad_list.append(new_grads[step_num][env_id])
                trajectories.append(grad_list)
                grad_list = []
            else:
                grad_list.append(new_grads[step_num][env_id])
        if step_num == num_steps - 1 and len(grad_list) > 0:
            trajectories.append(grad_list)

    return trajectories


def within_traj_correlations(trajectories, g_bar, k_steps=1):
    print(len(trajectories), "trajectories found.")
    sims = []
    
    for traj in trajectories:
        for t in range(len(traj) - k_steps):
            sims.append(
                pearson_corr(traj[t], traj[t + k_steps], g_bar).item()
            )
    return sims

def across_traj_correlations(trajectories, g_bar, num_samples=1000):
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

        sims.append(pearson_corr(g1, g2, g_bar).item())

    return sims

def plot_distributions(within, across, shuffled=None, title=None):
    plt.figure(figsize=(8, 5))

    plt.hist(
        within,
        bins=50,
        alpha=0.9,
        rwidth=1.0,
        linewidth=0,
        edgecolor="none",
        label="Within trajectory",
        color="#403369",
    )
    plt.hist(
        across,
        bins=50,
        alpha=0.6,
        rwidth=1.0,
        linewidth=0,
        edgecolor="none",
        label="Across trajectories",
        color=sns.color_palette("tab20")[2],
    )

    if shuffled is not None:
        plt.hist(shuffled, bins=50, alpha=0.6, label="Shuffled within")
    plt.axvline(0, color="black", linestyle="--", linewidth=1)
    plt.xlabel("Correlation")
    plt.ylabel("Density")
    plt.legend()
    plt.title(title if title is not None else "Gradient auto/cross-correlation distributions")
    plt.tight_layout()
    plt.show()

def plot_distributions_grid(results):
    """
    results: dict[k] -> (within, across)
    global_step: str or int
    """

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes = axes.flatten()

    within_color = "#403369"
    across_color = sns.color_palette('tab20')[2]#sns.color_palette("hot")[4]

    for ax, (k, (within, across)) in zip(axes, results.items()):
        ax.hist(
            within,
            bins=50,
            alpha=0.9,
            density=True,
            rwidth=1.0,
            linewidth=0,
            edgecolor="none",
            label="Within trajectory",
            color=within_color
        )
        ax.hist(
            across,
            bins=50,
            alpha=0.6,
            density=True,
            rwidth=1.0,
            linewidth=0,
            edgecolor="none",
            label="Across trajectories",
            color=across_color
        )

        ax.axvline(0, color="black", linestyle="--", linewidth=1)

        # Subplot title / caption
        ax.set_title(rf"$\lambda = {k}$", fontsize=14)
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
        "Gradient auto/cross-correlation distributions \n for lag k = 40",
        fontsize=16,
        y=0.98,
    )

    fig.subplots_adjust(wspace=0.12)
    plt.tight_layout(rect=[0, 0, 0.95, 0.95])
    plt.show()
############################################## GRADIENT VARIANCE ANALYSIS #####################################################


def per_sample_gradients(per_step_grads):
    """
    Returns list of (env_id, grad_tensor) for every (t,e)
    """
    per_step = per_step_grads  # [T][E][D]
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

def global_mean_from_batches(batches):
    all_grads = []
    for batch in batches:
        all_grads.extend(batch)
    return torch.stack(all_grads, dim=0).mean(dim=0)

def pearson_to_reference(ref_grad, batch, g_bar):
    return [
        pearson_corr(ref_grad, g, g_bar).item()
        for g in batch
    ]


############################################### GRADIENT NORM VARIANCE ANALYSIS #####################################################

def collect_grad_norms(per_sample_grads):
    norms = []
    for t in range(len(per_sample_grads)):
        for e in range(len(per_sample_grads[t])):
            g = per_sample_grads[t][e]
            norms.append(g.norm().item())
    return np.array(norms)

def batchwise_grad_norms(per_sample_grads, batch_size):
    """
    Returns list of arrays, one per batch.
    """
    flat = []
    for t in range(len(per_sample_grads)):
        for e in range(len(per_sample_grads[t])):
            flat.append(per_sample_grads[t][e])

    batches = []
    for i in range(0, len(flat), batch_size):
        
        batch = flat[i:i+batch_size]
        norms = [g.norm().item() for g in batch]
        batches.append(np.array(norms))
    # import pdb ; pdb.set_trace()
    return batches

def plot_norm_variance(batches, title):
    vars_ = [np.var(b) for b in batches]
    means = [np.mean(b) for b in batches]

    plt.figure(figsize=(6,4))
    plt.plot(vars_, marker='o', label='Variance')
    plt.plot(means, marker='x', label='Mean norm')
    plt.xlabel("Batch index")
    plt.ylabel("Value")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.show()


def collect_adv_by_distance(advantages, dones):
    """
    Returns dict: distance_to_done -> list of advantage values
    """
    T, E = advantages.shape
    adv_by_dist = defaultdict(list)

    for e in range(E):
        traj = []
        for t in range(T):
            traj.append(advantages[t, e].item())
            if dones[t+1, e]:
                L = len(traj)
                for i, a in enumerate(traj):
                    dist = L - i - 1
                    adv_by_dist[dist].append(a)
                traj = []

        if len(traj) > 0:
            L = len(traj)
            for i, a in enumerate(traj):
                dist = L - i - 1
                adv_by_dist[dist].append(a)

    return adv_by_dist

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


def plot_advantage_vs_distance(adv_by_dist, title):
    dists = sorted(adv_by_dist.keys())
    means = [np.mean(adv_by_dist[d]) for d in dists]
    stds  = [np.std(adv_by_dist[d]) for d in dists]

    plt.figure(figsize=(6,4))
    plt.plot(dists, means, label="Mean advantage")
    plt.fill_between(
        dists,
        np.array(means) - np.array(stds),
        np.array(means) + np.array(stds),
        alpha=0.3,
        label="±1 std"
    )
    plt.xlabel("Steps remaining until termination")
    plt.ylabel("Advantage")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.show()

def collect_gradnorm_by_distance(per_sample_grads, dones):
    """
    Returns dict: distance_to_done -> list of gradient norms
    """
    T = len(per_sample_grads)
    E = len(per_sample_grads[0])
    grad_by_dist = defaultdict(list)

    for e in range(E):
        traj = []
        for t in range(T):
            traj.append(per_sample_grads[t][e].norm().item())
            if dones[t+1, e]:
                L = len(traj)
                for i, g in enumerate(traj):
                    dist = L - i - 1
                    grad_by_dist[dist].append(g)
                traj = []

        if len(traj) > 0:
            L = len(traj)
            for i, g in enumerate(traj):
                dist = L - i - 1
                grad_by_dist[dist].append(g)

    return grad_by_dist

def plot_mean_grad(results):
    """
    results: dict[lambda] -> list or array of cosine similarities
             (e.g., cosine to batch mean, or pairwise cosines)
    """

    sns.set_theme(style="whitegrid")

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    axes = axes.flatten()

    color = sns.color_palette("tab20")[2]

    for ax, (lam, sims) in zip(axes, results.items()):
        sims = np.asarray(sims)

        ax.hist(
            sims,
            bins=40,
            alpha=0.85,
            color=color,
            edgecolor="white",
        )

        ax.axvline(0, color="black", linestyle="--", linewidth=1)

        ax.set_title(rf"$\lambda = {lam}$", fontsize=14)
        ax.set_xlabel("Pearson correlation", fontsize=12)
        ax.tick_params(axis="both", labelsize=11)

        # # Show variance explicitly (very helpful)
        # var = np.var(sims)
        # ax.text(
        #     0.02,
        #     0.95,
        #     rf"$\mathrm{{Var}} = {var:.3f}$",
        #     transform=ax.transAxes,
        #     fontsize=11,
        #     verticalalignment="top",
        #     bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
        # )

    axes[0].set_ylabel("Count", fontsize=12)

    fig.suptitle(
        "Pearson correlation of per-sample gradients to the batch mean gradient",
        fontsize=16,
        y=0.98,
    )

    plt.tight_layout()
    plt.show()
    

def plot_batch_cosine_heatmaps_lambda(results):
    """
    results: dict[lambda] -> cosine similarity matrix (B x B)
             e.g. {0.0: mat0, 0.95: mat95, 1.0: mat1}
    """

    sns.set_theme(style="white")

    lambdas = list(results.keys())

    fig = plt.figure(figsize=(16, 7))
    gs = GridSpec(
        1, 4,
        width_ratios=[1, 1, 1, 0.04],  # last column = colorbar
        wspace=0.25
    )

    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    cax = fig.add_subplot(gs[0, 3])

    cmap = sns.color_palette("RdBu", as_cmap=True)
    norm = TwoSlopeNorm(vmin=-1, vcenter=0.0, vmax=1)

    for ax, lam in zip(axes, lambdas):
        mat = results[lam]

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
        ax.set_title(rf"$\lambda = {lam}$", fontsize=15, pad=18)

        ax.tick_params(axis="y", left=True, labelleft=True)
        ax.spines["left"].set_visible(True)

    # Shared title
    fig.suptitle(
        "Pearson correlation matrix between batch mean gradients",
        fontsize=18,
        y=0.98,
    )

    # Colorbar
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label("Pearson correlation", fontsize=14)
    cbar.ax.tick_params(labelsize=12)

    fig.subplots_adjust(
        left=0.06,
        right=0.93,
        top=0.85,
        bottom=0.12
    )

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
    global_step = "450560" #450560 440320
    folder_path_batch_data = os.path.join(dir_path, "..", f"{args.folder_name}", f"{args.num_envs}-{args.num_steps}-{args.minibatch_size}-{args.gae_lambda}", "batch_data")
    data = read_batch_data(folder_path_batch_data, global_step)
    # import pdb ; pdb.set_trace()
    
    gamma = 0.99
    lam = 0.0
    new_advantages = compute_gae_from_saved(
        data[global_step]["rewards"].to(torch.float32),
        data[global_step]["values"].to(torch.float32),
        data[global_step]["dones"].to(torch.float32),
        gamma=gamma,
        lam=lam,
    )[0]
    new_advantages = normalize_advantages_batch_wise(
        new_advantages,
        batch_size=args.num_envs,
    )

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

    new_grads = per_sample_gradients_with_adv(
        actor_policy,
        data[global_step]["obs"].to(device),
        data[global_step]["actions"].to(device),
        new_advantages.to(device), param_refs
    )
    
    samples = per_sample_gradients(new_grads)
    batches = split_samples_into_batches(samples, batch_size=args.num_envs)
    g_bar = global_mean_from_batches(batches)

    ref_mean = batch_mean_gradient(batches[0])
    sims_lam0 = pearson_to_reference(ref_mean, batches[0], g_bar)

    cosine_similarity_matrix_lam0 = np.zeros((len(batches), len(batches)))
    for i in range(len(batches)):
        mean_i = batch_mean_gradient(batches[i])
        for j in range(len(batches)):
            mean_j = batch_mean_gradient(batches[j])
            sim_ij = pearson_corr(mean_i, mean_j, g_bar).item()
            cosine_similarity_matrix_lam0[i, j] = sim_ij

    # plt.figure(figsize=(8, 5))

    # for i, batch in enumerate(batches[0:1]):
    #     sims = cosine_to_reference(ref_mean, batch)
    #     plt.hist(sims, bins=40, alpha=0.5, label=f"Batch {i}", density=True)

    #     plt.axvline(0, color="black", linestyle="--")
    #     plt.xlabel("Cosine similarity to reference mean")
    #     plt.ylabel("Density")
    #     plt.xlim(-1, 1)

    #     plt.legend()
    #     plt.title(f"Per-sample gradient for num_envs {args.num_envs}, num_steps {args.num_steps}, lambda {lam}")
    #     plt.tight_layout()
    #     plt.show()

    # adv_by_dist = collect_adv_by_distance(new_advantages.cpu().numpy(), data[global_step]["dones"].numpy())
    # plot_advantage_vs_distance(
    #     adv_by_dist,
    #     title=f"Advantage vs distance to termination (λ={lam})"
    # )
    

    # grad_by_dist = collect_gradnorm_by_distance(new_grads, data[global_step]["dones"])
    # plot_advantage_vs_distance(
    #     grad_by_dist,
    #     title=f"Gradient norm vs distance to termination (λ={lam})"
    # )


    #plotting gradient variance comparison
    trajectories = separate_trajectories(data[global_step], new_grads)
    within_0 = within_traj_correlations(trajectories, g_bar=g_bar, k_steps=40)
    across_0 = across_traj_correlations(trajectories, g_bar=g_bar, num_samples=4000)
    # plot_distributions(within, across, title=f"num envs {args.num_envs}, num_steps {args.num_steps}, lambda {lam}")

    results = {}
    results[0] = (within_0, across_0)



    lam = 0.95
    new_advantages = compute_gae_from_saved(
        data[global_step]["rewards"].to(torch.float32),
        data[global_step]["values"].to(torch.float32),
        data[global_step]["dones"].to(torch.float32),
        gamma=gamma,
        lam=lam,
    )[0]
    new_advantages = normalize_advantages_batch_wise(
        new_advantages,
        batch_size=args.num_envs,
    )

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

    new_grads = per_sample_gradients_with_adv(
        actor_policy,
        data[global_step]["obs"].to(device),
        data[global_step]["actions"].to(device),
        new_advantages.to(device), param_refs
    )
    samples = per_sample_gradients(new_grads)
    batches = split_samples_into_batches(samples, batch_size=args.num_envs)
    g_bar = global_mean_from_batches(batches)
    ref_mean = batch_mean_gradient(batches[0])
    sims_lam95 = pearson_to_reference(ref_mean, batches[0], g_bar)
    cosine_similarity_matrix_lam95 = np.zeros((len(batches), len(batches)))
    for i in range(len(batches)):
        mean_i = batch_mean_gradient(batches[i])
        for j in range(len(batches)):
            mean_j = batch_mean_gradient(batches[j])
            sim_ij = pearson_corr(mean_i, mean_j, g_bar).item()
            cosine_similarity_matrix_lam95[i, j] = sim_ij






    lam = 1.0
    new_advantages = compute_gae_from_saved(
        data[global_step]["rewards"].to(torch.float32),
        data[global_step]["values"].to(torch.float32),
        data[global_step]["dones"].to(torch.float32),
        gamma=gamma,
        lam=lam,
    )[0]
    new_advantages = normalize_advantages_batch_wise(
        new_advantages,
        batch_size=args.num_envs,
    )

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

    new_grads = per_sample_gradients_with_adv(
        actor_policy,
        data[global_step]["obs"].to(device),
        data[global_step]["actions"].to(device),
        new_advantages.to(device), param_refs
    )
    samples = per_sample_gradients(new_grads)
    batches = split_samples_into_batches(samples, batch_size=args.num_envs)
    g_bar = global_mean_from_batches(batches)
    ref_mean = batch_mean_gradient(batches[0])
    sims_lam1 = pearson_to_reference(ref_mean, batches[0], g_bar)
    cosine_similarity_matrix_lam1 = np.zeros((len(batches), len(batches)))
    for i in range(len(batches)):
        mean_i = batch_mean_gradient(batches[i])
        for j in range(len(batches)):
            mean_j = batch_mean_gradient(batches[j])
            sim_ij = pearson_corr(mean_i, mean_j, g_bar).item()
            cosine_similarity_matrix_lam1[i, j] = sim_ij

    k = [0,0.95,1.0]
    heatmap_results = {
        0.0: cosine_similarity_matrix_lam0,
        0.95: cosine_similarity_matrix_lam95,
        1.0: cosine_similarity_matrix_lam1,
    }

    plot_batch_cosine_heatmaps_lambda(heatmap_results)

    # plot_mean_grad(results)



    trajectories = separate_trajectories(data[global_step], new_grads)
    within_1 = within_traj_correlations(trajectories, g_bar=g_bar, k_steps=40)
    across_1 = across_traj_correlations(trajectories, g_bar=g_bar, num_samples=4000)
    corr_results = {
        0.0: (within_0, across_0),
        1.0: (within_1, across_1),
    }


    plot_distributions_grid(corr_results)

    # gradient variance analysis

    # samples = per_sample_gradients(new_grads)
    # batches = split_samples_into_batches(samples, batch_size=args.num_envs)
    # cosine_similarity_matrix = np.zeros((len(batches), len(batches)))
    # for i in range(len(batches)):
    #     mean_i = batch_mean_gradient(batches[i])
    #     for j in range(len(batches)):
    #         mean_j = batch_mean_gradient(batches[j])
    #         sim_ij = cosine_sim(mean_i, mean_j).item()
    #         cosine_similarity_matrix[i, j] = sim_ij
    # # plot heatmap
    # cmap = sns.color_palette("RdBu", as_cmap=True)
    # norm = TwoSlopeNorm(vmin=-1, vcenter=0.0, vmax=1)
    # plt.figure(figsize=(6,5))
    # plt.imshow(cosine_similarity_matrix, cmap=cmap, norm=norm)
    # plt.colorbar(label='Cosine Similarity')
    # plt.xlabel("Batch index")
    # plt.ylabel("Batch index")
    # plt.title(f"Cosine similarity matrix between batch mean gradients \n (num_envs {args.num_envs}, num_steps {args.num_steps}, lambda {lam})")
    # plt.tight_layout()
    # plt.show()



    # ref_mean = batch_mean_gradient(batches[0])

    # plt.figure(figsize=(8, 5))

    # for i, batch in enumerate(batches[0:1]):
    #     sims = cosine_to_reference(ref_mean, batch)
    #     plt.hist(sims, bins=40, alpha=0.5, label=f"Batch {i}", density=True)

    #     plt.axvline(0, color="black", linestyle="--")
    #     plt.xlabel("Cosine similarity to reference mean")
    #     plt.ylabel("Density")
    #     plt.xlim(-1, 1)

    #     plt.legend()
    #     plt.title(f"Per-sample gradient for num_envs {args.num_envs}, num_steps {args.num_steps}, lambda {lam}")
    #     plt.tight_layout()
    #     plt.show()


    # gradient norm variance analysis
    # all_norms = collect_grad_norms(new_grads)
   
    # print(f"Overall gradient norm: mean {np.mean(all_norms):.4f}, var {np.var(all_norms):.4f}")
    # batches_norms = batchwise_grad_norms(new_grads, batch_size=args.num_steps*args.num_envs)
    # plot_norm_variance(batches_norms, title=f"norm variance (num_envs {args.num_envs}, num_steps {args.num_steps}, lambda {lam})")   

    




