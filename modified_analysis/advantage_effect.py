import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch
import argparse
from ppo_continuous import Agent
import gymnasium as gym
import numpy as np
import random
from matplotlib import pyplot as plt
from collections import defaultdict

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









def cosine_sim(a, b, eps=1e-8):
    return torch.dot(a, b) / (a.norm() * b.norm() + eps)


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
    plt.figure(figsize=(8, 5))

    plt.hist(within, bins=50, alpha=0.6, label="Within trajectory", density=True)
    plt.hist(across, bins=50, alpha=0.6, label="Across trajectories", density=True)

    if shuffled is not None:
        plt.hist(shuffled, bins=50, alpha=0.6, label="Shuffled within", density=True)

    plt.axvline(0, color="black", linestyle="--", linewidth=1)
    plt.xlabel("Cosine similarity")
    plt.ylabel("Density")
    plt.legend()
    plt.title("Gradient cosine similarity distributions")
    plt.tight_layout()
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

def cosine_to_reference(ref_grad, batch):
    return [
        cosine_sim(ref_grad, g).item()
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

if __name__ == "__main__":
    args = parse_args()
    args.gym_id = "Pendulum-v1"
    args.folder_name = "pendulum"
    args.num_envs = 16
    args.num_steps = 64
    args.minibatch_size = 256
    args.gae_lambda = 0.95

    dir_path = os.path.dirname(os.path.abspath(__file__))
    #399360, 737280
    global_step = "737280"
    folder_path_batch_data = os.path.join(dir_path, "..", f"{args.folder_name}", f"{args.num_envs}-{args.num_steps}-{args.minibatch_size}-{args.gae_lambda}", "batch_data")
    data = read_batch_data(folder_path_batch_data, global_step)

    
    gamma = 0.99
    lam = 0.0
    new_advantages = compute_gae_from_saved(
        data[global_step]["rewards"].to(torch.float32),
        data[global_step]["values"].to(torch.float32),
        data[global_step]["dones"].to(torch.float32),
        gamma=gamma,
        lam=lam,
    )[0]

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
    
    #cross_check with old per-sample grads
    old_per_sample_grads = data[global_step]["per_sample_gradients"]
    old = old_per_sample_grads[0][0].float()
    new = new_grads[0][0].cpu().float()

    print(sum(old == new), len(old), "elements match between old and new per-sample gradients.")
    
    #plotting gradient variance comparison
    trajectories = separate_trajectories(data[global_step], new_grads)
    # within = within_traj_cosines(trajectories, k_steps=1)
    # across = across_traj_cosines(trajectories, num_samples=2000)
    # plot_distributions(within, across)


    # gradient variance analysis

    # samples = per_sample_gradients(new_grads)
    # batches = split_samples_into_batches(samples, batch_size=args.num_envs)

    # ref_mean = batch_mean_gradient(batches[0])

    # plt.figure(figsize=(8, 5))

    # for i, batch in enumerate(batches):
    #     sims = cosine_to_reference(ref_mean, batch)
    #     plt.hist(sims, bins=40, alpha=0.5, label=f"Batch {i}", density=True)

    # plt.axvline(0, color="black", linestyle="--")
    # plt.xlabel("Cosine similarity to reference mean")
    # plt.ylabel("Density")
    # plt.legend()
    # plt.title(f"Per-sample gradient for num_envs {args.num_envs}, num_steps {args.num_steps}, lambda {lam}")
    # plt.tight_layout()
    # plt.show()


    # gradient norm variance analysis
    all_norms = collect_grad_norms(new_grads)
   
    print(f"Overall gradient norm: mean {np.mean(all_norms):.4f}, var {np.var(all_norms):.4f}")
    batches_norms = batchwise_grad_norms(new_grads, batch_size=args.num_steps*args.num_envs)
    plot_norm_variance(batches_norms, title=f"norm variance (num_envs {args.num_envs}, num_steps {args.num_steps}, lambda {lam})")   

    




