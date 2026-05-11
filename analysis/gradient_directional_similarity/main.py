import torch
import os
# KMP_DUPLICATE_LIB_OK=TRUE
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import numpy as np

from collections import defaultdict
from training.envs import make_env
import gymnasium as gym
from analysis.gradient_directional_similarity.config import get_config
from analysis.gradient_directional_similarity.load_utils import read_batch_data, load_policy


def parse_args(args, parser):
    # fmt: off
    all_args = parser.parse_known_args(args)[0]
    return all_args



def cosine_sim(a, b, eps=1e-8):
    return torch.dot(a, b) / (a.norm() * b.norm() + eps)


def flatten_gradients_list(per_sample_gradients):
    """
    Returns list of (env_id, grad_tensor) for every (t,e)
    """
    
    T = len(per_sample_gradients)
    E = len(per_sample_gradients[0])
    grads = []
    for e in range(E):
        for t in range(T):
            grads.append((e, per_sample_gradients[t][e]))
    return grads


def split_gradients_into_batches(samples, batch_size):
    """
    Groups per-sample gradients into batches to analyze gradient variance.
    
    In the actual training run, we used one specific batch (e.g., batch 0) for 
    backpropagation. But we want to understand: what if we had collected a 
    different batch instead? How much would the gradient have differed?
    
    This function divides the collected gradients into separate batches, where
    each batch represents a hypothetical alternative training batch. By comparing
    the mean gradient across these batches, we can measure how much the gradient
    estimate varies depending on which batch of data we happened to collect.
    
    Example with 16 total_num_envs and 4 as num_envs :
    - Batch 0: envs 0-3  (what we actually used for training)
    - Batch 1: envs 4-7  (hypothetical: if we'd collected this instead)
    - Batch 2: envs 8-11 (hypothetical: if we'd collected this instead)
    - Batch 3: envs 12-15 (hypothetical: if we'd collected this instead)
    
    Args:
        samples: List of (env_id, gradient) tuples
        batch_size: Number of environments per batch (typically num_envs)
    
    Returns:
        List of batches, where each batch is a list of gradient tensors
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






def normalize_advantages_batch_wise(advantages, batch_size, eps=1e-8):
    """
    advantages: Tensor of shape [T, E]
    Normalizes over the full batch (all time steps and envs)
    """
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


def calculate_normalized_grads(agent, obs, actions, advantages, param_refs):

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




def main(args):
    parser = get_config()
    all_args = parse_args(args, parser)
    device = torch.device("cuda" if all_args.cuda and torch.cuda.is_available() else "cpu")
    
    dir_path = os.path.dirname(os.path.abspath(__file__))

    envs = gym.vector.SyncVectorEnv(
        [make_env(all_args.gym_id, all_args.seed + i) for i in range(all_args.num_envs)]
    ) 
    
    global_step = all_args.global_step

    batch_data_dir = os.path.join(dir_path, 
                        "..", "..", f"{all_args.data_dir}", 
                        f"{all_args.num_envs}-{all_args.num_steps}-{all_args.minibatch_size}-{all_args.gae_lambda}", 
                        "batch_data")
    data = read_batch_data(batch_data_dir, global_step)[global_step]
    policy_dir = os.path.join(dir_path, 
                        "..", "..", f"{all_args.data_dir}", 
                        f"{all_args.num_envs}-{all_args.num_steps}-{all_args.minibatch_size}-{all_args.gae_lambda}", 
                        "policies")
    actor_policy = load_policy(policy_dir, global_step, envs, device=device)
    param_refs = []
    for name, param in actor_policy.named_parameters():
        if param.requires_grad:
            param_refs.append(param)

    # we use the saved advantages value, normalize it and then calculate gradients
    advantages = data["advantages"].to(torch.float32)
    advantages_normalized = normalize_advantages_batch_wise(advantages, batch_size=all_args.num_envs)
    grads_normalized = calculate_normalized_grads(
        actor_policy,
        data["obs"].to(device),
        data["actions"].to(device),
        advantages_normalized.to(device), param_refs
    )
    flattened_list = flatten_gradients_list(grads_normalized)
    gradients_batched = split_gradients_into_batches(flattened_list, batch_size=all_args.num_envs)


    cosine_sim_matrix = np.zeros((len(gradients_batched), len(gradients_batched)))
    for i, batch_i in enumerate(gradients_batched):
        for j, batch_j in enumerate(gradients_batched):
            sim = cosine_sim(
                batch_mean_gradient(batch_i),
                batch_mean_gradient(batch_j)
            ).item()
            cosine_sim_matrix[i, j] = sim   


    # save this 
    save_dir = os.path.join(dir_path, "matrix_data", f"cosine_sim_matrix_{all_args.num_envs}x{all_args.num_steps}.npy")
    np.save(save_dir, cosine_sim_matrix)


if __name__ == "__main__":
    import sys
    main(sys.argv[1:])
    