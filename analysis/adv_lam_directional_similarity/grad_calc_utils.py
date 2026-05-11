import torch
from collections import defaultdict


def calc_per_sample_gradients(agent, obs, actions, advantages, param_refs):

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


def cosine_sim(a, b, eps=1e-8):
    return torch.dot(a, b) / (a.norm() * b.norm() + eps)

def cosine_to_reference(ref_grad, batch):
    return [
        cosine_sim(ref_grad, g).item()
        for g in batch
    ]

# def group_gradients_by_trajectory(batch_data):
#     """
#     batch_data: dict with keys 'dones', 'observations', 'actions', etc.

#     Split per-sample gradients into per-episode trajectories using done flags.
#     For each environment stream, gradients are appended step-by-step until
#     dones[t+1, env_id] is True, which marks an episode boundary; that gradient
#     is included as the final step of the trajectory, then a new trajectory starts.
#     Any unfinished tail at rollout end is also kept as a trajectory.

#     Returns: List[List[Tensor]] where each inner list is the sequence of per-step 
#     gradient vectors for one trajectory (episode segment).
#     """
#     # import pdb ; pdb.set_trace()
#     dones = batch_data['dones']  # [T+1, E]
#     per_step_gradients = batch_data['per_sample_gradients']  # [T, E, ...]
    
#     num_steps, num_envs = dones.shape[0] - 1, dones.shape[1]
#     trajectories = []
#     for env_id in range(num_envs):
#         grad_list = []
#         for step_num in range(num_steps):
#             if dones[step_num+1, env_id]:
#                 grad_list.append(per_step_gradients[step_num][env_id])
#                 trajectories.append(grad_list)
#                 grad_list = []
#             else:
#                 grad_list.append(per_step_gradients[step_num][env_id])
#         if step_num == num_steps - 1 and len(grad_list) > 0:
#             trajectories.append(grad_list)
#     return trajectories










# def within_traj_cosines(trajectories, k_steps=1):
#     print(len(trajectories), "trajectories found.")
#     sims = []
    
#     for traj in trajectories:
#         for t in range(len(traj) - k_steps):
#             sims.append(
#                 cosine_sim(traj[t], traj[t + k_steps]).item()
#             )
#     return sims

# def across_traj_cosines(trajectories, num_samples=1000):
#     """
#     Randomly sample gradient pairs from different trajectories.
#     """
#     sims = []

#     # Pre-collect gradients by trajectory
#     traj_grads = [
#         [(traj_id, g) for g in traj]
#         for traj_id, traj in enumerate(trajectories)
#     ]

#     num_trajs = len(traj_grads)

#     for _ in range(num_samples):
#         # choose two DIFFERENT trajectories
#         i, j = random.sample(range(num_trajs), 2)

#         g1 = random.choice(traj_grads[i])[1]
#         g2 = random.choice(traj_grads[j])[1]

#         sims.append(cosine_sim(g1, g2).item())

#     return sims