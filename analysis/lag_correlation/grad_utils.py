import torch
from typing import List


def normalize_advantages_batch_wise(advantages, batch_size, eps=1e-8):
    """
    Normalize saved advantages per group of batch_size envs independently.
    advantages: [T, E]
    """
    num_batches = advantages.shape[1] // batch_size
    normalized = torch.zeros_like(advantages)
    for i in range(num_batches):
        batch_adv = advantages[:, i * batch_size:(i + 1) * batch_size]
        flat = batch_adv.reshape(-1)
        mean = flat.mean()
        std = flat.std(unbiased=False)
        normalized[:, i * batch_size:(i + 1) * batch_size] = (batch_adv - mean) / (std + eps)
    return normalized


def calc_per_sample_gradients(agent, obs, actions, advantages, param_refs):
    """
    Compute per-sample gradients for all (t, e) pairs.
    Returns: [T][E] list of flat gradient tensors
    """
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
                loss, param_refs, retain_graph=True, allow_unused=True
            )
            flat_grad = torch.cat([
                g.flatten() if g is not None else torch.zeros_like(p.flatten())
                for g, p in zip(grads, param_refs)
            ])
            per_sample_grads[t][e] = flat_grad.detach().cpu()

    return per_sample_grads


def separate_trajectories(dones, per_sample_grads):
    """
    Split per-sample gradients into per-episode trajectories using done flags.

    Args:
        dones: [T+1, E] tensor
        per_sample_grads: [T][E] list of flat gradient tensors

    Returns:
        List of trajectories, each a list of gradient tensors
    """
    num_steps = dones.shape[0] - 1
    num_envs = dones.shape[1]
    trajectories = []

    for env_id in range(num_envs):
        grad_list = []
        for step in range(num_steps):
            g = per_sample_grads[step][env_id]
            if not isinstance(g, torch.Tensor):
                g = torch.tensor(g)
            grad_list.append(g.reshape(-1).to(torch.float32))
            if dones[step + 1, env_id]:
                trajectories.append(grad_list)
                grad_list = []
        if len(grad_list) > 0:
            trajectories.append(grad_list)

    return trajectories


def global_mean(trajectories: List[List[torch.Tensor]]) -> torch.Tensor:
    grads = [g for traj in trajectories for g in traj]
    return torch.stack(grads, dim=0).mean(dim=0)
