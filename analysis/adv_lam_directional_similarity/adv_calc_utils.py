import torch

def compute_gae(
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