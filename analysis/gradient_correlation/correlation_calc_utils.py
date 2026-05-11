import torch
import random

def corr(a, b, eps=1e-8):
    return torch.dot(a, b) / (a.norm() * b.norm() + eps)

def pearson_corr_with_batch_mean(g_i, g_j, g_bar, eps=1e-8):
    g_i_centered = g_i - g_bar
    g_j_centered = g_j - g_bar
    return corr(g_i_centered, g_j_centered, eps=eps)



def autocorrelation_within_traj(trajectories, g_bar, lag=1):
    print(len(trajectories), "trajectories found.")
    sims = []
    for traj in trajectories:
        for t in range(len(traj) - lag):
            sims.append(
                pearson_corr_with_batch_mean(traj[t], traj[t + lag], g_bar).item()
            )
    return sims



def cross_correlation_across_traj(trajectories, g_bar, lag=1, num_samples=1000):
    """
    Randomly sample gradient pairs from different trajectories with lag k:
    pick g_i from (traj_a, t) and g_j from (traj_b, t + k), where traj_a != traj_b.
    """
    sims = []
    num_trajs = len(trajectories)
    if num_trajs < 2:
        return sims

    valid_pairs = []
    for i in range(num_trajs):
        for j in range(num_trajs):
            if i == j:
                continue
            max_t = min(len(trajectories[i]), len(trajectories[j]) - lag)
            if max_t > 0:
                valid_pairs.append((i, j, max_t))

    if not valid_pairs:
        return sims

    for _ in range(num_samples):
        i, j, max_t = random.choice(valid_pairs)
        t = random.randrange(max_t)
        g1 = trajectories[i][t]
        g2 = trajectories[j][t + lag]
        sims.append(pearson_corr_with_batch_mean(g1, g2, g_bar).item())

    return sims