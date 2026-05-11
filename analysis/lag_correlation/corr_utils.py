import numpy as np
import torch
from typing import Dict, List, Tuple

def calc_within_corr(trajectories, g_bar, lag):
    dots = []
    norm_i_sq = []
    norm_j_sq = []
    
    for traj in trajectories:
        if len(traj) <= lag:
            continue
        for t in range(len(traj) - lag):
            gi = traj[t] - g_bar
            gj = traj[t + lag] - g_bar
            dots.append(torch.dot(gi, gj).item())
            norm_i_sq.append(torch.dot(gi, gi).item())
            norm_j_sq.append(torch.dot(gj, gj).item())

    if not dots:
        return float("nan"), 0

    denom = np.sqrt(np.mean(norm_i_sq) * np.mean(norm_j_sq))
    return float(np.mean(dots) / denom)



def calc_across_corr(trajectories: List[List[torch.Tensor]], g_bar: torch.Tensor, lag: int) -> Tuple[float, int]:
    dots = []
    norm_i_sq = []
    norm_j_sq = []
    num_trajs = len(trajectories)

    for i in range(num_trajs):
        for j in range(num_trajs):
            if i == j:
                continue
            max_t = min(len(trajectories[i]), len(trajectories[j]) - lag)
            if max_t <= 0:
                continue
            for t in range(max_t):
                gi = trajectories[i][t] - g_bar
                gj = trajectories[j][t + lag] - g_bar
                dots.append(torch.dot(gi, gj).item())
                norm_i_sq.append(torch.dot(gi, gi).item())
                norm_j_sq.append(torch.dot(gj, gj).item())

    if not dots:
        return float("nan"), 0
    denom = np.sqrt(np.mean(norm_i_sq) * np.mean(norm_j_sq))
    return float(np.mean(dots) / denom)



def calc_across_corr_sampled(
    trajectories: List[List[torch.Tensor]],
    g_bar: torch.Tensor,
    lag: int,
    num_samples: int,
    rng: np.random.Generator,
) -> Tuple[float, int]:
    num_trajs = len(trajectories)
    weighted_pairs = []
    weights = []

    for i in range(num_trajs):
        for j in range(num_trajs):
            if i == j:
                continue
            max_t = min(len(trajectories[i]), len(trajectories[j])  - lag )  # symmetric fix
            if max_t > 0:
                weighted_pairs.append((i, j, max_t))
                weights.append(max_t)

    if not weighted_pairs:
        return float("nan"), 0

    
    probs = np.array(weights, dtype=np.float64)
    probs /= probs.sum()

    dots = []
    norm_i_sq = []
    norm_j_sq = []

    pair_idx_samples = rng.choice(len(weighted_pairs), size=num_samples, replace=True, p=probs)
    for pair_idx in pair_idx_samples:
        i, j, max_t = weighted_pairs[pair_idx]
        t = int(rng.integers(0, max_t))
        gi = trajectories[i][t] - g_bar
        gj = trajectories[j][t + lag] - g_bar
        dots.append(torch.dot(gi, gj).item())
        norm_i_sq.append(torch.dot(gi, gi).item())
        norm_j_sq.append(torch.dot(gj, gj).item())

    denom = np.sqrt(np.mean(norm_i_sq) * np.mean(norm_j_sq))
    return float(np.mean(dots) / denom)
