import os
import torch
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import gymnasium as gym
from training.envs import make_env
from analysis.adv_lam_traj_correlation.config import get_config
from analysis.adv_lam_traj_correlation.load_utils import read_batch_data, load_policy
from analysis.adv_lam_traj_correlation.adv_calc_utils import compute_gae, normalize_advantages_batch_wise
from analysis.adv_lam_traj_correlation.corr_calc_utils import (
    calc_per_sample_gradients,
    separate_trajectories,
    global_mean,
    within_traj_correlations,
    across_traj_correlations,
)
from analysis.adv_lam_traj_correlation.plot_utils import plot_distributions_grid


def parse_args(args, parser):
    all_args = parser.parse_known_args(args)[0]
    return all_args


def compute_corr_for_lam(all_args, lam, data, actor_policy, param_refs, device, k_steps=40, num_across_samples=4000):
    """
    For a given lambda:
    - Recomputes advantages with that lambda
    - Normalizes advantages
    - Computes per-sample gradients
    - Splits into trajectories
    - Returns within and across trajectory Pearson correlations
    """
    advantages = compute_gae(
        data["rewards"].to(torch.float32),
        data["values"].to(torch.float32),
        data["dones"].to(torch.float32),
        gamma=all_args.gamma,
        lam=lam,
    )[0]
    normalized_advantages = normalize_advantages_batch_wise(advantages, batch_size=all_args.num_envs)

    per_sample_grads = calc_per_sample_gradients(
        actor_policy,
        data["obs"].to(device),
        data["actions"].to(device),
        normalized_advantages.to(device),
        param_refs,
    )

    trajectories = separate_trajectories(data["dones"], per_sample_grads)
    g_bar = global_mean(trajectories)

    within = within_traj_correlations(trajectories, g_bar=g_bar, k_steps=k_steps)
    across = across_traj_correlations(trajectories, g_bar=g_bar, num_samples=num_across_samples)

    return within, across


def main(args):
    parser = get_config()
    all_args = parse_args(args, parser)
    device = torch.device("cuda" if all_args.cuda and torch.cuda.is_available() else "cpu")

    dir_path = os.path.dirname(os.path.abspath(__file__))
    global_step = all_args.global_step

    envs = gym.vector.SyncVectorEnv(
        [make_env(all_args.gym_id, all_args.seed + i) for i in range(all_args.num_envs)]
    )

    batch_data_dir = os.path.join(
        dir_path, "..", "..",
        f"{all_args.data_dir}",
        f"{all_args.num_envs}-{all_args.num_steps}-{all_args.minibatch_size}-{all_args.gae_lambda}",
        "batch_data",
    )
    data = read_batch_data(batch_data_dir, global_step)[global_step]

    policy_dir = os.path.join(
        dir_path, "..", "..",
        f"{all_args.data_dir}",
        f"{all_args.num_envs}-{all_args.num_steps}-{all_args.minibatch_size}-{all_args.gae_lambda}",
        "policies",
    )
    actor_policy = load_policy(policy_dir, global_step, envs, device=device)
    param_refs = [p for p in actor_policy.parameters() if p.requires_grad]

    within_lam0, across_lam0 = compute_corr_for_lam(all_args, lam=0.0, data=data,
                                                      actor_policy=actor_policy, param_refs=param_refs, device=device)
    within_lam1, across_lam1 = compute_corr_for_lam(all_args, lam=1.0, data=data,
                                                      actor_policy=actor_policy, param_refs=param_refs, device=device)

    corr_results = {
        0.0: (within_lam0, across_lam0),
        1.0: (within_lam1, across_lam1),
    }

    plot_distributions_grid(corr_results)


if __name__ == "__main__":
    import sys
    main(sys.argv[1:])
