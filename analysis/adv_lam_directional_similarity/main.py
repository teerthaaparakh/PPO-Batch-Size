import torch
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import numpy as np
import gymnasium as gym
from analysis.adv_lam_directional_similarity.load_utils import read_batch_data, load_policy
from training.envs import make_env
from analysis.adv_lam_directional_similarity.config import get_config
from analysis.adv_lam_directional_similarity.adv_calc_utils import compute_gae, normalize_advantages_batch_wise
from analysis.adv_lam_directional_similarity.grad_calc_utils import (
    cosine_sim,
    cosine_to_reference,
    batch_mean_gradient,
    split_gradients_into_batches,
    calc_per_sample_gradients,
    flatten_gradients_list,
)
from analysis.adv_lam_directional_similarity.plot_utils import plot_cosine_heatmaps, plot_mean_grad

def parse_args(args, parser):
    all_args = parser.parse_known_args(args)[0]
    return all_args


def cosine_similarity_lam(all_args, lam, data, actor_policy, param_refs, device):
    new_advantages = compute_gae(
                    data["rewards"].to(torch.float32),
                    data["values"].to(torch.float32),
                    data["dones"].to(torch.float32),
                    gamma=all_args.gamma,
                    lam=lam,
                )[0]
    normalized_advantages = normalize_advantages_batch_wise(
        new_advantages,
        batch_size=all_args.num_envs,
    )
    new_grads = calc_per_sample_gradients(
        actor_policy,
        data["obs"].to(device),
        data["actions"].to(device),
        normalized_advantages.to(device), param_refs
    )
    flattened_list = flatten_gradients_list(new_grads)
    gradient_batches = split_gradients_into_batches(flattened_list, batch_size=all_args.num_envs)
    cosine_similarity_matrix= np.zeros((len(gradient_batches), len(gradient_batches)))
    for i in range(len(gradient_batches)):
        mean_i = batch_mean_gradient(gradient_batches[i])
        for j in range(len(gradient_batches)):
            mean_j = batch_mean_gradient(gradient_batches[j])
            sim_ij = cosine_sim(mean_i, mean_j).item()
            cosine_similarity_matrix[i, j] = sim_ij
    return gradient_batches, cosine_similarity_matrix




def main(args):
    parser = get_config()
    all_args = parse_args(args, parser)
    device = torch.device("cuda" if all_args.cuda and torch.cuda.is_available() else "cpu")

    dir_path = os.path.dirname(os.path.abspath(__file__))
    global_step = all_args.global_step
    # env setup
    envs = gym.vector.SyncVectorEnv(
        [make_env(all_args.gym_id, all_args.seed + i) for i in range(all_args.num_envs)]
    )


    batch_data_dir = os.path.join(dir_path, "..", "..", f"{all_args.data_dir}", f"{all_args.num_envs}-{all_args.num_steps}-{all_args.minibatch_size}-{all_args.gae_lambda}", "batch_data")
    data = read_batch_data(batch_data_dir, global_step)[global_step]
    
    folder_path_policy = os.path.join(dir_path, "..", "..", f"{all_args.data_dir}", f"{all_args.num_envs}-{all_args.num_steps}-{all_args.minibatch_size}-{all_args.gae_lambda}", "policies")
    actor_policy = load_policy(folder_path_policy, global_step, envs, device=device)
    
    param_refs = []
    for name, param in actor_policy.named_parameters():
        if param.requires_grad:
            param_refs.append(param)

    

    gradient_batches_lam0, cosine_similarity_matrix_lam0 = \
                cosine_similarity_lam(all_args, 0.0, data, actor_policy, param_refs, device)
    gradient_batches_lam95, cosine_similarity_matrix_lam95 = \
                cosine_similarity_lam(all_args, 0.95, data, actor_policy, param_refs, device)
    gradient_batches_lam1, cosine_similarity_matrix_lam1 = \
                cosine_similarity_lam(all_args, 1.0, data, actor_policy, param_refs, device)
  
    k = [0,0.95,1.0]
    results = {
        0.0: cosine_similarity_matrix_lam0,
        0.95: cosine_similarity_matrix_lam95,
        1.0: cosine_similarity_matrix_lam1,
    }

    plot_cosine_heatmaps(results)

    ##########################################################################################
    ##########################################################################################

    # Compute how aligned each individual gradient in batch 0 is with the
    # mean gradient of batch 0. High similarity means the batch is internally
    # consistent — all samples are pushing the policy in roughly the same direction.

    ref_mean0 = batch_mean_gradient(gradient_batches_lam0[0])
    sims_lam0 = cosine_to_reference(ref_mean0, gradient_batches_lam0[0])

    ref_mean95 = batch_mean_gradient(gradient_batches_lam95[0])
    sims_lam95 = cosine_to_reference(ref_mean95, gradient_batches_lam95[0])

    ref_mean1 = batch_mean_gradient(gradient_batches_lam1[0])
    sims_lam1 = cosine_to_reference(ref_mean1, gradient_batches_lam1[0])

    mean_grad_results = {
        0.0:  sims_lam0,
        0.95: sims_lam95,
        1.0:  sims_lam1,
    }
    plot_mean_grad(mean_grad_results)




if __name__ == "__main__":
    import sys
    main(sys.argv[1:])

   


