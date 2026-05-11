#read .pt file

import torch
import os
# KMP_DUPLICATE_LIB_OK=TRUE
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import random

from analysis.gradient_correlation.config import get_config
from analysis.gradient_correlation.correlation_calc_utils import autocorrelation_within_traj, cross_correlation_across_traj
from analysis.gradient_correlation.plotting_utils import plot_distributions_grid


def parse_args(args, parser):
    all_args = parser.parse_known_args(args)[0]
    return all_args

def read_batch_data(folder_path, global_step = None):
    """
    Reads a batch of data from a .pt file.

    Args:
        folder_path (str): The path to the folder containing .pt with name "fb_global_<number>.pt files.
    Returns:
        data (dict): The data loaded from the .pt file.
    """
    data = {}
    if global_step is not None:
        file_name = f"fb_global_{global_step}.pt"
        file_path = os.path.join(folder_path, file_name)
        data[global_step] = torch.load(file_path)
        return data

    # read all .pt files in the folder and save them in dict data with key as the number in the file name
    data = {}
    # Loop through all files in the folder
  
    for file_name in os.listdir(folder_path):
        if file_name.endswith(".pt") and file_name.startswith("fb_global_"):
            # Extract the number from the file name
            global_step = file_name[len("fb_global_"):-len(".pt")]
            # Load the .pt file
            file_path = os.path.join(folder_path, file_name)
            data[global_step] = torch.load(file_path)
    
    return data


def group_gradients_by_trajectory(batch_data):
    """
    batch_data: dict with keys 'dones', 'observations', 'actions', etc.

    Split per-sample gradients into per-episode trajectories using done flags.
    For each environment stream, gradients are appended step-by-step until
    dones[t+1, env_id] is True, which marks an episode boundary; that gradient
    is included as the final step of the trajectory, then a new trajectory starts.
    Any unfinished tail at rollout end is also kept as a trajectory.

    Returns: List[List[Tensor]] where each inner list is the sequence of per-step 
    gradient vectors for one trajectory (episode segment).
    """
    # import pdb ; pdb.set_trace()
    dones = batch_data['dones']  # [T+1, E]
    per_step_gradients = batch_data['per_sample_gradients']  # [T, E, ...]
    
    num_steps, num_envs = dones.shape[0] - 1, dones.shape[1]
    trajectories = []
    for env_id in range(num_envs):
        grad_list = []
        for step_num in range(num_steps):
            if dones[step_num+1, env_id]:
                grad_list.append(per_step_gradients[step_num][env_id])
                trajectories.append(grad_list)
                grad_list = []
            else:
                grad_list.append(per_step_gradients[step_num][env_id])
        if step_num == num_steps - 1 and len(grad_list) > 0:
            trajectories.append(grad_list)
    return trajectories

def batch_mean_gradient(trajectories):
    """
    mean gradient of all steps of all trajectories 
    """
    all_grads = []
    for traj in trajectories:
        all_grads.extend(traj)
    return torch.stack(all_grads, dim=0).mean(dim=0)




def compute_results_for_lag(
    data, lag_vals_list
):
    # Build episode-wise gradient trajectories by splitting at done boundaries.
    trajectories = group_gradients_by_trajectory(data)
    # mean gradient for all steps for all trajectories
    g_bar = batch_mean_gradient(trajectories)

    results = {}
    for lag in lag_vals_list:
        within = autocorrelation_within_traj(trajectories, g_bar=g_bar, lag=lag)
        across = cross_correlation_across_traj(
            trajectories,
            g_bar=g_bar,
            lag=lag,
            num_samples=len(within),
        )
        results[lag] = (within, across)
    return results


def main(args):
    parser = get_config()
    all_args = parse_args(args, parser)

    script_dir_path = os.path.dirname(os.path.abspath(__file__))
    batch_data_dir = os.path.join(
        script_dir_path,
        "..", "..",
        f"{all_args.data_dir}",
        f"{all_args.num_envs}-{all_args.num_steps}-{all_args.minibatch_size}-{all_args.gae_lambda}",
        "batch_data",
    )

    global_steps = ["399360", "450560"]
    lag_values_dict = {
        "399360": [1, 3, 5, 7],
        "450560": [1, 5, 10, 40],
    }
    

    for global_step in global_steps:
        data = read_batch_data(batch_data_dir, global_step)[global_step]
        lag_vals = lag_values_dict.get(global_step, [1, 5, 10, 20]) #default lag values [1, 5, 10, 20]

        correlation_values = compute_results_for_lag(
            data = data,
            lag_vals_list=lag_vals
        )

        plot_distributions_grid(correlation_values, int(global_step))



if __name__ == "__main__":
    import sys
    main(sys.argv[1:])

    
