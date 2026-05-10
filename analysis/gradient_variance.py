#read .pt file

import torch
import os
# KMP_DUPLICATE_LIB_OK=TRUE
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import pdb
import argparse
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
import random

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

def cosine_sim(a, b, eps=1e-8):
    return torch.dot(a, b) / (a.norm() * b.norm() + eps)


def per_sample_gradients(batch_data):
    """
    Returns list of (env_id, grad_tensor) for every (t,e)
    """
    per_step = batch_data["per_sample_gradients"]  # [T][E][D]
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
    global_step = "399360"
    folder_path_batch_data = os.path.join(dir_path, "..", f"{args.folder_name}", f"{args.num_envs}-{args.num_steps}-{args.minibatch_size}-{args.gae_lambda}", "batch_data")
    data = read_batch_data(folder_path_batch_data, global_step)
  
    

    samples = per_sample_gradients(data[global_step])
    batches = split_samples_into_batches(samples, batch_size=args.num_envs)

    ref_mean = batch_mean_gradient(batches[0])

    plt.figure(figsize=(8, 5))

    for i, batch in enumerate(batches):
        sims = cosine_to_reference(ref_mean, batch)
        plt.hist(sims, bins=40, alpha=0.5, label=f"Batch {i}")

    plt.axvline(0, color="black", linestyle="--")
    plt.xlabel("Cosine similarity to reference mean")
    plt.ylabel("Density")
    plt.legend()
    plt.title(f"Per-sample gradient for num_envs {args.num_envs}, num_steps {args.num_steps}")
    plt.tight_layout()
    plt.show()