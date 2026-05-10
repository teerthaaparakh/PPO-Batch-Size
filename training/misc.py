import torch
import numpy as np
import os
import random

def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


def set_random_seeds(all_args):
    random.seed(all_args.seed)
    np.random.seed(all_args.seed)
    torch.manual_seed(all_args.seed)
    torch.backends.cudnn.deterministic = all_args.torch_deterministic


def setup_output_dirs(all_args, run_name):
    save_root = os.path.join(all_args.save_dir, run_name)
    batch_data_root = os.path.join(save_root, "batch_data")
    policies_root = os.path.join(save_root, "policies")
    os.makedirs(batch_data_root, exist_ok=True)
    os.makedirs(policies_root, exist_ok=True)
    return batch_data_root, policies_root
