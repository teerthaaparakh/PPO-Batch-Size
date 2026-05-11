import os
import torch
from training.agent import Agent


def list_batch_files(batch_dir):
    files = []
    for file_name in os.listdir(batch_dir):
        if file_name.startswith("fb_global_") and file_name.endswith(".pt"):
            files.append(os.path.join(batch_dir, file_name))
    files.sort()
    return files


def read_batch_file(file_path):
    return torch.load(file_path, map_location="cpu", weights_only=False)


def load_policy(folder_path, file_num, envs, device="cpu"):
    file_path = os.path.join(folder_path, f"global_{file_num}.pt")
    agent = Agent(envs)
    checkpoint = torch.load(file_path, map_location=device, weights_only=False)
    agent.load_state_dict(checkpoint["model_state_dict"])
    agent.to(device).eval()
    return agent
