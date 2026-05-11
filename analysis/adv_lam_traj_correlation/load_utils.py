import os
import torch
from training.agent import Agent


def read_batch_data(folder_path, global_step=None):
    data = {}
    if global_step is not None:
        file_name = f"fb_global_{global_step}.pt"
        file_path = os.path.join(folder_path, file_name)
        data[global_step] = torch.load(file_path)
        return data

    for file_name in os.listdir(folder_path):
        if file_name.endswith(".pt") and file_name.startswith("fb_global_"):
            number = file_name[len("fb_global_"):-len(".pt")]
            file_path = os.path.join(folder_path, file_name)
            data[number] = torch.load(file_path)
    return data


def load_policy(folder_path, file_num, envs, device="cpu"):
    file_name = f"global_{file_num}.pt"
    file_path = os.path.join(folder_path, file_name)
    agent = Agent(envs)
    checkpoint = torch.load(file_path, map_location=device)
    agent.load_state_dict(checkpoint["model_state_dict"])
    agent.to(device).eval()
    return agent
