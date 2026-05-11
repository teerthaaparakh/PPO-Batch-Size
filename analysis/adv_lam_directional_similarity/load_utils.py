import os
import torch
from training.agent import Agent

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
            number = file_name[len("fb_global_"):-len(".pt")]
            # Load the .pt file
            file_path = os.path.join(folder_path, file_name)
            data[number] = torch.load(file_path)
    
    return data


def load_policy(folder_path, file_num, envs, device="cpu"):
    """
    Loads a saved policy from a .pt file.

    Args:
        folder_path (str): The path to the folder containing policy .pt files.
        file_num (str): The identifier number of the policy file to load.
    Returns:
        policy (torch.nn.Module): The loaded policy model.
    """
    file_name = f"global_{file_num}.pt"
    file_path = os.path.join(folder_path, file_name)

    agent = Agent(envs)  # initialize agent
    checkpoint = torch.load(file_path, map_location=device)
    agent.load_state_dict(checkpoint["model_state_dict"])
    agent.to(device).eval()
    return agent
