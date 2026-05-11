
import time

import numpy as np
from torch.utils.tensorboard import SummaryWriter


def init_wandb(all_args, run_name):

    import wandb

    if not all_args.wandb_entity or not all_args.wandb_entity.strip():
        raise ValueError(
            "wandb_entity is required when --track is enabled. "
            "Pass --wandb-entity <your-entity> or set it in the config."
        )

    wandb.init(
        project=all_args.wandb_project_name,
        entity=all_args.wandb_entity,
        sync_tensorboard=True,
        config=vars(all_args),
        name=run_name,
        monitor_gym=True,
        save_code=False,
    )


def tensorboard_writer(all_args, run_name):
    writer = SummaryWriter(f"runs/{run_name}")
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(all_args).items()])),
    )
    return writer


def log_rollout_metrics(writer, global_step, update_reward_list, update_length_list):
    print("global_step:", global_step)
    writer.add_scalar("charts/episodic_return", np.mean(update_reward_list), global_step)
    writer.add_scalar("charts/episodic_length", np.mean(update_length_list), global_step)


def log_training_metrics(
    writer,
    global_step,
    data_dict
):
    for key, value in data_dict.items():
        writer.add_scalar(key, value, global_step)
    
