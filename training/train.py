import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from training.agent import Agent
from training.config import get_config
from training.envs import setup_envs
from training.gradient_utils import get_param_refs, compute_per_sample_gradients, save_gradients
from training.log_data_utils import (
    init_wandb,
    log_rollout_metrics,
    log_training_metrics,
    tensorboard_writer
)
from training.misc import set_random_seeds, setup_output_dirs


def parse_args(args, parser):
    all_args = parser.parse_known_args(args)[0]
    if all_args.total_num_envs is None:
        all_args.total_num_envs = all_args.num_envs + all_args.num_analysis_envs
    else:
        all_args.num_analysis_envs = all_args.total_num_envs - all_args.num_envs

    if all_args.num_envs < 1:
        raise ValueError("num_envs must be at least 1")
    if all_args.total_num_envs < all_args.num_envs:
        raise ValueError("total_num_envs must be greater than or equal to num_envs")
    if all_args.num_analysis_envs < 0:
        raise ValueError("num_analysis_envs must be non-negative")
    if all_args.total_num_envs % all_args.num_envs != 0:
        raise ValueError("total_num_envs must be a multiple of num_envs")
    if all_args.num_analysis_envs % all_args.num_envs != 0:
        raise ValueError("num_analysis_envs must be a multiple of num_envs")

    all_args.batch_size = int(all_args.num_envs * all_args.num_steps)
    all_args.minibatch_size = int(all_args.batch_size // all_args.num_minibatches)
    return all_args


def init_rollout_buffers(all_args, envs, device):
    obs = torch.zeros((all_args.num_steps, all_args.total_num_envs) + envs.single_observation_space.shape).to(device)
    actions = torch.zeros((all_args.num_steps, all_args.total_num_envs) + envs.single_action_space.shape).to(device)
    logprobs = torch.zeros((all_args.num_steps, all_args.total_num_envs)).to(device)
    rewards = torch.zeros((all_args.num_steps, all_args.total_num_envs)).to(device)
    dones = torch.zeros((all_args.num_steps, all_args.total_num_envs)).to(device)
    values = torch.zeros((all_args.num_steps, all_args.total_num_envs)).to(device)
    buffer = {
        "obs": obs,
        "actions": actions,
        "logprobs": logprobs,
        "rewards": rewards,
        "dones": dones,
        "values": values,
    }
    return buffer


def collect_rollout(
    all_args, envs, agent, device, buffer, next_obs, next_done):
    reward_list = []
    length_list = []

    for step in range(all_args.num_steps):
        buffer["obs"][step] = next_obs
        buffer["dones"][step] = next_done

        with torch.no_grad():
            action, logprob, _, value = agent.get_action_and_value(next_obs)
            buffer["values"][step] = value.flatten()

        buffer["actions"][step] = action
        buffer["logprobs"][step] = logprob

        next_obs_np, reward, terminated, truncated, info = envs.step(action.cpu().numpy())
        done = np.logical_or(terminated, truncated)
        buffer["rewards"][step] = torch.tensor(reward).to(device).view(-1)
        next_obs = torch.Tensor(next_obs_np).to(device)
        next_done = torch.Tensor(done).to(device)

        if "episode" in info:
            reward_list.extend(info["episode"]["r"][done])
            length_list.extend(info["episode"]["l"][done])

    return next_obs, next_done, reward_list, length_list


def compute_advantages_and_returns(all_args, buffer, next_obs, next_done, agent, device):
    rewards = buffer["rewards"]
    dones = buffer["dones"]
    values = buffer["values"]
    with torch.no_grad():
        next_value = agent.get_value(next_obs).reshape(1, -1)

        if all_args.gae:
            advantages = torch.zeros_like(rewards).to(device)
            lastgaelam = 0
            for t in reversed(range(all_args.num_steps)):
                if t == all_args.num_steps - 1:
                    nextnonterminal = 1.0 - next_done
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - dones[t + 1]
                    nextvalues = values[t + 1]
                delta = rewards[t] + all_args.gamma * nextvalues * nextnonterminal - values[t]
                advantages[t] = lastgaelam = (
                    delta + all_args.gamma * all_args.gae_lambda * nextnonterminal * lastgaelam
                )
            returns = advantages + values
        else:
            returns = torch.zeros_like(rewards).to(device)
            for t in reversed(range(all_args.num_steps)):
                if t == all_args.num_steps - 1:
                    nextnonterminal = 1.0 - next_done
                    next_return = next_value
                else:
                    nextnonterminal = 1.0 - dones[t + 1]
                    next_return = returns[t + 1]
                returns[t] = rewards[t] + all_args.gamma * nextnonterminal * next_return
            advantages = returns - values

    return advantages, returns, next_value



def build_training_batch(train_env_slice, buffer, advantages, returns, envs):
    obs = buffer["obs"]
    logprobs = buffer["logprobs"]
    actions = buffer["actions"]
    values = buffer["values"]
    b_obs = obs[:, train_env_slice].reshape((-1,) + envs.single_observation_space.shape)
    b_logprobs = logprobs[:, train_env_slice].reshape(-1)
    b_actions = actions[:, train_env_slice].reshape((-1,) + envs.single_action_space.shape)
    b_advantages = advantages[:, train_env_slice].reshape(-1)
    b_returns = returns[:, train_env_slice].reshape(-1)
    b_values = values[:, train_env_slice].reshape(-1)
    return b_obs, b_logprobs, b_actions, b_advantages, b_returns, b_values


def train(all_args, buffer, envs, device, batch_data_dir, policies_dir, writer):
    agent = Agent(envs).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=all_args.learning_rate, eps=1e-5)
    train_env_slice = slice(0, all_args.num_envs)
    
    global_step = 0
    num_updates = all_args.total_timesteps // all_args.batch_size
    param_specs, param_refs = get_param_refs(agent)

    next_obs = torch.Tensor(envs.reset()[0]).to(device)
    next_done = torch.zeros(all_args.total_num_envs).to(device)

    for update in range(1, num_updates + 1):
        if all_args.anneal_lr:
            frac = 1.0 - (update - 1.0) / num_updates
            optimizer.param_groups[0]["lr"] = frac * all_args.learning_rate

        next_obs, next_done, reward_list, length_list = collect_rollout(
                    all_args, envs, agent, device, buffer, next_obs, next_done)
        global_step += all_args.batch_size
        log_rollout_metrics(writer, global_step, reward_list, length_list)

        advantages, returns, next_value = compute_advantages_and_returns(
            all_args, buffer, next_obs, next_done, agent, device,
        )

        ####################### Data Saving ########################
        if (update-1) % all_args.save_policy_frequency == 0:
            ckpt_path = os.path.join(policies_dir, f"global_{global_step:06d}.pt")
            torch.save(
                {
                    "update": update,
                    "model_state_dict": agent.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "args": vars(all_args),
                },
                ckpt_path,
            )

        if all_args.save_gradients and ((update-1) % all_args.save_gradients_frequency == 0):
            agent.eval()
            per_sample_grads = compute_per_sample_gradients(
                    agent, buffer["obs"], buffer["actions"], advantages,
                    param_refs, all_args.num_steps, all_args.total_num_envs,
                )
            save_gradients(
                all_args, batch_data_dir, buffer, 
                advantages, returns, next_obs, next_done, next_value,
                param_specs, per_sample_grads,
                envs, device,
                update, global_step,
            )
            agent.train()


        ############################ Training ############################
        b_obs, b_logprobs, b_actions, b_advantages, b_returns, b_values = build_training_batch(
            train_env_slice,
            buffer, advantages, returns, envs,
        )

        b_inds = np.arange(all_args.batch_size)
        clipfracs = []

        for epoch in range(all_args.update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, all_args.batch_size, all_args.minibatch_size):
                end = start + all_args.minibatch_size
                mb_inds = b_inds[start:end]

                _, newlogprob, entropy, newvalue = agent.get_action_and_value(b_obs[mb_inds], b_actions[mb_inds])
                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()

                with torch.no_grad():
                    old_approx_kl = (-logratio).mean()
                    approx_kl = ((ratio - 1) - logratio).mean()
                    clipfracs.append(((ratio - 1.0).abs() > all_args.clip_coef).float().mean().item())

                mb_advantages = b_advantages[mb_inds]
                if all_args.norm_adv:
                    mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - all_args.clip_coef, 1 + all_args.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                newvalue = newvalue.view(-1)
                if all_args.clip_vloss:
                    v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                    v_clipped = b_values[mb_inds] + torch.clamp(
                        newvalue - b_values[mb_inds],
                        -all_args.clip_coef,
                        all_args.clip_coef,
                    )
                    v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                    v_loss_max = torch.max(v_loss_unclipped, v_loss_clipped)
                    v_loss = 0.5 * v_loss_max.mean()
                else:
                    v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()

                entropy_loss = entropy.mean()
                loss = pg_loss - all_args.ent_coef * entropy_loss + v_loss * all_args.vf_coef

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), all_args.max_grad_norm)
                optimizer.step()

            if all_args.target_kl is not None and approx_kl > all_args.target_kl:
                break


        ################### Logging training metrics ##################
        y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
        var_y = np.var(y_true)
        explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y

        data_dict = {
            "learning_rate": optimizer.param_groups[0]["lr"],
            "v_loss": v_loss.item(),
            "pg_loss": pg_loss.item(),
            "entropy_loss": entropy_loss.item(),
            "old_approx_kl": old_approx_kl.item(),
            "approx_kl": approx_kl.item(),
            "clipfracs": np.mean(clipfracs),
            "explained_var": explained_var,
        }


        log_training_metrics(
            writer,
            global_step,
            data_dict)

    envs.close()
    writer.close()


def main(args):
    parser = get_config()
    all_args = parse_args(args, parser)
    device = torch.device("cuda" if torch.cuda.is_available() and all_args.cuda else "cpu")

    run_name = (
        f"{all_args.num_envs}-"
        f"{all_args.num_steps}-{all_args.minibatch_size}-{all_args.gae_lambda}"
    )
    

    if all_args.wandb:
        init_wandb(all_args, run_name)

    batch_data_dir, policies_dir = setup_output_dirs(all_args, run_name)
    writer = tensorboard_writer(all_args, run_name)

    set_random_seeds(all_args)
    envs = setup_envs(all_args, run_name)

    buffer = init_rollout_buffers(all_args, envs, device)

    train(all_args, buffer, envs, device, batch_data_dir, policies_dir, writer)


if __name__ == "__main__":
    import sys
    main(sys.argv[1:])
