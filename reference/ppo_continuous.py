import os
import random
import time

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions.normal import Normal
from torch.utils.tensorboard import SummaryWriter

from training.config import get_config
from training.agent import Agent
from training.misc import make_env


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

    all_args.batch_size = int(all_args.num_envs * all_args.num_steps)
    all_args.minibatch_size = int(all_args.batch_size // all_args.num_minibatches)
    return all_args


def main(args):
    parser = get_config()
    all_args = parse_args(args, parser)
    run_name = f"{all_args.num_envs}-{all_args.num_steps}-{all_args.minibatch_size}-{all_args.gae_lambda}"
    train_env_slice = slice(0, all_args.num_envs)
    if all_args.track:
        import wandb

        wandb.init(
            project=all_args.wandb_project_name,
            entity=all_args.wandb_entity,
            sync_tensorboard=True,
            config=vars(all_args),
            name=run_name,
            monitor_gym=True,
            save_code=False,
        )
    # Create output structure: <save-dir>/<run_name>/{batch_data,policies}
    save_root = os.path.join(all_args.save_dir, run_name)
    batch_data_root = os.path.join(save_root, "batch_data")
    policies_root = os.path.join(save_root, "policies")
    os.makedirs(batch_data_root, exist_ok=True)
    os.makedirs(policies_root, exist_ok=True)
    writer = SummaryWriter(f"runs/{run_name}")
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(all_args).items()])),
    )

    # TRY NOT TO MODIFY: seeding
    random.seed(all_args.seed)
    np.random.seed(all_args.seed)
    torch.manual_seed(all_args.seed)
    torch.backends.cudnn.deterministic = all_args.torch_deterministic

    device = torch.device("cuda" if torch.cuda.is_available() and all_args.cuda else "cpu")

    # env setup
    envs = gym.vector.SyncVectorEnv(
        [make_env(all_args.gym_id, all_args.seed + i, i, all_args.capture_video, run_name) for i in range(all_args.total_num_envs)]
    )
    assert isinstance(envs.single_action_space, gym.spaces.Box), "only continuous action space is supported"

    agent = Agent(envs).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=all_args.learning_rate, eps=1e-5)

    # ALGO Logic: Storage setup
    obs = torch.zeros((all_args.num_steps, all_args.total_num_envs) + envs.single_observation_space.shape).to(device)
    actions = torch.zeros((all_args.num_steps, all_args.total_num_envs) + envs.single_action_space.shape).to(device)
    logprobs = torch.zeros((all_args.num_steps, all_args.total_num_envs)).to(device)
    rewards = torch.zeros((all_args.num_steps, all_args.total_num_envs)).to(device)
    dones = torch.zeros((all_args.num_steps, all_args.total_num_envs)).to(device)
    values = torch.zeros((all_args.num_steps, all_args.total_num_envs)).to(device)

    # TRY NOT TO MODIFY: start the game
    global_step = 0
    start_time = time.time()
    next_obs = torch.Tensor(envs.reset()[0]).to(device)
    next_done = torch.zeros(all_args.total_num_envs).to(device)
    num_updates = all_args.total_timesteps // all_args.batch_size

    param_specs = []
    param_refs = []
    for name, param in agent.named_parameters():
        if param.requires_grad:
            param_specs.append((name, tuple(param.shape)))
            param_refs.append(param)

    for update in range(1, num_updates + 1):
        # Annealing the rate if instructed to do so.
        if all_args.anneal_lr:
            frac = 1.0 - (update - 1.0) / num_updates
            lrnow = frac * all_args.learning_rate
            optimizer.param_groups[0]["lr"] = lrnow

        update_reward_list = []
        update_length_list = []
        for step in range(0, all_args.num_steps):
            global_step += all_args.num_envs
            obs[step] = next_obs
            dones[step] = next_done

            # ALGO LOGIC: action logic
            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(next_obs)
                values[step] = value.flatten()
            actions[step] = action
            logprobs[step] = logprob

            # TRY NOT TO MODIFY: execute the game and log data.
            next_obs, reward, terminated, truncated, info = envs.step(action.cpu().numpy())
            done = np.logical_or(terminated, truncated)  # shape (total_num_envs,)
            rewards[step] = torch.tensor(reward).to(device).view(-1)
            next_obs, next_done = torch.Tensor(next_obs).to(device), torch.Tensor(done).to(device)

            
            if "episode" in info.keys():
                update_reward_list.extend(info["episode"]["r"][done])
                update_length_list.extend(info["episode"]["l"][done])
                
                # print(f"global_step={global_step}, episodic_return={info['episode']['r'][done]}")
                # writer.add_scalar("charts/episodic_return", np.mean(info["episode"]["r"][done]), global_step)
                # writer.add_scalar("charts/episodic_length", np.mean(info["episode"]["l"][done]), global_step)
        print("global_step:", global_step)    
        writer.add_scalar("charts/episodic_return", np.mean(update_reward_list), global_step)
        writer.add_scalar("charts/episodic_length", np.mean(update_length_list), global_step)
                    

        # bootstrap value if not done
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
                    advantages[t] = lastgaelam = delta + all_args.gamma * all_args.gae_lambda * nextnonterminal * lastgaelam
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

        # flatten the batch
        if all_args.save_full_batch and (update % all_args.batch_calc_frequency == 0):

            ckpt_path = os.path.join(policies_root, f"global_{global_step:06d}.pt")
            torch.save({
                "update": update,
                "model_state_dict": agent.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "args": vars(all_args),
            }, ckpt_path)

            # ------------------------------------------------------------
            agent.eval()  # important: freeze behavior

            # (1) Build dash (t+1) arrays
            full_obs_dash = torch.zeros(
                (all_args.num_steps + 1, all_args.total_num_envs) + envs.single_observation_space.shape,
                device=device,
            )
            full_obs_dash[:all_args.num_steps] = obs
            full_obs_dash[all_args.num_steps] = next_obs

            full_dones_dash = torch.zeros((all_args.num_steps + 1, all_args.total_num_envs), device=device)
            full_dones_dash[:all_args.num_steps] = dones
            full_dones_dash[all_args.num_steps] = next_done

            full_values_dash = torch.zeros((all_args.num_steps + 1, all_args.total_num_envs), device=device)
            full_values_dash[:all_args.num_steps] = values
            full_values_dash[all_args.num_steps] = next_value.flatten()
            # ------------------------------------------------------------
            # 4. Compute PER-SAMPLE policy gradients
            #    g_{t,e} = ∇θ [ -logπ(a_t,e|s_t,e) * A_t,e ]
            # ------------------------------------------------------------
            T, E = all_args.num_steps, all_args.total_num_envs
            per_sample_grads = [[None for _ in range(E)] for _ in range(T)]

            for t in range(T):
                for e in range(E):

                    agent.zero_grad()

                    obs_te = obs[t, e].unsqueeze(0)
                    act_te = actions[t, e].unsqueeze(0)
                    adv_te = advantages[t, e]

                    _, logprob_te, _, _ = agent.get_action_and_value(
                        obs_te, act_te
                    )

                    # UNCLIPPED per-sample policy gradient loss
                    loss_te = -(logprob_te * adv_te)

                    grads = torch.autograd.grad(
                        loss_te,
                        param_refs,
                        retain_graph=True,
                        allow_unused=True,
                    )

                    # flatten into a single vector (for cosine similarity etc.)
                    flat_grad = torch.cat([
                        g.flatten() if g is not None else torch.zeros_like(p.flatten())
                        for g, p in zip(grads, param_refs)
                    ])

                    per_sample_grads[t][e] = flat_grad.detach().cpu()

            # ------------------------------------------------------------
            # 5. Save everything
            # ------------------------------------------------------------
            full_batch_dump = {
                "update": int(update),
                "global_step": int(global_step),
                "obs": full_obs_dash.detach().cpu(),
                "actions": actions.detach().cpu(),
                "rewards": rewards.detach().cpu(),
                "old_logprobs": logprobs.detach().cpu(),
                "advantages": advantages.detach().cpu(),
                "returns": returns.detach().cpu(),
                "values": full_values_dash.detach().cpu(),
                "dones": full_dones_dash.detach().cpu(),
                "meta": {
                    "num_envs": int(all_args.num_envs),
                    "num_analysis_envs": int(all_args.num_analysis_envs),
                    "total_num_envs": int(all_args.total_num_envs),
                    "num_steps": int(all_args.num_steps),
                    "gamma": float(all_args.gamma),
                    "gae_lambda": float(all_args.gae_lambda),
                },
                "param_specs": param_specs,
                "per_sample_gradients": per_sample_grads,
            }

            
            full_update_root = os.path.join(batch_data_root, f"fb_global_{global_step:06d}.pt")
            torch.save(full_batch_dump, full_update_root)
            agent.train()  # unfreeze behavior


        b_obs = obs[:, train_env_slice].reshape((-1,) + envs.single_observation_space.shape)
        b_logprobs = logprobs[:, train_env_slice].reshape(-1)
        b_actions = actions[:, train_env_slice].reshape((-1,) + envs.single_action_space.shape)
        b_advantages = advantages[:, train_env_slice].reshape(-1)
        b_returns = returns[:, train_env_slice].reshape(-1)
        b_values = values[:, train_env_slice].reshape(-1)
        # Optimizing the policy and value network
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
                    # calculate approx_kl http://joschu.net/blog/kl-approx.html
                    old_approx_kl = (-logratio).mean()
                    approx_kl = ((ratio - 1) - logratio).mean()
                    clipfracs += [((ratio - 1.0).abs() > all_args.clip_coef).float().mean().item()]

                mb_advantages = b_advantages[mb_inds]
                if all_args.norm_adv:
                    mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

                # Policy loss
                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - all_args.clip_coef, 1 + all_args.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Value loss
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

            if all_args.target_kl is not None:
                if approx_kl > all_args.target_kl:
                    break

        y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
        var_y = np.var(y_true)
        explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y

        # TRY NOT TO MODIFY: record rewards for plotting purposes
        writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], global_step)
        writer.add_scalar("losses/value_loss", v_loss.item(), global_step)
        writer.add_scalar("losses/policy_loss", pg_loss.item(), global_step)
        writer.add_scalar("losses/entropy", entropy_loss.item(), global_step)
        writer.add_scalar("losses/old_approx_kl", old_approx_kl.item(), global_step)
        writer.add_scalar("losses/approx_kl", approx_kl.item(), global_step)
        writer.add_scalar("losses/clipfrac", np.mean(clipfracs), global_step)
        writer.add_scalar("losses/explained_variance", explained_var, global_step)
        # print("SPS:", int(global_step / (time.time() - start_time)))
        writer.add_scalar("charts/SPS", int(global_step / (time.time() - start_time)), global_step)

        # # Save policy checkpoint per frequency
        # import pdb; pdb.set_trace()
            
            

    envs.close()
    writer.close()


