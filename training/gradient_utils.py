import os

import torch


def get_param_refs(agent):
    param_specs = []
    param_refs = []
    for name, param in agent.named_parameters():
        if param.requires_grad:
            param_specs.append((name, tuple(param.shape)))
            param_refs.append(param)
    return param_specs, param_refs


def compute_per_sample_gradients(agent, obs, actions, advantages, param_refs, num_steps, total_num_envs):
    per_sample_grads = [[None for _ in range(total_num_envs)] for _ in range(num_steps)]

    for t in range(num_steps):
        for e in range(total_num_envs):
            agent.zero_grad()

            obs_te = obs[t, e].unsqueeze(0)
            act_te = actions[t, e].unsqueeze(0)
            adv_te = advantages[t, e]

            _, logprob_te, _, _ = agent.get_action_and_value(obs_te, act_te)
            loss_te = -(logprob_te * adv_te)

            grads = torch.autograd.grad(
                loss_te,
                param_refs,
                retain_graph=True,
                allow_unused=True,
            )

            flat_grad = torch.cat(
                [
                    g.flatten() if g is not None else torch.zeros_like(p.flatten())
                    for g, p in zip(grads, param_refs)
                ]
            )
            per_sample_grads[t][e] = flat_grad.detach().cpu()

    return per_sample_grads


def save_gradients(
    all_args, batch_data_dir, buffer, 
    advantages, returns, next_obs, next_done, next_value,
    param_specs, per_sample_grads,
    envs, device,
    update, global_step,
):
    

    obs = buffer["obs"]
    actions = buffer["actions"]
    logprobs = buffer["logprobs"]
    rewards = buffer["rewards"]
    dones = buffer["dones"]
    values = buffer["values"]

    full_obs_dash = torch.zeros(
        (all_args.num_steps + 1, all_args.total_num_envs) + envs.single_observation_space.shape,
        device=device,
    )
    full_obs_dash[: all_args.num_steps] = obs
    full_obs_dash[all_args.num_steps] = next_obs

    full_dones_dash = torch.zeros((all_args.num_steps + 1, all_args.total_num_envs), device=device)
    full_dones_dash[: all_args.num_steps] = dones
    full_dones_dash[all_args.num_steps] = next_done

    full_values_dash = torch.zeros((all_args.num_steps + 1, all_args.total_num_envs), device=device)
    full_values_dash[: all_args.num_steps] = values
    full_values_dash[all_args.num_steps] = next_value.flatten()

    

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

    full_update_root = os.path.join(batch_data_dir, f"fb_global_{global_step:06d}.pt")
    torch.save(full_batch_dump, full_update_root)
   
