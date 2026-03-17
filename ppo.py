import argparse
import os
import random
import time
from distutils.util import strtobool

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions.categorical import Categorical
from torch.utils.tensorboard import SummaryWriter

from env_wrapper import DenseRewardOneHotWrapper


def parse_args():
    # fmt: off
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-name", type=str, default=os.path.basename(__file__).rstrip(".py"),
        help="the name of this experiment")
    parser.add_argument("--gym-id", type=str, default="CartPole-v1",
        help="the id of the gym environment")
    parser.add_argument("--learning-rate", type=float, default=2.5e-4,
        help="the learning rate of the optimizer")
    parser.add_argument("--seed", type=int, default=1,
        help="seed of the experiment")
    parser.add_argument("--total-timesteps", type=int, default=25000,
        help="total timesteps of the experiments")
    parser.add_argument("--torch-deterministic", type=lambda x: bool(strtobool(x)), default=True, nargs="?", const=True,
        help="if toggled, `torch.backends.cudnn.deterministic=False`")
    parser.add_argument("--cuda", type=lambda x: bool(strtobool(x)), default=True, nargs="?", const=True,
        help="if toggled, cuda will be enabled by default")
    parser.add_argument("--track", type=lambda x: bool(strtobool(x)), default=False, nargs="?", const=True,
        help="if toggled, this experiment will be tracked with Weights and Biases")
    parser.add_argument("--wandb-project-name", type=str, default="ppo-implementation-details",
        help="the wandb's project name")
    parser.add_argument("--wandb-entity", type=str, default=None,
        help="the entity (team) of wandb's project")
    parser.add_argument("--capture-video", type=lambda x: bool(strtobool(x)), default=False, nargs="?", const=True,
        help="weather to capture videos of the agent performances (check out `videos` folder)")

    # Algorithm specific arguments
    parser.add_argument("--num-envs", type=int, default=4,
        help="the number of parallel game environments")
    parser.add_argument("--num-steps", type=int, default=128,
        help="the number of steps to run in each environment per policy rollout")
    parser.add_argument("--anneal-lr", type=lambda x: bool(strtobool(x)), default=True, nargs="?", const=True,
        help="Toggle learning rate annealing for policy and value networks")
    parser.add_argument("--gae", type=lambda x: bool(strtobool(x)), default=True, nargs="?", const=True,
        help="Use GAE for advantage computation")
    parser.add_argument("--gamma", type=float, default=0.99,
        help="the discount factor gamma")
    parser.add_argument("--gae-lambda", type=float, default=0.95,
        help="the lambda for the general advantage estimation")
    parser.add_argument("--num-minibatches", type=int, default=4,
        help="the number of mini-batches")
    parser.add_argument("--num-env-divisor", type=int, default=1,
        help="divide num_envs by this to create env-batches for precomputed gradients")
   

    parser.add_argument(
        "--save-full-batch",
        type=lambda x: bool(strtobool(x)),
        default=False,
        nargs="?",
        const=True,
        help="if toggled, save full-batch rollout data and a full-batch gradient (no optimizer step)",
    )


    parser.add_argument("--save-dir", type=str, default="runs_out",
        help="base directory to save outputs")
    parser.add_argument("--batch-calc-frequency", type=int, default=1,
        help="calculate batch data every N updates when --batch-calc-frequency is set")
    parser.add_argument("--save-policy-frequency", type=int, default=5,
        help="save policy checkpoint every N updates to policies folder")
    parser.add_argument("--update-epochs", type=int, default=4,
        help="the K epochs to update the policy")
    parser.add_argument("--norm-adv", type=lambda x: bool(strtobool(x)), default=True, nargs="?", const=True,
        help="Toggles advantages normalization")
    parser.add_argument("--clip-coef", type=float, default=0.2,
        help="the surrogate clipping coefficient")
    parser.add_argument("--clip-vloss", type=lambda x: bool(strtobool(x)), default=True, nargs="?", const=True,
        help="Toggles whether or not to use a clipped loss for the value function, as per the paper.")
    parser.add_argument("--ent-coef", type=float, default=0.01,
        help="coefficient of the entropy")
    parser.add_argument("--vf-coef", type=float, default=1,
        help="coefficient of the value function")
    parser.add_argument("--max-grad-norm", type=float, default=10,
        help="the maximum norm for the gradient clipping")
    parser.add_argument("--target-kl", type=float, default=0.05,
        help="the target KL divergence threshold")
    

    args = parser.parse_args()
    

    
    if args.num_env_divisor < 1:
        args.num_env_divisor = 1
    args.num_env_per_batch = max(1, int(args.num_envs // args.num_env_divisor))

    args.batch_size = int(args.num_env_per_batch * args.num_steps)
    args.minibatch_size = int(args.batch_size // args.num_minibatches)
    # fmt: on
    return args


def make_env(gym_id, seed, idx, capture_video, run_name):
    def thunk():
        env = gym.make(gym_id, desc=None,
                map_name="8x8",
                is_slippery=True,
                success_rate=3/4.0,
                reward_schedule=(1, 0, 0))
        
        env = DenseRewardOneHotWrapper(env)
        env = gym.wrappers.RecordEpisodeStatistics(env)
        if capture_video:
            if idx == 0:
                env = gym.wrappers.RecordVideo(env, f"videos/{run_name}")
        env.action_space.seed(seed)
        env.observation_space.seed(seed)
        return env

    return thunk



def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


class Agent(nn.Module):
    def __init__(self, envs):
        super(Agent, self).__init__()
        self.critic = nn.Sequential(
            layer_init(nn.Linear(np.array(envs.single_observation_space.shape).prod(), 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 1), std=1.0),
        )
        self.actor = nn.Sequential(
            layer_init(nn.Linear(np.array(envs.single_observation_space.shape).prod(), 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, envs.single_action_space.n), std=0.01),
        )
        self.single_action_space_shape = envs.single_action_space.shape
        self.single_observation_space_shape = envs.single_observation_space.shape

    def get_value(self, x):
        return self.critic(x)

    def get_action_and_value(self, x, action=None):
        logits = self.actor(x)
        probs = Categorical(logits=logits)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action), probs.entropy(), self.critic(x)


if __name__ == "__main__":
    args = parse_args()
    # Build naming convention: (dense|sparse)-numenvs-numsteps-minibatchsize-gaelambda
    
    naming = f"{args.num_env_per_batch}-{args.num_steps}-{args.minibatch_size}-{args.gae_lambda}"
    run_name = naming
    if args.track:
        import wandb

        wandb.init(
            project=args.wandb_project_name,
            entity=args.wandb_entity,
            sync_tensorboard=True,
            config=vars(args),
            name=run_name,
            monitor_gym=True,
            save_code=True,
        )
    # Create output structure: <save-dir>/<run_name>/{batch_data,policies}
    save_root = os.path.join(args.save_dir, run_name)
    batch_data_root = os.path.join(save_root, "batch_data")
    policies_root = os.path.join(save_root, "policies")
    os.makedirs(batch_data_root, exist_ok=True)
    os.makedirs(policies_root, exist_ok=True)
    writer = SummaryWriter(f"runs/{run_name}")
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
    )

    # TRY NOT TO MODIFY: seeding
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")


    # env setup
    envs = gym.vector.SyncVectorEnv(
        [make_env(args.gym_id, args.seed + i, i, args.capture_video, run_name) for i in range(args.num_envs)]
    )

    # make copy of these envs (placeholder removed)
    assert isinstance(envs.single_action_space, gym.spaces.Discrete), "only discrete action space is supported"

    agent = Agent(envs).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)

    # ALGO Logic: Storage setup
    obs = torch.zeros((args.num_steps, args.num_envs) + envs.single_observation_space.shape).to(device)
    actions = torch.zeros((args.num_steps, args.num_envs) + envs.single_action_space.shape).to(device)
    logprobs = torch.zeros((args.num_steps, args.num_envs)).to(device)
    rewards = torch.zeros((args.num_steps, args.num_envs)).to(device)
    dones = torch.zeros((args.num_steps, args.num_envs)).to(device)
    values = torch.zeros((args.num_steps, args.num_envs)).to(device)


    # TRY NOT TO MODIFY: start the game
    global_step = 0
    start_time = time.time()
    
    next_obs = torch.Tensor(envs.reset()[0]).to(device)
    next_done = torch.zeros(args.num_envs).to(device)
    num_updates = args.total_timesteps // args.batch_size

    for update in range(1, num_updates + 1):
        # Annealing the rate if instructed to do so.
        if args.anneal_lr:
            frac = 1.0 - (update - 1.0) / num_updates
            lrnow = frac * args.learning_rate
            optimizer.param_groups[0]["lr"] = lrnow

        update_reward_list = []
        update_length_list = []
        for step in range(0, args.num_steps):
            global_step += 1 * args.num_env_per_batch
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
            done = np.logical_or(terminated, truncated)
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
            if args.gae:
                advantages = torch.zeros_like(rewards).to(device)
                lastgaelam = 0
                for t in reversed(range(args.num_steps)):
                    if t == args.num_steps - 1:
                        nextnonterminal = 1.0 - next_done
                        nextvalues = next_value
                    else:
                        nextnonterminal = 1.0 - dones[t + 1]
                        nextvalues = values[t + 1]
                    delta = rewards[t] + args.gamma * nextvalues * nextnonterminal - values[t]
                    advantages[t] = lastgaelam = delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
                returns = advantages + values
            else:
                returns = torch.zeros_like(rewards).to(device)
                for t in reversed(range(args.num_steps)):
                    if t == args.num_steps - 1:
                        nextnonterminal = 1.0 - next_done
                        next_return = next_value
                    else:
                        nextnonterminal = 1.0 - dones[t + 1]
                        next_return = returns[t + 1]
                    returns[t] = rewards[t] + args.gamma * nextnonterminal * next_return
                advantages = returns - values

        
        # flatten the batch
        b_obs = obs
        b_logprobs = logprobs
        b_actions = actions
        b_advantages = advantages
        b_returns = returns
        b_values = values
        b_dones = dones
        
        # Precompute gradients per env-batch without stepping optimizer
        # Split by env index groups across the flattened time-major tensors
  
        
        if args.save_full_batch and (update % args.batch_calc_frequency == 0):
            #save the policy that is used to generate the data
            ckpt_path = os.path.join(policies_root, f"global_{global_step:06d}.pt")
            torch.save({
                "update": update,
                "global_step": global_step,
                "model_state_dict": agent.state_dict(),
                "args": vars(args),
            }, ckpt_path)

            agent.eval()  # important: freeze behavior

            full_obs_dash = torch.zeros(
                (args.num_steps + 1, args.num_envs) + envs.single_observation_space.shape,
                device=device,
            )
            full_obs_dash[:args.num_steps] = obs
            full_obs_dash[args.num_steps] = next_obs

            full_dones_dash = torch.zeros((args.num_steps + 1, args.num_envs), device=device)
            full_dones_dash[:args.num_steps] = dones
            full_dones_dash[args.num_steps] = next_done

            full_values_dash = torch.zeros((args.num_steps + 1, args.num_envs), device=device)
            full_values_dash[:args.num_steps] = values
            full_values_dash[args.num_steps] = next_value.flatten()

            # ------------------------------------------------------------
            # 3. Fix parameter order ONCE
            # ------------------------------------------------------------
            param_specs = []
            param_refs = []
            for name, param in agent.named_parameters():
                if param.requires_grad:
                    param_specs.append((name, tuple(param.shape)))
                    param_refs.append(param)

            # ------------------------------------------------------------
            # 4. Compute PER-SAMPLE policy gradients
            #    g_{t,e} = ∇θ [ -logπ(a_t,e|s_t,e) * A_t,e ]
            # ------------------------------------------------------------
            T, E = args.num_steps, args.num_envs
            per_sample_grads = [[None for _ in range(E)] for _ in range(T)]

            for t in range(T):
                for e in range(E):

                    agent.zero_grad()

                    obs_te = obs[t, e].unsqueeze(0)
                    act_te = actions[t, e].unsqueeze(0)
                    adv_te = advantages[t, e]

                    _, logprob_te, _, _ = agent.get_action_and_value(
                        obs_te, act_te.long()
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
                    "num_envs": int(args.num_envs),
                    "num_steps": int(args.num_steps),
                    "gamma": float(args.gamma),
                    "gae_lambda": float(args.gae_lambda),
                },
                "param_specs": param_specs,
                "per_sample_gradients": per_sample_grads,
            }

            # # Flatten full batch over time and envs
            # fb_obs = obs.reshape((-1,) + envs.single_observation_space.shape)
            # fb_actions = actions.reshape((-1,) + envs.single_action_space.shape)
            # fb_logprobs = logprobs.reshape(-1)
            # fb_advantages = advantages.reshape(-1)
            # fb_returns = returns.reshape(-1)
            # fb_values = values.reshape(-1)

            # # Recompute PPO loss on the full batch using the current policy,
            # # but DO NOT step the optimizer. We'll just take gradients.
            # _, fb_newlogprob, fb_entropy, fb_newvalue = agent.get_action_and_value(
            #     fb_obs, fb_actions.long()
            # )
            # fb_logratio = fb_newlogprob - fb_logprobs
            # fb_ratio = fb_logratio.exp()

            # fb_adv = fb_advantages.clone()
            # if args.norm_adv:
            #     fb_adv = (fb_adv - fb_adv.mean()) / (fb_adv.std() + 1e-8)

            # fb_pg_loss1 = -fb_adv * fb_ratio
            # fb_pg_loss2 = -fb_adv * torch.clamp(
            #     fb_ratio, 1 - args.clip_coef, 1 + args.clip_coef
            # )
            # fb_pg_loss = torch.max(fb_pg_loss1, fb_pg_loss2).mean()

            # fb_newvalue = fb_newvalue.view(-1)
            # if args.clip_vloss:
            #     fb_v_loss_unclipped = (fb_newvalue - fb_returns) ** 2
            #     fb_v_clipped = fb_values + torch.clamp(
            #         fb_newvalue - fb_values,
            #         -args.clip_coef,
            #         args.clip_coef,
            #     )
            #     fb_v_loss_clipped = (fb_v_clipped - fb_returns) ** 2
            #     fb_v_loss = 0.5 * torch.max(fb_v_loss_unclipped, fb_v_loss_clipped).mean()
            # else:
            #     fb_v_loss = 0.5 * ((fb_newvalue - fb_returns) ** 2).mean()

            # fb_entropy_loss = fb_entropy.mean()
            # fb_total_loss = fb_pg_loss - args.ent_coef * fb_entropy_loss + fb_v_loss * args.vf_coef

            # # Fix param spec order once for mapping gradients
            # full_param_specs = []
            # full_param_refs = []
            # for n, p in agent.named_parameters():
            #     if p.requires_grad:
            #         full_param_specs.append((n, tuple(p.shape)))
            #         full_param_refs.append(p)

            # fb_grads = torch.autograd.grad(
            #     fb_total_loss,
            #     full_param_refs,
            #     retain_graph=False,
            #     create_graph=False,
            #     allow_unused=True,
            # )

            # # Move everything to CPU and package into a dict
            # full_batch_dump = {
            #     "update": int(update),
            #     "global_step": int(global_step),
            #     "obs": full_obs_dash.detach().cpu(),
            #     "actions": actions.detach().cpu(),
            #     "rewards": rewards.detach().cpu(),
            #     "old_logprobs": logprobs.detach().cpu(),
            #     "advantages": advantages.detach().cpu(),
            #     "returns": returns.detach().cpu(),
            #     "values": full_values_dash.detach().cpu(),
            #     "dones": full_dones_dash.detach().cpu(),
            #     "meta": {
            #         "num_envs": int(args.num_envs),
            #         "num_steps": int(args.num_steps),
            #         "gamma": float(args.gamma),
            #         "gae_lambda": float(args.gae_lambda),
            #         "clip_coef": float(args.clip_coef),
            #         "ent_coef": float(args.ent_coef),
            #         "vf_coef": float(args.vf_coef),
            #         "norm_adv": bool(args.norm_adv),
            #     },
            #     "param_specs": full_param_specs,
            #     "gradients": {
            #         name: (g.detach().cpu() if g is not None else None)
            #         for (name, _shape), g in zip(full_param_specs, fb_grads)
            #     },
            # }
          
            full_update_root = os.path.join(batch_data_root, f"fb_global_{global_step:06d}.pt")
            torch.save(full_batch_dump, full_update_root)
            agent.train()  # unfreeze behavior

   
        mb_inds_tensor = range(args.num_env_per_batch)
        # if first_env_batch_only_inds is not None:
        mb_inds_tensor = torch.tensor(mb_inds_tensor, device=device)
        
        b_obs = obs[: , mb_inds_tensor].reshape((-1,) + envs.single_observation_space.shape)
        b_logprobs = logprobs[: , mb_inds_tensor].reshape(-1)
        b_actions = actions[: , mb_inds_tensor].reshape((-1,) + envs.single_action_space.shape)
        b_advantages = advantages[: , mb_inds_tensor].reshape(-1)
        b_returns = returns[: , mb_inds_tensor].reshape(-1)
        b_values = values[: , mb_inds_tensor].reshape(-1)

        # Optimizing the policy and value network
        b_inds = np.arange(args.batch_size)
        clipfracs = []
        for epoch in range(args.update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, args.batch_size, args.minibatch_size):
                end = start + args.minibatch_size
                mb_inds = b_inds[start:end]

                _, newlogprob, entropy, newvalue = agent.get_action_and_value(b_obs[mb_inds], b_actions.long()[mb_inds])
                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()

                with torch.no_grad():
                    # calculate approx_kl http://joschu.net/blog/kl-approx.html
                    old_approx_kl = (-logratio).mean()
                    approx_kl = ((ratio - 1) - logratio).mean()
                    clipfracs += [((ratio - 1.0).abs() > args.clip_coef).float().mean().item()]

                mb_advantages = b_advantages[mb_inds]
                if args.norm_adv:
                    mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

                # Policy loss
                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Value loss
                newvalue = newvalue.view(-1)
                if args.clip_vloss:
                    v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                    v_clipped = b_values[mb_inds] + torch.clamp(
                        newvalue - b_values[mb_inds],
                        -args.clip_coef,
                        args.clip_coef,
                    )
                    v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                    v_loss_max = torch.max(v_loss_unclipped, v_loss_clipped)
                    v_loss = 0.5 * v_loss_max.mean()
                else:
                    v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()

                entropy_loss = entropy.mean()
                loss = pg_loss - args.ent_coef * entropy_loss + v_loss * args.vf_coef

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                optimizer.step()

            if args.target_kl is not None:
                if approx_kl > args.target_kl:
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
        # if (update % args.save_policy_frequency) == 0:
            

    envs.close()
    writer.close()