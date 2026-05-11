import argparse


def get_config():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gym-id", type=str, default="Pendulum-v1",
        help="the id of the gym environment")
    parser.add_argument("--data-dir", type=str, default="pendulum",
        help="the folder name where batch data is stored")
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--num-steps", type=int, default=256)
    parser.add_argument("--minibatch-size", type=int, default=256)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cuda", action="store_true", default=False)
    parser.add_argument("--global-step", type=str, default=None,
        help="the global step to load batch data from.")
    return parser
