import argparse
import os
from distutils.util import strtobool


def get_config():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gym-id", type=str, default="FrozenLake-v1",
        help="the id of the gym environment")
    parser.add_argument("--data-dir", type=str, default="frozen_lake",
        help="the folder name where batch data is stored")
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--num-steps", type=int, default=8)
    parser.add_argument("--minibatch-size", type=int, default=32)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--seed", type=int, default=42, help="seed of the experiment")
    parser.add_argument("--cuda", action="store_true", default=False, help="by default, we use the cpu. this flag will use the gpu if available")
    parser.add_argument("--global-step", type=str, default=None, help="the global step to load batch data from.")
    return parser
    