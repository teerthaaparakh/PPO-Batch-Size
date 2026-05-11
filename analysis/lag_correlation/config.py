import argparse
from distutils.util import strtobool


def get_config():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gym-id", type=str, default="Pendulum-v1")
    parser.add_argument("--data-dir", type=str, default="pendulum")
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--num-steps", type=int, default=256)
    parser.add_argument("--minibatch-size", type=int, default=256)
    parser.add_argument("--gae-lambda", type=float, default=0.95,
        help="Used only for locating the data folder, not for recomputing advantages.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cuda", action="store_true", default=False)
    parser.add_argument(
        "--lags",
        type=str,
        default="1,5,10,20",
        help="Comma-separated lag values, e.g. 1,5,10,20",
    )
    parser.add_argument("--step-stride", type=int, default=1,
        help="Use every n-th policy checkpoint")
    parser.add_argument("--max-policies", type=int, default=20,
        help="0 means use all available")
    parser.add_argument("--save-path", type=str, default="")
    parser.add_argument(
        "--num-across-samples",
        type=int,
        default=20000,
        help="Number of sampled across-trajectory pairs per lag. Set 0 for exhaustive (slow).",
    )
    parser.add_argument(
        "--use-precomputed-gradients",
        type=lambda x: bool(strtobool(x)),
        default=False,
        nargs="?",
        const=True,
        help=(
            "If True, load per_sample_gradients directly from the saved batch data. "
            "If False (default), recompute gradients from scratch using the saved policy, "
            "obs, actions, and normalized advantages."
        ),
    )
    parser.add_argument(
        "--load-corr-data",
        action="store_true",
        default=False,
        help="Load precomputed correlation matrices instead of recomputing.",
    )
    return parser
