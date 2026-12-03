#!/usr/bin/env python
"""Train (or fine-tune) the MAPPO-Lagrangian policy in the Unity builds, optionally with the
cooperative-forecasting exchange going through a network model (--comm_model, see docs/cosim.md).

The repository releases evaluation code only; this entry point drives UnityCRunner.run(), the
training loop of onpolicy/runner/shared/unity_runner_cost.py, with the same arguments as
eval_unity.py plus --train_env_family (the builds the rollout threads use; thread r runs layout
(r mod 3) + 1). Example (full command in docs/cosim.md):

    python onpolicy/scripts/train/train_unity.py --env_name unity --algorithm_name rmappo \
        --experiment_name ft_ns3 --num_agents 3 --n_rollout_threads 3 --episode_length 200 \
        ... --comm_model ns3 --comm_log_dir results/comm_ft_ns3
"""
import multiprocessing
import os
import sys
from pathlib import Path

import numpy as np
import setproctitle
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from onpolicy.config import get_config
from onpolicy.envs.env_continuous import ContinuousActionEnv
from onpolicy.envs.env_wrappers import DummyVecEnv, SubprocVecEnv
from onpolicy.scripts.eval.eval_unity import REPO_ROOT, make_eval_env, parse_args
from predictor.scripts.model import RVAEP


def make_train_env(all_args):
    env_dir = Path(all_args.unity_env_dir)
    if not env_dir.is_absolute():
        env_dir = REPO_ROOT / env_dir

    def build_path(rank):
        if all_args.train_env_family == 'custom':
            path = Path(all_args.unity_env_path)
            return str(path if path.is_absolute() else REPO_ROOT / path)
        scene_id = (rank % 3) + 1
        build = {'iid': 'iid_{}', 'ood': 'ood_{}'}[all_args.train_env_family]
        return str(env_dir / (build.format(scene_id) + f'_n{all_args.num_agents}.x86_64'))

    all_args.train_scenes = [build_path(r) for r in range(all_args.n_rollout_threads)]

    def get_env_fn(rank):
        def init_env():
            all_args.unity_env_path = all_args.train_scenes[rank]
            all_args.rank = rank
            env = ContinuousActionEnv(all_args)
            env.seed(all_args.seed + rank * 1000)
            return env
        return init_env

    if all_args.n_rollout_threads == 1:
        return DummyVecEnv([get_env_fn(0)])
    return SubprocVecEnv([get_env_fn(i) for i in range(all_args.n_rollout_threads)])


def main(args):
    parser = get_config()
    parser.add_argument('--train_env_family', type=str, default='iid', choices=['iid', 'ood', 'custom'],
                        help="builds of the rollout threads (the training layouts are iid)")
    parser.add_argument('--eval_port_offset', type=int, default=50,
                        help="the evaluation threads use base_port + this offset")
    all_args = parse_args(args, parser)
    if all_args.algorithm_name == "rmappo":
        all_args.use_recurrent_policy = True
        all_args.use_naive_recurrent_policy = False
    elif all_args.algorithm_name == "mappo":
        all_args.use_recurrent_policy = False
        all_args.use_naive_recurrent_policy = False

    device = torch.device("cuda:0") if all_args.cuda and torch.cuda.is_available() else torch.device("cpu")
    torch.set_num_threads(all_args.n_training_threads)
    run_dir = (REPO_ROOT / "results" / "train" / all_args.experiment_name / f"seed{all_args.seed}")
    run_dir.mkdir(parents=True, exist_ok=True)
    setproctitle.setproctitle(f"{all_args.algorithm_name}-{all_args.env_name}-{all_args.experiment_name}")
    torch.manual_seed(all_args.seed)
    torch.cuda.manual_seed_all(all_args.seed)
    np.random.seed(all_args.seed)

    envs = make_train_env(all_args)
    eval_envs = None
    if all_args.use_eval:
        train_port = all_args.base_port
        all_args.base_port = train_port + all_args.eval_port_offset
        eval_envs = make_eval_env(all_args)
        all_args.base_port = train_port
    print(all_args)

    checkpoint = torch.load(all_args.prediction_checkpoint_path, map_location=device)
    model = RVAEP(latent_dim=checkpoint['latent_dim']).to(device)
    model.load_state_dict(checkpoint['model'])
    model.eval()

    config = {"all_args": all_args, "envs": envs, "eval_envs": eval_envs, "num_agents": all_args.num_agents,
              "device": device, "run_dir": run_dir, "prediction_model": model}
    from onpolicy.runner.shared.unity_runner_cost import UnityCRunner as Runner
    runner = Runner(config)
    try:
        runner.run()
    finally:
        runner.close_comm()
        envs.close()
        if eval_envs is not None:
            eval_envs.close()
        runner.writter.close()


if __name__ == "__main__":
    multiprocessing.set_start_method("spawn")
    main(sys.argv[1:])
    sys.stdout.flush()
    os._exit(0)
