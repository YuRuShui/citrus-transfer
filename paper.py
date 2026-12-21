"""Train and evaluate dexterous citrus transfer controllers in MuJoCo."""

import argparse
from contextlib import closing
import json
from pathlib import Path
from zipfile import ZipFile

import torch
from stable_baselines3.common.monitor import Monitor

from fine_tuning import finetune, load_config, save_final
from hand_transfer_observation import normalization_config
from method_registry import build_model, make_method_env, registry_by_method
from paper_evaluate import evaluate, read_fruit, summarize
from paper_paths import FORMAL_SEEDS, observer_file_ids
from recurrent_config import load_recurrent_config
from training_curriculum import TrainingCurriculum, STAGE_TIMESTEPS, _load_protocol

METHODS = ("FFC", "D-PPO", "R-PPO", "MR-PPO", "L-R-PPO", "LMRPPO")


def train(args):
    observer_files = observer_file_ids(args.observer_dir)
    args.output.mkdir(parents=True, exist_ok=False)
    base = make_method_env(
        args.method, mesh_dir=args.mesh_dir, observer_model_dir=args.observer_dir,
        observer_device=args.device,
    )
    env = Monitor(TrainingCurriculum(base, training_seed=args.seed),
                  filename=str(args.output / "monitor.csv"))
    with closing(env):
        model = build_model(env, args.method, args.seed, device=args.device)
        spec = registry_by_method()[args.method]
        record = {
            "method_id": args.method, "seed": args.seed, "control_hz": base.unwrapped.control_hz,
            "device": str(model.device), "smoke_test": args.smoke,
            "rollout_length": model.n_steps, "stage_timesteps": STAGE_TIMESTEPS,
            "rule": "Immediate", "normalization": normalization_config(),
            "observer_sha256": observer_files,
            "ppo": (load_recurrent_config() if spec.recurrent else _load_protocol())["ppo"],
        }
        (args.output / "run_config.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        if args.smoke:
            model.learn(total_timesteps=model.n_steps)
            model.save(args.output / "smoke_model.zip")
            return
        for stage in range(1, 5):
            model.learn(total_timesteps=STAGE_TIMESTEPS, reset_num_timesteps=stage == 1)
            if model.num_timesteps != stage * STAGE_TIMESTEPS:
                raise RuntimeError("Unexpected curriculum step count")
            model.save(args.output / f"checkpoint_stage{stage}_{model.num_timesteps}_steps.zip")
        save_final(model, args.output, record)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="Train one learning method at 20 Hz")
    training.add_argument("--method", choices=METHODS[1:], required=True)
    training.add_argument("--seed", type=int, choices=FORMAL_SEEDS, required=True)
    training.add_argument("--smoke", action="store_true", help="Run one PPO rollout and update")
    tuning = commands.add_parser("finetune", help="Fine-tune a final 20 Hz LMRPPO policy at 5 Hz")
    tuning.add_argument("--source-model", type=Path, required=True, help="Path to final_model.zip")
    tuning.add_argument("--seed", type=int, choices=FORMAL_SEEDS, default=load_config()["seed"],
                        help="Source and fine-tuning seed (default: %(default)s)")
    evaluation = commands.add_parser("evaluate", help="Evaluate a 20 Hz controller on supplied fruit")
    evaluation.add_argument("--method", choices=METHODS, required=True)
    evaluation.add_argument("--fruit", type=Path, required=True)
    evaluation.add_argument("--policy", type=Path)
    evaluation.add_argument("--profiles", nargs="+", choices=[f"P{i}" for i in range(1, 9)],
                            default=[f"P{i}" for i in range(1, 9)])
    for command in (training, tuning, evaluation):
        command.add_argument("--output", type=Path, required=True,
                             help="New JSON file" if command is evaluation else "New run directory")
        command.add_argument("--mesh-dir", type=Path, help="External mesh directory (or CITRUS_MESH_DIR)")
        command.add_argument("--observer-dir", type=Path, help="Calibrated models (or CITRUS_OBSERVER_DIR)")
        command.add_argument("--device", default="auto", help="PyTorch device (default: auto)")
        command.add_argument("--torch-threads", type=int, help="Number of PyTorch CPU threads")
    tuning.set_defaults(torch_threads=1)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.torch_threads is not None:
        torch.set_num_threads(args.torch_threads)
    if args.command == "train":
        return train(args)
    if args.command == "finetune":
        torch.set_num_interop_threads(1)
        return finetune(args)
    if len(set(args.profiles)) != len(args.profiles):
        parser.error("Profiles must be unique")
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.policy:
        path = args.policy if args.policy.exists() else args.policy.with_suffix(".zip")
        with ZipFile(path) as archive:
            metadata = json.loads(archive.read("data")).get("training_record", {})
        if metadata.get("control_hz", 20) != 20 or metadata.get("method_id", args.method) != args.method:
            parser.error("The selected method requires a matching 20 Hz policy")
    result = evaluate(args.method, read_fruit(args.fruit), args.profiles,
                      args.policy, args.mesh_dir, args.device, args.observer_dir)
    with args.output.open("x") as handle:
        json.dump({"summary": summarize(result), "episodes": result}, handle, indent=2, allow_nan=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
