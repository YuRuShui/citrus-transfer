"""Initialize a 5 Hz recurrent policy from the final 20 Hz LMRPPO policy."""

from contextlib import closing
import io
import json
from pathlib import Path
from zipfile import ZipFile

from gymnasium.spaces.utils import flatdim
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.callbacks import BaseCallback
import torch

from hand_transfer_observation import normalization_config
from paper_paths import ROOT, file_id, is_reference_observer, observer_file_ids
from recurrent_config import load_recurrent_config
from recurrent_policy import recurrent_policy_kwargs
from training_curriculum import STAGE_TIMESTEPS, TOTAL_TIMESTEPS, TrainingCurriculum


def load_config() -> dict:
    """Check the time conversion against the 20 Hz recurrent training profile."""
    cfg = json.loads((ROOT / "docs/fine_tuning_config.json").read_text(encoding="utf-8"))
    base = load_recurrent_config()["ppo"]
    env, ppo, train = cfg["environment"], cfg["ppo"], cfg["training"]
    ratio = cfg["source_control_hz"] / env["control_hz"]
    if not (
        cfg["method_id"] == "LMRPPO" and cfg["source_control_hz"] == 20 and ratio == 4
        and env["frame_skip"] * env["physics_dt_s"] == env["observer_dt_s"] == 0.2
        and env["force_delta_factor"] == 1 / ratio
        and ppo["gamma"] == env["reward_gamma"] == base["gamma"] ** ratio
        and ppo["gae_lambda"] == base["gae_lambda"] ** ratio
        and ppo["n_steps"] * ratio == base["n_steps"]
        and all(ppo[k] == base[k] for k in ("batch_size", "learning_rate", "n_epochs",
                                            "clip_range", "ent_coef", "vf_coef", "max_grad_norm"))
        and train["total_timesteps"] == TOTAL_TIMESTEPS
        and train["stage_timesteps"] == STAGE_TIMESTEPS
        and train["checkpoint_interval"] == 32_768
        and train["check_lift_after"] == 131_072
        and train["check_success_after_stage"] == "S1"
    ):
        raise ValueError("Inconsistent 5 Hz training configuration")
    return cfg


def save_final(model, output: Path, record: dict) -> None:
    """Keep the source identity and input conventions with a portable policy ZIP."""
    if (model.num_timesteps != TOTAL_TIMESTEPS or record.get("smoke_test")
            or model.seed != record["seed"]):
        raise ValueError("Only a completed curriculum can produce a final model")
    model.training_record = {
        **record, "completed_steps": model.num_timesteps,
        "observation_keys": list(model.observation_space.spaces),
        "action_dimension": flatdim(model.action_space),
    }
    path = output / "final_model.zip"
    model.save(path)
    record = {**model.training_record, "final_model_sha256": file_id(path)}
    (output / "run_config.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def source_weights(path: Path, seed: int, observer: dict, space) -> dict:
    """Read only the policy tensors. Never restore an optimizer or a rollout."""
    with ZipFile(path) as archive:
        data = json.loads(archive.read("data"))
        record = data.get("training_record")
        if record is None:
            # Older public training runs kept the method and seed in a sidecar.
            sidecar = path.with_name("run_config.json")
            if not sidecar.is_file() or path.name != "final_model.zip":
                raise ValueError("Missing source training metadata")
            old = json.loads(sidecar.read_text(encoding="utf-8"))
            if (old.get("method_id", "").replace("-", "") != "LMRPPO"
                    or old.get("seed") != seed or old.get("smoke_test") is not False
                    or old.get("rollout_length") != 2048 or old.get("stage_timesteps") != STAGE_TIMESTEPS
                    or old.get("control_hz", 20) != 20 or "completed_steps" in old
                    or not is_reference_observer(observer)):
                raise ValueError("Incompatible source training metadata")
            print("Source has no embedded observer identity. Verified external reference observer.")
        else:
            expected = {
                "method_id": "LMRPPO", "control_hz": 20, "seed": seed, "smoke_test": False,
                "rule": "Immediate", "completed_steps": TOTAL_TIMESTEPS,
                "observation_keys": list(space.spaces), "action_dimension": 12,
                "normalization": normalization_config(), "observer_sha256": observer,
            }
            for name, value in expected.items():
                if (name == "observer_sha256" and is_reference_observer(value)
                        and is_reference_observer(record.get(name))):
                    continue
                if record.get(name) != value:
                    raise ValueError(f"Source model mismatch in {name}")
        if (data.get("num_timesteps") != TOTAL_TIMESTEPS or data.get("seed") != seed
                or data.get("n_steps") != 2048 or data.get("gamma") != 0.99
                or data.get("gae_lambda") != 0.95 or data["action_space"]["_shape"] != [12]
                or data["observation_space"]["spaces"] != str(space.spaces)):
            raise ValueError("Expected a complete 20 Hz LMRPPO run with the selected seed")
        kwargs = recurrent_policy_kwargs()
        kwargs["activation_fn"] = str(kwargs["activation_fn"])
        if any(data["policy_kwargs"].get(key) != value for key, value in kwargs.items()):
            raise ValueError("Source recurrent network configuration mismatch")
        return torch.load(io.BytesIO(archive.read("policy.pth")), map_location="cpu", weights_only=True)


def initialize_policy(env, cfg: dict, source: Path, observer: dict, *, seed: int, device: str):
    """Transfer actor and critic parameters into a new one-environment learner."""
    if flatdim(env.observation_space) != cfg["observation_dimension"] or (
        env.action_space.shape != (cfg["action_dimension"],)
    ):
        raise ValueError("Expected 97 observation values and 12 actions")
    weights = source_weights(source, seed, observer, env.observation_space)
    model = RecurrentPPO(
        "MultiInputLstmPolicy", env, seed=seed, device=device,
        policy_kwargs=recurrent_policy_kwargs(), **cfg["ppo"],
    )
    expected = model.policy.state_dict()
    if set(weights) != set(expected) or len(weights) != 21:
        raise ValueError("Source actor and critic parameter names do not match")
    for key, tensor in weights.items():
        if (tensor.shape != expected[key].shape or tensor.dtype != expected[key].dtype
                or not torch.isfinite(tensor).all()):
            raise ValueError(f"Invalid source tensor {key}")
    model.policy.load_state_dict(weights, strict=True)
    if any(not torch.equal(t.cpu(), weights[k]) for k, t in model.policy.state_dict().items()):
        raise RuntimeError("Policy weight transfer failed")
    if (model.num_timesteps or model.policy.optimizer.state or model.rollout_buffer.pos
            or model._last_obs is not None or not all(p.requires_grad for p in model.policy.parameters())
            or any(t.count_nonzero().item() for pair in model._last_lstm_states for t in pair)):
        raise RuntimeError("Fine-tuning requires a fresh learner and recurrent state")
    return model


class ProgressChecks(BaseCallback):
    """Read task events without changing rewards or terminating episodes."""

    def __init__(self):
        super().__init__()
        self.lift = False
        self.first_stage_success = False

    def _on_step(self) -> bool:
        info = self.locals["infos"][0]
        self.lift |= bool(info["entered_lift"])
        if info["curriculum_stage"] == "S1":
            self.first_stage_success |= bool(info["task_success"])
        return True

    def stop_reason(self, steps, stage_index, training):
        if steps >= training["check_lift_after"] and not self.lift:
            return "No episode reached lift by the first progress check"
        if (steps >= training["stage_timesteps"] and stage_index >= 1
                and not self.first_stage_success):
            return "No complete success in the first curriculum stage"
        return None


def finetune(args) -> None:
    from low_frequency_env import make_low_frequency_env

    cfg = load_config()
    train = cfg["training"]
    observer = observer_file_ids(args.observer_dir)
    source_id = file_id(args.source_model)
    if args.output.exists():
        raise FileExistsError(args.output)
    base = make_low_frequency_env(cfg, mesh_dir=args.mesh_dir, observer_model_dir=args.observer_dir,
                                  observer_device=args.device)
    with closing(base):
        curriculum = TrainingCurriculum(base, training_seed=args.seed)
        model = initialize_policy(curriculum, cfg, args.source_model, observer,
                                  seed=args.seed, device=args.device)
        args.output.mkdir(parents=True, exist_ok=False)
        record = {
            **cfg, "seed": args.seed, "control_hz": cfg["environment"]["control_hz"],
            "device": str(model.device), "source_sha256": source_id,
            "normalization": normalization_config(), "observer_sha256": observer,
            "rule": cfg["environment"]["rule"], "smoke_test": False,
        }
        model.training_record = record
        (args.output / "run_config.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        checks = ProgressChecks()
        rollout = model.n_steps
        while model.num_timesteps < train["total_timesteps"]:
            before = model.num_timesteps
            model.learn(total_timesteps=rollout, reset_num_timesteps=before == 0, callback=checks)
            steps = model.num_timesteps
            if steps != before + rollout or steps != curriculum.total_env_steps:
                raise RuntimeError("Unexpected fine-tuning step count")
            reason = checks.stop_reason(steps, curriculum.episode_stage, train)
            if reason or steps % train["checkpoint_interval"] == 0:
                model.save(args.output / f"checkpoint_{steps}_steps.zip")
                print(f"Completed {steps:,} of {TOTAL_TIMESTEPS:,} fine-tuning steps")
            if reason:
                raise RuntimeError(f"{reason}. Checkpoint saved at {steps} steps.")
        save_final(model, args.output, record)
