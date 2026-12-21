from __future__ import annotations
import json
from pathlib import Path
from typing import Any
from paper_paths import ROOT
from training_curriculum import TOTAL_TIMESTEPS, STAGE_TIMESTEPS
from paper_paths import FORMAL_SEEDS

PROTOCOL_PATH = ROOT / "docs" / "recurrent_policy_config.json"

PROTOCOL_VERSION = "recurrent_ppo"

PROTOCOL_STATUS = "RECURRENT_PPO"

def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise RuntimeError(f"Missing recurrent policy configuration: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"Recurrent policy JSON object required: {path}")
    return value

def load_recurrent_config() -> dict[str, Any]:
    protocol = _read_json(PROTOCOL_PATH)
    if protocol.get("protocol_version") != PROTOCOL_VERSION:
        raise RuntimeError("Recurrent policy protocol version mismatch")
    if protocol.get("status") != PROTOCOL_STATUS:
        raise RuntimeError("Unexpected recurrent policy configuration status")
    if protocol.get("parent_method") != "MR-PPO":
        raise RuntimeError("Recurrent policy parent must be transfer_reward MR-PPO")
    if protocol.get("reward_profile") != "transfer_reward":
        raise RuntimeError("Recurrent policy reward profile must remain transfer_reward")
    if protocol.get("observation_dimension") != 97 or protocol.get("action_shape") != [12]:
        raise RuntimeError("Recurrent policy observation/action contract changed")
    task = protocol.get("task_semantics", {})
    if float(task.get("transfer_grasp_loss_confirm_s", -1.0)) != 0.15:
        raise RuntimeError("Recurrent policy must retain the transfer_reward 0.15 s transfer-loss criterion")
    if task.get("recovery") is not False:
        raise RuntimeError("Recurrent policy cannot inherit recovery semantics")
    policy = protocol.get("policy", {})
    expected_policy = {
        "algorithm": "RecurrentPPO",
        "policy_type": "MultiInputLstmPolicy",
        "implementation": "sb3_contrib.RecurrentPPO",
        "lstm_hidden_size": 256,
        "n_lstm_layers": 1,
        "shared_lstm": False,
        "enable_critic_lstm": True,
        "net_arch": [256, 256],
        "activation_fn": "Tanh",
    }
    for key, expected in expected_policy.items():
        if policy.get(key) != expected:
            raise RuntimeError(f"Recurrent policy architecture mismatch: {key}")
    ppo = protocol.get("ppo", {})
    for key, expected in {
        "n_steps": 2048,
        "batch_size": 64,
        "learning_rate": 0.0003,
        "ent_coef": 0.0,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip_range": 0.2,
        "log_std_init": -2.302585092994046,
        "n_epochs": 10,
        "vf_coef": 0.5,
        "max_grad_norm": 0.5,
        "total_timesteps": TOTAL_TIMESTEPS,
        "stage_timesteps": STAGE_TIMESTEPS,
        "stage_count": 4,
    }.items():
        if ppo.get(key) != expected:
            raise RuntimeError(f"Recurrent policy PPO contract mismatch: {key}")
    if tuple(protocol.get("training", {}).get("seeds", ())) != FORMAL_SEEDS:
        raise RuntimeError("Recurrent policy seed registry mismatch")
    if protocol.get("training", {}).get("same_training_episode_sequence_claim") is not False:
        raise RuntimeError("Episode sequences may differ across methods even with identical seeds")
    if protocol.get("training", {}).get("validation_read") is not False:
        raise RuntimeError("The training protocol excludes validation data")
    if protocol.get("training", {}).get("test_read") is not False:
        raise RuntimeError("The training protocol excludes test data")
    if protocol.get("training", {}).get("confirmation_read") is not False:
        raise RuntimeError("The training protocol excludes confirmation data")
    return protocol
