"""Exercise policy transfer and both training interfaces without any learning."""

from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import tempfile
import unittest

import gymnasium as gym
import numpy as np
import torch

from fine_tuning import (
    ProgressChecks, initialize_policy, load_config, save_final, source_weights,
)
from hand_transfer_observation import normalization_config
from method_registry import build_model
from paper import build_parser
from paper_paths import reference_observer_ids
from policy_observation import PolicyObservationWrapper
from training_curriculum import STAGE_TIMESTEPS, TOTAL_TIMESTEPS


class TrainingInterfaceTests(unittest.TestCase):
    def test_commands(self):
        parser = build_parser()
        args = parser.parse_args("train --method LMRPPO --seed 10 --output example".split())
        self.assertFalse(args.smoke)
        self.assertEqual(args.device, "auto")
        args = parser.parse_args("finetune --source-model example/final_model.zip --output tuned".split())
        self.assertEqual((args.seed, args.torch_threads, args.device), (10, 1, "auto"))
        self.assertEqual(args.source_model, Path("example/final_model.zip"))
        for invalid in ("train --method FFC --seed 10 --output example", "finetune --output example"):
            with self.subTest(invalid=invalid), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parser.parse_args(invalid.split())

    def test_time_conversion(self):
        cfg = load_config()
        self.assertEqual(cfg["training"]["total_timesteps"], 4 * STAGE_TIMESTEPS)
        self.assertEqual(cfg["ppo"]["n_steps"], 512)
        self.assertEqual(cfg["ppo"]["batch_size"], 64)
        self.assertEqual(cfg["ppo"]["gamma"], 0.99 ** 4)
        self.assertEqual(cfg["ppo"]["gae_lambda"], 0.95 ** 4)
        self.assertEqual(cfg["environment"]["reward_gamma"], cfg["ppo"]["gamma"])

    def test_checks_at_rollout_boundaries(self):
        checks = ProgressChecks()
        schedule = load_config()["training"]
        self.assertIsNone(checks.stop_reason(130560, 0, schedule))
        self.assertIsNotNone(checks.stop_reason(131072, 0, schedule))
        checks.locals = {"infos": [dict(curriculum_stage="S1", entered_lift=True, task_success=False)]}
        self.assertTrue(checks._on_step())
        self.assertIsNone(checks.stop_reason(STAGE_TIMESTEPS, 0, schedule))
        self.assertIsNotNone(checks.stop_reason(STAGE_TIMESTEPS, 1, schedule))
        checks.locals["infos"][0]["task_success"] = True
        self.assertTrue(checks._on_step())
        self.assertIsNone(checks.stop_reason(STAGE_TIMESTEPS + 512, 1, schedule))


class PolicyTransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Only spaces and serialization are exercised. No physics or policy update is required.
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, previous_threads)
        plant = gym.Env()
        plant.action_space = gym.spaces.Box(-1.0, 1.0, (12,), dtype=np.float32)
        cls.env = PolicyObservationWrapper(plant, None, include_risk=True)
        cls.addClassCleanup(cls.env.close)
        cls.cfg = load_config()
        cls.observer = reference_observer_ids()
        cls.model = build_model(cls.env, "LMRPPO", 10, device="cpu")
        cls.record = {
            "method_id": "LMRPPO", "control_hz": 20, "seed": 10, "smoke_test": False,
            "rule": "Immediate", "normalization": normalization_config(), "observer_sha256": cls.observer,
        }

    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.path = Path(work.name) / "final_model.zip"
        # The temporary ZIP has a simulated counter and untrained tensors.
        self.model.num_timesteps = TOTAL_TIMESTEPS
        save_final(self.model, self.path.parent, self.record)

    def test_fresh_learner(self):
        new = initialize_policy(self.env, self.cfg, self.path, self.observer, seed=10, device="cpu")
        self.assertEqual(new.num_timesteps, 0)
        self.assertEqual(new._n_updates, 0)
        self.assertEqual(new.rollout_buffer.pos, 0)
        self.assertFalse(new.policy.optimizer.state)
        self.assertEqual((new.n_steps, new.batch_size, new.n_epochs), (512, 64, 10))
        self.assertEqual(sum(p.numel() for p in new.policy.parameters()), 993561)
        self.assertEqual(len(new.policy.state_dict()), 21)
        for key, param in new.policy.state_dict().items():
            self.assertTrue(torch.equal(param, self.model.policy.state_dict()[key]), key)
        obs = self.env.observation_space.sample()
        first, state = new.predict(obs, deterministic=True)
        _, updated = new.predict(obs, state=state, deterministic=True)
        again, reset = new.predict(obs, state=updated, episode_start=np.array([True]), deterministic=True)
        np.testing.assert_array_equal(first, again)
        np.testing.assert_array_equal(state, reset)
        self.assertFalse(np.array_equal(state, updated))
        self.assertEqual(json.loads(self.path.with_name("run_config.json").read_text())["control_hz"], 20)

    def test_incompatible_source(self):
        for key, other in (("method_id", "MR-PPO"), ("control_hz", 5), ("normalization", {}),
                           ("observer_sha256", {}), ("rule", "Continue")):
            with self.subTest(field=key):
                save_final(self.model, self.path.parent, {**self.record, key: other})
                with self.assertRaisesRegex(ValueError, key):
                    source_weights(self.path, 10, self.observer, self.env.observation_space)

    def test_incomplete_or_wrong_seed(self):
        with self.assertRaisesRegex(ValueError, "seed"):
            source_weights(self.path, 11, self.observer, self.env.observation_space)
        self.model.num_timesteps = STAGE_TIMESTEPS
        with self.assertRaises(ValueError):
            save_final(self.model, self.path.parent, self.record)
        self.model.save(self.path)
        with self.assertRaises(ValueError):
            source_weights(self.path, 10, self.observer, self.env.observation_space)
