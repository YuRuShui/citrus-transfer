"""Public smoke checks. Geometry-dependent checks require authorized local assets."""
import os
import unittest
from contextlib import closing
from dataclasses import replace

import numpy as np
from gymnasium.spaces.utils import flatdim

from calibrate_observer import _select_threshold
from hand_transfer_baselines import baseline_action
from method_registry import make_method_env, registry_by_method
from observer_targets import observation_features, privileged_targets
from online_mechanics_observer import OnlineMechanicsObserver
from paper import METHODS
from paper_evaluate import PROFILE_ORDER
from paper_paths import (
    OBSERVER_MODEL_DIR, ROOT, file_id, is_reference_observer,
    observer_file_ids, reference_observer_ids,
)
from rh56_control_core import HandMotionCommand
from simulation_runtime import make_transfer_env, validate_transfer_reset
from train_observer import CONTROLLERS, PROFILES, ROLE_EPISODES, ROLE_SEEDS, _load_protocol


HAS_OBSERVER = (OBSERVER_MODEL_DIR / "ensemble_manifest.json").is_file()


class PaperReleaseTests(unittest.TestCase):
    def test_command_records_are_read_only(self):
        command = HandMotionCommand(550, 40)
        with self.assertRaises(AttributeError):
            command.target_raw = 10
        with self.assertRaises(AttributeError):
            del command.speed
        updated = replace(command, target_raw=10)
        self.assertEqual((command.target_raw, updated.target_raw), (40, 10))
        self.assertEqual(len({command, HandMotionCommand(550, 40), updated}), 2)

    def test_reference_metadata_matches_the_supplied_files(self):
        expected = reference_observer_ids()
        for name in ("ensemble_manifest.json", "runtime_calibration.json"):
            self.assertEqual(file_id(ROOT / "observer" / name), expected[name])
        self.assertTrue(is_reference_observer(expected))
        self.assertFalse(is_reference_observer({**expected, "runtime_calibration.json": ""}))

    def test_paper_registry(self):
        self.assertEqual(set(METHODS), set(registry_by_method()))
        self.assertEqual(len(METHODS), 6)
        self.assertEqual(PROFILE_ORDER, tuple(f"P{i}" for i in range(1, 9)))

    @unittest.skipUnless(HAS_OBSERVER, "external observer required")
    def test_calibrated_observer(self):
        observer = OnlineMechanicsObserver(OBSERVER_MODEL_DIR, device="cpu")
        self.assertEqual(len(observer.models), 5)
        self.assertEqual(observer.mean.shape, (89,))

    def test_reference_metadata_alone_cannot_enable_inference(self):
        with self.assertRaisesRegex(FileNotFoundError, "CITRUS_OBSERVER_DIR"):
            observer_file_ids(ROOT / "observer")

    def test_calibration_uses_only_the_held_out_split(self):
        _load_protocol()
        self.assertEqual(ROLE_EPISODES, {"fit": 576, "calibration": 144})
        self.assertNotEqual(ROLE_SEEDS["fit"], ROLE_SEEDS["calibration"])
        features = np.zeros((4, 89))
        features[1, 0] = 1
        threshold, info = _select_threshold(
            {"load_force_N": np.array([0, 2, 3, 8]), "features": features},
            np.array([0.1, 0.5, 0.2, 0.9]),
        )
        self.assertEqual(threshold, 0.5)
        self.assertEqual(info["selected_low_load_false_negatives"], 1)
        self.assertEqual(info["selected_mid_high_false_negatives"], 0)

    @unittest.skipUnless(os.environ.get("CITRUS_MESH_DIR"), "external scene assets required")
    def test_thumb_flexion_mapping(self):
        with closing(make_transfer_env("train")) as env:
            obs, _ = env.reset(seed=10)
            np.testing.assert_array_equal(obs["hand_actangle_raw"], [0] * 6)
            np.testing.assert_array_equal(obs["hand_target_raw"], [0] * 6)
            thumb = env.unwrapped.sim.hand.controller("RH56_thumb_flex")
            self.assertEqual((thumb.spec.raw_min, thumb.spec.raw_max), (0, 1000))
            for count in range(1001):
                angle = thumb.raw_to_q(count)
                self.assertAlmostEqual(angle, thumb.q_min + count * thumb.q_span / 1000)
                self.assertAlmostEqual(thumb.q_to_raw(angle), count)
            for count in (-1, 1001):
                with self.assertRaises(ValueError):
                    thumb.raw_to_q(count)

    @unittest.skipUnless(os.environ.get("CITRUS_MESH_DIR"), "external scene assets required")
    def test_observer_inputs_without_weights(self):
        # Exercise the two collection controllers without writing data or fitting a model.
        with closing(make_transfer_env("train")) as env:
            for index, profile in enumerate(PROFILES.values()):
                obs, info = env.reset(seed=ROLE_SEEDS["fit"] + index, options=profile.to_options_dict())
                validate_transfer_reset(info, "train")
                for step, mode in enumerate(CONTROLLERS):
                    obs, _, _, _, info = env.step(baseline_action(obs, step, mode))
                    self.assertEqual(observation_features(obs).shape, (89,))
                    target = privileged_targets(info)
                    self.assertEqual(target["loaded"], float(target["burgers_load_force_N"] > 0))
                    self.assertTrue(0 <= target["force_weighted_axiality"] <= 1)

    @unittest.skipUnless(os.environ.get("CITRUS_MESH_DIR"), "external scene assets required")
    @unittest.skipUnless(HAS_OBSERVER, "external observer required")
    def test_environment_interfaces(self):
        dimensions = {"FFC": 89, "D-PPO": 94, "R-PPO": 94, "MR-PPO": 97,
                      "L-R-PPO": 94, "LMRPPO": 97}
        for label, size in dimensions.items():
            with self.subTest(method=label), closing(make_method_env(
                label, observer_device="cpu"
            )) as env:
                obs, info = env.reset(seed=10)
                self.assertEqual(info["hand_target_raw"], (0,) * 6)
                self.assertEqual(flatdim(env.observation_space), size)
                self.assertTrue(env.observation_space.contains(obs))
                self.assertEqual(env.action_space.shape, (12,))
                obs, reward, _, _, _ = env.step(np.zeros(12, dtype=np.float32))
                self.assertTrue(env.observation_space.contains(obs))
                self.assertTrue(np.isfinite(reward))
