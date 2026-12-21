"""Check the hand controller, timing and termination semantics without learning."""

from dataclasses import replace
import json
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import gymnasium as gym
import numpy as np
from numpy.testing import assert_array_equal

from hand_transfer_task import HandTransferPhase as Phase
from low_frequency_env import RateLimitedResidual, make_low_frequency_env, project_target
from paper_paths import OBSERVER_MODEL_DIR, ROOT


CONFIG = json.loads((ROOT / "docs/fine_tuning_config.json").read_text(encoding="utf-8"))
LIMITS = np.array([10, 10, 10, 10, 10, 40])


class CommandTests(unittest.TestCase):
    def setUp(self):
        plant = gym.Env()
        plant.unload = np.zeros(6, dtype=bool)
        self.controller = RateLimitedResidual(
            plant, SimpleNamespace(risk=np.zeros(3)), None, CONFIG["environment"]
        )
        self.current = np.full(6, 100, dtype=np.float32)
        self.controller._base_target_raw = self.current.copy()
        self.obs = {
            "hand_target_raw": self.current,
            "supervisor_phase": np.eye(11)[Phase.PREGRASP.value],
            "hand_force_gf": np.zeros(6),
        }

    def test_signed_nominal_contact(self):
        for gf in (-31, 0, 19, 20, 25, 29, 30, 31):
            with self.subTest(gf=gf):
                self.obs["hand_force_gf"].fill(gf)
                base = self.controller._baseline_action(self.obs)
                expected = [10 if gf < 20 else 0] * 5 + [40 if gf < 30 else 0]
                assert_array_equal(base[:6] * 40, expected)

    def test_reverse_and_travel_limits(self):
        start = np.array([5, 990, 500, 500, 9, 890])
        target, _, bypass = project_target(
            start, np.array([-1, 1, -1, 1, -1, -0.5]), LIMITS, np.zeros(6, dtype=bool)
        )
        assert_array_equal(target, [0, 1000, 490, 510, 0, 870])
        self.assertFalse(bypass.any())
        for at, expected in ((879, 11), (890, 0)):
            self.controller._base_target_raw[-1] = at
            self.assertEqual(self.controller._baseline_action(self.obs)[5] * 40, expected)

    def test_negative_overload_preempts_rate_limit(self):
        self.obs["hand_force_gf"][0] = -900
        self.assertEqual(self.controller._baseline_action(self.obs)[0], 0)
        self.obs["hand_force_gf"][0] = -1100
        desired, gate = self.controller._apply_safety_constraints(
            self.current + 40, self.current, self.obs
        )
        self.assertEqual(gate["action"], "unload")
        target, _, bypass = project_target(
            self.current, (desired - self.current) / 40, LIMITS, self.controller.env.unload
        )
        assert_array_equal(target, [80, 110, 110, 110, 110, 140])
        assert_array_equal(np.flatnonzero(bypass), [0])

    def test_risk_attenuates_positive_residuals(self):
        self.controller.mechanics_state.risk[:] = 1
        desired, _ = self.controller._apply_safety_constraints(
            self.current + [40, -40] * 3, self.current, self.obs
        )
        assert_array_equal(desired, [120, 60] * 3)
        _, info = self.controller._attenuate_speed_residual(np.array([1, -1] * 6), self.obs)
        assert_array_equal(info["speed_offset_requested"], [100, -100] * 3)
        assert_array_equal(info["speed_offset_applied"], [50, -100] * 3)


@unittest.skipUnless(os.environ.get("CITRUS_MESH_DIR"), "external scene assets required")
@unittest.skipUnless((OBSERVER_MODEL_DIR / "ensemble_manifest.json").is_file(), "external observer required")
class EnvironmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = make_low_frequency_env(CONFIG, observer_device="cpu")
        cls.addClassCleanup(cls.env.close)

    def setUp(self):
        self.raw = self.env.unwrapped
        self.env.reset(seed=10)

    def test_control_cycle_and_observation(self):
        assert_array_equal(self.raw._hand_target_raw, [0] * 6)
        assert_array_equal(self.raw.sim.hand.get_actangle(), [0] * 6)
        self.assertEqual(self.raw.sim.dt, 0.002)
        self.assertEqual(self.raw.control_dt, 0.2)
        self.assertEqual(self.raw.reward_evaluator.config.gamma, 0.99 ** 4)
        self.assertEqual(self.raw.task_evaluator.rule, "Continue")
        self.assertEqual(gym.spaces.utils.flatdim(self.env.observation_space), 97)
        self.raw._previous_force_gf.fill(-100)
        with patch.object(self.env.state, "update", wraps=self.env.state.update) as update:
            obs, reward, done, truncated, info = self.env.step(np.ones(12, dtype=np.float32))
        self.assertFalse(done or truncated)
        self.assertEqual(self.raw.sim.physics_step_count, 100)
        self.assertAlmostEqual(self.raw.sim.simulation_time, 0.2)
        self.assertEqual(reward, info["reward"]["total"])
        self.assertTrue(self.env.observation_space.contains(obs))
        self.assertEqual(update.call_args.args[1], 0.2)
        delta = self.env.env._last_obs["hand_force_delta_gf"]
        self.assertTrue(delta.any())
        assert_array_equal(update.call_args.args[0]["hand_force_delta_gf"], delta * 0.25)
        assert_array_equal(obs["hand_force_delta_gf"], delta * 0.25 / 500)
        assert_array_equal(info["rate"]["nominal"] - info["rate"]["start"], LIMITS)
        assert_array_equal(info["rate"]["target"] - info["rate"]["start"], LIMITS)
        assert_array_equal(info["hand_speed_command"], [450] * 6)
        assert_array_equal(obs["previous_action"][:6], LIMITS / 40)
        assert_array_equal(obs["previous_action"], info["residual_final_action"])
        assert_array_equal(info["residual_ppo_output"], np.ones(12))

    def test_policy_flags_and_nominal_contact_differ_on_abduction(self):
        force = np.array([-80, 19, 20, 21, 30, 20])
        with patch.object(self.raw.sim, "get_hand_force_gf", return_value=force):
            obs = self.raw._observe(update_history=False)
        assert_array_equal(obs["hand_contact_observed"], [0, 0, 1, 1, 1, 1])
        assert_array_equal(self.env.env._baseline_action(obs)[:6] * 40, [10, 10, 0, 0, 0, 40])

    def test_continue_ignores_transient_loss_but_checks_drop(self):
        task = self.raw.task_evaluator
        task._set_phase(Phase.UNSUPPORTED_GRASP_VERIFICATION)
        task._stable_duration_s = task.config.detached_hold_s
        task._advance(True, False, False, 0.002)
        self.assertTrue(task.entered_lift)
        for _ in range(74):
            task._advance(False, False, False, 0.002)
        self.assertFalse(task.immediate_loss)
        task._advance(False, False, False, 0.002)
        self.assertTrue(task.immediate_loss)
        self.assertEqual(task.phase, Phase.LIFT)
        task._current_envelope["outside_without_contact"] = True
        task._advance(False, False, False, 0.002)
        self.assertEqual(task.failure_reason, "FRUIT_DROPPED")

    def test_unload_clears_nominal_lead_and_abduction_can_reverse(self):
        # Inject a prior command at the abduction limit and a negative overload on one finger.
        residual = self.env.env
        self.raw._hand_target_raw[:] = [100] * 5 + [890]
        residual._last_obs["hand_target_raw"][:] = self.raw._hand_target_raw
        residual._base_target_raw = np.array([140] * 5 + [890], dtype=np.float32)
        residual._last_obs["hand_force_gf"][:] = [-1100, 0, 0, 0, 0, 30]
        action = np.zeros(12, dtype=np.float32)
        action[5] = -0.5
        obs, _, _, _, info = self.env.step(action)
        assert_array_equal(info["rate"]["target"], [80, 110, 110, 110, 110, 870])
        assert_array_equal(info["rate"]["nominal_next"], [80, 150, 150, 150, 150, 890])
        assert_array_equal(obs["previous_action"][:6], [-0.5, 0.25, 0.25, 0.25, 0.25, -0.5])
        obs, _ = self.env.reset(seed=10)
        self.assertFalse(self.raw.unload.any())
        self.assertFalse(obs["previous_action"].any())
        assert_array_equal(residual._base_target_raw, [0] * 6)

    def test_timeout_is_a_truncation(self):
        self.assertEqual(self.raw.max_episode_seconds, 20)
        self.raw._episode_step = 99
        _, _, done, truncated, info = self.env.step(np.zeros(12, dtype=np.float32))
        self.assertTrue(truncated)
        self.assertFalse(done or info["task_success"])
        self.assertEqual(info["reward"]["components"]["terminal"], 0)

    def test_fixed_release_overrides_policy_and_restores_limits(self):
        # Exercise the opening subphase in isolation with a synthetic prior target.
        raw = self.raw
        task = raw.task_evaluator
        task._set_phase(Phase.RELEASE)
        task.phase_elapsed_s = raw._release_flip_duration_s
        raw._task_state = replace(
            raw._task_state,
            base=replace(raw._task_state.base, phase=task.phase, phase_elapsed_s=task.phase_elapsed_s),
        )
        raw._hand_target_raw.fill(200)
        raw._hand_speed.fill(100)
        obs, _, _, _, info = self.env.step(np.ones(12, dtype=np.float32))
        self.assertTrue(info["release_action_overridden"])
        assert_array_equal(info["hand_target_raw"], [40] * 6)
        assert_array_equal(info["hand_speed_command"], [500] * 6)
        assert_array_equal(obs["previous_action"][:6], [-1] * 6)
        self.assertEqual((raw.raw_delta_limit, raw.speed_slew), (40, 100))
        _, _, _, _, final = self.env.step(np.ones(12, dtype=np.float32))
        assert_array_equal(final["hand_target_raw"], [0] * 6)
