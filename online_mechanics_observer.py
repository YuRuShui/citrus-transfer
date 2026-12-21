"""Estimate equivalent compression load and contact axiality from hand observations. Average the member probability-weighted conditional loads and apply the calibrated probability threshold. The reset observation yields zero load."""

from __future__ import annotations

import json
from value_records import immutable_record
from pathlib import Path
from typing import Mapping

import numpy as np
import torch
from torch import nn

from paper_paths import observer_file_ids
from observer_targets import (
    OBSERVATION_FEATURE_NAMES,
    irreversible_increment_mm,
    load_regime,
    observation_features,
)


INPUT_DIM = len(OBSERVATION_FEATURE_NAMES)
HIDDEN_DIM = 128
MODEL_VERSION = "online_mechanics_observer"
RUNTIME_VERSION = "calibrated_mechanics_observer"
ENSEMBLE_SEEDS = tuple(range(20260902, 20260907))


class MechanicsObserverNet(nn.Module):
    """Three-head network: loaded probability, conditional force, axiality."""

    def __init__(self) -> None:
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(INPUT_DIM, HIDDEN_DIM),
            nn.SiLU(),
            nn.Linear(HIDDEN_DIM, HIDDEN_DIM),
            nn.SiLU(),
        )
        self.loaded_head = nn.Linear(HIDDEN_DIM, 1)
        self.force_head = nn.Linear(HIDDEN_DIM, 1)
        self.axiality_head = nn.Linear(HIDDEN_DIM, 1)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden = self.shared(x)
        loaded_probability = torch.sigmoid(self.loaded_head(hidden)).squeeze(-1)
        conditional_force = torch.nn.functional.softplus(
            self.force_head(hidden)
        ).squeeze(-1)
        axiality = torch.sigmoid(self.axiality_head(hidden)).squeeze(-1)
        return loaded_probability, conditional_force, axiality


@immutable_record
class MechanicsPrediction:
    force_N: float
    conservative_force_N: float
    axiality: float
    loaded: bool
    loaded_probability: float
    load_regime: str


class OnlineMechanicsObserver:
    """Load the calibrated ensemble for online estimation."""

    def __init__(
        self,
        model_dir: Path,
        *,
        device: str = "auto",
        axiality_mode: str = "estimated",
    ) -> None:
        model_dir = Path(model_dir)
        observer_file_ids(model_dir)
        manifest_path = model_dir / "ensemble_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("feature_names") != list(OBSERVATION_FEATURE_NAMES):
            raise ValueError("Observer feature order differs from the policy interface")
        calibration = json.loads((model_dir / manifest["runtime_calibration_file"]).read_text(encoding="utf-8"))
        if (calibration["loaded_probability_threshold"] != manifest["calibration_loaded_probability_threshold"]
                or calibration["calibration_force_residual_q99_N"] != manifest["calibration_force_residual_q99_N"]):
            raise ValueError("Observer calibration does not match the ensemble manifest")
        if manifest.get("force_target") != "burgers_load_force_N":
            raise ValueError("Burgers observer force target mismatch")
        semantics = manifest.get("force_semantics", {})
        if semantics.get("lower_dead_zone") is not False:
            raise ValueError("Burgers observer cannot have a lower force dead-zone")
        if semantics.get("upper_force_cap_N") is not None:
            raise ValueError("Burgers observer cannot cap its force target")
        if semantics.get("exact_zero_source") != "canonical_policy_visible_all_zero_observation":
            raise ValueError("Burgers observer zero gate is not deployable")
        if semantics.get("point_force_formula") != "mean_member_p_times_conditional_force":
            raise ValueError("Burgers point-force formula mismatch")
        if semantics.get("loaded_gate_role") != "point_and_conservative_activation":
            raise ValueError("Burgers loaded gate role mismatch")
        if axiality_mode not in ("estimated", "radial_worst_case"):
            raise ValueError("unsupported Burgers axiality integration mode")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.mean = np.asarray(manifest["feature_mean"], dtype=np.float32)
        self.scale = np.asarray(manifest["feature_scale"], dtype=np.float32)
        if self.mean.shape != (INPUT_DIM,) or self.scale.shape != (INPUT_DIM,):
            raise ValueError("Burgers observer normalization shape mismatch")
        if (
            not np.all(np.isfinite(self.mean))
            or not np.all(np.isfinite(self.scale))
            or np.any(self.scale <= 0.0)
        ):
            raise ValueError("Burgers observer normalization is invalid")
        self.residual_q99_N = float(manifest["calibration_force_residual_q99_N"])
        self.loaded_probability_threshold = float(
            manifest["calibration_loaded_probability_threshold"]
        )
        self.zero_evidence_epsilon_gf = float(
            manifest.get("zero_evidence_epsilon_gf", 0.0)
        )
        if not np.isfinite(self.residual_q99_N) or self.residual_q99_N < 0.0:
            raise ValueError("Burgers conservative residual is invalid")
        if (
            not np.isfinite(self.loaded_probability_threshold)
            or not 0.0 < self.loaded_probability_threshold < 1.0
        ):
            raise ValueError("Burgers loaded probability threshold is invalid")
        if (
            not np.isfinite(self.zero_evidence_epsilon_gf)
            or self.zero_evidence_epsilon_gf < 0.0
        ):
            raise ValueError("Burgers zero-load epsilon is invalid")
        self.axiality_mode = axiality_mode
        self.models: list[MechanicsObserverNet] = []
        members = manifest.get("members", [])
        if [int(item.get("seed", -1)) for item in members] != list(ENSEMBLE_SEEDS):
            raise ValueError("Burgers observer ensemble seed registry mismatch")
        for item in members:
            path = model_dir / str(item["file"])
            model = MechanicsObserverNet().to(self.device)
            model.load_state_dict(
                torch.load(path, map_location=self.device, weights_only=True)
            )
            model.eval()
            self.models.append(model)
        self.reset()

    def reset(self) -> None:
        self.irreversible_displacement_mm = 0.0
        self.conservative_irreversible_displacement_mm = 0.0
        self._last_loaded_axiality = 0.0

    def _canonical_zero(self, features: np.ndarray) -> bool:
        # The canonical no-load test/reset vector has every non-phase feature
        # exactly zero and only supervisor_phase_0 active.  This narrow check is
        # intentionally not a hand-force threshold and cannot erase 0-5 N data.
        return bool(
            np.all(features[:77] == 0.0)
            and features[77] == 1.0
            and np.all(features[78:] == 0.0)
        )

    def predict(
        self, observation: Mapping[str, object]
    ) -> MechanicsPrediction:
        features = observation_features(observation)
        normalized = ((features.astype(np.float32) - self.mean) / self.scale).reshape(1, -1)
        tensor = torch.as_tensor(normalized, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            outputs = [model(tensor) for model in self.models]
            member_probabilities = torch.stack([item[0][0] for item in outputs])
            member_conditional_forces = torch.stack([item[1][0] for item in outputs])
            loaded_probability = float(member_probabilities.mean().cpu())
            expected_force = float(
                (member_probabilities * member_conditional_forces).mean().cpu()
            )
            axiality = float(
                torch.stack([item[2][0] for item in outputs]).mean().cpu()
            )
        canonical_zero = self._canonical_zero(features)
        loaded = bool(
            not canonical_zero
            and loaded_probability >= self.loaded_probability_threshold
        )
        force = max(0.0, expected_force) if loaded else 0.0
        conservative = force + self.residual_q99_N if loaded else 0.0
        axiality = float(np.clip(axiality, 0.0, 1.0))
        return MechanicsPrediction(
            force_N=float(force),
            conservative_force_N=float(conservative),
            axiality=axiality,
            loaded=loaded,
            loaded_probability=float(np.clip(loaded_probability, 0.0, 1.0)),
            load_regime=load_regime(force),
        )

    def update(
        self,
        observation: Mapping[str, object],
        dt_s: float,
    ) -> MechanicsPrediction:
        prediction = self.predict(observation)
        if prediction.loaded:
            self._last_loaded_axiality = prediction.axiality
        axiality = (
            prediction.axiality
            if self.axiality_mode == "estimated"
            else 0.0
        )
        self.irreversible_displacement_mm += float(
            irreversible_increment_mm(prediction.force_N, axiality, dt_s)
        )
        self.conservative_irreversible_displacement_mm += float(
            irreversible_increment_mm(
                prediction.conservative_force_N, axiality, dt_s
            )
        )
        return prediction


__all__ = [
    "ENSEMBLE_SEEDS",
    "HIDDEN_DIM",
    "INPUT_DIM",
    "MODEL_VERSION",
    "RUNTIME_VERSION",
    "OnlineMechanicsObserver",
    "MechanicsObserverNet",
    "MechanicsPrediction",
]
