"""Paper-informed virtual mechanics for the rigid MuJoCo citrus.

The MuJoCo geom remains rigid and visually unchanged. This module maintains
deformation and damage proxies for task diagnostics and reward computation.
The policy cannot access these quantities. Burgers calibration values come from Zhang et al.
(2026), DOI 10.1007/s11694-025-03941-z. Variable loads are integrated as a
piecewise-constant engineering extension of the paper's static-load equation.
"""

from __future__ import annotations

from dataclasses import asdict
from value_records import immutable_record

import numpy as np

from fruit_contact_analysis import FruitContactSnapshot


@immutable_record
class BurgersLoadRegression:
    """Linear load-dependent Burgers parameters from paper Table 5."""

    e0_intercept_N_per_mm: float
    e0_slope_per_mm: float
    e1_intercept_N_per_mm: float
    e1_slope_per_mm: float
    eta0_intercept_N_s_per_mm: float
    eta0_slope_s_per_mm: float
    eta1_intercept_N_s_per_mm: float
    eta1_slope_s_per_mm: float

    def evaluate(self, force_N: float) -> "BurgersParameters":
        force = float(force_N)
        return BurgersParameters(
            e0_N_per_mm=(
                self.e0_intercept_N_per_mm
                + self.e0_slope_per_mm * force
            ),
            e1_N_per_mm=(
                self.e1_intercept_N_per_mm
                + self.e1_slope_per_mm * force
            ),
            eta0_N_s_per_mm=(
                self.eta0_intercept_N_s_per_mm
                + self.eta0_slope_s_per_mm * force
            ),
            eta1_N_s_per_mm=(
                self.eta1_intercept_N_s_per_mm
                + self.eta1_slope_s_per_mm * force
            ),
        )


@immutable_record
class BurgersParameters:
    e0_N_per_mm: float
    e1_N_per_mm: float
    eta0_N_s_per_mm: float
    eta1_N_s_per_mm: float

    def as_info(self) -> dict[str, float]:
        return asdict(self)


PAPER_AXIAL_BURGERS = BurgersLoadRegression(
    e0_intercept_N_per_mm=3.145,
    e0_slope_per_mm=0.029,
    e1_intercept_N_per_mm=8.642,
    e1_slope_per_mm=0.400,
    eta0_intercept_N_s_per_mm=2155.177,
    eta0_slope_s_per_mm=60.759,
    eta1_intercept_N_s_per_mm=60.094,
    eta1_slope_s_per_mm=4.808,
)

PAPER_RADIAL_BURGERS = BurgersLoadRegression(
    e0_intercept_N_per_mm=1.823,
    e0_slope_per_mm=0.044,
    e1_intercept_N_per_mm=6.426,
    e1_slope_per_mm=0.431,
    eta0_intercept_N_s_per_mm=1497.044,
    eta0_slope_s_per_mm=87.080,
    eta1_intercept_N_s_per_mm=30.553,
    eta1_slope_s_per_mm=6.789,
)


@immutable_record
class FruitVirtualMechanicsConfig:
    """Calibration domain and paper-derived directional constants."""

    creep_calibration_min_force_N: float = 5.0
    creep_calibration_max_force_N: float = 45.0
    axial_burgers: BurgersLoadRegression = PAPER_AXIAL_BURGERS
    radial_burgers: BurgersLoadRegression = PAPER_RADIAL_BURGERS
    radial_compression_rupture_force_N: float = 130.0
    axial_compression_rupture_force_N: float = 148.0
    radial_pericarp_stiffness_N_per_mm: float = 1.52
    axial_pericarp_stiffness_N_per_mm: float = 1.98
    radial_peel_thickness_mm: float = 1.98
    axial_peel_thickness_mm: float = 2.97
    puncture_probe_diameter_mm: float = 2.0
    puncture_rate_min_mm_per_s: float = 0.5
    puncture_rate_max_mm_per_s: float = 1.5
    puncture_confirmation_duration_s: float = 0.004

    def as_info(self) -> dict[str, object]:
        result = asdict(self)
        result["source"] = "Zhang et al. 2026, DOI 10.1007/s11694-025-03941-z"
        result["visible_deformation_enabled"] = False
        result["puncture_force_derivation"] = "pericarp_stiffness*peel_thickness"
        return result


@immutable_record
class FruitVirtualMechanicsSnapshot:
    simulation_time_s: float
    applied_compression_force_N: float
    force_weighted_axiality: float
    burgers_model_force_N: float
    creep_force_in_calibration_domain: bool
    creep_force_below_calibration_domain: bool
    creep_force_above_calibration_domain: bool
    burgers_parameters: BurgersParameters
    instantaneous_displacement_mm: float
    delayed_elastic_displacement_mm: float
    irreversible_displacement_mm: float
    total_virtual_displacement_mm: float
    peak_irreversible_displacement_mm: float
    compression_rupture_force_N: float
    compression_rupture_utilization: float
    peak_compression_rupture_utilization: float
    compression_damage_latched: bool
    puncture_force_threshold_N: float
    puncture_utilization: float
    peak_puncture_utilization: float
    puncture_candidate: bool
    puncture_candidate_duration_s: float
    puncture_damage_latched: bool
    puncture_rate_in_paper_domain: bool
    virtual_damage_detected: bool

    def as_info(self) -> dict[str, object]:
        return {
            "simulation_time_s": self.simulation_time_s,
            "input": {
                "applied_compression_force_N": (
                    self.applied_compression_force_N
                ),
                "force_weighted_axiality": self.force_weighted_axiality,
            },
            "creep": {
                "burgers_model_force_N": self.burgers_model_force_N,
                "force_in_calibration_domain": (
                    self.creep_force_in_calibration_domain
                ),
                "force_below_calibration_domain": (
                    self.creep_force_below_calibration_domain
                ),
                "force_above_calibration_domain": (
                    self.creep_force_above_calibration_domain
                ),
                "parameters": self.burgers_parameters.as_info(),
                "instantaneous_displacement_mm": (
                    self.instantaneous_displacement_mm
                ),
                "delayed_elastic_displacement_mm": (
                    self.delayed_elastic_displacement_mm
                ),
                "irreversible_displacement_mm": (
                    self.irreversible_displacement_mm
                ),
                "total_virtual_displacement_mm": (
                    self.total_virtual_displacement_mm
                ),
                "peak_irreversible_displacement_mm": (
                    self.peak_irreversible_displacement_mm
                ),
            },
            "compression": {
                "rupture_force_N": self.compression_rupture_force_N,
                "rupture_utilization": (
                    self.compression_rupture_utilization
                ),
                "peak_rupture_utilization": (
                    self.peak_compression_rupture_utilization
                ),
                "damage_latched": self.compression_damage_latched,
            },
            "puncture": {
                "force_threshold_N": self.puncture_force_threshold_N,
                "utilization": self.puncture_utilization,
                "peak_utilization": self.peak_puncture_utilization,
                "candidate": self.puncture_candidate,
                "candidate_duration_s": (
                    self.puncture_candidate_duration_s
                ),
                "damage_latched": self.puncture_damage_latched,
                "rate_in_paper_domain": (
                    self.puncture_rate_in_paper_domain
                ),
                "contact_area_assumption": (
                    "each MuJoCo contact is treated as a conservative "
                    "2 mm probe-equivalent point contact"
                ),
            },
            "virtual_damage_detected": self.virtual_damage_detected,
            "visible_deformation_enabled": False,
            "privileged_state": True,
        }


class FruitVirtualMechanics:
    """Integrate virtual citrus mechanics from per-step contact diagnostics."""

    def __init__(
        self,
        config: FruitVirtualMechanicsConfig | None = None,
    ) -> None:
        self.config = config or FruitVirtualMechanicsConfig()
        self._validate_config()
        self._last_snapshot: FruitVirtualMechanicsSnapshot | None = None
        self.reset()

    @property
    def snapshot(self) -> FruitVirtualMechanicsSnapshot:
        if self._last_snapshot is None:
            raise RuntimeError("virtual mechanics has not been reset")
        return self._last_snapshot

    def reset(
        self,
        *,
        simulation_time_s: float = 0.0,
    ) -> FruitVirtualMechanicsSnapshot:
        self._delayed_elastic_mm = 0.0
        self._irreversible_mm = 0.0
        self._peak_irreversible_mm = 0.0
        self._peak_compression_utilization = 0.0
        self._compression_damage_latched = False
        self._peak_puncture_utilization = 0.0
        self._puncture_candidate_duration_s = 0.0
        self._puncture_damage_latched = False
        self._last_loaded_axiality = 0.0
        self._last_snapshot = self._build_snapshot(
            simulation_time_s=float(simulation_time_s),
            applied_force_N=0.0,
            axiality=0.0,
            model_force_N=0.0,
            parameters=self._parameters(0.0, 0.0),
            puncture_threshold_N=self._puncture_threshold_N(0.0),
            puncture_utilization=0.0,
            puncture_candidate=False,
            puncture_rate_in_domain=True,
        )
        return self._last_snapshot

    def update(
        self,
        contact: FruitContactSnapshot,
        *,
        dt_s: float,
    ) -> FruitVirtualMechanicsSnapshot:
        dt = float(dt_s)
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt_s must be finite and positive")

        applied_force = max(
            0.0, float(contact.equivalent_compression_force_N)
        )
        axiality = float(
            np.clip(contact.force_weighted_axiality, 0.0, 1.0)
        )
        minimum = self.config.creep_calibration_min_force_N
        maximum = self.config.creep_calibration_max_force_N
        in_domain = minimum <= applied_force <= maximum
        if applied_force >= minimum:
            model_force = min(applied_force, maximum)
            self._last_loaded_axiality = axiality
        else:
            model_force = 0.0

        parameter_axiality = (
            axiality if model_force > 0.0 else self._last_loaded_axiality
        )
        parameter_force = max(model_force, minimum)
        parameters = self._parameters(parameter_force, parameter_axiality)

        equilibrium_delayed = model_force / parameters.e1_N_per_mm
        decay = float(
            np.exp(
                -parameters.e1_N_per_mm
                / parameters.eta1_N_s_per_mm
                * dt
            )
        )
        self._delayed_elastic_mm = (
            equilibrium_delayed
            + (self._delayed_elastic_mm - equilibrium_delayed) * decay
        )
        self._irreversible_mm += (
            model_force / parameters.eta0_N_s_per_mm * dt
        )
        self._peak_irreversible_mm = max(
            self._peak_irreversible_mm, self._irreversible_mm
        )

        rupture_force = self._compression_rupture_force_N(axiality)
        compression_utilization = applied_force / rupture_force
        self._peak_compression_utilization = max(
            self._peak_compression_utilization,
            compression_utilization,
        )
        if compression_utilization >= 1.0:
            self._compression_damage_latched = True

        (
            puncture_threshold,
            puncture_utilization,
            puncture_candidate,
            puncture_rate_in_domain,
        ) = self._puncture_metrics(contact)
        self._peak_puncture_utilization = max(
            self._peak_puncture_utilization, puncture_utilization
        )
        self._puncture_candidate_duration_s = (
            self._puncture_candidate_duration_s + dt
            if puncture_candidate
            else 0.0
        )
        if (
            self._puncture_candidate_duration_s + 1e-12
            >= self.config.puncture_confirmation_duration_s
        ):
            self._puncture_damage_latched = True

        self._last_snapshot = self._build_snapshot(
            simulation_time_s=contact.simulation_time_s,
            applied_force_N=applied_force,
            axiality=axiality,
            model_force_N=model_force,
            parameters=parameters,
            puncture_threshold_N=puncture_threshold,
            puncture_utilization=puncture_utilization,
            puncture_candidate=puncture_candidate,
            puncture_rate_in_domain=puncture_rate_in_domain,
            force_in_domain=in_domain,
        )
        return self._last_snapshot

    def _build_snapshot(
        self,
        *,
        simulation_time_s: float,
        applied_force_N: float,
        axiality: float,
        model_force_N: float,
        parameters: BurgersParameters,
        puncture_threshold_N: float,
        puncture_utilization: float,
        puncture_candidate: bool,
        puncture_rate_in_domain: bool,
        force_in_domain: bool = False,
    ) -> FruitVirtualMechanicsSnapshot:
        instantaneous = model_force_N / parameters.e0_N_per_mm
        total = (
            instantaneous
            + self._delayed_elastic_mm
            + self._irreversible_mm
        )
        rupture_force = self._compression_rupture_force_N(axiality)
        compression_utilization = applied_force_N / rupture_force
        virtual_damage = bool(
            self._puncture_damage_latched
            or self._compression_damage_latched
        )
        return FruitVirtualMechanicsSnapshot(
            simulation_time_s=float(simulation_time_s),
            applied_compression_force_N=applied_force_N,
            force_weighted_axiality=axiality,
            burgers_model_force_N=model_force_N,
            creep_force_in_calibration_domain=force_in_domain,
            creep_force_below_calibration_domain=(
                0.0 < applied_force_N
                < self.config.creep_calibration_min_force_N
            ),
            creep_force_above_calibration_domain=(
                applied_force_N
                > self.config.creep_calibration_max_force_N
            ),
            burgers_parameters=parameters,
            instantaneous_displacement_mm=instantaneous,
            delayed_elastic_displacement_mm=self._delayed_elastic_mm,
            irreversible_displacement_mm=self._irreversible_mm,
            total_virtual_displacement_mm=total,
            peak_irreversible_displacement_mm=(
                self._peak_irreversible_mm
            ),
            compression_rupture_force_N=rupture_force,
            compression_rupture_utilization=compression_utilization,
            peak_compression_rupture_utilization=(
                self._peak_compression_utilization
            ),
            compression_damage_latched=(
                self._compression_damage_latched
            ),
            puncture_force_threshold_N=puncture_threshold_N,
            puncture_utilization=puncture_utilization,
            peak_puncture_utilization=self._peak_puncture_utilization,
            puncture_candidate=puncture_candidate,
            puncture_candidate_duration_s=(
                self._puncture_candidate_duration_s
            ),
            puncture_damage_latched=self._puncture_damage_latched,
            puncture_rate_in_paper_domain=puncture_rate_in_domain,
            virtual_damage_detected=virtual_damage,
        )

    def _parameters(
        self,
        force_N: float,
        axiality: float,
    ) -> BurgersParameters:
        radial = self.config.radial_burgers.evaluate(force_N)
        axial = self.config.axial_burgers.evaluate(force_N)
        weight = float(np.clip(axiality, 0.0, 1.0))
        return BurgersParameters(
            e0_N_per_mm=self._blend(
                radial.e0_N_per_mm, axial.e0_N_per_mm, weight
            ),
            e1_N_per_mm=self._blend(
                radial.e1_N_per_mm, axial.e1_N_per_mm, weight
            ),
            eta0_N_s_per_mm=self._blend(
                radial.eta0_N_s_per_mm,
                axial.eta0_N_s_per_mm,
                weight,
            ),
            eta1_N_s_per_mm=self._blend(
                radial.eta1_N_s_per_mm,
                axial.eta1_N_s_per_mm,
                weight,
            ),
        )

    def _compression_rupture_force_N(self, axiality: float) -> float:
        return self._blend(
            self.config.radial_compression_rupture_force_N,
            self.config.axial_compression_rupture_force_N,
            axiality,
        )

    def _puncture_threshold_N(self, axiality: float) -> float:
        stiffness = self._blend(
            self.config.radial_pericarp_stiffness_N_per_mm,
            self.config.axial_pericarp_stiffness_N_per_mm,
            axiality,
        )
        thickness = self._blend(
            self.config.radial_peel_thickness_mm,
            self.config.axial_peel_thickness_mm,
            axiality,
        )
        return stiffness * thickness

    def _puncture_metrics(
        self,
        contact: FruitContactSnapshot,
    ) -> tuple[float, float, bool, bool]:
        threshold = self._puncture_threshold_N(
            contact.force_weighted_axiality
        )
        utilization = 0.0
        candidate = False
        rate_in_domain = True
        for item in contact.contacts:
            item_threshold = self._puncture_threshold_N(item.axiality)
            item_utilization = item.normal_force_N / item_threshold
            rate_mm_s = item.closing_speed_m_s * 1000.0
            item_rate_in_domain = bool(
                self.config.puncture_rate_min_mm_per_s
                <= rate_mm_s
                <= self.config.puncture_rate_max_mm_per_s
            )
            if item_utilization > utilization:
                utilization = item_utilization
                threshold = item_threshold
            if item_utilization >= 1.0 and item_rate_in_domain:
                candidate = True
            if item.normal_force_N > 0.0:
                if not item_rate_in_domain:
                    rate_in_domain = False
        return threshold, float(utilization), candidate, rate_in_domain

    @staticmethod
    def _blend(radial: float, axial: float, axiality: float) -> float:
        weight = float(np.clip(axiality, 0.0, 1.0))
        return float(radial + weight * (axial - radial))

    def _validate_config(self) -> None:
        values = []
        for key, value in asdict(self.config).items():
            if isinstance(value, dict):
                values.extend(value.values())
            elif isinstance(value, (int, float)):
                values.append(value)
        if not all(np.isfinite(value) and value > 0.0 for value in values):
            raise ValueError(
                "virtual mechanics configuration must be finite and positive"
            )
        if (
            self.config.creep_calibration_max_force_N
            <= self.config.creep_calibration_min_force_N
        ):
            raise ValueError("creep calibration force range is invalid")
        if (
            self.config.axial_compression_rupture_force_N
            < self.config.radial_compression_rupture_force_N
        ):
            raise ValueError("axial rupture force must not be below radial")
        if (
            self.config.puncture_rate_max_mm_per_s
            <= self.config.puncture_rate_min_mm_per_s
        ):
            raise ValueError("puncture rate range is invalid")
