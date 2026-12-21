"""Burgers virtual mechanics with separate load and parameter forces.

The MuJoCo fruit remains rigid.  ``F_load`` is the true non-negative
equivalent compression force and is never clipped at the Burgers calibration
boundaries.  Only ``F_param`` used to query the published Table-5 material
regressions is clipped to [5, 45] N.
"""

from __future__ import annotations

from value_records import immutable_record

import numpy as np

from fruit_contact_analysis import FruitContactSnapshot
from fruit_virtual_mechanics import (
    BurgersParameters,
    FruitVirtualMechanics,
    FruitVirtualMechanicsSnapshot,
)


BURGERS_MECHANICS_VERSION = "burgers_load_parameters"


@immutable_record
class BurgersMechanicsSnapshot(FruitVirtualMechanicsSnapshot):
    """Contact mechanics snapshot with separate driving and parameter-selection loads."""

    burgers_load_force_N: float
    burgers_parameter_force_N: float
    burgers_semantics_version: str = BURGERS_MECHANICS_VERSION

    def as_info(self) -> dict[str, object]:
        result = super().as_info()
        creep = dict(result["creep"])
        creep.update({
            "burgers_semantics_version": self.burgers_semantics_version,
            "load_force_N": self.burgers_load_force_N,
            "parameter_force_N": self.burgers_parameter_force_N,
            "burgers_model_force_N": self.burgers_model_force_N,
            "model_force_alias_semantics": "equals_unclipped_load_force_N",
            "load_force_clipped": False,
            "parameter_force_clipped_to_calibration_domain": True,
        })
        result["creep"] = creep
        result["mechanics_version"] = BURGERS_MECHANICS_VERSION
        return result


class BurgersMechanics(FruitVirtualMechanics):
    """Integrate all Burgers terms with unclipped drive force."""

    @property
    def snapshot(self) -> BurgersMechanicsSnapshot:
        value = super().snapshot
        if not isinstance(value, BurgersMechanicsSnapshot):
            raise RuntimeError("Burgers snapshot type mismatch")
        return value

    def reset(
        self,
        *,
        simulation_time_s: float = 0.0,
    ) -> BurgersMechanicsSnapshot:
        self._delayed_elastic_mm = 0.0
        self._irreversible_mm = 0.0
        self._peak_irreversible_mm = 0.0
        self._peak_compression_utilization = 0.0
        self._compression_damage_latched = False
        self._peak_puncture_utilization = 0.0
        self._puncture_candidate_duration_s = 0.0
        self._puncture_damage_latched = False
        self._last_loaded_axiality = 0.0
        parameter_force = self.config.creep_calibration_min_force_N
        self._last_snapshot = self._build_burgers_snapshot(
            simulation_time_s=float(simulation_time_s),
            load_force_N=0.0,
            parameter_force_N=parameter_force,
            axiality=0.0,
            parameters=self._parameters(parameter_force, 0.0),
            puncture_threshold_N=self._puncture_threshold_N(0.0),
            puncture_utilization=0.0,
            puncture_candidate=False,
            puncture_rate_in_domain=True,
        )
        return self.snapshot

    def update(
        self,
        contact: FruitContactSnapshot,
        *,
        dt_s: float,
    ) -> BurgersMechanicsSnapshot:
        dt = float(dt_s)
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt_s must be finite and positive")

        load_force = max(0.0, float(contact.equivalent_compression_force_N))
        axiality = float(np.clip(contact.force_weighted_axiality, 0.0, 1.0))
        minimum = self.config.creep_calibration_min_force_N
        maximum = self.config.creep_calibration_max_force_N
        parameter_force = float(np.clip(load_force, minimum, maximum))
        if load_force > 0.0:
            self._last_loaded_axiality = axiality
        parameter_axiality = (
            axiality if load_force > 0.0 else self._last_loaded_axiality
        )
        parameters = self._parameters(parameter_force, parameter_axiality)

        equilibrium_delayed = load_force / parameters.e1_N_per_mm
        decay = float(
            np.exp(-parameters.e1_N_per_mm / parameters.eta1_N_s_per_mm * dt)
        )
        self._delayed_elastic_mm = (
            equilibrium_delayed
            + (self._delayed_elastic_mm - equilibrium_delayed) * decay
        )
        self._irreversible_mm += load_force / parameters.eta0_N_s_per_mm * dt
        self._peak_irreversible_mm = max(
            self._peak_irreversible_mm, self._irreversible_mm
        )

        rupture_force = self._compression_rupture_force_N(axiality)
        compression_utilization = load_force / rupture_force
        self._peak_compression_utilization = max(
            self._peak_compression_utilization, compression_utilization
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

        self._last_snapshot = self._build_burgers_snapshot(
            simulation_time_s=contact.simulation_time_s,
            load_force_N=load_force,
            parameter_force_N=parameter_force,
            axiality=axiality,
            parameters=parameters,
            puncture_threshold_N=puncture_threshold,
            puncture_utilization=puncture_utilization,
            puncture_candidate=puncture_candidate,
            puncture_rate_in_domain=puncture_rate_in_domain,
        )
        return self.snapshot

    def _build_burgers_snapshot(
        self,
        *,
        simulation_time_s: float,
        load_force_N: float,
        parameter_force_N: float,
        axiality: float,
        parameters: BurgersParameters,
        puncture_threshold_N: float,
        puncture_utilization: float,
        puncture_candidate: bool,
        puncture_rate_in_domain: bool,
    ) -> BurgersMechanicsSnapshot:
        instantaneous = load_force_N / parameters.e0_N_per_mm
        total = instantaneous + self._delayed_elastic_mm + self._irreversible_mm
        rupture_force = self._compression_rupture_force_N(axiality)
        compression_utilization = load_force_N / rupture_force
        minimum = self.config.creep_calibration_min_force_N
        maximum = self.config.creep_calibration_max_force_N
        return BurgersMechanicsSnapshot(
            simulation_time_s=float(simulation_time_s),
            applied_compression_force_N=load_force_N,
            force_weighted_axiality=axiality,
            burgers_model_force_N=load_force_N,
            creep_force_in_calibration_domain=minimum <= load_force_N <= maximum,
            creep_force_below_calibration_domain=0.0 < load_force_N < minimum,
            creep_force_above_calibration_domain=load_force_N > maximum,
            burgers_parameters=parameters,
            instantaneous_displacement_mm=instantaneous,
            delayed_elastic_displacement_mm=self._delayed_elastic_mm,
            irreversible_displacement_mm=self._irreversible_mm,
            total_virtual_displacement_mm=total,
            peak_irreversible_displacement_mm=self._peak_irreversible_mm,
            compression_rupture_force_N=rupture_force,
            compression_rupture_utilization=compression_utilization,
            peak_compression_rupture_utilization=self._peak_compression_utilization,
            compression_damage_latched=self._compression_damage_latched,
            puncture_force_threshold_N=puncture_threshold_N,
            puncture_utilization=puncture_utilization,
            peak_puncture_utilization=self._peak_puncture_utilization,
            puncture_candidate=puncture_candidate,
            puncture_candidate_duration_s=self._puncture_candidate_duration_s,
            puncture_damage_latched=self._puncture_damage_latched,
            puncture_rate_in_paper_domain=puncture_rate_in_domain,
            virtual_damage_detected=bool(
                self._puncture_damage_latched or self._compression_damage_latched
            ),
            burgers_load_force_N=load_force_N,
            burgers_parameter_force_N=parameter_force_N,
        )


__all__ = [
    "BURGERS_MECHANICS_VERSION",
    "BurgersMechanicsSnapshot",
    "BurgersMechanics",
]
