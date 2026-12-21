from __future__ import annotations

from value_records import immutable_record

from typing import Any

@immutable_record
class PerturbationProfile:
    """Configuration for a specific perturbation profile."""
    
    name: str
    """Profile name for identification."""
    
    friction_scale_override: float | None = None
    """Override friction scale. None means use randomization."""
    
    pose_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Position offset in hand frame (meters)."""
    
    pose_offset_deg: float = 0.0
    """Rotation in degrees about the unit vector parallel to (1, 1, 1)."""
    
    transfer_disturbance: bool = False
    """Enable transfer disturbance."""
    
    transfer_disturbance_amp_rad: float = 0.02
    """Transfer disturbance amplitude in radians."""
    
    transfer_disturbance_freq_hz: float = 2.0
    """Transfer disturbance frequency in Hz."""
    
    def to_options_dict(self) -> dict[str, Any]:
        """Convert to environment options dictionary."""
        options = {}
        
        if self.friction_scale_override is not None:
            options["friction_scale_override"] = self.friction_scale_override
            
        if any(offset != 0.0 for offset in self.pose_offset_m):
            options["pose_offset_m"] = self.pose_offset_m
            
        if self.pose_offset_deg != 0.0:
            # Express the rotation as a unit quaternion.
            import numpy as np
            angle_rad = np.radians(self.pose_offset_deg)
            axis = np.array([1.0, 1.0, 1.0])
            axis = axis / np.linalg.norm(axis)
            
            cos_a = np.cos(angle_rad / 2)
            sin_a = np.sin(angle_rad / 2)
            w, x, y, z = (
                cos_a,
                sin_a * axis[0],
                sin_a * axis[1], 
                sin_a * axis[2]
            )
            options["pose_offset_quat_wxyz"] = (w, x, y, z)
        
        if self.transfer_disturbance:
            options["transfer_disturbance"] = {
                "amplitude_rad": self.transfer_disturbance_amp_rad,
                "frequency_hz": self.transfer_disturbance_freq_hz,
            }
        
        return options
