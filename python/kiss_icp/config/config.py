# MIT License
#
# Copyright (c) 2022 Ignacio Vizzo, Tiziano Guadagnino, Benedikt Mersch, Cyrill
# Stachniss.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
from typing import Optional

from pydantic import BaseModel


class DataConfig(BaseModel):
    max_range: float = 100.0
    min_range: float = 0.0
    deskew: bool = True


class MappingConfig(BaseModel):
    voxel_size: Optional[float] = None  # auto-computed from max_range if not set

    # --- Mesh precision ---
    mesh_precision_threshold: float = 1.0  # Std dev threshold for precise triangles (m)

    # Mesh-ICP odometry uses a point-to-point residual with a shrinkage
    # confidence weight. Its four constants are exposed below (defaults are the
    # KITTI-tuned values); C++ MapManager reads them from this config. No
    # variant toggles are exposed.

    # --- Map voxelization scale ---
    map_voxel_scale: float = 0.5  # Multiplier for map update voxelization

    # --- Covariance tuning ---
    sensor_noise_range_std: float = 0.02  # LiDAR range noise std dev (meters)
    sensor_noise_elevation_std: float = 0.03  # LiDAR elevation angle noise std dev (degrees)
    sensor_noise_azimuth_std: float = 0.03  # LiDAR azimuth angle noise std dev (degrees)

    # --- Mesh builder parameters ---
    mesh_neighbours_to_build: int = 5  # Min free points to seed a loose triangle
    mesh_expansion_scale: float = 1.0  # Multiplier for maxMapExpansionRadius_
    mesh_time_threshold: float = 2.0  # Free point expiration time (seconds)
    mesh_frame_dt: float = 0.1  # Deterministic per-frame time step (s); 1/scan_rate (0.1=10Hz)
    mesh_deterministic_reduce: bool = False  # thread-count-independent TBB reduce (reproducible)

    # --- Triangle freeze ---
    mesh_freeze_covariance_threshold: float = (
        0.005  # Freeze when vertex cov below this (0 = disabled)
    )

    # --- Mesh-ICP shrinkage confidence weight (KITTI-tuned defaults) ---
    mesh_confidence_prior_var: float = 0.01  # prior plane-position variance (young weight = 1/this)
    mesh_confidence_prior_strength: float = 12.0  # prior strength n0 (equivalent samples)
    mesh_confidence_variance_floor: float = 0.00125  # variance floor = weight ceiling (1/this)
    mesh_confidence_normal_balance: float = 1.0  # directional-balancing exponent beta (0 = off)

    # --- Rotation-scaled ICP search radius (Python-side; see kiss_icp.py) ---
    # max_dist = 3*sigma + min(angle * gain, cap). Widens correspondence search
    # during turns (constant-velocity model less reliable). gain=0 disables it.
    mesh_rotation_bonus_gain: float = 10.0  # meters of search bonus per radian of turn
    mesh_rotation_bonus_cap: float = 1.0  # max search bonus (m)


class RegistrationConfig(BaseModel):
    max_num_iterations: int = 500
    convergence_criterion: float = 0.0001
    max_num_threads: int = 0  # 0 means automatic


class AdaptiveThresholdConfig(BaseModel):
    fixed_threshold: Optional[float] = None
    initial_threshold: float = 2.0
    min_motion_th: float = 0.1
