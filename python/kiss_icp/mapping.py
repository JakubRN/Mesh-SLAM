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
import numpy as np

from kiss_icp.config import KISSConfig
from kiss_icp.pybind import kiss_icp_pybind


def get_voxel_hash_map(config: KISSConfig):
    m = config.mapping
    mapping_config = kiss_icp_pybind._MappingConfig(
        precision_threshold=m.mesh_precision_threshold,
        sensor_noise_range_std=m.sensor_noise_range_std,
        sensor_noise_elevation_std=m.sensor_noise_elevation_std,
        sensor_noise_azimuth_std=m.sensor_noise_azimuth_std,
        mesh_neighbours_to_build=m.mesh_neighbours_to_build,
        mesh_expansion_scale=m.mesh_expansion_scale,
        mesh_time_threshold=m.mesh_time_threshold,
        mesh_frame_dt=m.mesh_frame_dt,
        mesh_freeze_covariance_threshold=m.mesh_freeze_covariance_threshold,
        mesh_confidence_prior_var=m.mesh_confidence_prior_var,
        mesh_confidence_prior_strength=m.mesh_confidence_prior_strength,
        mesh_confidence_variance_floor=m.mesh_confidence_variance_floor,
        mesh_confidence_normal_balance=m.mesh_confidence_normal_balance,
        mesh_deterministic_reduce=m.mesh_deterministic_reduce,
    )
    return VoxelHashMap(
        voxel_size=m.voxel_size,
        max_distance=config.data.max_range,
        mapping_config=mapping_config,
    )


class VoxelHashMap:
    def __init__(
        self,
        voxel_size: float,
        max_distance: float,
        mapping_config,
    ):
        self._internal_map = kiss_icp_pybind._VoxelHashMap(
            voxel_size=voxel_size,
            max_distance=max_distance,
            mapping_config=mapping_config,
        )

    def clear(self):
        return self._internal_map._clear()

    def empty(self):
        return self._internal_map._empty()

    def update(self, points: np.ndarray, pose: np.ndarray, pose_covariance: np.ndarray):
        """Add points to the internal map representation."""
        pts = kiss_icp_pybind._Vector3dVector(points)
        self._internal_map._update_with_covariance(pts, pose, pose_covariance)

    def remove_far_away_points(self, origin):
        self._internal_map._remove_far_away_points(origin)

    def point_cloud(self) -> np.ndarray:
        """Return the internal representation as a np.array (point cloud)."""
        return np.asarray(self._internal_map._point_cloud())

    def mesh(self):
        """Return (vertices, triangles) — both numpy arrays.
        triangles are uint32 indices into vertices, dense (no tombstones)."""
        verts, tris = self._internal_map._mesh()
        return np.asarray(verts), np.asarray(tris)

    def diagnostics(self) -> dict:
        return dict(self._internal_map._diagnostics())
