// MIT License
//
// Copyright (c) 2022 Ignacio Vizzo, Tiziano Guadagnino, Benedikt Mersch, Cyrill
// Stachniss.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#pragma once

#include <Eigen/Core>
#include <array>
#include <limits>
#include <sophus/se3.hpp>
#include <string>
#include <vector>

#include "kiss_icp/mesh/MapBuilder.hpp"

namespace Eigen {
using Matrix6d = Eigen::Matrix<double, 6, 6>;
}

namespace kiss_icp {

/// Per-correspondence data for the mesh ICP solve (face correspondences only)
struct CorrespondenceData {
    Eigen::Vector3d source = Eigen::Vector3d::Zero();
    Eigen::Vector3d target = Eigen::Vector3d::Zero();
    Eigen::Vector3d normal = Eigen::Vector3d::Zero();  ///< Triangle face normal
    double covariance_weight = 1.0;  ///< Per-correspondence weight from surface confidence
};

struct MeshDiagnostics {
    unsigned int frame = 0;

    size_t queried_points = 0;
    size_t accepted_correspondences = 0;
    size_t rejected_no_triangle = 0;
    size_t rejected_precision = 0;
    size_t rejected_distance = 0;
    size_t face_correspondences = 0;
    double correspondence_fraction = 0.0;
    double mean_residual = 0.0;
    double max_residual = 0.0;

    size_t update_points = 0;
    size_t update_attempts = 0;
    size_t created_triangles = 0;
    size_t mesh_update_errors = 0;

    // Point routing breakdown (per-frame counters from MapBuilder)
    size_t route_no_triangle = 0;
    size_t route_face_updated = 0;
    size_t route_face_frozen = 0;
    size_t route_face_once_per_frame = 0;
    size_t route_edge_updated = 0;
    size_t route_edge_frozen = 0;
    size_t route_edge_once_per_frame = 0;
    size_t route_vertex_updated = 0;
    size_t route_vertex_frozen = 0;
    size_t route_vertex_once_per_frame = 0;
    size_t route_edge_incomplete_build = 0;
    size_t route_skip_kalman = 0;

    size_t mesh_vertices = 0;
    size_t mesh_triangles = 0;
    size_t frozen_triangles = 0;
    size_t free_points = 0;
    size_t triangle_corrections = 0;
    double mean_triangle_area = 0.0;
    double min_triangle_area = 0.0;
    double max_triangle_area = 0.0;
    double mean_triangle_aspect_ratio = 0.0;
    double max_triangle_aspect_ratio = 0.0;
};

/// Configuration for the mesh-based mapping pipeline (registration, mesh builder,
/// pose covariance, sensor noise). Defaults here mirror the Python MappingConfig.
struct MappingConfig {
    /// Std dev threshold for considering a triangle "precise" (variance < threshold²)
    double precision_threshold = 1.0;

    // --- Mesh-ICP odometry residual & confidence weight ---
    // Point-to-point residual, covariance-weighted by a shrinkage confidence
    // estimator whose constants are the mesh_confidence_* fields below.
    // See docs/mesh-icp.md. There are no variant toggles.

    // --- Covariance tuning ---
    double sensor_noise_range_std = 0.02;      ///< LiDAR range noise std dev (m)
    double sensor_noise_elevation_std = 0.03;  ///< LiDAR elevation angle noise std dev (deg)
    double sensor_noise_azimuth_std = 0.03;    ///< LiDAR azimuth angle noise std dev (deg)

    // --- Mesh builder parameters (MapBuilder construction) ---
    unsigned int mesh_neighbours_to_build = 5;  ///< Min free points to seed a loose triangle
    double mesh_expansion_scale = 1.0;  ///< Multiplier for maxMapExpansionRadius_ (maxEdge * scale)
    double mesh_time_threshold = 2.0;   ///< Free point expiration time in seconds
    /// Deterministic per-frame time step (s) for free-point aging. The mesh clock
    /// advances by this each frame instead of using wall-clock time, so results are
    /// reproducible. Set to 1/scan_rate (0.1 = 10 Hz) to keep mesh_time_threshold's
    /// "seconds" meaning. NOTE: the old wall-clock path aged points by processing
    /// speed (~2-3 frames at this pipeline's ~1.4 fps); with dt=0.1 and threshold
    /// 2.0s retention becomes ~20 frames — the intended scan-time semantics.
    double mesh_frame_dt = 0.1;
    /// Use thread-count-independent (deterministic) TBB reduction on the rich
    /// correspondence-gathering and linear-system reduces. Removes the residual
    /// float-summation-order run-to-run variance. Default off — behavior is
    /// identical to the standard parallel reduce until enabled.
    bool mesh_deterministic_reduce = false;

    // --- Triangle freeze ---
    double mesh_freeze_covariance_threshold = 0.005;  ///< Freeze when all vertex covariances drop
                                                      ///< below this (0 = disabled)

    // --- Mesh-ICP shrinkage confidence weight (see docs/mesh-icp.md). ---
    double mesh_confidence_prior_var = 0.01;        ///< Prior plane-position variance (young weight 1/this)
    double mesh_confidence_prior_strength = 12.0;   ///< Prior strength n0 (equivalent samples)
    double mesh_confidence_variance_floor = 0.00125;///< Variance floor = weight ceiling (1/this)
    double mesh_confidence_normal_balance = 1.0;    ///< Directional-balancing exponent beta (0 = off)
};

/// MapManager owns the triangular mesh used for correspondence finding and
/// mapping. Point clouds returned by Pointcloud() are derived from mesh vertices.
struct MapManager {
    using Vector3dVector = std::vector<Eigen::Vector3d>;
    using Vector3dVectorTuple = std::tuple<Vector3dVector, Vector3dVector>;

    explicit MapManager(double voxel_size, double max_distance, const MappingConfig &mapping_config)
        : voxel_size_(voxel_size),
          max_distance_(max_distance),
          mapping_config_(mapping_config),
          builder_(voxel_size,
                   100,
                   mapping_config.mesh_neighbours_to_build,
                   mapping_config.mesh_expansion_scale,
                   mapping_config.mesh_time_threshold,
                   mapping_config.mesh_freeze_covariance_threshold) {}

    /// Get mesh correspondences (with normals, confidence weights, and type)
    /// for ICP registration.
    std::vector<CorrespondenceData> GetCorrespondencesRich(const Vector3dVector &points,
                                                           const Sophus::SE3d &pose,
                                                           double max_correspondance_distance);

    /// Update the mesh with new points.
    /// @param points Point cloud in sensor frame
    /// @param pose Sensor pose in world frame
    /// @param pose_covariance 6x6 covariance in se(3) tangent space from ICP
    void Update(const Vector3dVector &points,
                const Sophus::SE3d &pose,
                const Eigen::Matrix6d &pose_covariance);

    /// Check if mesh map is empty
    inline bool Empty() const { return builder_.currentMap.getMeshVerticesVector().empty(); }

    /// Reset the mesh map. NOT IMPLEMENTED — currently a no-op, so
    /// KissICP::Reset() (e.g. the ROS `kiss/reset` service) does NOT actually
    /// clear the mesh. A correct clear needs a dedicated MapBuilder::clear()
    /// that consistently resets the mesh (including tombstone/vertex-ID state)
    /// and the free-point grid/list — MapBuilder has no in-place reset and is
    /// not reassignable (unique_ptr members + user destructor). Until then,
    /// construct a fresh MapManager/KissICP to reset.
    inline void Clear() {}

    /// Get mesh vertices as point cloud for visualization
    Vector3dVector Pointcloud() const;

    /// Dense mesh snapshot for export: live vertices + triangles with remapped
    /// indices. Tombstoned vertices and dangling triangles are dropped, so
    /// `triangles` always indexes valid entries in `vertices`.
    struct MeshSnapshot {
        Vector3dVector vertices;
        std::vector<std::array<size_t, 3>> triangles;
    };
    MeshSnapshot Mesh() const;

    /// Remove points far from given location (no-op in mesh-only mode)
    void RemovePointsFarFromLocation(const Eigen::Vector3d & /*origin*/) {}

    /// Access mapping configuration
    const MappingConfig &config() const { return mapping_config_; }

    /// Last mesh-internal diagnostics snapshot.
    MeshDiagnostics Diagnostics() const;

    enum class MeshMatchStatus { NoTriangle, RejectedPrecision, Found };

private:
    /// Result of mesh triangle lookup (shared by GetCorrespondences and GetCorrespondencesRich)
    struct MeshCorrespondence {
        Eigen::Vector3d projection{-1e5, -1e5, -1e5};
        Eigen::Vector3d normal = Eigen::Vector3d::Zero();
        double measured_normal_variance = 0.0;  ///< Welford variance of along-normal innovations
        size_t support_count = 0;                ///< Innovation samples backing the triangle
        MeshMatchStatus status = MeshMatchStatus::NoTriangle;
        bool found = false;
    };

    /// Find the closest mesh face correspondence for a point (triangle lookup,
    /// precision gating, face projection).
    MeshCorrespondence FindMeshCorrespondence(const Eigen::Vector3d &point,
                                              const Eigen::Vector3d &origin) const;

    void AddPoints(const Vector3dVector &points,
                   const Sophus::SE3d &pose,
                   const Eigen::Matrix6d &pose_covariance);
    void AddPointsToMesh(const Vector3dVector &points_world,
                         const Sophus::SE3d &pose,
                         const Eigen::Matrix6d &pose_covariance,
                         bool skip_kalman_update);
    Eigen::Matrix3d ComputePointCovariance(const Eigen::Vector3d &point_sensor,
                                           const Eigen::Matrix3d &R,
                                           const Eigen::Matrix6d &pose_covariance) const;
    Eigen::Matrix3d ComputeSensorCovariance(const Eigen::Vector3d &point_sensor) const;
    MeshDiagnostics ComputeMeshStateDiagnostics() const;

    // Configuration
    double voxel_size_;
    double max_distance_;
    MappingConfig mapping_config_;

    // Mesh map
    mesh::MapBuilder builder_;

    // Localization statistics
    unsigned long long triangle_localization_counter_ = 0;
    unsigned int frame_counter_ = 0;
    double last_correspondence_fraction_ = 0.0;
    mutable unsigned long long mesh_update_errors_ = 0;
    MeshDiagnostics last_diagnostics_;
};

}  // namespace kiss_icp
