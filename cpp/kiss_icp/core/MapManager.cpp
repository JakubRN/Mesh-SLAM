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

#define SOPHUS_DISABLE_ENSURES

#include "MapManager.hpp"

#include <tbb/blocked_range.h>
#include <tbb/parallel_reduce.h>

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <sophus/so3.hpp>
#include <vector>

#include "kiss_icp/mesh/Triangle.hpp"

namespace {
using kiss_icp::CorrespondenceData;

/// Sentinel point returned when no correspondence is found
static const Eigen::Vector3d kNoMatchSentinel(-1e5, -1e5, -1e5);

// The per-correspondence confidence weight is 1/(cov_eff+eps), where cov_eff
// blends a prior with measured along-normal variance. Values come from
// MappingConfig (mesh_confidence_*); see docs/mesh-icp.md.
//   prior_var      = 0.01     (young-triangle weight 1/0.01 = 100)
//   prior_strength = 12.0     (n0 in equivalent samples)
//   variance_floor = 0.00125  (doubles as weight ceiling 1/floor = 800)
//   normal_balance = 1.0      (directional-balancing exponent beta; 0 = off)

struct RichResultTuple {
    RichResultTuple(std::size_t n) {
        correspondences.reserve(n);
        stats.queried_points = n;
    }

    RichResultTuple operator+(const RichResultTuple &other) {
        this->correspondences.insert(this->correspondences.end(),
                                     std::make_move_iterator(other.correspondences.begin()),
                                     std::make_move_iterator(other.correspondences.end()));
        this->mesh_count += other.mesh_count;
        this->stats.accepted_correspondences += other.stats.accepted_correspondences;
        this->stats.rejected_no_triangle += other.stats.rejected_no_triangle;
        this->stats.rejected_precision += other.stats.rejected_precision;
        this->stats.rejected_distance += other.stats.rejected_distance;
        this->stats.face_correspondences += other.stats.face_correspondences;
        this->stats.mean_residual += other.stats.mean_residual;
        this->stats.max_residual = std::max(this->stats.max_residual, other.stats.max_residual);
        return *this;
    }

    std::vector<CorrespondenceData> correspondences;
    size_t mesh_count = 0;
    kiss_icp::MeshDiagnostics stats;
};

void CountRejectedStatus(kiss_icp::MeshDiagnostics &stats,
                         kiss_icp::MapManager::MeshMatchStatus status) {
    if (status == kiss_icp::MapManager::MeshMatchStatus::RejectedPrecision) {
        ++stats.rejected_precision;
    } else {
        ++stats.rejected_no_triangle;
    }
}

std::tuple<double, double> TriangleAreaAndAspect(const kiss_icp::mesh::Triangle &triangle,
                                                 const kiss_icp::mesh::Map &map) {
    const auto &p0 = map.getPoint(triangle.verticesID[0]);
    const auto &p1 = map.getPoint(triangle.verticesID[1]);
    const auto &p2 = map.getPoint(triangle.verticesID[2]);
    const Eigen::Vector3d a(p0.getX(), p0.getY(), p0.getZ());
    const Eigen::Vector3d b(p1.getX(), p1.getY(), p1.getZ());
    const Eigen::Vector3d c(p2.getX(), p2.getY(), p2.getZ());

    const double e0 = (b - a).norm();
    const double e1 = (c - b).norm();
    const double e2 = (a - c).norm();
    const double shortest_edge = std::min({e0, e1, e2});
    const double longest_edge = std::max({e0, e1, e2});
    const double area = 0.5 * (b - a).cross(c - a).norm();
    const double aspect_ratio = shortest_edge > 1e-12 ? longest_edge / shortest_edge
                                                      : std::numeric_limits<double>::infinity();
    return {area, aspect_ratio};
}

}  // namespace

namespace kiss_icp {

MapManager::MeshCorrespondence MapManager::FindMeshCorrespondence(
    const Eigen::Vector3d &point, const Eigen::Vector3d &origin) const {
    MeshCorrespondence result;
    const double cov_threshold =
        mapping_config_.precision_threshold * mapping_config_.precision_threshold;

    auto closestTriangleRel = builder_.currentMap.getClosestTriangle(
        mesh::Vec3(point[0], point[1], point[2]), voxel_size_,
        mesh::Vec3(origin[0], origin[1], origin[2]));

    if (closestTriangleRel.triangle == nullptr) {
        return result;  // no triangle nearby → no correspondence
    }

    result.status = MeshMatchStatus::RejectedPrecision;

    auto &triangle = const_cast<mesh::Triangle &>(*closestTriangleRel.triangle);

    // Precision gating: at least one vertex must have low covariance
    bool precise = false;
    for (size_t i = 0; i < 3; i++) {
        double cov = builder_.currentMap.getPoint(triangle.verticesID[i]).covariance(0, 0);
        if (cov < cov_threshold) precise = true;
    }
    if (!precise) return result;

    // Data-driven surface precision for the odometry-side confidence weight.
    result.measured_normal_variance = triangle.innovationVariance();
    result.support_count = triangle.innovationSampleCount();

    // Triangle quality gates (min area, max aspect ratio) are enforced at
    // build time in MapBuilder::triangleQualityNotFitting() — they are now part
    // of the same predicate chain as triangleEdgesNotFitting and anglesNotFitting,
    // so any triangle reaching this point has already passed them.
    result.status = MeshMatchStatus::Found;

    auto dist_rel = triangle.getDistanceToPoint(mesh::Vec3(point[0], point[1], point[2]),
                                                builder_.currentMap.getMeshVertices());
    const auto &verts = builder_.currentMap.getMeshVertices();

    // Face-only correspondences: accept the match only when the point projects
    // onto the triangle face. Points closest to an edge or vertex are rejected.
    if (dist_rel.relation == mesh::PointToTriangleRelation::face) {
        auto proj = triangle.projectPointOntoTrianglePlane(mesh::Vec3(point[0], point[1], point[2]),
                                                           builder_.currentMap);
        result.projection = Eigen::Vector3d(proj.x(), proj.y(), proj.z());
        auto n = triangle.getNormal(verts);
        result.normal = Eigen::Vector3d(n.x(), n.y(), n.z()).normalized();
        result.found = true;
    }

    return result;
}

std::vector<CorrespondenceData> MapManager::GetCorrespondencesRich(
    const Vector3dVector &points, const Sophus::SE3d &pose, double max_correspondance_distance) {
    const auto &cfg = mapping_config_;
    const Eigen::Vector3d &origin = pose.translation();

    auto rich_body = [&](const tbb::blocked_range<size_t> &r,
                         RichResultTuple res) -> RichResultTuple {
            res.correspondences.reserve(r.size());
            for (size_t i = r.begin(); i < r.end(); ++i) {
                const Eigen::Vector3d &point = points[i];
                CorrespondenceData corr;
                corr.source = point;

                auto mesh = FindMeshCorrespondence(point, origin);

                if (mesh.found) {
                    corr.target = mesh.projection;
                    corr.normal = mesh.normal;
                    // Shrinkage confidence weight (see docs/mesh-icp.md).
                    // Bayesian blend of a prior (variance mesh_confidence_prior_var,
                    // strength mesh_confidence_prior_strength in samples) with the
                    // measured along-normal variance-of-the-mean s²/n. Ramps
                    // smoothly from prior (young triangle) to measurement (mature);
                    // alpha fixed at 1. mesh_confidence_variance_floor floors the
                    // variance and thereby doubles as the single weight ceiling.
                    const double n = static_cast<double>(mesh.support_count);
                    double cov_eff;
                    if (n >= 1.0) {
                        const double s2 = mesh.measured_normal_variance;  // 0 if n<2
                        cov_eff = (cfg.mesh_confidence_prior_strength * cfg.mesh_confidence_prior_var +
                                   (n - 1.0) * s2) /
                                  ((cfg.mesh_confidence_prior_strength + n - 1.0) * n);
                    } else {
                        cov_eff = cfg.mesh_confidence_prior_var;
                    }
                    cov_eff = std::max(cov_eff, cfg.mesh_confidence_variance_floor);
                    corr.covariance_weight = 1.0 / (cov_eff + 1e-6);
                } else {
                    CountRejectedStatus(res.stats, mesh.status);
                    continue;
                }

                const double residual = (corr.target - point).norm();
                if (residual < max_correspondance_distance) {
                    res.correspondences.emplace_back(corr);
                    res.mesh_count++;
                    ++res.stats.accepted_correspondences;
                    ++res.stats.face_correspondences;
                    res.stats.mean_residual += residual;
                    res.stats.max_residual = std::max(res.stats.max_residual, residual);
                } else {
                    ++res.stats.rejected_distance;
                }
            }
            return res;
        };
    auto rich_combine = [](RichResultTuple a, const RichResultTuple &b) -> RichResultTuple {
        return a + b;
    };

    // Deterministic reduction fixes the correspondence-vector order (and hence all
    // downstream float sums) so results are thread-count-independent and reproducible.
    constexpr size_t kRichGrain = 256;
    auto result = cfg.mesh_deterministic_reduce
                      ? tbb::parallel_deterministic_reduce(
                            tbb::blocked_range<size_t>{0, points.size(), kRichGrain},
                            RichResultTuple(points.size()), rich_body, rich_combine)
                      : tbb::parallel_reduce(tbb::blocked_range<size_t>{0, points.size()},
                                             RichResultTuple(points.size()), rich_body,
                                             rich_combine);

    // Update counters (thread-safe — sequential after parallel reduce)
    triangle_localization_counter_ += result.mesh_count;

    // Degeneracy-aware directional balancing: down-weight face correspondences
    // whose normal direction is over-represented among this frame's matches, so a
    // single dominant surface (e.g. a highway road plane, all vertical normals)
    // cannot swamp the ICP normal equations and starve the weak (along-track)
    // direction. rho = share of the weighted normal-scatter matrix in n's
    // direction (rho > 1 → over-represented); weight is divided by rho^beta.
    const double balance_beta = cfg.mesh_confidence_normal_balance;
    if (balance_beta > 0.0) {
        Eigen::Matrix3d normal_scatter = Eigen::Matrix3d::Zero();
        for (const auto &c : result.correspondences) {
            if (c.normal.squaredNorm() > 0.5) {
                normal_scatter.noalias() += c.covariance_weight * c.normal * c.normal.transpose();
            }
        }
        const double mean_eig = normal_scatter.trace() / 3.0;
        if (mean_eig > 1e-12) {
            for (auto &c : result.correspondences) {
                if (c.normal.squaredNorm() > 0.5) {
                    const double rho = c.normal.dot(normal_scatter * c.normal) / mean_eig;
                    // Down-weight ONLY over-represented directions (rho > 1). Never
                    // boost under-represented normals — on feature-poor scenes those
                    // rare matches are often spurious, and boosting them destabilises
                    // the solve.
                    if (rho > 1.0) {
                        c.covariance_weight /= std::pow(rho, balance_beta);
                    }
                }
            }
        }
    }

    if (!points.empty()) {
        last_correspondence_fraction_ =
            static_cast<double>(result.correspondences.size()) / static_cast<double>(points.size());
    }

    last_diagnostics_.queried_points = points.size();
    last_diagnostics_.accepted_correspondences = result.correspondences.size();
    last_diagnostics_.rejected_no_triangle = result.stats.rejected_no_triangle;
    last_diagnostics_.rejected_precision = result.stats.rejected_precision;
    last_diagnostics_.rejected_distance = result.stats.rejected_distance;
    last_diagnostics_.face_correspondences = result.stats.face_correspondences;
    last_diagnostics_.correspondence_fraction = last_correspondence_fraction_;
    last_diagnostics_.mean_residual =
        result.correspondences.empty()
            ? 0.0
            : result.stats.mean_residual / static_cast<double>(result.correspondences.size());
    last_diagnostics_.max_residual = result.stats.max_residual;

    return result.correspondences;
}

void MapManager::Update(const Vector3dVector &points,
                        const Sophus::SE3d &pose,
                        const Eigen::Matrix6d &pose_covariance) {
    last_diagnostics_.frame = frame_counter_;
    last_diagnostics_.update_points = points.size();
    last_diagnostics_.update_attempts = 0;
    last_diagnostics_.created_triangles = 0;

    // Transform points to world frame
    Vector3dVector points_transformed(points.size());
    std::transform(points.cbegin(), points.cend(), points_transformed.begin(),
                   [&](const auto &point) { return pose * point; });

    AddPoints(points_transformed, pose, pose_covariance);

    const auto mesh_state = ComputeMeshStateDiagnostics();
    last_diagnostics_.mesh_vertices = mesh_state.mesh_vertices;
    last_diagnostics_.mesh_triangles = mesh_state.mesh_triangles;
    last_diagnostics_.frozen_triangles = mesh_state.frozen_triangles;
    last_diagnostics_.free_points = mesh_state.free_points;
    last_diagnostics_.triangle_corrections = mesh_state.triangle_corrections;
    last_diagnostics_.mean_triangle_area = mesh_state.mean_triangle_area;
    last_diagnostics_.min_triangle_area = mesh_state.min_triangle_area;
    last_diagnostics_.max_triangle_area = mesh_state.max_triangle_area;
    last_diagnostics_.mean_triangle_aspect_ratio = mesh_state.mean_triangle_aspect_ratio;
    last_diagnostics_.max_triangle_aspect_ratio = mesh_state.max_triangle_aspect_ratio;
    last_diagnostics_.mesh_update_errors = mesh_update_errors_;

    // Point routing breakdown from MapBuilder
    const auto &fd = builder_.frameDiagnostics();
    last_diagnostics_.route_no_triangle = fd.no_triangle;
    last_diagnostics_.route_face_updated = fd.face_updated;
    last_diagnostics_.route_face_frozen = fd.face_frozen;
    last_diagnostics_.route_face_once_per_frame = fd.face_once_per_frame;
    last_diagnostics_.route_edge_updated = fd.edge_updated;
    last_diagnostics_.route_edge_frozen = fd.edge_frozen;
    last_diagnostics_.route_edge_once_per_frame = fd.edge_once_per_frame;
    last_diagnostics_.route_vertex_updated = fd.vertex_updated;
    last_diagnostics_.route_vertex_frozen = fd.vertex_frozen;
    last_diagnostics_.route_vertex_once_per_frame = fd.vertex_once_per_frame;
    last_diagnostics_.route_edge_incomplete_build = fd.edge_incomplete_build;
    last_diagnostics_.route_skip_kalman = fd.skip_kalman;

    // Increment frame counter for bootstrap tracking
    ++frame_counter_;
}

void MapManager::AddPoints(const Vector3dVector &points,
                           const Sophus::SE3d &pose,
                           const Eigen::Matrix6d &pose_covariance) {
    AddPointsToMesh(points, pose, pose_covariance, false);
}

void MapManager::AddPointsToMesh(const Vector3dVector &points_world,
                                 const Sophus::SE3d &pose,
                                 const Eigen::Matrix6d &pose_covariance,
                                 bool skip_kalman_update) {
    const Eigen::Vector3d &origin = pose.translation();
    const Eigen::Quaterniond &q = pose.unit_quaternion();
    const Eigen::Matrix3d R = pose.rotationMatrix();

    // Deterministic frame-based clock for free-point aging. Replaces wall-clock
    // elapsed time (std::chrono), which made free-point expiration depend on
    // processing SPEED — a non-reproducible, speed-dependent confound that was the
    // dominant source of run-to-run variance. frame_time advances by
    // mesh_frame_dt per frame, so mesh_time_threshold keeps its "seconds" meaning
    // at the nominal scan rate (dt = 1/rate) and results are reproducible.
    const double frame_time =
        static_cast<double>(frame_counter_) * mapping_config_.mesh_frame_dt;

    mesh::Vec3 scannerPos(origin[0], origin[1], origin[2]);
    mesh::QuaternionRotation scannerRot(q.w(), q.x(), q.y(), q.z());

    // Begin frame tracking (limit each triangle to one Kalman update per frame)
    builder_.beginFrame(true);

    last_diagnostics_.update_attempts += points_world.size();
    size_t created_triangles = 0;

    std::for_each(points_world.cbegin(), points_world.cend(), [&](const auto &point) {
        mesh::Vec3 scanPoint(point[0], point[1], point[2]);

        // Compute point covariance that incorporates both sensor noise and pose uncertainty
        // point_local is the point in sensor frame
        Eigen::Vector3d point_local = R.transpose() * (point - origin);
        Eigen::Matrix3d point_cov = ComputePointCovariance(point_local, R, pose_covariance);

        try {
            if (builder_.updateMapFromPointGlobal(scanPoint, point_cov, scannerPos, scannerRot,
                                                  frame_time, skip_kalman_update)) {
                ++created_triangles;
            }
        } catch (const std::exception &e) {
            ++mesh_update_errors_;
            if (mesh_update_errors_ <= 5) {
                std::cerr << "Mesh update exception (" << mesh_update_errors_ << "): " << e.what()
                          << std::endl;
            } else if (mesh_update_errors_ == 6) {
                std::cerr << "Suppressing further mesh update errors..." << std::endl;
            }
        } catch (...) {
            ++mesh_update_errors_;
            if (mesh_update_errors_ <= 5) {
                std::cerr << "Mesh update exception (unknown)" << std::endl;
            }
        }
    });

    last_diagnostics_.created_triangles += created_triangles;
}

Eigen::Matrix3d MapManager::ComputePointCovariance(const Eigen::Vector3d &point_sensor,
                                                   const Eigen::Matrix3d &R,
                                                   const Eigen::Matrix6d &pose_covariance) const {
    // Jacobian-based covariance propagation:
    //   p_world = R * p_sensor + t
    //   J = [I₃ | -[R·p_sensor]×]  (3×6, translation cols 0-2, rotation cols 3-5)
    //   Σ_point = J · Σ_pose · J^T + Σ_sensor

    const Eigen::Vector3d p_rotated = R * point_sensor;

    // Skew-symmetric matrix [p_rotated]×
    Eigen::Matrix3d skew;
    skew << 0.0, -p_rotated.z(), p_rotated.y(), p_rotated.z(), 0.0, -p_rotated.x(), -p_rotated.y(),
        p_rotated.x(), 0.0;

    // Extract pose covariance blocks (convention: [0:3]=translation, [3:6]=rotation)
    const Eigen::Matrix3d Sigma_tt = pose_covariance.block<3, 3>(0, 0);
    const Eigen::Matrix3d Sigma_rr = pose_covariance.block<3, 3>(3, 3);
    const Eigen::Matrix3d Sigma_tr = pose_covariance.block<3, 3>(0, 3);

    // Full propagation: J · Σ · J^T
    // = Σ_tt - Σ_tr·[p]×^T - [p]×·Σ_tr^T + [p]×·Σ_rr·[p]×^T
    Eigen::Matrix3d point_cov = Sigma_tt - Sigma_tr * skew.transpose() -
                                skew * Sigma_tr.transpose() + skew * Sigma_rr * skew.transpose();

    // Add anisotropic sensor noise (spherical coordinate model)
    point_cov += ComputeSensorCovariance(point_sensor);

    // Safety clamp on diagonal elements
    constexpr double kMinVar = 0.001 * 0.001;  // (1mm)²
    constexpr double kMaxVar = 1.0 * 1.0;      // (1m)²
    for (int i = 0; i < 3; ++i) {
        point_cov(i, i) = std::clamp(point_cov(i, i), kMinVar, kMaxVar);
    }

    return point_cov;
}

Eigen::Matrix3d MapManager::ComputeSensorCovariance(const Eigen::Vector3d &point_sensor) const {
    // Anisotropic sensor noise model: propagate spherical coordinate noise to Cartesian.
    //   Measurement in spherical: (r, θ_elev, φ_azim) with independent noise σ_r, σ_θ, σ_φ.
    //   Σ_sensor_cartesian = J_s · diag(σ_r², σ_θ², σ_φ²) · J_s^T
    //   where J_s = ∂(x,y,z)/∂(r,θ,φ) is the spherical-to-Cartesian Jacobian.
    //
    // Convention (sensor frame): x=forward, y=left, z=up
    //   r     = ||p||
    //   θ     = asin(z/r)         (elevation from xy-plane, [-π/2, π/2])
    //   φ     = atan2(y, x)       (azimuth from x-axis, [-π, π])

    constexpr double kDegToRad = M_PI / 180.0;
    const double sigma_r = mapping_config_.sensor_noise_range_std;
    const double sigma_theta = mapping_config_.sensor_noise_elevation_std * kDegToRad;
    const double sigma_phi = mapping_config_.sensor_noise_azimuth_std * kDegToRad;

    const double r = point_sensor.norm();

    // Degenerate case: point at origin — return isotropic floor
    constexpr double kMinRange = 0.1;  // 10cm
    if (r < kMinRange) {
        return Eigen::Matrix3d::Identity() * (sigma_r * sigma_r);
    }

    const double x = point_sensor.x();
    const double y = point_sensor.y();
    const double z = point_sensor.z();

    const double r_xy = std::sqrt(x * x + y * y);

    // Spherical angles
    const double sin_theta = z / r;
    const double cos_theta = r_xy / r;
    // Guard against cos_theta ≈ 0 (point straight up/down)
    const double cos_theta_safe = std::max(cos_theta, 1e-6);

    const double sin_phi = (r_xy > 1e-6) ? y / r_xy : 0.0;
    const double cos_phi = (r_xy > 1e-6) ? x / r_xy : 1.0;

    // Jacobian J_s = ∂(x,y,z)/∂(r,θ,φ)
    //   x = r·cos(θ)·cos(φ)     y = r·cos(θ)·sin(φ)     z = r·sin(θ)
    // ∂x/∂r = cos(θ)cos(φ)    ∂x/∂θ = -r·sin(θ)cos(φ)  ∂x/∂φ = -r·cos(θ)sin(φ)
    // ∂y/∂r = cos(θ)sin(φ)    ∂y/∂θ = -r·sin(θ)sin(φ)  ∂y/∂φ =  r·cos(θ)cos(φ)
    // ∂z/∂r = sin(θ)          ∂z/∂θ =  r·cos(θ)         ∂z/∂φ =  0
    Eigen::Matrix3d Js;
    Js(0, 0) = cos_theta * cos_phi;
    Js(0, 1) = -r * sin_theta * cos_phi;
    Js(0, 2) = -r * cos_theta_safe * sin_phi;
    Js(1, 0) = cos_theta * sin_phi;
    Js(1, 1) = -r * sin_theta * sin_phi;
    Js(1, 2) = r * cos_theta_safe * cos_phi;
    Js(2, 0) = sin_theta;
    Js(2, 1) = r * cos_theta;
    Js(2, 2) = 0.0;

    // Σ_spherical = diag(σ_r², σ_θ², σ_φ²)
    const Eigen::Vector3d sigma_sq(sigma_r * sigma_r, sigma_theta * sigma_theta,
                                   sigma_phi * sigma_phi);

    // Σ_cartesian = J_s · Σ_spherical · J_s^T
    return Js * sigma_sq.asDiagonal() * Js.transpose();
}

MapManager::Vector3dVector MapManager::Pointcloud() const {
    const auto &verts = builder_.currentMap.getMeshVerticesVector();
    Vector3dVector cloud;
    cloud.reserve(verts.size());
    for (const auto &v : verts) {
        if (!v.isRemoved) {
            cloud.emplace_back(v.getX(), v.getY(), v.getZ());
        }
    }
    return cloud;
}

MapManager::MeshSnapshot MapManager::Mesh() const {
    const auto &verts = builder_.currentMap.getMeshVerticesVector();
    const auto &triangles = builder_.currentMap.getMeshTrianglesVector();

    MeshSnapshot snapshot;
    snapshot.vertices.reserve(verts.size());

    // Remap original vertex IDs -> compact indices into snapshot.vertices.
    constexpr size_t kInvalid = std::numeric_limits<size_t>::max();
    std::vector<size_t> remap(verts.size(), kInvalid);
    for (size_t i = 0; i < verts.size(); ++i) {
        if (verts[i].isRemoved) continue;
        remap[i] = snapshot.vertices.size();
        snapshot.vertices.emplace_back(verts[i].getX(), verts[i].getY(), verts[i].getZ());
    }

    snapshot.triangles.reserve(triangles.size());
    for (const auto &t : triangles) {
        if (t.isRemoved) continue;
        if (t.verticesID[0] >= remap.size() || t.verticesID[1] >= remap.size() ||
            t.verticesID[2] >= remap.size())
            continue;
        const size_t v0 = remap[t.verticesID[0]];
        const size_t v1 = remap[t.verticesID[1]];
        const size_t v2 = remap[t.verticesID[2]];
        if (v0 == kInvalid || v1 == kInvalid || v2 == kInvalid) continue;
        snapshot.triangles.push_back({v0, v1, v2});
    }
    return snapshot;
}

MeshDiagnostics MapManager::ComputeMeshStateDiagnostics() const {
    MeshDiagnostics diagnostics;
    const auto &vertices = builder_.currentMap.getMeshVerticesVector();
    const auto &triangles = builder_.currentMap.getMeshTrianglesVector();

    diagnostics.mesh_vertices = std::count_if(vertices.cbegin(), vertices.cend(),
                                              [](const auto &v) { return !v.isRemoved; });
    diagnostics.free_points =
        std::count_if(builder_.freePointList.cbegin(), builder_.freePointList.cend(),
                      [](const auto &p) { return !p.isRemoved; });

    double area_sum = 0.0;
    double aspect_sum = 0.0;
    diagnostics.min_triangle_area = std::numeric_limits<double>::max();

    for (const auto &triangle : triangles) {
        if (triangle.isRemoved) continue;
        ++diagnostics.mesh_triangles;
        diagnostics.triangle_corrections += triangle.numberOfCorrections;
        if (triangle.frozen_) ++diagnostics.frozen_triangles;

        const auto [area, aspect_ratio] = TriangleAreaAndAspect(triangle, builder_.currentMap);

        area_sum += area;
        aspect_sum += aspect_ratio;
        diagnostics.min_triangle_area = std::min(diagnostics.min_triangle_area, area);
        diagnostics.max_triangle_area = std::max(diagnostics.max_triangle_area, area);
        diagnostics.max_triangle_aspect_ratio =
            std::max(diagnostics.max_triangle_aspect_ratio, aspect_ratio);
    }

    if (diagnostics.mesh_triangles > 0) {
        diagnostics.mean_triangle_area = area_sum / static_cast<double>(diagnostics.mesh_triangles);
        diagnostics.mean_triangle_aspect_ratio =
            aspect_sum / static_cast<double>(diagnostics.mesh_triangles);
    } else {
        diagnostics.min_triangle_area = 0.0;
    }

    return diagnostics;
}

MeshDiagnostics MapManager::Diagnostics() const {
    auto diagnostics = last_diagnostics_;
    const auto mesh_state = ComputeMeshStateDiagnostics();
    diagnostics.mesh_vertices = mesh_state.mesh_vertices;
    diagnostics.mesh_triangles = mesh_state.mesh_triangles;
    diagnostics.frozen_triangles = mesh_state.frozen_triangles;
    diagnostics.free_points = mesh_state.free_points;
    diagnostics.triangle_corrections = mesh_state.triangle_corrections;
    diagnostics.mean_triangle_area = mesh_state.mean_triangle_area;
    diagnostics.min_triangle_area = mesh_state.min_triangle_area;
    diagnostics.max_triangle_area = mesh_state.max_triangle_area;
    diagnostics.mean_triangle_aspect_ratio = mesh_state.mean_triangle_aspect_ratio;
    diagnostics.max_triangle_aspect_ratio = mesh_state.max_triangle_aspect_ratio;
    diagnostics.mesh_update_errors = mesh_update_errors_;
    return diagnostics;
}

}  // namespace kiss_icp
