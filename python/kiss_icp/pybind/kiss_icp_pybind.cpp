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

#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl_bind.h>

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <memory>
#include <tuple>
#include <vector>

#include "kiss_icp/core/MapManager.hpp"
#include "kiss_icp/core/Preprocessing.hpp"
#include "kiss_icp/core/Registration.hpp"
#include "kiss_icp/core/Threshold.hpp"
#include "kiss_icp/core/VoxelUtils.hpp"
#include "kiss_icp/metrics/Metrics.hpp"
#include "stl_vector_eigen.h"

namespace py = pybind11;
using namespace py::literals;

PYBIND11_MAKE_OPAQUE(std::vector<Eigen::Vector3d>);

namespace kiss_icp {
PYBIND11_MODULE(kiss_icp_pybind, m) {
    auto vector3dvector = pybind_eigen_vector_of_vector<Eigen::Vector3d>(
        m, "_Vector3dVector", "std::vector<Eigen::Vector3d>",
        py::py_array_to_vectors_double<Eigen::Vector3d>);

    // Mapping configuration — all fields required, no defaults
    py::class_<MappingConfig>(m, "_MappingConfig")
        .def(py::init(
                 [](double precision, double sensor_noise_range_std,
                    double sensor_noise_elevation_std, double sensor_noise_azimuth_std,
                    unsigned int mesh_neighbours_to_build, double mesh_expansion_scale,
                    double mesh_time_threshold, double mesh_frame_dt,
                    double mesh_freeze_covariance_threshold,
                    double mesh_confidence_prior_var, double mesh_confidence_prior_strength,
                    double mesh_confidence_variance_floor, double mesh_confidence_normal_balance,
                    bool mesh_deterministic_reduce) {
                     MappingConfig config;
                     config.precision_threshold = precision;
                     config.sensor_noise_range_std = sensor_noise_range_std;
                     config.sensor_noise_elevation_std = sensor_noise_elevation_std;
                     config.sensor_noise_azimuth_std = sensor_noise_azimuth_std;
                     config.mesh_neighbours_to_build = mesh_neighbours_to_build;
                     config.mesh_expansion_scale = mesh_expansion_scale;
                     config.mesh_time_threshold = mesh_time_threshold;
                     config.mesh_frame_dt = mesh_frame_dt;
                     config.mesh_freeze_covariance_threshold = mesh_freeze_covariance_threshold;
                     config.mesh_confidence_prior_var = mesh_confidence_prior_var;
                     config.mesh_confidence_prior_strength = mesh_confidence_prior_strength;
                     config.mesh_confidence_variance_floor = mesh_confidence_variance_floor;
                     config.mesh_confidence_normal_balance = mesh_confidence_normal_balance;
                     config.mesh_deterministic_reduce = mesh_deterministic_reduce;
                     return config;
                 }),
             "precision_threshold"_a, "sensor_noise_range_std"_a, "sensor_noise_elevation_std"_a,
             "sensor_noise_azimuth_std"_a, "mesh_neighbours_to_build"_a, "mesh_expansion_scale"_a,
             "mesh_time_threshold"_a, "mesh_frame_dt"_a, "mesh_freeze_covariance_threshold"_a,
             "mesh_confidence_prior_var"_a, "mesh_confidence_prior_strength"_a,
             "mesh_confidence_variance_floor"_a, "mesh_confidence_normal_balance"_a,
             "mesh_deterministic_reduce"_a)
        .def_readwrite("precision_threshold", &MappingConfig::precision_threshold)
        .def_readwrite("sensor_noise_range_std", &MappingConfig::sensor_noise_range_std)
        .def_readwrite("sensor_noise_elevation_std", &MappingConfig::sensor_noise_elevation_std)
        .def_readwrite("sensor_noise_azimuth_std", &MappingConfig::sensor_noise_azimuth_std)
        .def_readwrite("mesh_neighbours_to_build", &MappingConfig::mesh_neighbours_to_build)
        .def_readwrite("mesh_expansion_scale", &MappingConfig::mesh_expansion_scale)
        .def_readwrite("mesh_time_threshold", &MappingConfig::mesh_time_threshold)
        .def_readwrite("mesh_frame_dt", &MappingConfig::mesh_frame_dt)
        .def_readwrite("mesh_freeze_covariance_threshold",
                       &MappingConfig::mesh_freeze_covariance_threshold)
        .def_readwrite("mesh_confidence_prior_var", &MappingConfig::mesh_confidence_prior_var)
        .def_readwrite("mesh_confidence_prior_strength",
                       &MappingConfig::mesh_confidence_prior_strength)
        .def_readwrite("mesh_confidence_variance_floor",
                       &MappingConfig::mesh_confidence_variance_floor)
        .def_readwrite("mesh_confidence_normal_balance",
                       &MappingConfig::mesh_confidence_normal_balance)
        .def_readwrite("mesh_deterministic_reduce", &MappingConfig::mesh_deterministic_reduce);

    // Map representation (MapManager with mesh)
    py::class_<MapManager> internal_map(m, "_VoxelHashMap", "Don't use this");
    internal_map
        .def(py::init<double, double, MappingConfig>(), "voxel_size"_a, "max_distance"_a,
             "mapping_config"_a)
        .def("_clear", &MapManager::Clear)
        .def("_empty", &MapManager::Empty)
        .def(
            "_update_with_covariance",
            [](MapManager &self, const std::vector<Eigen::Vector3d> &points,
               const Eigen::Matrix4d &T, const Eigen::Matrix<double, 6, 6> &covariance) {
                Sophus::SE3d pose(T);
                self.Update(points, pose, covariance);
            },
            "points"_a, "pose"_a, "pose_covariance"_a)
        .def("_remove_far_away_points", &MapManager::RemovePointsFarFromLocation, "origin"_a)
        .def("_point_cloud", &MapManager::Pointcloud)
        .def("_mesh",
             [](const MapManager &self) {
                 const auto snap = self.Mesh();
                 py::array_t<uint32_t> tris(
                     {static_cast<py::ssize_t>(snap.triangles.size()), py::ssize_t{3}});
                 auto buf = tris.mutable_unchecked<2>();
                 for (size_t i = 0; i < snap.triangles.size(); ++i) {
                     buf(i, 0) = static_cast<uint32_t>(snap.triangles[i][0]);
                     buf(i, 1) = static_cast<uint32_t>(snap.triangles[i][1]);
                     buf(i, 2) = static_cast<uint32_t>(snap.triangles[i][2]);
                 }
                 return py::make_tuple(snap.vertices, tris);
             })
        .def("_diagnostics", [](const MapManager &self) {
            const auto d = self.Diagnostics();
            py::dict out;
            out["frame"] = d.frame;
            out["queried_points"] = d.queried_points;
            out["accepted_correspondences"] = d.accepted_correspondences;
            out["rejected_no_triangle"] = d.rejected_no_triangle;
            out["rejected_precision"] = d.rejected_precision;
            out["rejected_distance"] = d.rejected_distance;
            out["face_correspondences"] = d.face_correspondences;
            out["correspondence_fraction"] = d.correspondence_fraction;
            out["mean_residual"] = d.mean_residual;
            out["max_residual"] = d.max_residual;
            out["update_points"] = d.update_points;
            out["update_attempts"] = d.update_attempts;
            out["created_triangles"] = d.created_triangles;
            out["mesh_update_errors"] = d.mesh_update_errors;
            out["mesh_vertices"] = d.mesh_vertices;
            out["mesh_triangles"] = d.mesh_triangles;
            out["frozen_triangles"] = d.frozen_triangles;
            out["free_points"] = d.free_points;
            out["triangle_corrections"] = d.triangle_corrections;
            out["mean_triangle_area"] = d.mean_triangle_area;
            out["min_triangle_area"] = d.min_triangle_area;
            out["max_triangle_area"] = d.max_triangle_area;
            out["mean_triangle_aspect_ratio"] = d.mean_triangle_aspect_ratio;
            out["max_triangle_aspect_ratio"] = d.max_triangle_aspect_ratio;
            // Point routing breakdown
            out["route_no_triangle"] = d.route_no_triangle;
            out["route_face_updated"] = d.route_face_updated;
            out["route_face_frozen"] = d.route_face_frozen;
            out["route_face_once_per_frame"] = d.route_face_once_per_frame;
            out["route_edge_updated"] = d.route_edge_updated;
            out["route_edge_frozen"] = d.route_edge_frozen;
            out["route_edge_once_per_frame"] = d.route_edge_once_per_frame;
            out["route_vertex_updated"] = d.route_vertex_updated;
            out["route_vertex_frozen"] = d.route_vertex_frozen;
            out["route_vertex_once_per_frame"] = d.route_vertex_once_per_frame;
            out["route_edge_incomplete_build"] = d.route_edge_incomplete_build;
            out["route_skip_kalman"] = d.route_skip_kalman;
            return out;
        });

    py::class_<Preprocessor> internal_preprocessor(m, "_Preprocessor", "Don't use this");
    internal_preprocessor
        .def(py::init<double, double, bool, int>(), "max_range"_a, "min_range"_a, "deskew"_a,
             "max_num_threads"_a)
        .def(
            "_preprocess",
            [](Preprocessor &self, const std::vector<Eigen::Vector3d> &points,
               const std::vector<double> &timestamps, const Eigen::Matrix4d &relative_motion) {
                Sophus::SE3d motion(relative_motion);
                return self.Preprocess(points, timestamps, motion);
            },
            "points"_a, "timestamps"_a, "relative_motion"_a);

    // Point Cloud registration
    py::class_<Registration> internal_registration(m, "_Registration", "Don't use this");
    internal_registration
        .def(py::init<int, double, int>(), "max_num_iterations"_a, "convergence_criterion"_a,
             "max_num_threads"_a)
        .def(
            "_align_points_to_map_with_covariance",
            [](Registration &self, const std::vector<Eigen::Vector3d> &points,
               MapManager &map_manager, const Eigen::Matrix4d &T_guess,
               const Eigen::Matrix6d &previous_covariance, double max_correspondence_distance,
               double kernel) {
                Sophus::SE3d initial_guess(T_guess);
                const auto &[pose, covariance] =
                    self.AlignPointsToMap(points, map_manager, initial_guess, previous_covariance,
                                          max_correspondence_distance, kernel);
                return std::make_tuple(pose.matrix(), covariance);
            },
            "points"_a, "voxel_map"_a, "initial_guess"_a, "previous_covariance"_a,
            "max_correspondance_distance"_a, "kernel"_a)
        .def("_diagnostics", [](const Registration &self) {
            const auto d = self.DiagnosticsSnapshot();
            py::dict out;
            out["iterations"] = d.iterations;
            out["converged"] = d.converged;
            out["final_correspondences"] = d.final_correspondences;
            out["final_dx_norm"] = d.final_dx_norm;
            out["residual_variance"] = d.residual_variance;
            out["condition_number"] = d.condition_number;
            return out;
        });

    // AdaptiveThreshold bindings
    py::class_<AdaptiveThreshold> adaptive_threshold(m, "_AdaptiveThreshold", "Don't use this");
    adaptive_threshold
        .def(py::init<double, double, double>(), "initial_threshold"_a, "min_motion_th"_a,
             "max_range"_a)
        .def("_compute_threshold", &AdaptiveThreshold::ComputeThreshold)
        .def(
            "_update_model_deviation",
            [](AdaptiveThreshold &self, const Eigen::Matrix4d &T) {
                Sophus::SE3d model_deviation(T);
                self.UpdateModelDeviation(model_deviation);
            },
            "model_deviation"_a);

    // prerpocessing modules
    m.def("_voxel_down_sample", &VoxelDownsample, "frame"_a, "voxel_size"_a);
    /// This function only applies for the KITTI dataset, and should NOT be used by any other
    /// dataset, the original idea and part of the implementation is taking from CT-ICP(Although
    /// IMLS-SLAM Originally introduced the calibration factor)
    m.def(
        "_correct_kitti_scan",
        [](const std::vector<Eigen::Vector3d> &frame) {
            constexpr double VERTICAL_ANGLE_OFFSET = (0.205 * M_PI) / 180.0;
            std::vector<Eigen::Vector3d> frame_ = frame;
            std::transform(frame_.cbegin(), frame_.cend(), frame_.begin(), [&](const auto pt) {
                const Eigen::Vector3d rotationVector = pt.cross(Eigen::Vector3d(0., 0., 1.));
                return Eigen::AngleAxisd(VERTICAL_ANGLE_OFFSET, rotationVector.normalized()) * pt;
            });
            return frame_;
        },
        "frame"_a);

    // Metrics
    m.def("_kitti_seq_error", &metrics::SeqError, "gt_poses"_a, "results_poses"_a);
    m.def("_absolute_trajectory_error", &metrics::AbsoluteTrajectoryError, "gt_poses"_a,
          "results_poses"_a);
}

}  // namespace kiss_icp
