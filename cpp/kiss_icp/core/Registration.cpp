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

#include "Registration.hpp"

#include <tbb/blocked_range.h>
#include <tbb/global_control.h>
#include <tbb/info.h>
#include <tbb/parallel_reduce.h>
#include <tbb/task_arena.h>

#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <sophus/se3.hpp>
#include <sophus/so3.hpp>
#include <tuple>

#include "MapManager.hpp"

namespace Eigen {
using Matrix3_6d = Eigen::Matrix<double, 3, 6>;
using Matrix1_6d = Eigen::Matrix<double, 1, 6>;
using Matrix2_6d = Eigen::Matrix<double, 2, 6>;
using Vector6d = Eigen::Matrix<double, 6, 1>;
}  // namespace Eigen

namespace {
inline double square(double x) { return x * x; }

void TransformPoints(const Sophus::SE3d &T, std::vector<Eigen::Vector3d> &points) {
    std::transform(points.cbegin(), points.cend(), points.begin(),
                   [&](const auto &point) { return T * point; });
}

struct ResultTuple {
    ResultTuple() {
        JTJ.setZero();
        JTr.setZero();
        residual_sum = 0.0;
        num_correspondences = 0;
    }

    ResultTuple operator+(const ResultTuple &other) {
        this->JTJ += other.JTJ;
        this->JTr += other.JTr;
        this->residual_sum += other.residual_sum;
        this->num_correspondences += other.num_correspondences;
        return *this;
    }

    Eigen::Matrix6d JTJ;
    Eigen::Vector6d JTr;
    double residual_sum;
    size_t num_correspondences;
};

/// Build linear system from mesh correspondences (point-to-point residual,
/// covariance-weighted).
std::tuple<Eigen::Matrix6d, Eigen::Vector6d, double, size_t> BuildLinearSystemRich(
    const std::vector<kiss_icp::CorrespondenceData> &correspondences,
    double kernel,
    bool deterministic) {
    using namespace kiss_icp;

    auto body = [&](const tbb::blocked_range<size_t> &r, ResultTuple J) -> ResultTuple {
            auto Weight = [&](double residual2) {
                return square(kernel) / square(kernel + residual2);
            };
            auto &[JTJ_private, JTr_private, res_sum, n_corr] = J;

            for (auto i = r.begin(); i < r.end(); ++i) {
                const auto &corr = correspondences[i];
                const Eigen::Vector3d &src = corr.source;
                const Eigen::Vector3d &tgt = corr.target;
                const double cov_w = corr.covariance_weight;

                // Point-to-point residual (covariance-weighted). Skew-symmetric
                // matrix for the rotation part of the Jacobian.
                const Eigen::Matrix3d hat_src = Sophus::SO3d::hat(src);
                const Eigen::Vector3d residual = src - tgt;
                Eigen::Matrix3_6d J_r;
                J_r.block<3, 3>(0, 0) = Eigen::Matrix3d::Identity();
                J_r.block<3, 3>(0, 3) = -hat_src;

                const double residual2 = residual.squaredNorm();
                const double w = Weight(residual2) * cov_w;

                JTJ_private.noalias() += J_r.transpose() * w * J_r;
                JTr_private.noalias() += J_r.transpose() * w * residual;
                res_sum += w * residual2;
                n_corr++;
            }
            return J;
        };
    auto combine = [&](ResultTuple a, const ResultTuple &b) -> ResultTuple { return a + b; };

    // Deterministic reduction (thread-count-independent summation order) when
    // requested — removes the residual TBB float-order run-to-run variance.
    // Byte-identical to parallel_reduce in expectation; only the sum order changes.
    constexpr size_t kGrain = 512;
    ResultTuple acc = deterministic
                          ? tbb::parallel_deterministic_reduce(
                                tbb::blocked_range<size_t>{0, correspondences.size(), kGrain},
                                ResultTuple(), body, combine)
                          : tbb::parallel_reduce(
                                tbb::blocked_range<size_t>{0, correspondences.size()},
                                ResultTuple(), body, combine);
    const auto &[JTJ, JTr, residual_sum, num_corr] = acc;
    return std::make_tuple(JTJ, JTr, residual_sum, num_corr);
}
}  // namespace

namespace kiss_icp {

Registration::Registration(int max_num_iteration, double convergence_criterion, int max_num_threads)
    : max_num_iterations_(max_num_iteration),
      convergence_criterion_(convergence_criterion),
      max_num_threads_(max_num_threads > 0 ? max_num_threads
                                           : tbb::this_task_arena::max_concurrency()) {
    static const auto tbb_control_settings = tbb::global_control(
        tbb::global_control::max_allowed_parallelism, static_cast<size_t>(max_num_threads_));
}

Registration::RegistrationResult Registration::AlignPointsToMap(
    const std::vector<Eigen::Vector3d> &frame,
    MapManager &map_manager,
    const Sophus::SE3d &initial_guess,
    const Eigen::Matrix6d &previous_covariance,
    const double max_distance,
    const double kernel_scale) {
    // First frame: map is empty, pose is known exactly (origin)
    if (map_manager.Empty()) {
        Eigen::Matrix6d zero_covariance = Eigen::Matrix6d::Zero();
        return std::make_tuple(initial_guess, zero_covariance);
    }

    const auto &cfg = map_manager.config();

    // Transform source points by initial guess
    std::vector<Eigen::Vector3d> source = frame;
    TransformPoints(initial_guess, source);

    // ICP-loop
    Sophus::SE3d T_icp = Sophus::SE3d();
    Eigen::Matrix6d JTJ_final;
    JTJ_final.setIdentity();
    // Start with previous covariance - only update if ICP succeeds
    Eigen::Matrix6d pose_covariance = previous_covariance;
    double residual_variance = 1.0;
    size_t total_correspondences = 0;
    double final_dx_norm = 0.0;
    bool converged = false;
    int iterations = 0;
    double final_residual_sum = 0.0;

    for (int j = 0; j < max_num_iterations_; ++j) {
        iterations = j + 1;
        Eigen::Matrix6d JTJ;
        Eigen::Vector6d JTr_vec;
        double residual_sum;
        size_t num_corr;

        auto correspondences =
            map_manager.GetCorrespondencesRich(source, initial_guess, max_distance);
        if (correspondences.empty()) break;

        std::tie(JTJ, JTr_vec, residual_sum, num_corr) = BuildLinearSystemRich(
            correspondences, kernel_scale, cfg.mesh_deterministic_reduce);

        const Eigen::Vector6d dx = JTJ.ldlt().solve(-JTr_vec);
        if (!dx.allFinite()) break;
        final_dx_norm = dx.norm();

        const Sophus::SE3d estimation = Sophus::SE3d::exp(dx);
        TransformPoints(estimation, source);
        T_icp = estimation * T_icp;
        JTJ_final = JTJ;
        total_correspondences = num_corr;
        final_residual_sum = residual_sum;

        if (num_corr > 6) {
            residual_variance = residual_sum / static_cast<double>(num_corr - 6);
        }

        if (final_dx_norm < convergence_criterion_) {
            converged = true;
            break;
        }
    }

    Eigen::JacobiSVD<Eigen::Matrix6d> svd(JTJ_final);
    const auto singular_values = svd.singularValues();
    const double min_singular = singular_values.minCoeff();
    const double max_singular = singular_values.maxCoeff();
    const double condition_number = min_singular > 1e-12 ? max_singular / min_singular
                                                         : std::numeric_limits<double>::infinity();

    last_diagnostics_.iterations = iterations;
    last_diagnostics_.converged = converged;
    last_diagnostics_.final_correspondences = total_correspondences;
    last_diagnostics_.final_dx_norm = final_dx_norm;
    last_diagnostics_.residual_variance =
        total_correspondences > 0 ? final_residual_sum / static_cast<double>(total_correspondences)
                                  : 0.0;
    last_diagnostics_.condition_number = condition_number;

    // Compute pose covariance: Cov = sigma^2 * (J^T J)^{-1}
    if (total_correspondences > 6) {
        Eigen::Matrix6d JTJ_regularized = JTJ_final + Eigen::Matrix6d::Identity() * 1e-6;
        pose_covariance = residual_variance * JTJ_regularized.inverse();

        constexpr double min_trans_var = 1e-6;
        constexpr double max_trans_var = 1.0;
        constexpr double min_rot_var = 1e-8;
        constexpr double max_rot_var = 0.01;

        for (int i = 0; i < 3; ++i) {
            pose_covariance(i, i) = std::clamp(pose_covariance(i, i), min_trans_var, max_trans_var);
        }
        for (int i = 3; i < 6; ++i) {
            pose_covariance(i, i) = std::clamp(pose_covariance(i, i), min_rot_var, max_rot_var);
        }
    }

    return std::make_tuple(T_icp * initial_guess, pose_covariance);
}

}  // namespace kiss_icp
