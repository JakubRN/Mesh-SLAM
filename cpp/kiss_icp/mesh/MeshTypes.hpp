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
#include <Eigen/Dense>
#include <cmath>

namespace kiss_icp::mesh {

/// Primary scalar type for mesh geometry - using double for consistency with cpp/ codebase
using Scalar = double;

/// 3D vector type for mesh vertex coordinates and directions
using Vec3 = Eigen::Vector3d;

/// 3x3 matrix type for covariances and transformations
using Mat3 = Eigen::Matrix3d;

/// Unaligned 3x3 matrix for storage efficiency in mesh structures
using Mat3Unaligned = Eigen::Matrix<Scalar, 3, 3, Eigen::DontAlign>;

/// 7-element covariance matrix for position (3) + quaternion (4)
constexpr int kPositionQuatSize = 7;
using CovarianceMatrix = Eigen::Matrix<Scalar, kPositionQuatSize, kPositionQuatSize>;

/// 6-element covariance matrix for position (3) + RPY (3)
constexpr int kPositionRpySize = 6;
using RpyCovarianceMatrix = Eigen::Matrix<Scalar, kPositionRpySize, kPositionRpySize>;

//------------------------------------------------------------------------------
// Helper functions replacing custom Vector class methods
//------------------------------------------------------------------------------

/// Compute Euclidean distance between two 3D points
inline Scalar distance(const Vec3 &a, const Vec3 &b) { return (a - b).norm(); }

/// Project vector v onto the direction defined by 'onto' (scalar projection result as vector)
/// Returns the component of v in the direction of 'onto'
inline Vec3 scalarProjection(const Vec3 &v, const Vec3 &onto) {
    Scalar onto_len = onto.norm();
    if (onto_len < 1e-12) return Vec3::Zero();
    Vec3 onto_normalized = onto / onto_len;
    return onto_normalized * (v.dot(onto) / onto_len);
}

/// Get the length of the scalar projection of v onto direction b
inline Scalar scalarProjectionLength(const Vec3 &v, const Vec3 &b) {
    Scalar b_len = b.norm();
    if (b_len < 1e-12) return 0.0;
    return v.dot(b) / b_len;
}

/// Get the component of v perpendicular to the plane normal defined by 'planeNormal'
/// This is: projection_onto_normal - v  (which gives the perpendicular part)
/// Note: Original implementation was: getScalarProjection(b) - *this
/// So this returns the perpendicular component as: scalarProjection(v, planeNormal) - v
inline Vec3 perpendicularProjection(const Vec3 &v, const Vec3 &planeNormal) {
    return scalarProjection(v, planeNormal) - v;
}

/// Normalize a vector, returning zero vector if length is too small
inline Vec3 safeNormalize(const Vec3 &v) {
    Scalar len = v.norm();
    if (len < 1e-12) return Vec3::Zero();
    return v / len;
}

}  // namespace kiss_icp::mesh
