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

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <cmath>
#include <iostream>

#include "MeshTypes.hpp"

namespace kiss_icp::mesh {

class QuaternionRotation;

/// Euler rotation representation (ZYX rotation order: yaw, pitch, roll)
class EulerRotation {
    friend class QuaternionRotation;

    Scalar roll_, pitch_, yaw_;

public:
    Scalar roll() const { return roll_; }
    Scalar pitch() const { return pitch_; }
    Scalar yaw() const { return yaw_; }

    /// Default constructor: all angles zero
    EulerRotation() : roll_(0), pitch_(0), yaw_(0) {}

    /// Construct with roll, pitch, yaw angles (in radians)
    EulerRotation(Scalar roll, Scalar pitch, Scalar yaw) : roll_(roll), pitch_(pitch), yaw_(yaw) {}

    /// Reassign rotation angles
    void reassignRotation(Scalar roll, Scalar pitch, Scalar yaw) {
        roll_ = roll;
        pitch_ = pitch;
        yaw_ = yaw;
    }

    friend std::ostream &operator<<(std::ostream &strm, const EulerRotation &a) {
        return strm << a.roll_ << ", " << a.pitch_ << ", " << a.yaw_;
    }
};

/// Quaternion rotation representation (w, x, y, z)
class QuaternionRotation {
    Scalar w_, x_, y_, z_;

public:
    /// Normalize the quaternion in-place
    QuaternionRotation &norm() {
        const Scalar sum = std::sqrt(w_ * w_ + x_ * x_ + y_ * y_ + z_ * z_);
        if (sum > 1e-12) {
            w_ /= sum;
            x_ /= sum;
            y_ /= sum;
            z_ /= sum;
        }
        return *this;
    }

    /// Default constructor: identity rotation (w=1, x=y=z=0)
    QuaternionRotation() : w_(1), x_(0), y_(0), z_(0) {}

    /// Construct with explicit quaternion components
    QuaternionRotation(Scalar w, Scalar x, Scalar y, Scalar z) : w_(w), x_(x), y_(y), z_(z) {}

    /// Reassign quaternion components
    void reassignRotation(Scalar w, Scalar x, Scalar y, Scalar z) {
        w_ = w;
        x_ = x;
        y_ = y;
        z_ = z;
    }

    /// Construct quaternion from Euler rotation (ZYX order)
    explicit QuaternionRotation(const EulerRotation &euler) {
        constexpr Scalar half = 0.5;
        const Scalar cy = std::cos(euler.yaw() * half);
        const Scalar sy = std::sin(euler.yaw() * half);
        const Scalar cr = std::cos(euler.roll() * half);
        const Scalar sr = std::sin(euler.roll() * half);
        const Scalar cp = std::cos(euler.pitch() * half);
        const Scalar sp = std::sin(euler.pitch() * half);

        w_ = cy * cr * cp + sy * sr * sp;
        x_ = cy * sr * cp - sy * cr * sp;
        y_ = cy * cr * sp + sy * sr * cp;
        z_ = sy * cr * cp - cy * sr * sp;
    }

    /// Convert to Euler rotation (ZYX order)
    EulerRotation toEuler() const {
        Eigen::Quaternion<Scalar> q(w_, x_, y_, z_);
        auto euler = q.toRotationMatrix().eulerAngles(2, 1, 0);
        return EulerRotation(euler(2), euler(1), euler(0));
    }

    // Accessors
    Scalar getW() const { return w_; }
    Scalar getX() const { return x_; }
    Scalar getY() const { return y_; }
    Scalar getZ() const { return z_; }

    /// Return the conjugate quaternion (inverse rotation for unit quaternions)
    QuaternionRotation conjugate() const { return QuaternionRotation(w_, -x_, -y_, -z_); }

    /// Quaternion multiplication (rotation composition)
    QuaternionRotation operator*(const QuaternionRotation &rhs) const {
        const QuaternionRotation &q1 = *this;
        const QuaternionRotation &q2 = rhs;
        const Scalar lx = q1.x_ * q2.w_ + q1.y_ * q2.z_ - q1.z_ * q2.y_ + q1.w_ * q2.x_;
        const Scalar ly = -q1.x_ * q2.z_ + q1.y_ * q2.w_ + q1.z_ * q2.x_ + q1.w_ * q2.y_;
        const Scalar lz = q1.x_ * q2.y_ - q1.y_ * q2.x_ + q1.z_ * q2.w_ + q1.w_ * q2.z_;
        const Scalar lw = -q1.x_ * q2.x_ - q1.y_ * q2.y_ - q1.z_ * q2.z_ + q1.w_ * q2.w_;
        return QuaternionRotation(lw, lx, ly, lz);
    }

    /// Quaternion addition
    QuaternionRotation operator+(const QuaternionRotation &rhs) const {
        return QuaternionRotation(w_ + rhs.w_, x_ + rhs.x_, y_ + rhs.y_, z_ + rhs.z_);
    }

    /// Quaternion subtraction
    QuaternionRotation operator-(const QuaternionRotation &rhs) const {
        return QuaternionRotation(w_ - rhs.w_, x_ - rhs.x_, y_ - rhs.y_, z_ - rhs.z_);
    }

    friend std::ostream &operator<<(std::ostream &strm, const QuaternionRotation &a) {
        return strm << a.w_ << ", " << a.x_ << ", " << a.y_ << ", " << a.z_;
    }
};

}  // namespace kiss_icp::mesh
