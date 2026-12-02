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

#include "Point.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace kiss_icp::mesh {

Point::Point() {
    coordinates_ = Vec3::Zero();
    covariance.setIdentity();
    covariance *= 0.0025;  // Initial covariance: 5cm std dev
}

Point::Point(
    const Scalar x, const Scalar y, const Scalar z, const size_t id, const Mat3 &pointCovariance)
    : coordinates_(x, y, z), id_(id), covariance(pointCovariance) {
    // Use the provided point covariance - this allows proper propagation
    // of sensor and pose uncertainty through the mesh
}

bool Point::addEdge(size_t edgeId, bool counter_clockwise) {
    if (counter_clockwise) {
        if (edgeList.push_back(edgeId)) {
            return true;
        } else {
            throw std::runtime_error("Edge list full for vertex " + std::to_string(id_));
        }
    } else {
        if (edgeList.push_front(edgeId)) {
            return true;
        } else {
            throw std::runtime_error("Edge list full for vertex " + std::to_string(id_));
        }
    }
}

size_t Point::findCommonEdge(const Point &other) const {
    for (const auto &currentId : edgeList) {
        for (const auto &otherId : other.edgeList) {
            if (currentId == otherId) {
                return currentId;
            }
        }
    }
    return static_cast<size_t>(-1);
}

Scalar Point::getDistance(const Point &other) const {
    return distance(coordinates_, other.coordinates_);
}

void Point::reassignCoordinates(Scalar x, Scalar y, Scalar z) { coordinates_ = Vec3(x, y, z); }

void Point::reassignCoordinates(const Vec3 &newCoords) { coordinates_ = newCoords; }

void Point::openVertexInEdge(size_t edgeID) {
    is_complete_ = false;
    auto stop_counter = edgeList.size();
    // Rotate edge list so that edgeID is at the back
    while (edgeList.back() != edgeID && --stop_counter > 0) {
        auto tmp = edgeList.back();
        edgeList.pop_back();
        edgeList.push_front(tmp);
    }
}

bool Point::operator>(const Scalar rhs) const {
    return coordinates_.x() > rhs || coordinates_.y() > rhs || coordinates_.z() > rhs;
}

std::ostream &operator<<(std::ostream &strm, const Point &a) {
    return strm << " Point ( " << a.coordinates_.x() << ", " << a.coordinates_.y() << ", "
                << a.coordinates_.z() << ", Id: " << a.getId() << ") ";
}

}  // namespace kiss_icp::mesh
