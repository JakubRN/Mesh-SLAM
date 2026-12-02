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

#include <iostream>
#include <limits>

#include "DoublyLinkedList.hpp"
#include "MeshTypes.hpp"

namespace kiss_icp::mesh {

/// Flag value for temporary/invalid point IDs
constexpr size_t kTemporaryPointFlag = std::numeric_limits<size_t>::max();

/// Maximum number of edges that can be connected to a single vertex
constexpr size_t kMaximumEdgesCount = 30;

class Edge;

/// Represents a vertex (point) in the triangular mesh.
/// Each point stores its 3D coordinates, a unique ID, covariance matrix,
/// and a doubly-linked list of connected edge IDs (ordered around the vertex).
class Point {
    Vec3 coordinates_;
    size_t id_ = 0;
    bool is_complete_ = false;  // True if vertex is completely surrounded by triangles

public:
    bool isRemoved = false;

    /// Covariance matrix for the vertex position uncertainty
    Mat3Unaligned covariance;

    /// Ordered list of edge IDs connected to this vertex
    /// Edges are ordered clockwise/counter-clockwise around the vertex
    DoublyLinkedList<size_t, kMaximumEdgesCount> edgeList;

    /// Default constructor: coordinates at origin, identity covariance scaled
    Point();

    /// Full constructor with position, ID, and covariance
    Point(Scalar x, Scalar y, Scalar z, size_t id, const Mat3 &pointCovariance);

    // Accessors
    size_t getId() const { return id_; }
    Scalar getX() const { return coordinates_.x(); }
    Scalar getY() const { return coordinates_.y(); }
    Scalar getZ() const { return coordinates_.z(); }

    /// Get the coordinate vector (read-only reference)
    const Vec3 &getCoordinates() const { return coordinates_; }

    /// Add an edge to this vertex's edge list
    /// @param edgeId ID of the edge to add
    /// @param counter_clockwise If true, add to back; if false, add to front
    /// @return true if successful
    bool addEdge(size_t edgeId, bool counter_clockwise = false);

    /// Find the common edge between this vertex and another
    /// @return Edge ID if found, size_t(-1) otherwise
    size_t findCommonEdge(const Point &other) const;

    /// Calculate Euclidean distance to another point
    Scalar getDistance(const Point &other) const;

    /// Reassign vertex coordinates
    void reassignCoordinates(Scalar x, Scalar y, Scalar z);

    /// Reassign vertex coordinates from a vector
    void reassignCoordinates(const Vec3 &newCoords);

    /// Check if vertex is complete (surrounded by triangles)
    bool isComplete() const { return is_complete_; }

    /// Set the completion state of the vertex
    void setComplete(bool complete = true) { is_complete_ = complete; }

    /// Open the vertex at a specific edge (mark incomplete and reorder edge list)
    void openVertexInEdge(size_t edgeID);

    /// Check if any coordinate exceeds a threshold
    bool operator>(Scalar rhs) const;

    /// Vector from rhs to this point
    Vec3 operator-(const Point &rhs) const { return coordinates_ - rhs.coordinates_; }

    /// Implicit conversion to Vec3 (coordinates)
    operator Vec3() const { return coordinates_; }

    /// Implicit conversion to size_t (ID)
    operator size_t() const { return id_; }

    friend std::ostream &operator<<(std::ostream &strm, const Point &a);
};

}  // namespace kiss_icp::mesh
