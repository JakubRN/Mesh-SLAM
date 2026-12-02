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
#include <vector>

#include "MeshTypes.hpp"

namespace kiss_icp::mesh {

class Triangle;
class Point;
class Map;

/// Represents an edge in the triangular mesh.
/// Each edge connects two vertices and can be shared by up to two triangle faces.
class Edge {
    size_t id_;

public:
    /// IDs of the two endpoint vertices
    size_t verticesID[2] = {};

    /// IDs of adjacent triangle faces (0, 1, or 2 faces)
    std::vector<size_t> faces;

    /// Covariance matrix for edge correlation between vertices
    Mat3Unaligned covariance = Mat3::Zero();

    bool isRemoved = false;

    /// Default constructor: invalid edge ID
    Edge();

    /// Construct edge between two vertices with given ID
    Edge(size_t firstPoint, size_t secondPoint, size_t id);

    // Accessors
    size_t getId() const { return id_; }
    void setId(size_t id) { id_ = id; }

    /// Check if vertex is one of the edge's endpoints
    bool containsVertex(size_t v) const { return verticesID[0] == v || verticesID[1] == v; }

    /// Check if edge has two adjacent faces (is complete/interior)
    bool isComplete() const { return faces.size() == 2; }

    /// Compute distance from a point to this edge, projected onto a plane
    /// @param point The query point
    /// @param planeNormal Normal of the projection plane
    /// @param pointList Array of all mesh vertices
    Scalar getDistanceToPointProjected(const Vec3 &point,
                                       const Vec3 &planeNormal,
                                       const Point *pointList) const;

    /// Compute 3D distance from a point to this edge
    Scalar getDistanceToVector(const Vec3 &otherVertex, const Point *pointList) const;

    /// Get the index (0 or 1) of a vertex in this edge
    /// @throws if vertex is not part of this edge
    size_t getVertexIndex(size_t current) const;

    /// Get the other vertex of this edge
    size_t getOtherVertex(size_t current) const {
        return verticesID[getVertexIndex(current) == 0 ? 1 : 0];
    }

    /// Get the other face sharing this edge
    /// @return Face ID or size_t(-1) if edge has only one face
    size_t getOtherFace(size_t current) const;

    /// Get the index (0 or 1) of a face in this edge's face list
    /// @return Face index or size_t(-1) if not found
    size_t getFaceIndex(size_t current) const;

    /// Add a new face to this edge
    void addFace(size_t faceID);

    /// Remove a face from this edge
    void removeFace(size_t faceID);

    /// Get edge correlation matrix between two vertex indices
    Mat3 getEdgeCorrelation(size_t ind1, size_t ind2) const;

    /// Apply edge correlation matrix
    void applyEdgeCorrelation(size_t ind1, size_t ind2, const Mat3 &cor);

    friend std::ostream &operator<<(std::ostream &strm, const Edge &a);
};

}  // namespace kiss_icp::mesh
