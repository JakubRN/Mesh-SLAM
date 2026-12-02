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

#include "MeshTypes.hpp"

namespace kiss_icp::mesh {

class Point;
class Edge;
class Map;

/// Describes which part of a triangle is closest to a query point
enum class PointToTriangleRelation {
    face,     ///< Point projects onto the triangle face
    edge12,   ///< Point is closest to edge between vertices 1-2
    edge23,   ///< Point is closest to edge between vertices 2-3
    edge31,   ///< Point is closest to edge between vertices 3-1
    vertex1,  ///< Point is closest to vertex 1
    vertex2,  ///< Point is closest to vertex 2
    vertex3   ///< Point is closest to vertex 3
};

/// Describes how a triangle was created in the mesh
enum class TriangleOrigin {
    diamond,          ///< Initial "diamond" creation from free points
    expansion,        ///< Mesh expansion from new scan point
    meshMerge,        ///< Merging two mesh fronts
    mapClosing,       ///< Closing a gap in the mesh
    vertexReduction,  ///< Created during vertex join/reduction
    edgeFlip,         ///< Created during edge flip operation
    holeClosing,      ///< Closing a hole in the mesh
    brokenTriangle    ///< Marked as potentially broken
};

struct triangleToPointData;

/// Represents a triangle face in the mesh.
/// Each triangle has three vertices (counter-clockwise when viewed from outside),
/// three edges, and tracks how it was created.
class Triangle {
    size_t id_;

    // Welford accumulators for the along-normal innovation (signed plane
    // distance) of scan points that corrected this triangle. Used ONLY on the
    // odometry side to estimate measured surface precision — never feeds back
    // into the Kalman covariance update.
    double innovationMean_ = 0.0;
    double innovationM2_ = 0.0;
    size_t innovationCount_ = 0;

public:
    /// IDs of the three vertices (ordered counter-clockwise for outward normal)
    size_t verticesID[3];

    /// IDs of the three edges
    /// edgesID[0] connects verticesID[0]-verticesID[1]
    /// edgesID[1] connects verticesID[1]-verticesID[2]
    /// edgesID[2] connects verticesID[2]-verticesID[0]
    size_t edgesID[3];

    /// How this triangle was created
    TriangleOrigin origin = TriangleOrigin::diamond;

    bool isRemoved = false;

    /// Number of Kalman filter corrections applied to this triangle
    size_t numberOfCorrections = 0;

    /// Counter for broken triangle detection
    size_t brokenTriangleCounter = 0;

    /// True if all vertex covariances have converged below freeze threshold.
    /// Frozen triangles skip Kalman updates entirely.
    bool frozen_ = false;

    /// Default constructor: invalid triangle
    Triangle();

    /// Full constructor
    /// @param trianglePoints Array of 3 vertex IDs
    /// @param givenEdges Array of 3 edge IDs
    /// @param referencePoint Scanner position (for normal orientation)
    /// @param id Triangle ID
    /// @param myMap Reference to the mesh map
    /// @param flipNormal If true, orient normal away from referencePoint
    /// @param debug Enable debug output
    /// @param origin How this triangle was created
    Triangle(const size_t trianglePoints[3],
             const size_t givenEdges[3],
             const Vec3 &referencePoint,
             size_t id,
             Map &myMap,
             bool flipNormal = true,
             bool debug = false,
             TriangleOrigin origin = TriangleOrigin::diamond);

    // Accessors
    size_t getId() const { return id_; }

    /// Mark triangle as potentially broken (for cleanup)
    void broken(Map &currentMap);

    /// Check if a point is behind the triangle's plane (on the back side)
    bool pointBehindTrianglePlane(const Vec3 &reference, const Point *pointList) const;

    /// Compute distance and relation from a point to this triangle
    triangleToPointData getDistanceToPoint(const Vec3 &ref, const Point *meshVerticesList) const;

    /// Get signed distance from a point to the triangle's plane
    /// Positive = in front, Negative = behind
    Scalar getDistanceToPlane(const Vec3 &ref, const Point *meshVerticesList) const;

    /// Compute the triangle's unit normal vector
    Vec3 getNormal(const Point *pointList) const;

    /// Compute normal from three points
    Vec3 getNormal(const Point &a, const Point &b, const Point &c) const;

    /// Check if this triangle's normal is flipped relative to neighbors
    bool isNormalFlipped(Point *pointList, Edge *edgeList, Triangle *triangleList) const;

    /// Get the edge array index for a given edge
    size_t getNewEdgeIndex(const Edge *e) const;

    /// Get the vertex array index for a given vertex ID
    size_t getVertexIndex(size_t p_i) const;

    /// Check if a vertex is part of this triangle
    bool vertexIsPartOfTriangle(size_t p_i) const;

    /// Get the third vertex given two vertices
    size_t getThirdVertex(size_t first, size_t second) const;

    /// Get the edge between two vertices
    size_t getEdgeBetweenVertices(size_t first, size_t second) const;

    /// Check if point update conditions are met for a given relation
    static bool pointUpdateConditionsMet(PointToTriangleRelation relation, int index);

    /// Project a point onto the triangle's plane
    Vec3 projectPointOntoTrianglePlane(const Vec3 &pt, const Map &data) const;

    /// Get the combined covariance matrix for the triangle's vertices
    Mat3 getTriangleCovariance(const Map &currentMap) const;

    /// Apply updated covariance to triangle vertices
    void applyTriangleCovariance(Mat3 &triangleCovariance, Map &currentMap);

    /// Fold one along-normal innovation sample into the running variance
    /// (Welford). Call once per committed Kalman correction. Odometry-only
    /// statistic — does not affect the covariance update.
    void recordInnovation(Scalar innovation) {
        ++innovationCount_;
        const Scalar delta = innovation - innovationMean_;
        innovationMean_ += delta / static_cast<Scalar>(innovationCount_);
        const Scalar delta2 = innovation - innovationMean_;
        innovationM2_ += delta * delta2;
    }

    /// Sample variance of the recorded along-normal innovations (0 if <2 samples).
    /// A data-driven estimate of how noisy the input points were around this surface.
    Scalar innovationVariance() const {
        return innovationCount_ > 1 ? innovationM2_ / static_cast<Scalar>(innovationCount_ - 1)
                                    : Scalar(0);
    }

    /// Number of innovation samples folded in (equals committed corrections).
    size_t innovationSampleCount() const { return innovationCount_; }

    /// Discard the accumulated innovation statistics. Call when the triangle's
    /// geometry changes in place (e.g. vertex reduction) so the running variance
    /// is not carried across incompatible surfaces.
    void resetInnovation() {
        innovationMean_ = 0.0;
        innovationM2_ = 0.0;
        innovationCount_ = 0;
    }

    friend std::ostream &operator<<(std::ostream &strm, const Triangle &a);
};

/// Result of triangle-to-point distance query
struct triangleToPointData {
    Scalar distance;
    PointToTriangleRelation relation;
    const Triangle *data;

    triangleToPointData() : distance(0), relation(PointToTriangleRelation::face), data(nullptr) {}

    triangleToPointData(Scalar d, PointToTriangleRelation r, const Triangle *t)
        : distance(d), relation(r), data(t) {}
};

}  // namespace kiss_icp::mesh
