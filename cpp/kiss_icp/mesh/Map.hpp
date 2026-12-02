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

#include <array>
#include <limits>
#include <memory>
#include <set>
#include <vector>

#include "Edge.hpp"
#include "MeshTypes.hpp"
#include "Point.hpp"
#include "SparseGrid3D.hpp"
#include "Triangle.hpp"

#ifdef KISS_ICP_DEBUG_MESH
#include "MapHistoryManager.hpp"
#endif

namespace kiss_icp::mesh {

/// Data structure returned by getClosestTriangle
struct TriangleQueryResult {
    Scalar distance = std::numeric_limits<Scalar>::max();
    PointToTriangleRelation relation = PointToTriangleRelation::face;
    const Triangle *triangle = nullptr;

    bool isValid() const { return triangle != nullptr; }
};

/// Main mesh map class for nearest triangle queries.
/// Stores and manages all triangles, edges, and points.
class Map {
public:
    /// Container structure holding all mesh primitives
    struct MapContainers {
        std::vector<Triangle> mainTriangleList;
        std::vector<size_t> emptyTriangleIndexes;

        std::vector<Edge> mainEdgeList;
        std::vector<size_t> emptyEdgeIndexes;

        std::vector<Point> mainPointList;
        std::vector<size_t> emptyPointIndexes;
    };

private:
    Scalar maxEdgeLength_;
    Scalar minEdgeLength_;
    Scalar minTriangleUpdateDistance_;

    std::unique_ptr<SparseGrid3D> grid_;
    std::unique_ptr<MapContainers> mapData_;

    int numberOfNeighboursToSearch_ = 30;
    std::set<size_t> trianglesScheduledForRemoval_;

#ifdef KISS_ICP_DEBUG_MESH
    std::unique_ptr<MapHistoryManager> history_;
#endif

public:
    /// Constructor with configurable edge length and initial grid size
    explicit Map(Scalar maxEdge, [[maybe_unused]] size_t initialSize)
        : maxEdgeLength_(maxEdge),
          minEdgeLength_(maxEdge * 0.15),
          minTriangleUpdateDistance_(minEdgeLength_ * 0.2),
          grid_(std::make_unique<SparseGrid3D>(maxEdge)),
          mapData_(std::make_unique<MapContainers>()) {}

    // Prevent copying
    Map(const Map &) = delete;
    Map &operator=(const Map &) = delete;

    // Allow move
    Map(Map &&) = default;
    Map &operator=(Map &&) = default;

    ~Map() = default;

    // ========== Query Methods ==========

    /// Find the closest triangle to a scanned point within a radius
    /// @param scannedPosition The point to query
    /// @param radius Search radius
    /// @param shootingPosition The sensor position (for normal filtering)
    /// @return Query result with distance and triangle reference
    TriangleQueryResult getClosestTriangle(const Vec3 &scannedPosition,
                                           Scalar radius,
                                           const Vec3 &shootingPosition) const;

    /// Find non-completed vertices (boundary vertices) near a point
    /// @param scannedPosition Query position
    /// @param radius Search radius
    /// @param shootingPosition Sensor position
    /// @return Vector of vertex IDs that are not complete
    std::vector<size_t> getNonCompletedVertices(const Vec3 &scannedPosition,
                                                Scalar radius,
                                                const Vec3 &shootingPosition) const;

    // ========== Accessors ==========

    Scalar getMinEdgeLength() const { return minEdgeLength_; }
    Scalar getMinTriangleUpdateDistance() const { return minTriangleUpdateDistance_; }
    Scalar getMaxEdge() const { return maxEdgeLength_; }
    bool isEmpty() const { return mapData_->mainTriangleList.empty(); }

    Point &getPoint(size_t id);
    const Point &getPoint(size_t id) const;
    bool pointOutOfRange(size_t id) const;

    Edge &getEdge(size_t id);
    const Edge &getEdge(size_t id) const;

    Triangle &getTriangle(size_t id);
    const Triangle &getTriangle(size_t id) const;
    bool triangleOutOfRange(size_t id) const;

    Triangle &getNewestTriangle();
    const Triangle &getNewestTriangle() const;

    /// Get raw pointer to point array (for grid queries)
    Point *getMeshVertices();
    const Point *getMeshVertices() const;

    std::vector<Point> &getMeshVerticesVector() { return mapData_->mainPointList; }
    const std::vector<Point> &getMeshVerticesVector() const { return mapData_->mainPointList; }

    Edge *getMeshEdges();
    const Edge *getMeshEdges() const;

    Triangle *getMeshTriangles();
    const Triangle *getMeshTriangles() const;

    std::vector<Triangle> &getMeshTrianglesVector() { return mapData_->mainTriangleList; }
    const std::vector<Triangle> &getMeshTrianglesVector() const {
        return mapData_->mainTriangleList;
    }

    SparseGrid3D *getGrid() { return grid_.get(); }
    const SparseGrid3D *getGrid() const { return grid_.get(); }

    // ========== Modification Methods ==========

    /// Add a point to the map
    /// @param x, y, z Coordinates
    /// @param pointCovariance Initial covariance matrix
    /// @return Index of the added point
    size_t addPoint(Scalar x,
                    Scalar y,
                    Scalar z,
                    const Mat3 &pointCovariance = Mat3::Identity() * 0.0025);

    /// Add a point to the map with default covariance
    size_t addPoint(const Vec3 &pos);

    /// Add a triangle with automatic edge creation
    /// @param points Array of 3 vertex IDs
    /// @param referencePoint Reference position for normal orientation
    /// @return true if triangle was successfully added
    bool addTriangleAndEdges(std::array<size_t, 3> &points, const Vec3 &referencePoint);

    /// Check if triangle edges would violate length constraints
    bool triangleEdgesNotFitting(const size_t vertices[3]) const;

    /// Add an edge between two points
    size_t addEdge(size_t firstPoint, size_t secondPoint);

    /// Add a triangle with given vertices and edges
    size_t addTriangle(const size_t trianglePoints[3],
                       const size_t givenEdges[3],
                       const Vec3 &referencePoint,
                       bool flipNormal = true,
                       TriangleOrigin origin = TriangleOrigin::diamond);

    /// Remove an edge from the map
    void removeEdge(size_t index, bool removeRefs = true);

    /// Remove a point from the map
    void removePoint(size_t index);

    /// Remove a triangle from the map
    void removeTriangle(size_t index);

    /// Remove a triangle and clean up any orphaned edges/points
    void removeTriangleAndLooseData(size_t index);

    /// Remove all triangles connected to a point
    void removeAllTriangles(size_t point);

    // ========== Scheduled Removal ==========

    void scheduleTriangleRemoval(size_t id);
    void scheduleVertexRemoval(size_t id);
    void finalizeTriangleRemoval();

    // ========== Debug/IO Methods ==========

#ifdef KISS_ICP_DEBUG_MESH
    void enableHistory() { history_ = std::make_unique<MapHistoryManager>(); }
    MapHistoryManager *getHistory() { return history_.get(); }
    void dumpMapToFile(const std::string &path = "../output/");
#endif

    void dumpCovariancesToFile(const std::string &path);
    void dumpVertexCovarianceToFile(const std::string &path);
    void readCovariancesFromFile(const std::string &path);
};

}  // namespace kiss_icp::mesh
