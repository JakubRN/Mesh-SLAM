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
#include <stack>
#include <tuple>
#include <unordered_set>
#include <vector>

#include "Map.hpp"
#include "MapHelperFunctions.hpp"
#include "MeshTypes.hpp"
#include "Point.hpp"
#include "Rotation.hpp"
#include "SparseGrid3D.hpp"

#ifdef KISS_ICP_DEBUG_MESH
#include "MapHistoryManager.hpp"
#endif

namespace kiss_icp::mesh {

/// Main class for incremental mesh building from point cloud data.
/// Handles the logic of adding points to the mesh, creating triangles,
/// and maintaining mesh topology.
class MapBuilder {
public:
    /// Scanner pose data including position and rotation
    struct PositionData {
        Vec3 position;
        QuaternionRotation rotation;
    };

private:
    /// Data associated with free points waiting to be integrated
    struct FreePointData {
        PositionData scannerPos;
        Scalar timestamp;
        Mat3 pointCovariance;
        size_t nextPointIndex;
        bool diamond_rejected = false;  // suppress re-seeding from rejected diamond clusters
    };

    // Configuration parameters
    Scalar maxMapExpansionRadius_ = 0.4;
    Scalar triangleQueryRadius_ = 0.3;
    Scalar minLooseTriangleLength_ = 0.3 * 0.3;
    Scalar buildingQueryRadius_ = 0.3;
    unsigned neighboursToBuildLooseTriangle_ = 5;
    Scalar tooLargeAngle_ = 0.97 * M_PI;
    Scalar tooSmallAngle_ = 0.03 * M_PI;
    Scalar timeThreshold_ = 2.0;

    /// Covariance threshold below which triangles are permanently frozen (0 = disabled)
    Scalar freeze_covariance_threshold_ = 0.0;

    /// Set of triangle IDs updated in current frame (for once-per-frame limiting)
    std::unordered_set<size_t> updated_triangles_this_frame_;
    bool limit_one_update_per_triangle_ = false;

    // Diagnostic counters (reset per beginFrame)
    struct FrameDiagnostics {
        size_t total_points = 0;
        size_t no_triangle = 0;         // no triangle within query radius
        size_t face_updated = 0;        // face hit → Kalman update performed
        size_t face_frozen = 0;         // face hit → triangle frozen, skipped
        size_t face_once_per_frame = 0; // face hit → already updated this frame
        size_t face_innovation_gate = 0;// face hit → innovation too large
        size_t edge_updated = 0;        // complete edge → Kalman update performed
        size_t edge_frozen = 0;         // complete edge → frozen
        size_t edge_once_per_frame = 0; // complete edge → already updated
        size_t vertex_updated = 0;      // complete vertex → Kalman update performed
        size_t vertex_frozen = 0;       // complete vertex → frozen
        size_t vertex_once_per_frame = 0; // complete vertex → already updated
        size_t edge_incomplete_build = 0;  // incomplete edge/vertex → tried to build
        size_t skip_kalman = 0;         // perturbation skip
        size_t loose_tri_built = 0;                  // diamond loose triangle successfully built
        size_t loose_tri_reject_cluster_shape = 0;   // diamond rejected by planarity/extent gate
        size_t loose_tri_reject_view_angle = 0;      // diamond rejected by per-triangle view angle
        size_t loose_tri_reject_quality = 0;         // diamond rejected by area/aspect quality gate
        size_t loose_tri_seed_filtered_by_flag = 0;  // would-be seed members suppressed by flag
    } frame_diag_;

    void resetFrameDiagnostics() {
        frame_diag_ = FrameDiagnostics{};
    }

    // Free point management
    std::vector<FreePointData> freePointData_;
    std::stack<size_t> indexesOfRemovedPoints_;
    size_t oldestPoint_ = 0;
    size_t newestPoint_ = 0;

    // Private methods for mesh building
    void addFreePoint(PositionData &scannerPosition,
                      Vec3 &coords,
                      Scalar timestamp,
                      Mat3 &pointCovariance);
    void manageLastFreePoint(size_t newPoint);
    void removeFreePoint(size_t index);

    void updateTriangle(TriangleQueryResult &triangleData,
                        const Vec3 &scannedPoint,
                        const PositionData &scannerPos,
                        const Mat3 &pointCovariance);

    void createLooseTriangle(Vec3 &scannerPos, std::vector<size_t> &freeNeighbours);

    bool createNewTriangles(Vec3 &scannerReferencePosition,
                            Point &scanPoint,
                            std::vector<size_t> &nonCompletedVerts);

    bool commonEdgeExists(size_t fst, size_t second, bool debug = false);
    bool verticesJoin(size_t first, size_t second, bool clockwise);

    size_t iterateClockwise(Point &scanPoint,
                            Vec3 &referenceNormal,
                            Vec3 &referencePoint,
                            std::vector<std::tuple<size_t, double>> &nonCompletedVertsSorted,
                            int &trianglesBuilt);

    size_t iterateCounterClockwise(Point &scanPoint,
                                   Vec3 &referenceNormal,
                                   Vec3 &referencePoint,
                                   std::vector<std::tuple<size_t, double>> &nonCompletedVertsSorted,
                                   int &trianglesBuilt,
                                   size_t &lastBuiltVertex);

    void tryHoleClosing(size_t &mergeVertex, Vec3 &referencePosition);
    void closeHoleWithCentroid(Vec3 &centroid,
                               Vec3 &referencePosition,
                               std::vector<size_t> &vertices,
                               std::vector<size_t> &edges);

public:
    /// Grid for spatial indexing of free points
    SparseGrid3D freePointGrid;

    /// List of free points not yet integrated into the mesh
    std::vector<Point> freePointList;

    /// The mesh map being built
    Map currentMap;

    /// Access per-frame diagnostics
    const FrameDiagnostics &frameDiagnostics() const { return frame_diag_; }

#ifdef KISS_ICP_DEBUG_MESH
    /// History manager for debugging
    MapHistoryManager history;
#endif

    /// Constructor with custom edge length and mesh building parameters.
    /// All parameters must be explicitly provided.
    /// @param maxEdge Maximum edge length for triangles (scales query radii)
    /// @param initialSize Initial capacity for map data structures
    /// @param neighboursToBuild Min free points required to seed a loose triangle
    /// @param expansionScale Multiplier for maxMapExpansionRadius_ = maxEdge * expansionScale
    /// @param freePointTimeThreshold Expiration time in seconds for free points
    /// @param freezeCovarianceThreshold Freeze threshold for triangle vertex covariance (0 =
    /// disabled)
    MapBuilder(Scalar maxEdge,
               [[maybe_unused]] size_t initialSize,
               unsigned neighboursToBuild,
               Scalar expansionScale,
               Scalar freePointTimeThreshold,
               Scalar freezeCovarianceThreshold)
        : freePointGrid(maxEdge), currentMap(maxEdge, initialSize) {
#ifdef KISS_ICP_DEBUG_MESH
        currentMap.enableHistory();
#endif
        triangleQueryRadius_ = maxEdge;
        minLooseTriangleLength_ = maxEdge * 0.2;
        maxMapExpansionRadius_ = maxEdge * expansionScale;
        buildingQueryRadius_ = maxEdge;
        neighboursToBuildLooseTriangle_ = neighboursToBuild;
        timeThreshold_ = freePointTimeThreshold;
        freeze_covariance_threshold_ = freezeCovarianceThreshold;
    }

    ~MapBuilder() {
#ifdef KISS_ICP_DEBUG_MESH
        history.dumpHistoryToTextFile("history.txt");
#endif
    }

    /// Get the number of neighbors required to build a loose triangle
    unsigned getNeighboursToBuildLooseTriangle() const { return neighboursToBuildLooseTriangle_; }

    /// Check if an angle is not fitting (too large or too small)
    bool isAngleNotFitting(Scalar angle) const;

    /// Check if an angle is too large
    bool angleTooLarge(Scalar angle) const;

    /// Check if an angle is too small
    bool angleTooSmall(Scalar angle) const;

    /// Triangle-quality gate hook, wired into the triangle-build predicates.
    /// Currently applies no criteria, so all triangles are accepted.
    bool triangleQualityNotFitting(const Point &p0,
                                   const Point &p1,
                                   const Point &p2) const;

    /// Overload for callsites that have raw vertex positions (e.g. the diamond
    /// builder, before any addPoint).
    bool triangleQualityNotFitting(const Vec3 &v0, const Vec3 &v1, const Vec3 &v2) const;

    /// Main entry point: update the map from a single point in global coordinates.
    /// This handles the logic of finding the closest triangle, updating it,
    /// or creating new mesh elements.
    ///
    /// @param coords Point coordinates in global frame
    /// @param pointCovariance Point measurement covariance (already includes pose uncertainty)
    /// @param scannerPos Scanner position
    /// @param scannerRot Scanner rotation (quaternion)
    /// @param timestamp Measurement timestamp
    /// @return true if a new triangle was created
    bool updateMapFromPointGlobal(Vec3 &coords,
                                  Mat3 &pointCovariance,
                                  Vec3 &scannerPos,
                                  QuaternionRotation &scannerRot,
                                  Scalar timestamp,
                                  bool skip_kalman_update);

    /// Clear per-frame state and optionally enable once-per-frame update limiting
    void beginFrame(bool limit_one_update = false) {
        updated_triangles_this_frame_.clear();
        limit_one_update_per_triangle_ = limit_one_update;
        resetFrameDiagnostics();
    }

    /// Process all accumulated free points and try to integrate them into the mesh
    void updateMapFromFreePoints();
};

}  // namespace kiss_icp::mesh
