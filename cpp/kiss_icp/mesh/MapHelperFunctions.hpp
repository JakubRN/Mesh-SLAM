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
#include <cmath>
#include <functional>
#include <tuple>
#include <vector>

#include "Map.hpp"
#include "MeshTypes.hpp"
#include "Point.hpp"
#include "Rotation.hpp"
#include "Triangle.hpp"

namespace kiss_icp::mesh {

/// Position + Quaternion covariance matrix (7x7)
constexpr int POSITION_QUAT_VECTOR = 7;
using CovarianceMatrix = Eigen::Matrix<Scalar, POSITION_QUAT_VECTOR, POSITION_QUAT_VECTOR>;

/// Position + RPY covariance matrix (6x6)
constexpr int POSITION_RPY_VECTOR = 6;
using RpyCovarianceMatrix = Eigen::Matrix<Scalar, POSITION_RPY_VECTOR, POSITION_RPY_VECTOR>;

/// Compute innovation covariance for Kalman filter update.
/// Returns the innovation variance and the Jacobian with respect to triangle vertices.
///
/// @param scannedPointGlobal The scanned point in global coordinates
/// @param hitTriangle The triangle that was hit
/// @param pos Scanner position
/// @param rot Scanner rotation (quaternion)
/// @param mapReference Reference to the map
/// @param pointCovariance Point measurement covariance (includes pose uncertainty)
/// @return Tuple of (innovation variance, map Jacobian)
std::tuple<Scalar, Eigen::Matrix<Scalar, 1, 3>> getInnovationCovariance(
    const Vec3 &scannedPointGlobal,
    const Triangle &hitTriangle,
    const Vec3 &pos,
    const QuaternionRotation &rot,
    const Map &mapReference,
    const Mat3 &pointCovariance);

/// Check if triangle angles would be invalid with the given vertices.
/// @param scanPoint New point being added
/// @param buildPoint First existing point
/// @param otherBuildPoint Second existing point
/// @param comparator Function that returns true if an angle is invalid
/// @return true if any angle fails the comparator check
bool anglesNotFitting(const Point &scanPoint,
                      const Point &buildPoint,
                      const Point &otherBuildPoint,
                      std::function<bool(Scalar)> comparator);

/// Check if conditions for triangle update are met.
/// @param closestTriangleRel Query result from getClosestTriangle
/// @param currentMap Reference to the map
/// @return true if triangle can be updated
bool triangleUpdateConditionsMet(const TriangleQueryResult &closestTriangleRel,
                                 const Map &currentMap);

/// Perform edge flip on the build edge side.
/// This operation improves triangle quality by flipping edges when the
/// Delaunay condition is violated.
///
/// @param scannerReferencePosition Scanner position for normal reference
/// @param lastBuiltVertex ID of the last vertex that was built
/// @param counter_clockwise Direction of iteration
/// @param scanPoint The new scan point
/// @param buildPoint The current build point
/// @param otherBuildPoint The other build point
/// @param currentMap Reference to the map
/// @return true if edge was flipped
bool edgeFlipBuildEdge(const Vec3 &scannerReferencePosition,
                       size_t lastBuiltVertex,
                       bool counter_clockwise,
                       Point &scanPoint,
                       Point &buildPoint,
                       Point &otherBuildPoint,
                       Map &currentMap);

/// Perform edge flip on the scan edge side.
/// @param scannerReferencePosition Scanner position for normal reference
/// @param lastBuiltVertex ID of the last vertex that was built
/// @param counter_clockwise Direction of iteration
/// @param mapMerge Whether this is a map merge operation
/// @param scanPoint The new scan point
/// @param buildPoint The current build point
/// @param otherBuildPoint The other build point
/// @param currentMap Reference to the map
/// @return true if edge was flipped
bool edgeFlipScanEdge(const Vec3 &scannerReferencePosition,
                      size_t lastBuiltVertex,
                      bool counter_clockwise,
                      bool mapMerge,
                      Point &scanPoint,
                      Point &buildPoint,
                      Point &otherBuildPoint,
                      Map &currentMap);

/// Check if a triangle flip would be valid.
/// @param commonEdge The edge shared between triangles
/// @param pt1 First endpoint of common edge
/// @param pt2 Second endpoint of common edge
/// @param notCommon Vertex not on the common edge
/// @param otherTriangle The other triangle sharing the edge
/// @param referenceNormal Normal direction for orientation check
/// @param currentMap Reference to the map
/// @return true if flip would be valid
bool checkTriangleFlip(Edge &commonEdge,
                       Point &pt1,
                       Point &pt2,
                       Point &notCommon,
                       Triangle &otherTriangle,
                       const Vec3 &referenceNormal,
                       Map &currentMap);

/// Check if triangle vertices are facing the reference normal.
/// @param verts Array of 3 vertex IDs
/// @param currentMap Reference to the map
/// @param referenceNormal Normal direction to check against
/// @return true if the triangle normal faces the reference direction
bool verticesFacingNormal(const size_t *verts, Map &currentMap, const Vec3 &referenceNormal);

/// Check if a triangle can be built with the given vertices.
/// Verifies edge constraints and orientation.
/// @param verts Array of 3 vertex IDs
/// @param referenceNormal Normal direction for orientation
/// @param currentMap Reference to the map
/// @return true if triangle can be built
bool triangleCanBeBuilt(const size_t *verts, const Vec3 &referenceNormal, Map &currentMap);

/// Check for edge flip conditions in sorted vertex list.
/// @param verts Sorted vertices with angles
/// @param scanPoint The scan point
/// @param refNormal Reference normal
/// @param currentMap Reference to the map
/// @param buildingQueryRadius Search radius
/// @return true if an edge flip is needed
bool sortedEdgeFlippedOnTheOtherSide(std::vector<std::tuple<size_t, double>> &verts,
                                     Point &scanPoint,
                                     Vec3 &refNormal,
                                     Map &currentMap,
                                     Scalar buildingQueryRadius);

/// Iterate and mark broken triangles around a point.
/// @param point Point ID to check
/// @param currentMap Reference to the map
void iterateBrokenTriangles(size_t point, Map &currentMap);

/// Sort vertices by angle around a scan point.
/// Projects vertices onto a plane perpendicular to the reference normal
/// and sorts them by angle from a reference direction.
///
/// @param scanPoint Center point for sorting
/// @param referenceNormal Normal defining the projection plane
/// @param startingVertex Reference vertex for angle 0
/// @param nonCompletedVerts Vertices to sort
/// @param currentMap Reference to the map
/// @return Vector of (vertex ID, angle) pairs sorted by angle
std::vector<std::tuple<size_t, double>> sortVertices(const Vec3 &scanPoint,
                                                     const Vec3 &referenceNormal,
                                                     size_t startingVertex,
                                                     std::vector<size_t> &nonCompletedVerts,
                                                     Map &currentMap);

}  // namespace kiss_icp::mesh
