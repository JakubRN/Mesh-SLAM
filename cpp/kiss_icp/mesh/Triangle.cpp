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

#include "Triangle.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#include "Edge.hpp"
#include "Map.hpp"
#include "Point.hpp"

namespace kiss_icp::mesh {

Triangle::Triangle() : id_(static_cast<size_t>(-1)), numberOfCorrections(0) {}

void Triangle::broken(Map &currentMap) {
    if (!isRemoved && origin != TriangleOrigin::brokenTriangle && ++brokenTriangleCounter > 8) {
        currentMap.scheduleTriangleRemoval(id_);
    }
}

bool Triangle::pointBehindTrianglePlane(const Vec3 &reference, const Point *pointList) const {
    Vec3 to_ref = reference - pointList[verticesID[0]].getCoordinates();
    Scalar result = to_ref.dot(getNormal(pointList));
    return result < 0;
}

triangleToPointData Triangle::getDistanceToPoint(const Vec3 &ref,
                                                 const Point *meshVerticesList) const {
    const Vec3 &a = meshVerticesList[verticesID[0]].getCoordinates();
    const Vec3 &b = meshVerticesList[verticesID[1]].getCoordinates();
    const Vec3 &c = meshVerticesList[verticesID[2]].getCoordinates();
    const Vec3 normal = getNormal(meshVerticesList);

    const Scalar lengthOfProjectionVector = getDistanceToPlane(ref, meshVerticesList);
    const Vec3 projectionVector = normal * (-lengthOfProjectionVector);
    const Vec3 projection = ref + projectionVector;

    // Edge vectors
    const Vec3 ab = b - a;
    const Vec3 bc = c - b;
    const Vec3 ca = a - c;

    // Vectors from projection to vertices
    const Vec3 pa = a - projection;
    const Vec3 pb = b - projection;
    const Vec3 pc = c - projection;

    // Compute signed areas to determine which region the projection falls in
    // These use cross products and dot with normal to get signed values
    // f1 checks if projection is on the correct side of the bisector at vertex a
    // f2 checks if projection is on the correct side of the bisector at vertex b
    // f3 checks if projection is on the correct side of the bisector at vertex c
    const Vec3 ab_norm = safeNormalize(ab);
    const Vec3 bc_norm = safeNormalize(bc);
    const Vec3 ca_norm = safeNormalize(ca);

    const Scalar f1 = (-ab_norm + ca_norm).cross(pa).dot(normal);
    const Scalar f2 = (-bc_norm + ab_norm).cross(pb).dot(normal);
    const Scalar f3 = (-ca_norm + bc_norm).cross(pc).dot(normal);

    // Check which Voronoi region the projection falls into
    if (f1 <= 0 && f2 > 0 && normal.dot(pa.cross(pb)) < 0) {
        // Projection is between vertex 1 and vertex 2 (edge 12 region)
        // Project onto edge ab to find closest point
        Vec3 projectionOntoLine = (ab.dot(-pa) / ab.dot(ab)) * ab;
        if (projectionOntoLine.dot(ab) < 0) {
            // Closest to vertex 1
            return {distance(ref, a), PointToTriangleRelation::vertex1, this};
        } else if (projectionOntoLine.norm() > ab.norm()) {
            // Closest to vertex 2
            return {distance(ref, b), PointToTriangleRelation::vertex2, this};
        }
        // Closest to edge 12
        return {distance(a + projectionOntoLine, ref), PointToTriangleRelation::edge12, this};

    } else if (f2 <= 0 && f3 > 0 && normal.dot(pb.cross(pc)) < 0) {
        // Projection is in edge 23 region
        Vec3 projectionOntoLine = (bc.dot(-pb) / bc.dot(bc)) * bc;
        if (projectionOntoLine.dot(bc) < 0) {
            return {distance(ref, b), PointToTriangleRelation::vertex2, this};
        } else if (projectionOntoLine.norm() > bc.norm()) {
            return {distance(ref, c), PointToTriangleRelation::vertex3, this};
        }
        return {distance(b + projectionOntoLine, ref), PointToTriangleRelation::edge23, this};

    } else if (f3 <= 0 && f1 > 0 && normal.dot(pc.cross(pa)) < 0) {
        // Projection is in edge 31 region
        Vec3 projectionOntoLine = (ca.dot(-pc) / ca.dot(ca)) * ca;
        if (projectionOntoLine.dot(ca) < 0) {
            return {distance(ref, c), PointToTriangleRelation::vertex3, this};
        } else if (projectionOntoLine.norm() > ca.norm()) {
            return {distance(ref, a), PointToTriangleRelation::vertex1, this};
        }
        return {distance(c + projectionOntoLine, ref), PointToTriangleRelation::edge31, this};

    } else {
        // Projection falls inside the triangle face
        return {std::abs(lengthOfProjectionVector), PointToTriangleRelation::face, this};
    }
}

Triangle::Triangle(const size_t trianglePoints[3],
                   const size_t givenEdges[3],
                   const Vec3 &referencePoint,
                   const size_t id,
                   Map &myMap,
                   bool flipNormal,
                   [[maybe_unused]] bool debug,
                   TriangleOrigin origin)
    : id_(id), origin(origin), numberOfCorrections(0) {
    // Copy vertex IDs
    for (int i = 0; i < 3; ++i) {
        verticesID[i] = trianglePoints[i];
    }

    // Orient vertices so normal points away from reference point
    if (flipNormal && pointBehindTrianglePlane(referencePoint, myMap.getMeshVertices())) {
        // Try swapping vertices to flip normal
        std::swap(verticesID[0], verticesID[1]);
        if (pointBehindTrianglePlane(referencePoint, myMap.getMeshVertices())) {
            std::swap(verticesID[1], verticesID[2]);
            if (pointBehindTrianglePlane(referencePoint, myMap.getMeshVertices())) {
                std::swap(verticesID[0], verticesID[2]);
                // If still wrong, the geometry is degenerate - silently accept
            }
        }
    }

    // Assign edges to correct positions based on which vertices they connect
    for (int i = 0; i < 3; ++i) {
        Edge &e = myMap.getEdge(givenEdges[i]);
        edgesID[getNewEdgeIndex(&e)] = e.getId();
        e.addFace(id_);
    }
}

Scalar Triangle::getDistanceToPlane(const Vec3 &ref, const Point *meshVerticesList) const {
    Vec3 normal = getNormal(meshVerticesList);
    Scalar d = meshVerticesList[verticesID[0]].getCoordinates().dot(normal);
    return ref.dot(normal) - d;
}

Vec3 Triangle::getNormal(const Point *pointList) const {
    const Point &a = pointList[verticesID[0]];
    const Point &b = pointList[verticesID[1]];
    const Point &c = pointList[verticesID[2]];
    return getNormal(a, b, c);
}

Vec3 Triangle::getNormal(const Point &a, const Point &b, const Point &c) const {
    Vec3 v1 = b.getCoordinates() - a.getCoordinates();
    Vec3 v2 = c.getCoordinates() - b.getCoordinates();
    return safeNormalize(v1.cross(v2));
}

bool Triangle::isNormalFlipped(Point *pointList, Edge *edgeList, Triangle *triangleList) const {
    for (size_t i = 0; i < 3; ++i) {
        size_t edge = edgesID[i];
        Edge &currentEdge = edgeList[edge];
        const Point &a = pointList[currentEdge.verticesID[0]];
        const Point &b = pointList[currentEdge.verticesID[1]];
        const Point &c =
            pointList[getThirdVertex(currentEdge.verticesID[0], currentEdge.verticesID[1])];
        Vec3 myEdgeNormal = getNormal(a, b, c);

        for (size_t face : currentEdge.faces) {
            if (face != id_) {
                Triangle &competitor = triangleList[face];
                const Point &_c = pointList[competitor.getThirdVertex(currentEdge.verticesID[0],
                                                                      currentEdge.verticesID[1])];
                Vec3 competitorEdgeNormal = competitor.getNormal(a, b, _c);

                Scalar myRelation = myEdgeNormal.dot(getNormal(pointList));
                Scalar competitorRelation =
                    competitorEdgeNormal.dot(competitor.getNormal(pointList));

                // Relations should have different signs if normals are consistent
                if ((myRelation > 0 && competitorRelation > 0) ||
                    (myRelation < 0 && competitorRelation < 0)) {
                    return true;
                }
            }
        }
    }
    return false;
}

size_t Triangle::getNewEdgeIndex(const Edge *e) const {
    if (e->containsVertex(verticesID[0]) && e->containsVertex(verticesID[1])) {
        return 0;  // Edge between v0 and v1
    } else if (e->containsVertex(verticesID[1]) && e->containsVertex(verticesID[2])) {
        return 1;  // Edge between v1 and v2
    } else if (e->containsVertex(verticesID[0]) && e->containsVertex(verticesID[2])) {
        return 2;  // Edge between v2 and v0
    } else {
        throw std::runtime_error("Triangle::getNewEdgeIndex: edge does not belong to triangle " +
                                 std::to_string(id_));
    }
}

size_t Triangle::getVertexIndex(size_t p_i) const {
    if (verticesID[0] == p_i) return 0;
    if (verticesID[1] == p_i) return 1;
    if (verticesID[2] == p_i) return 2;
    throw std::runtime_error("Triangle::getVertexIndex: vertex " + std::to_string(p_i) +
                             " not found in triangle " + std::to_string(id_));
}

bool Triangle::vertexIsPartOfTriangle(size_t p_i) const {
    return verticesID[0] == p_i || verticesID[1] == p_i || verticesID[2] == p_i;
}

size_t Triangle::getThirdVertex(size_t first, size_t second) const {
    if ((verticesID[0] == first || verticesID[0] == second) &&
        (verticesID[1] == first || verticesID[1] == second)) {
        return verticesID[2];
    } else if ((verticesID[1] == first || verticesID[1] == second) &&
               (verticesID[2] == first || verticesID[2] == second)) {
        return verticesID[0];
    } else if ((verticesID[0] == first || verticesID[0] == second) &&
               (verticesID[2] == first || verticesID[2] == second)) {
        return verticesID[1];
    } else {
        throw std::runtime_error("Triangle::getThirdVertex: vertices " + std::to_string(first) +
                                 ", " + std::to_string(second) + " not in triangle " +
                                 std::to_string(id_));
    }
}

size_t Triangle::getEdgeBetweenVertices(size_t first, size_t second) const {
    if ((verticesID[0] == first || verticesID[0] == second) &&
        (verticesID[1] == first || verticesID[1] == second)) {
        return edgesID[0];
    } else if ((verticesID[1] == first || verticesID[1] == second) &&
               (verticesID[2] == first || verticesID[2] == second)) {
        return edgesID[1];
    } else if ((verticesID[0] == first || verticesID[0] == second) &&
               (verticesID[2] == first || verticesID[2] == second)) {
        return edgesID[2];
    } else {
        throw std::runtime_error("Triangle::getEdgeBetweenVertices: vertices " +
                                 std::to_string(first) + ", " + std::to_string(second) +
                                 " not in triangle " + std::to_string(id_));
    }
}

bool Triangle::pointUpdateConditionsMet(PointToTriangleRelation relation, int index) {
    // Original implementation had commented-out logic, always returned true
    return true;
}

Vec3 Triangle::projectPointOntoTrianglePlane(const Vec3 &pt, const Map &data) const {
    Scalar dist = getDistanceToPlane(pt, data.getMeshVertices());
    Vec3 normal = getNormal(data.getMeshVertices());
    return pt - normal * dist;
}

Mat3 Triangle::getTriangleCovariance(const Map &currentMap) const {
    Mat3 triangleCovariance = Mat3::Zero();
    Scalar largest_cov = 0;

    // Get average covariance from each vertex (supports anisotropic 3x3)
    for (size_t i = 0; i < 3; i++) {
        Scalar cov = currentMap.getPoint(verticesID[i]).covariance.trace() / 3.0;
        if (cov > largest_cov) largest_cov = cov;
        triangleCovariance(i, i) = cov;
    }

    // Ensure minimum covariance values
    constexpr Scalar largest_cov_threshold = 5.0;
    constexpr Scalar cov_threshold = 0.001 * 0.001;

    for (size_t i = 0; i < 3; i++) {
        if (triangleCovariance(i, i) < (largest_cov / largest_cov_threshold)) {
            triangleCovariance(i, i) = largest_cov / largest_cov_threshold;
        }
        if (triangleCovariance(i, i) < cov_threshold) {
            triangleCovariance(i, i) = cov_threshold;
        }
    }

    return triangleCovariance;
}

void Triangle::applyTriangleCovariance(Mat3 &triangleCovariance, Map &currentMap) {
    // Apply diagonal covariance to each vertex (isotropic)
    for (size_t i = 0; i < 3; i++) {
        currentMap.getPoint(verticesID[i]).covariance(0, 0) = triangleCovariance(i, i);
        currentMap.getPoint(verticesID[i]).covariance(1, 1) = triangleCovariance(i, i);
        currentMap.getPoint(verticesID[i]).covariance(2, 2) = triangleCovariance(i, i);
    }
}

std::ostream &operator<<(std::ostream &strm, const Triangle &a) {
    return strm << a.verticesID[0] << ", " << a.verticesID[1] << ", " << a.verticesID[2] << ", "
                << a.id_;
}

}  // namespace kiss_icp::mesh
