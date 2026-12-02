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

#include "MapHelperFunctions.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace kiss_icp::mesh {

std::tuple<Scalar, Eigen::Matrix<Scalar, 1, 3>> getInnovationCovariance(
    const Vec3 &scannedPointGlobal,
    const Triangle &hitTriangle,
    const Vec3 &pos,
    const QuaternionRotation &rot,
    const Map &mapReference,
    const Mat3 &pointCovariance) {
    const Scalar qw = rot.getW(), qx = rot.getX(), qy = rot.getY(), qz = rot.getZ();

    // Rotation matrix from scanner to global frame
    Eigen::Matrix<Scalar, 3, 3> RglobScan;
    RglobScan(0, 0) = qw * qw + qx * qx - qy * qy - qz * qz;
    RglobScan(0, 1) = qw * qz * -2.0 + qx * qy * 2.0;
    RglobScan(0, 2) = qw * qy * 2.0 + qx * qz * 2.0;
    RglobScan(1, 0) = qw * qz * 2.0 + qx * qy * 2.0;
    RglobScan(1, 1) = qw * qw - qx * qx + qy * qy - qz * qz;
    RglobScan(1, 2) = qw * qx * -2.0 + qy * qz * 2.0;
    RglobScan(2, 0) = qw * qy * -2.0 + qx * qz * 2.0;
    RglobScan(2, 1) = qw * qx * 2.0 + qy * qz * 2.0;
    RglobScan(2, 2) = qw * qw - qx * qx - qy * qy + qz * qz;

    // Get distance to triangle plane
    Scalar dist =
        -hitTriangle.getDistanceToPlane(scannedPointGlobal, mapReference.getMeshVertices());

    // Get triangle vertices
    const Vec3 &w1 = mapReference.getPoint(hitTriangle.verticesID[0]).getCoordinates();
    const Vec3 &w2 = mapReference.getPoint(hitTriangle.verticesID[1]).getCoordinates();
    const Vec3 &w3 = mapReference.getPoint(hitTriangle.verticesID[2]).getCoordinates();

    // Compute triangle normal
    Vec3 n = (w2 - w1).cross(w3 - w1);
    Scalar magN = n.norm();
    n /= magN;

    // Point projected onto triangle plane
    Vec3 pRglob = scannedPointGlobal + n * dist;

    // Vectors from projected point to vertices
    Vec3 rw1 = w1 - pRglob, rw2 = w2 - pRglob, rw3 = w3 - pRglob;

    // Barycentric-like contributions for Jacobian w.r.t. triangle vertices
    Vec3 r1 = rw2.cross(rw1), r2 = rw1.cross(rw3), r3 = rw3.cross(rw2);

    // Jacobian with respect to map vertices (how each vertex affects the measurement)
    Eigen::Matrix<Scalar, 1, 3> nMapN;
    nMapN(0, 0) = r3.dot(n) / magN;
    nMapN(0, 1) = r2.dot(n) / magN;
    nMapN(0, 2) = r1.dot(n) / magN;

    // Get triangle covariance (3x3 diagonal with vertex covariances)
    auto triangleCov = hitTriangle.getTriangleCovariance(mapReference);

    // Convert normal to Eigen vector
    Eigen::Matrix<Scalar, 3, 1> nVector;
    nVector << n.x(), n.y(), n.z();

    // Scanner frame normal (1x3) - for projecting point covariance onto measurement direction
    Eigen::Matrix<Scalar, 1, 3> nscanner = nVector.transpose() * RglobScan;

    // Innovation covariance (scalar):
    // S = n^T * Cov_triangle * n + n^T * Cov_point * n
    // The point covariance now includes both sensor noise and pose uncertainty,
    // so we don't need to add pose covariance separately here.
    const auto result =
        nMapN * triangleCov * nMapN.transpose() + nscanner * pointCovariance * nscanner.transpose();

    return {result(0, 0), nMapN};
}

bool anglesNotFitting(const Point &scanPoint,
                      const Point &buildPoint,
                      const Point &otherBuildPoint,
                      std::function<bool(Scalar)> comparator) {
    // Normalize direction vectors
    Vec3 buildToScan = safeNormalize(scanPoint.getCoordinates() - buildPoint.getCoordinates());
    Vec3 buildToOther =
        safeNormalize(otherBuildPoint.getCoordinates() - buildPoint.getCoordinates());
    Vec3 otherToScan = safeNormalize(scanPoint.getCoordinates() - otherBuildPoint.getCoordinates());

    // Compute angles using dot products
    Scalar firstAngle = std::acos(std::clamp(buildToScan.dot(otherToScan), -1.0, 1.0));
    Scalar secondAngle = std::acos(std::clamp(buildToScan.dot(buildToOther), -1.0, 1.0));
    Scalar thirdAngle = std::acos(std::clamp(otherToScan.dot(-buildToOther), -1.0, 1.0));

    return comparator(firstAngle) || comparator(secondAngle) || comparator(thirdAngle);
}

bool triangleUpdateConditionsMet(const TriangleQueryResult &closestTriangleRel,
                                 const Map &currentMap) {
    if (!closestTriangleRel.isValid()) return false;
    const auto *tri = closestTriangleRel.triangle;

    auto isEdgeComplete = ((closestTriangleRel.relation == PointToTriangleRelation::edge12 &&
                            currentMap.getEdge(tri->edgesID[0]).isComplete()) ||
                           (closestTriangleRel.relation == PointToTriangleRelation::edge23 &&
                            currentMap.getEdge(tri->edgesID[1]).isComplete()) ||
                           (closestTriangleRel.relation == PointToTriangleRelation::edge31 &&
                            currentMap.getEdge(tri->edgesID[2]).isComplete()));

    auto isVertexComplete = ((closestTriangleRel.relation == PointToTriangleRelation::vertex1 &&
                              currentMap.getPoint(tri->verticesID[0]).isComplete()) ||
                             (closestTriangleRel.relation == PointToTriangleRelation::vertex2 &&
                              currentMap.getPoint(tri->verticesID[1]).isComplete()) ||
                             (closestTriangleRel.relation == PointToTriangleRelation::vertex3 &&
                              currentMap.getPoint(tri->verticesID[2]).isComplete()));

    return closestTriangleRel.relation == PointToTriangleRelation::face || isEdgeComplete ||
           isVertexComplete;
}

bool edgeFlipBuildEdge(const Vec3 &scannerReferencePosition,
                       size_t lastBuiltVertex,
                       bool counter_clockwise,
                       Point &scanPoint,
                       Point &buildPoint,
                       Point &otherBuildPoint,
                       Map &currentMap) {
    size_t buildEdgeID;
    if (counter_clockwise)
        buildEdgeID = buildPoint.edgeList.back();
    else
        buildEdgeID = buildPoint.edgeList.front();

    auto &buildEdge = currentMap.getEdge(buildEdgeID);
    auto &commonTriangle = currentMap.getTriangle(buildEdge.faces[0]);
    auto &thirdVertex = currentMap.getPoint(
        commonTriangle.getThirdVertex(buildEdge.verticesID[0], buildEdge.verticesID[1]));

    Vec3 buildToScan = safeNormalize(scanPoint.getCoordinates() - buildPoint.getCoordinates());
    Vec3 otherToScan = safeNormalize(scanPoint.getCoordinates() - otherBuildPoint.getCoordinates());
    Vec3 buildToThird = safeNormalize(thirdVertex.getCoordinates() - buildPoint.getCoordinates());
    Vec3 otherToThird =
        safeNormalize(thirdVertex.getCoordinates() - otherBuildPoint.getCoordinates());

    Scalar firstAngle = std::acos(std::clamp(buildToScan.dot(otherToScan), -1.0, 1.0));
    Scalar secondAngle = std::acos(std::clamp(buildToThird.dot(otherToThird), -1.0, 1.0));

    size_t vertices[3] = {otherBuildPoint.getId(), thirdVertex.getId(), scanPoint.getId()};
    if (counter_clockwise) {
        vertices[1] = scanPoint.getId();
        vertices[2] = thirdVertex.getId();
    }

    size_t tmpvertices[3] = {commonTriangle.verticesID[0], commonTriangle.verticesID[1],
                             commonTriangle.verticesID[2]};
    tmpvertices[commonTriangle.getVertexIndex(otherBuildPoint.getId())] = scanPoint.getId();

    Vec3 refNormal = scannerReferencePosition - scanPoint.getCoordinates();

    if ((firstAngle + secondAngle) > M_PI * 1.05 &&
        verticesFacingNormal(vertices, currentMap, refNormal) &&
        verticesFacingNormal(tmpvertices, currentMap, refNormal)) {
        auto firstEdgeID =
            commonTriangle.getEdgeBetweenVertices(buildPoint.getId(), thirdVertex.getId());
        auto secondEdgeID =
            commonTriangle.getEdgeBetweenVertices(otherBuildPoint.getId(), thirdVertex.getId());

        buildPoint.edgeList.removeValue(buildEdgeID);
        otherBuildPoint.edgeList.removeValue(buildEdgeID);
        buildEdge.verticesID[0] = thirdVertex.getId();
        buildEdge.verticesID[1] = scanPoint.getId();
        commonTriangle.verticesID[commonTriangle.getVertexIndex(otherBuildPoint.getId())] =
            scanPoint.getId();
        commonTriangle.edgesID[commonTriangle.getNewEdgeIndex(&buildEdge)] = buildEdge.getId();

        if (!thirdVertex.edgeList.addValueBetween(buildEdgeID, firstEdgeID, secondEdgeID)) {
            throw std::runtime_error("Couldn't insert new edge in edge flip method");
        }

        size_t thirdEdgeID;
        if (scanPoint.edgeList.size() == 0) {
            thirdEdgeID = currentMap.addEdge(scanPoint.getId(), buildPoint.getId());
            buildPoint.addEdge(thirdEdgeID, counter_clockwise);
            scanPoint.addEdge(thirdEdgeID, !counter_clockwise);
        } else {
            buildPoint.setComplete();
            if (counter_clockwise)
                thirdEdgeID = scanPoint.edgeList.back();
            else
                thirdEdgeID = scanPoint.edgeList.front();
        }

        scanPoint.addEdge(buildEdgeID, counter_clockwise);
        auto &thirdEdge = currentMap.getEdge(thirdEdgeID);
        commonTriangle.edgesID[commonTriangle.getNewEdgeIndex(&thirdEdge)] = thirdEdgeID;
        commonTriangle.origin = TriangleOrigin::edgeFlip;
        thirdEdge.addFace(commonTriangle.getId());
        auto &secondEdge = currentMap.getEdge(secondEdgeID);
        secondEdge.removeFace(commonTriangle.getId());

#ifdef KISS_ICP_DEBUG_MESH
        if (currentMap.getHistory()) {
            currentMap.getHistory()->modify(commonTriangle);
        }
#endif

        size_t fourthEdgeID;
        auto origin = TriangleOrigin::edgeFlip;
        if (lastBuiltVertex == otherBuildPoint.getId()) {
            origin = TriangleOrigin::mapClosing;
            otherBuildPoint.setComplete();
            scanPoint.setComplete();
            if (counter_clockwise)
                fourthEdgeID = scanPoint.edgeList.front();
            else
                fourthEdgeID = scanPoint.edgeList.back();
        } else {
            fourthEdgeID = currentMap.addEdge(scanPoint.getId(), otherBuildPoint.getId());
            otherBuildPoint.addEdge(fourthEdgeID, !counter_clockwise);
            scanPoint.addEdge(fourthEdgeID, counter_clockwise);
        }

        size_t edges[3] = {fourthEdgeID, buildEdgeID, secondEdgeID};
        currentMap.addTriangle(vertices, edges, scannerReferencePosition, false, origin);
        return true;
    }
    return false;
}

bool edgeFlipScanEdge(const Vec3 &scannerReferencePosition,
                      size_t lastBuiltVertex,
                      bool counter_clockwise,
                      bool mapMerge,
                      Point &scanPoint,
                      Point &buildPoint,
                      Point &otherBuildPoint,
                      Map &currentMap) {
    size_t buildEdgeID;
    if (counter_clockwise)
        buildEdgeID = scanPoint.edgeList.back();
    else
        buildEdgeID = scanPoint.edgeList.front();

    auto &buildEdge = currentMap.getEdge(buildEdgeID);
    auto &commonTriangle = currentMap.getTriangle(buildEdge.faces[0]);
    auto &thirdVertex = currentMap.getPoint(
        commonTriangle.getThirdVertex(buildEdge.verticesID[0], buildEdge.verticesID[1]));

    Vec3 scanToThird = safeNormalize(thirdVertex.getCoordinates() - scanPoint.getCoordinates());
    Vec3 buildToThird = safeNormalize(thirdVertex.getCoordinates() - buildPoint.getCoordinates());
    Vec3 scanToOther = safeNormalize(otherBuildPoint.getCoordinates() - scanPoint.getCoordinates());
    Vec3 buildToOther =
        safeNormalize(otherBuildPoint.getCoordinates() - buildPoint.getCoordinates());

    Scalar firstAngle = std::acos(std::clamp(scanToOther.dot(buildToOther), -1.0, 1.0));
    Scalar secondAngle = std::acos(std::clamp(buildToThird.dot(scanToThird), -1.0, 1.0));

    size_t vertices[3] = {thirdVertex.getId(), scanPoint.getId(), otherBuildPoint.getId()};
    if (counter_clockwise) {
        vertices[1] = otherBuildPoint.getId();
        vertices[2] = scanPoint.getId();
    }

    size_t tmpvertices[3] = {commonTriangle.verticesID[0], commonTriangle.verticesID[1],
                             commonTriangle.verticesID[2]};
    tmpvertices[commonTriangle.getVertexIndex(scanPoint.getId())] = otherBuildPoint.getId();

    Vec3 refNormal = scannerReferencePosition - scanPoint.getCoordinates();

    if ((firstAngle + secondAngle) > M_PI * 1.05 &&
        verticesFacingNormal(vertices, currentMap, refNormal) &&
        verticesFacingNormal(tmpvertices, currentMap, refNormal)) {
        auto firstEdgeID =
            commonTriangle.getEdgeBetweenVertices(buildPoint.getId(), thirdVertex.getId());
        auto secondEdgeID =
            commonTriangle.getEdgeBetweenVertices(scanPoint.getId(), thirdVertex.getId());

        buildPoint.edgeList.removeValue(buildEdgeID);
        scanPoint.edgeList.removeValue(buildEdgeID);
        buildEdge.verticesID[0] = thirdVertex.getId();
        buildEdge.verticesID[1] = otherBuildPoint.getId();
        commonTriangle.verticesID[commonTriangle.getVertexIndex(scanPoint.getId())] =
            otherBuildPoint.getId();
        commonTriangle.edgesID[commonTriangle.getNewEdgeIndex(&buildEdge)] = buildEdge.getId();
        thirdVertex.edgeList.addValueBetween(buildEdgeID, firstEdgeID, secondEdgeID);
        otherBuildPoint.addEdge(buildEdgeID, !counter_clockwise);

        size_t thirdEdgeID;
        if (mapMerge) {
            thirdEdgeID = currentMap.addEdge(buildPoint.getId(), otherBuildPoint.getId());
            buildPoint.addEdge(thirdEdgeID, !counter_clockwise);
            otherBuildPoint.addEdge(thirdEdgeID, counter_clockwise);
        } else {
            buildPoint.setComplete();
            if (counter_clockwise)
                thirdEdgeID = buildPoint.edgeList.back();
            else
                thirdEdgeID = buildPoint.edgeList.front();
        }

        auto &thirdEdge = currentMap.getEdge(thirdEdgeID);
        commonTriangle.edgesID[commonTriangle.getNewEdgeIndex(&thirdEdge)] = thirdEdgeID;
        commonTriangle.origin = TriangleOrigin::edgeFlip;
        thirdEdge.addFace(commonTriangle.getId());
        auto &secondEdge = currentMap.getEdge(secondEdgeID);
        secondEdge.removeFace(commonTriangle.getId());

        size_t fourthEdgeID;
        auto origin = TriangleOrigin::edgeFlip;
        if (lastBuiltVertex == otherBuildPoint.getId()) {
            origin = TriangleOrigin::mapClosing;
            commonTriangle.origin = TriangleOrigin::mapClosing;
            if (!mapMerge) otherBuildPoint.setComplete();
            scanPoint.setComplete();
            if (counter_clockwise)
                fourthEdgeID = scanPoint.edgeList.front();
            else
                fourthEdgeID = scanPoint.edgeList.back();
        } else {
            fourthEdgeID = currentMap.addEdge(scanPoint.getId(), otherBuildPoint.getId());
            otherBuildPoint.addEdge(fourthEdgeID, !counter_clockwise);
            scanPoint.addEdge(fourthEdgeID, counter_clockwise);
        }

        size_t edges[3] = {fourthEdgeID, buildEdgeID, secondEdgeID};

#ifdef KISS_ICP_DEBUG_MESH
        if (currentMap.getHistory()) {
            currentMap.getHistory()->modify(commonTriangle);
        }
#endif

        currentMap.addTriangle(vertices, edges, scannerReferencePosition, false, origin);
        return true;
    }
    return false;
}

bool checkTriangleFlip(Edge &commonEdge,
                       Point &pt1,
                       Point &pt2,
                       Point &notCommon,
                       Triangle &otherTriangle,
                       const Vec3 &referenceNormal,
                       Map &currentMap) {
    auto otherVertex = otherTriangle.getThirdVertex(pt1.getId(), pt2.getId());

    // Cross product: (pt1 - otherVertex) x (pt2 - pt1)
    Vec3 pseudoNormal1 = (pt1.getCoordinates() - currentMap.getPoint(otherVertex).getCoordinates())
                             .cross(pt2.getCoordinates() - pt1.getCoordinates());

    // Cross product: (pt1 - pt2) x (notCommon - pt1)
    Vec3 pseudoNormal2 = (pt1.getCoordinates() - pt2.getCoordinates())
                             .cross(notCommon.getCoordinates() - pt1.getCoordinates());

    return pseudoNormal1.dot(pseudoNormal2) < 0;
}

bool verticesFacingNormal(const size_t *verts, Map &currentMap, const Vec3 &referenceNormal) {
    const Vec3 &v1 = currentMap.getPoint(verts[0]).getCoordinates();
    const Vec3 &v2 = currentMap.getPoint(verts[1]).getCoordinates();
    const Vec3 &v3 = currentMap.getPoint(verts[2]).getCoordinates();

    // Compute triangle normal using cross product: (v2-v1) x (v3-v2)
    Vec3 triangleNormal = safeNormalize((v2 - v1).cross(v3 - v2));
    return triangleNormal.dot(referenceNormal) > 0.0;
}

bool triangleCanBeBuilt(const size_t *verts, const Vec3 &referenceNormal, Map &currentMap) {
    auto &v1 = currentMap.getPoint(verts[0]);
    auto &v2 = currentMap.getPoint(verts[1]);
    auto &v3 = currentMap.getPoint(verts[2]);

    auto ei1 = v1.findCommonEdge(v2);
    auto ei2 = v2.findCommonEdge(v3);
    auto ei3 = v1.findCommonEdge(v3);

    if (!verticesFacingNormal(verts, currentMap, referenceNormal)) return false;

    // Check edge 1
    if (ei1 != static_cast<size_t>(-1)) {
        auto &e1 = currentMap.getEdge(ei1);
        if (e1.faces.size() == 1) {
            auto &pt1 = currentMap.getPoint(verts[0]);
            auto &pt2 = currentMap.getPoint(verts[1]);
            auto &notCommon = currentMap.getPoint(verts[2]);
            auto &otherTriangle = currentMap.getTriangle(e1.faces[0]);
            if (otherTriangle.getNormal(currentMap.getMeshVertices()).dot(referenceNormal) < 0 ||
                checkTriangleFlip(e1, pt1, pt2, notCommon, otherTriangle, referenceNormal,
                                  currentMap))
                return false;
        } else if (e1.faces.size() == 2)
            return false;
    }

    // Check edge 2
    if (ei2 != static_cast<size_t>(-1)) {
        auto &e2 = currentMap.getEdge(ei2);
        if (e2.faces.size() == 1) {
            auto &pt1 = currentMap.getPoint(verts[1]);
            auto &pt2 = currentMap.getPoint(verts[2]);
            auto &notCommon = currentMap.getPoint(verts[0]);
            auto &otherTriangle = currentMap.getTriangle(e2.faces[0]);
            if (otherTriangle.getNormal(currentMap.getMeshVertices()).dot(referenceNormal) < 0 ||
                checkTriangleFlip(e2, pt1, pt2, notCommon, otherTriangle, referenceNormal,
                                  currentMap))
                return false;
        } else if (e2.faces.size() == 2)
            return false;
    }

    // Check edge 3
    if (ei3 != static_cast<size_t>(-1)) {
        auto &e3 = currentMap.getEdge(ei3);
        if (e3.faces.size() == 1) {
            auto &pt1 = currentMap.getPoint(verts[2]);
            auto &pt2 = currentMap.getPoint(verts[0]);
            auto &notCommon = currentMap.getPoint(verts[1]);
            auto &otherTriangle = currentMap.getTriangle(e3.faces[0]);
            if (otherTriangle.getNormal(currentMap.getMeshVertices()).dot(referenceNormal) < 0 ||
                checkTriangleFlip(e3, pt1, pt2, notCommon, otherTriangle, referenceNormal,
                                  currentMap))
                return false;
        } else if (e3.faces.size() == 2)
            return false;
    }

    return true;
}

bool sortedEdgeFlippedOnTheOtherSide(std::vector<std::tuple<size_t, double>> &verts,
                                     Point &scanPoint,
                                     Vec3 &refNormal,
                                     Map &currentMap,
                                     Scalar buildingQueryRadius) {
    size_t currentBuildingVertexId;
    double currentBuildingVertexAngle;

    // Check forward direction
    for (size_t i = 0; i < verts.size(); i++) {
        std::tie(currentBuildingVertexId, currentBuildingVertexAngle) = verts[i];
        auto &currVert = currentMap.getPoint(currentBuildingVertexId);
        auto &otherVert = currentMap.getPoint(
            currentMap.getEdge(currVert.edgeList.front()).getOtherVertex(std::get<0>(verts[i])));

        for (size_t j = i + 1; j < verts.size(); j++) {
            auto tmp = currentMap.getPoint(std::get<0>(verts[j]));
            auto angleBetween = std::abs(std::get<1>(verts[j]) - currentBuildingVertexAngle);
            if (angleBetween > M_PI || angleBetween < 0.) break;

            if (otherVert.getId() == tmp.getId() && (angleBetween < M_PI || angleBetween > 0.)) {
                Vec3 a = otherVert.getCoordinates() - currVert.getCoordinates();
                Vec3 b = scanPoint.getCoordinates() - otherVert.getCoordinates();
                Vec3 c = scanPoint.getCoordinates() - currVert.getCoordinates();
                if (b.norm() < buildingQueryRadius && c.cross(a).dot(refNormal) <= 0.0) return true;
                break;
            }
        }

        auto angleBetween = std::abs(std::get<1>(verts[0]) - currentBuildingVertexAngle);
        if (otherVert.getId() == currentMap.getPoint(std::get<0>(verts[0])).getId() &&
            (angleBetween < M_PI || angleBetween > 0.)) {
            Vec3 a = otherVert.getCoordinates() - currVert.getCoordinates();
            Vec3 b = scanPoint.getCoordinates() - otherVert.getCoordinates();
            Vec3 c = scanPoint.getCoordinates() - currVert.getCoordinates();
            if (b.norm() < buildingQueryRadius && c.cross(a).dot(refNormal) <= 0.0) return true;
            break;
        }
    }

    // Check backward direction
    for (int i = static_cast<int>(verts.size()) - 1; i >= 0; i--) {
        std::tie(currentBuildingVertexId, currentBuildingVertexAngle) = verts[i];
        auto &currVert = currentMap.getPoint(currentBuildingVertexId);
        auto &otherVert2 = currentMap.getPoint(
            currentMap.getEdge(currVert.edgeList.back()).getOtherVertex(std::get<0>(verts[i])));

        for (int j = i - 1; j >= 0; j--) {
            auto angleBetween = std::abs(std::get<1>(verts[j]) - currentBuildingVertexAngle);
            if (angleBetween > M_PI || angleBetween < 0.) break;
            auto tmp = currentMap.getPoint(std::get<0>(verts[j]));
            if (otherVert2.getId() == tmp.getId() && (angleBetween < M_PI || angleBetween > 0.)) {
                Vec3 a2 = otherVert2.getCoordinates() - currVert.getCoordinates();
                Vec3 b2 = scanPoint.getCoordinates() - otherVert2.getCoordinates();
                Vec3 c2 = scanPoint.getCoordinates() - currVert.getCoordinates();
                if (b2.norm() < buildingQueryRadius && c2.cross(a2).dot(refNormal) >= 0.0)
                    return true;
                break;
            }
        }

        auto angleBetween =
            std::abs(std::get<1>(verts[verts.size() - 1]) - currentBuildingVertexAngle);
        if (otherVert2.getId() ==
                currentMap.getPoint(std::get<0>(verts[verts.size() - 1])).getId() &&
            (angleBetween < M_PI || angleBetween > 0.)) {
            Vec3 a2 = otherVert2.getCoordinates() - currVert.getCoordinates();
            Vec3 b2 = scanPoint.getCoordinates() - otherVert2.getCoordinates();
            Vec3 c2 = scanPoint.getCoordinates() - currVert.getCoordinates();
            if (b2.norm() < buildingQueryRadius && c2.cross(a2).dot(refNormal) >= 0.0) return true;
            break;
        }
    }

    return false;
}

void iterateBrokenTriangles(size_t point1, Map &currentMap) {
    auto &p1 = currentMap.getPoint(point1);
    if (!p1.isComplete() && p1.edgeList.size() > 0 && p1.edgeList.back() != p1.edgeList.front()) {
        auto &e1 = currentMap.getEdge(p1.edgeList.back());
        auto &e2 = currentMap.getEdge(p1.edgeList.front());
        currentMap.getTriangle(e1.faces[0]).broken(currentMap);
        currentMap.getTriangle(e2.faces[0]).broken(currentMap);
    }
}

std::vector<std::tuple<size_t, double>> sortVertices(const Vec3 &scanPoint,
                                                     const Vec3 &referenceNormal,
                                                     size_t startingVertex,
                                                     std::vector<size_t> &nonCompletedVerts,
                                                     Map &currentMap) {
    const Vec3 &startingVertexCoords = currentMap.getPoint(startingVertex).getCoordinates();
    std::vector<std::tuple<size_t, double>> nonCompletedVertsSorted;

    // Project starting vertex onto plane perpendicular to reference normal
    Vec3 v = startingVertexCoords - scanPoint;
    Scalar dist = v.dot(referenceNormal);
    Vec3 bestVertexProjection = startingVertexCoords - referenceNormal * dist;

    // Reference vector for angle computation
    Vec3 referenceVector = bestVertexProjection - scanPoint;
    if (referenceVector.norm() < 0.01) return {};
    referenceVector.normalize();

    for (auto &nonCompVert : nonCompletedVerts) {
        if (startingVertex == nonCompVert) {
            nonCompletedVertsSorted.emplace_back(nonCompVert, 0);
            continue;
        }

        Vec3 point = currentMap.getPoint(nonCompVert).getCoordinates();
        Vec3 vp = point - scanPoint;
        Scalar distP = vp.dot(referenceNormal);
        Vec3 projection = point - referenceNormal * distP;
        Vec3 vectorToProjection = projection - scanPoint;

        if (vectorToProjection.norm() < 0.01) return {};
        vectorToProjection.normalize();

        // Compute signed angle
        Vec3 direction = referenceVector.cross(vectorToProjection);
        Scalar cosAngle =
            std::max(-0.9999999, std::min(vectorToProjection.dot(referenceVector), 0.9999999));
        Scalar angle = std::acos(cosAngle);

        if (direction.dot(referenceNormal) < 0) {
            angle = 2 * M_PI - angle;
        }

        if (std::isnan(angle)) {
            throw std::runtime_error("NaN when computing angle for cos = " +
                                     std::to_string(cosAngle));
        }

        nonCompletedVertsSorted.emplace_back(nonCompVert, angle);
    }

    // Sort by angle
    std::sort(std::begin(nonCompletedVertsSorted), std::end(nonCompletedVertsSorted),
              [](const std::tuple<size_t, double> &a, const std::tuple<size_t, double> &b) {
                  return std::get<1>(a) < std::get<1>(b);
              });

    return nonCompletedVertsSorted;
}

}  // namespace kiss_icp::mesh
