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

#include "MapBuilder.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>

namespace kiss_icp::mesh {

void MapBuilder::addFreePoint(PositionData &scannerPosition,
                              Vec3 &coords,
                              Scalar timestamp,
                              Mat3 &pointCovariance) {
    if (indexesOfRemovedPoints_.empty()) {
        auto pt = Point(coords.x(), coords.y(), coords.z(), freePointList.size(), pointCovariance);
        freePointList.push_back(std::move(pt));
        freePointGrid.addPoint(freePointList.back());
        freePointData_.push_back({scannerPosition, timestamp, pointCovariance, 0});
        manageLastFreePoint(freePointList.size() - 1);
    } else {
        auto tmpIndex = indexesOfRemovedPoints_.top();
        indexesOfRemovedPoints_.pop();
        // Note: The old point was already removed from grid in removeFreePoint()
        freePointList[tmpIndex] =
            Point(coords.x(), coords.y(), coords.z(), tmpIndex, pointCovariance);
        freePointGrid.addPoint(freePointList[tmpIndex]);
        freePointData_[tmpIndex] = {scannerPosition, timestamp, pointCovariance, 0};
        manageLastFreePoint(tmpIndex);
    }
}

void MapBuilder::manageLastFreePoint(size_t newPoint) {
    if (freePointData_.size() >= 2) {
        freePointData_[newestPoint_].nextPointIndex = newPoint;
        newestPoint_ = newPoint;
    }
    if (freePointData_[newestPoint_].timestamp - freePointData_[oldestPoint_].timestamp >
        timeThreshold_) {
        auto newOldestPoint = freePointData_[oldestPoint_].nextPointIndex;
        removeFreePoint(oldestPoint_);
        oldestPoint_ = newOldestPoint;
    }
}

void MapBuilder::removeFreePoint(size_t index) {
    if (freePointList[index].isRemoved) return;
    freePointGrid.removePoint(freePointList[index]);
    indexesOfRemovedPoints_.push(index);
    freePointList[index].isRemoved = true;
}

void MapBuilder::updateTriangle(TriangleQueryResult &triangleData,
                                const Vec3 &scannedPoint,
                                const PositionData &scannerPos,
                                const Mat3 &pointCovariance) {
    if (!triangleData.isValid()) return;
    auto &triangle = const_cast<Triangle &>(*triangleData.triangle);
    if (triangle.frozen_) return;

    Scalar innovationVariance;
    Eigen::Matrix<Scalar, 1, 3> nmap;
    Mat3 triangleCovariance = triangle.getTriangleCovariance(currentMap);

    std::tie(innovationVariance, nmap) =
        getInnovationCovariance(scannedPoint, triangle, scannerPos.position, scannerPos.rotation,
                                currentMap, pointCovariance);
    auto innovation = -triangle.getDistanceToPlane(scannedPoint, currentMap.getMeshVertices());

    auto normal = triangle.getNormal(currentMap.getMeshVertices());

    auto kalman = (triangleCovariance * nmap.transpose()) / innovationVariance;
    Eigen::Matrix<Scalar, 3, 1> gain = kalman * innovation;

    triangleCovariance.applyOnTheLeft(Mat3::Identity() - kalman * nmap);

    // Check for NaN values
    for (size_t i = 0; i < 3; i++) {
        for (size_t j = 0; j < 3; j++) {
            if (std::isnan(triangleCovariance(i, j))) return;
        }
    }

    auto &p1 = currentMap.getPoint(triangle.verticesID[0]);
    Vec3 p1_gain = normal * gain(0, 0);
    auto &p2 = currentMap.getPoint(triangle.verticesID[1]);
    Vec3 p2_gain = normal * gain(1, 0);
    auto &p3 = currentMap.getPoint(triangle.verticesID[2]);
    Vec3 p3_gain = normal * gain(2, 0);

    p1.reassignCoordinates(p1.getCoordinates() + p1_gain);
    p2.reassignCoordinates(p2.getCoordinates() + p2_gain);
    p3.reassignCoordinates(p3.getCoordinates() + p3_gain);

    // Check if the update causes normal flip with neighbors
    for (size_t i = 0; i < 3; i++) {
        auto other = currentMap.getEdge(triangle.edgesID[i]).getOtherFace(triangle.getId());
        if (other != static_cast<size_t>(-1)) {
            if (currentMap.getTriangle(other)
                    .getNormal(currentMap.getMeshVertices())
                    .dot(triangle.getNormal(currentMap.getMeshVertices())) < 0.5) {
                // Revert changes
                p1.reassignCoordinates(p1.getCoordinates() - p1_gain);
                p2.reassignCoordinates(p2.getCoordinates() - p2_gain);
                p3.reassignCoordinates(p3.getCoordinates() - p3_gain);
                return;
            }
        }
    }

#ifdef KISS_ICP_DEBUG_MESH
    history.modify(p1);
    history.modify(p2);
    history.modify(p3);
#endif

    triangle.numberOfCorrections++;
    // Record the (pre-update) along-normal residual for the odometry-side
    // measured-precision estimate. Only reached for committed corrections —
    // gated-out, NaN, and normal-flip-reverted updates never get here.
    triangle.recordInnovation(innovation);
    triangle.applyTriangleCovariance(triangleCovariance, currentMap);

    // Check freeze condition: if all vertex covariances below threshold, freeze permanently
    if (freeze_covariance_threshold_ > 0.0) {
        bool all_below = true;
        for (size_t i = 0; i < 3 && all_below; i++) {
            if (triangleCovariance(i, i) >= freeze_covariance_threshold_) {
                all_below = false;
            }
        }
        if (all_below) {
            triangle.frozen_ = true;
        }
    }
}

bool MapBuilder::updateMapFromPointGlobal(Vec3 &coords,
                                          Mat3 &pointCovariance,
                                          Vec3 &scannerPos,
                                          QuaternionRotation &scannerRot,
                                          Scalar timestamp,
                                          bool skip_kalman_update) {
    auto closestTriangleRel =
        currentMap.getClosestTriangle(coords, triangleQueryRadius_, scannerPos);
    PositionData scannerPosition{scannerPos, scannerRot};

    frame_diag_.total_points++;

#ifdef KISS_ICP_DEBUG_MESH
    history.setTimestamp(timestamp);
    history.lookup(coords);
#endif

    if (!closestTriangleRel.isValid()) {
        frame_diag_.no_triangle++;
        addFreePoint(scannerPosition, coords, timestamp, pointCovariance);
        auto freeNeighbours =
            freePointGrid.getNeighbours(coords, buildingQueryRadius_, 100, freePointList.data());
        const size_t before_filter = freeNeighbours.size();
        freeNeighbours.erase(std::remove_if(freeNeighbours.begin(), freeNeighbours.end(),
                                            [this](size_t id) {
                                                return freePointData_[id].diamond_rejected;
                                            }),
                             freeNeighbours.end());
        frame_diag_.loose_tri_seed_filtered_by_flag += (before_filter - freeNeighbours.size());
        if (freeNeighbours.size() > neighboursToBuildLooseTriangle_) {
            createLooseTriangle(scannerPos, freeNeighbours);
        }
    } else if (triangleUpdateConditionsMet(closestTriangleRel, currentMap)) {
        if (!skip_kalman_update) {
            const auto tri_id = closestTriangleRel.triangle->getId();
            const bool is_face = (closestTriangleRel.relation == PointToTriangleRelation::face);
            const bool is_edge = (closestTriangleRel.relation >= PointToTriangleRelation::edge12 &&
                                  closestTriangleRel.relation <= PointToTriangleRelation::edge31);

            if (!limit_one_update_per_triangle_ ||
                updated_triangles_this_frame_.find(tri_id) == updated_triangles_this_frame_.end()) {
                const auto &tri = *closestTriangleRel.triangle;
                if (tri.frozen_) {
                    // A frozen triangle skips the Kalman mutation, but its plane
                    // is stable — record the along-normal residual so the measured
                    // surface-precision estimate keeps improving on a stationary
                    // surface (the cleanest regime for it). Odometry-only stat.
                    auto &mutTri = const_cast<Triangle &>(tri);
                    mutTri.recordInnovation(
                        -mutTri.getDistanceToPlane(coords, currentMap.getMeshVertices()));
                    if (is_face) frame_diag_.face_frozen++;
                    else if (is_edge) frame_diag_.edge_frozen++;
                    else frame_diag_.vertex_frozen++;
                } else {
                    updateTriangle(closestTriangleRel, coords, scannerPosition, pointCovariance);
                    if (is_face) frame_diag_.face_updated++;
                    else if (is_edge) frame_diag_.edge_updated++;
                    else frame_diag_.vertex_updated++;
                }
                if (limit_one_update_per_triangle_) {
                    updated_triangles_this_frame_.insert(tri_id);
                }
            } else {
                if (is_face) frame_diag_.face_once_per_frame++;
                else if (is_edge) frame_diag_.edge_once_per_frame++;
                else frame_diag_.vertex_once_per_frame++;
            }
        } else {
            frame_diag_.skip_kalman++;
        }
    } else {
        frame_diag_.edge_incomplete_build++;
        auto nonCompletedVertices =
            currentMap.getNonCompletedVertices(coords, buildingQueryRadius_, scannerPos);

        if (nonCompletedVertices.size() >= 2) {
            auto newVertexId =
                currentMap.addPoint(coords.x(), coords.y(), coords.z(), pointCovariance);
            if (!createNewTriangles(scannerPos, currentMap.getPoint(newVertexId),
                                    nonCompletedVertices)) {
                currentMap.removePoint(newVertexId);
                addFreePoint(scannerPosition, coords, timestamp, pointCovariance);
            } else {
                return true;
            }
        } else {
            addFreePoint(scannerPosition, coords, timestamp, pointCovariance);
        }
    }
    return false;
}

void MapBuilder::updateMapFromFreePoints() {
    for (size_t i = 0; i < freePointList.size(); ++i) {
        auto &freePoint = freePointList[i];
        if (freePoint.isRemoved) continue;
        auto &pointData = freePointData_[i];
        const auto &coords = freePoint.getCoordinates();

        auto closestTriangleRel = currentMap.getClosestTriangle(coords, triangleQueryRadius_,
                                                                pointData.scannerPos.position);

#ifdef KISS_ICP_DEBUG_MESH
        history.setTimestamp(pointData.timestamp);
        history.lookup(coords);
#endif

        if (!closestTriangleRel.isValid()) {
            removeFreePoint(i);
            continue;
        } else if (triangleUpdateConditionsMet(closestTriangleRel, currentMap)) {
            updateTriangle(closestTriangleRel, coords, pointData.scannerPos,
                           Mat3(pointData.pointCovariance));
        } else if (distance(coords, pointData.scannerPos.position) < maxMapExpansionRadius_) {
            auto nonCompletedVertices = currentMap.getNonCompletedVertices(
                coords, buildingQueryRadius_, pointData.scannerPos.position);

            if (nonCompletedVertices.size() >= 2) {
                auto newVertexId = currentMap.addPoint(coords.x(), coords.y(), coords.z());
                Vec3 scannerPosRef = pointData.scannerPos.position;
                if (!createNewTriangles(scannerPosRef, currentMap.getPoint(newVertexId),
                                        nonCompletedVertices)) {
                    currentMap.removePoint(newVertexId);
                }
            }
        }
        removeFreePoint(i);
    }
}

void MapBuilder::createLooseTriangle(Vec3 &scannerPos, std::vector<size_t> &freeNeighbours) {
    Mat3 diamondCovariance = Mat3::Zero();
    Mat3 cloudCovarianceMatrix;
    Vec3 means = Vec3::Zero();

    for (size_t i = 0; i < freeNeighbours.size(); i++) {
        means = means + freePointList[freeNeighbours[i]].getCoordinates();
        diamondCovariance += freePointData_[freeNeighbours[i]].pointCovariance;
    }
    diamondCovariance *= (4.0 / std::pow(static_cast<Scalar>(freeNeighbours.size()), 2));
    means /= static_cast<Scalar>(freeNeighbours.size());

    // Compute cloud covariance matrix
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            cloudCovarianceMatrix(i, j) = 0.0;
            for (size_t k = 0; k < freeNeighbours.size(); k++) {
                cloudCovarianceMatrix(i, j) +=
                    (means[i] - freePointList[freeNeighbours[k]].getCoordinates()[i]) *
                    (means[j] - freePointList[freeNeighbours[k]].getCoordinates()[j]);
            }
            cloudCovarianceMatrix(i, j) /= static_cast<Scalar>(freeNeighbours.size() - 1);
        }
    }

    // Eigen decomposition
    Eigen::EigenSolver<Mat3> es(cloudCovarianceMatrix);
    auto D = es.pseudoEigenvalueMatrix();
    auto V = es.pseudoEigenvectors();

    std::vector<Vec3> directions;
    for (size_t i = 0; i < 3; i++) {
        auto lambda = std::sqrt(std::abs(D(i, i)));
        auto v = V.col(i) * lambda;
        directions.emplace_back(v(0), v(1), v(2));
    }

    std::sort(directions.begin(), directions.end(),
              [](const Vec3 &a, const Vec3 &b) -> bool { return a.norm() > b.norm(); });

    // (1) Cluster-shape gate: cloud must be planar enough (smallest eigen
    // direction << middle) and have sufficient principal extent. Rejected
    // members are flagged so the seeding query at updateMapFromPointGlobal
    // skips them next frame; they still serve as ICP loose-point fallbacks
    // and expire via timeThreshold_.
    if (directions[1].norm() < directions[2].norm() * 4.0 ||
        directions[0].norm() < minLooseTriangleLength_) {
        for (auto neighbour : freeNeighbours) {
            freePointData_[neighbour].diamond_rejected = true;
        }
        frame_diag_.loose_tri_reject_cluster_shape++;
        return;
    }

    // Shape regularizer: clamp |d0| to at most 2·|d1|. Runs AFTER the
    // cluster-shape gate (so the minLooseTriangleLength_ check sees the
    // original d0) and BEFORE p0..p3 are constructed (so the downstream
    // view-angle and quality gates see the regularized diamond). Final
    // triangle aspect is bounded by sqrt(5)/2 ≈ 1.118.
    if (directions[0].norm() > directions[1].norm() * 2.0) {
        directions[0] *= (2.0 * directions[1].norm()) / directions[0].norm();
    }

    // Orient d1 so the diamond face normal will point toward the scanner.
    // d0.cross(d1) direction is independent of d0 magnitude, so the clamp
    // above does not affect the sign decision.
    if (directions[0].cross(directions[1]).dot(scannerPos - means) < 0) {
        directions[1] = -directions[1];
    }

    auto cloudCov = std::pow(directions[2].norm(), 2) / static_cast<Scalar>(freeNeighbours.size());
    diamondCovariance(0, 0) += cloudCov;
    diamondCovariance(1, 1) += cloudCov;
    diamondCovariance(2, 2) += cloudCov;

    // Candidate diamond vertices (two triangles sharing edge p1-p2).
    size_t indOfVert[3];
    Vec3 p0 = means + directions[0];
    Vec3 p1 = means + directions[1];
    Vec3 p2 = means - directions[1];
    Vec3 p3 = means - directions[0];

    // (2) View-angle gate using the real candidate face normal — equivalent to
    // Triangle::getNormal(p0,p1,p2) without needing a Triangle instance.
    const Vec3 face_n = safeNormalize((p1 - p0).cross(p2 - p1));
    const Vec3 view_n = safeNormalize(scannerPos - means);
    if (std::abs(face_n.dot(view_n)) < std::cos((82.0 / 180.0) * M_PI)) {
        for (auto neighbour : freeNeighbours) {
            freePointData_[neighbour].diamond_rejected = true;
        }
        frame_diag_.loose_tri_reject_view_angle++;
        return;
    }

    // (3) Triangle-quality gate (area + aspect) — same predicate that fires at
    // every other mesh-expansion site alongside triangleEdgesNotFitting and
    // anglesNotFitting.
    if (triangleQualityNotFitting(p0, p1, p2) || triangleQualityNotFitting(p3, p2, p1)) {
        for (auto neighbour : freeNeighbours) {
            freePointData_[neighbour].diamond_rejected = true;
        }
        frame_diag_.loose_tri_reject_quality++;
        return;
    }

    indOfVert[0] = currentMap.addPoint(p0);
    indOfVert[1] = currentMap.addPoint(p1);
    indOfVert[2] = currentMap.addPoint(p2);

    for (size_t i = 0; i < 3; i++) {
        currentMap.getPoint(indOfVert[i]).covariance = diamondCovariance;
    }

    size_t indOfEdge[3];
    indOfEdge[0] = currentMap.addEdge(indOfVert[0], indOfVert[1]);
    indOfEdge[1] = currentMap.addEdge(indOfVert[0], indOfVert[2]);
    indOfEdge[2] = currentMap.addEdge(indOfVert[1], indOfVert[2]);

    currentMap.getPoint(indOfVert[0]).addEdge(indOfEdge[0]);
    currentMap.getPoint(indOfVert[0]).addEdge(indOfEdge[1], true);
    currentMap.getPoint(indOfVert[1]).addEdge(indOfEdge[0], true);
    currentMap.getPoint(indOfVert[1]).addEdge(indOfEdge[2]);
    currentMap.getPoint(indOfVert[2]).addEdge(indOfEdge[1]);
    currentMap.getPoint(indOfVert[2]).addEdge(indOfEdge[2], true);

    currentMap.addTriangle(indOfVert, indOfEdge, scannerPos, false, TriangleOrigin::diamond);

    // Create second triangle of diamond (p3 already computed and gate-checked above)
    indOfVert[0] = currentMap.addPoint(p3);
    currentMap.getPoint(indOfVert[0]).covariance = diamondCovariance;
    auto tmp = indOfVert[1];
    indOfVert[1] = indOfVert[2];
    indOfVert[2] = tmp;

    indOfEdge[0] = currentMap.addEdge(indOfVert[0], indOfVert[1]);
    indOfEdge[1] = currentMap.addEdge(indOfVert[0], indOfVert[2]);

    currentMap.getPoint(indOfVert[0]).addEdge(indOfEdge[0]);
    currentMap.getPoint(indOfVert[0]).addEdge(indOfEdge[1], true);
    currentMap.getPoint(indOfVert[1]).addEdge(indOfEdge[0], true);
    currentMap.getPoint(indOfVert[2]).addEdge(indOfEdge[1]);

    currentMap.addTriangle(indOfVert, indOfEdge, scannerPos, false, TriangleOrigin::diamond);

    for (auto &neighbour : freeNeighbours) {
        removeFreePoint(neighbour);
    }
    frame_diag_.loose_tri_built++;
}

bool MapBuilder::createNewTriangles(Vec3 &scannerReferencePosition,
                                    Point &scanPoint,
                                    std::vector<size_t> &nonCompletedVerts) {
    size_t currentBestVertex = 0, currentBestEdge = static_cast<size_t>(-1);
    Scalar currentBestDistance = 1;  // meters
    Vec3 referenceNormal = safeNormalize(scannerReferencePosition - scanPoint.getCoordinates());

    for (auto v : nonCompletedVerts) {
        auto &verticeRef = currentMap.getPoint(v);
        auto &front_edge = currentMap.getEdge(verticeRef.edgeList.front());
        auto &back_edge = currentMap.getEdge(verticeRef.edgeList.back());
        auto dist_1 = front_edge.getDistanceToPointProjected(scanPoint, referenceNormal,
                                                             currentMap.getMeshVertices());
        auto dist_2 = back_edge.getDistanceToPointProjected(scanPoint, referenceNormal,
                                                            currentMap.getMeshVertices());
        if (!front_edge.isComplete() && dist_1 < currentBestDistance) {
            currentBestDistance = dist_1;
            currentBestVertex = v;
            currentBestEdge = verticeRef.edgeList.front();
        }
        if (!back_edge.isComplete() && dist_2 < currentBestDistance) {
            currentBestDistance = dist_2;
            currentBestVertex = v;
            currentBestEdge = verticeRef.edgeList.back();
        }
    }

    if (currentBestEdge == static_cast<size_t>(-1)) return false;

    auto &bestEdgeRef = currentMap.getEdge(currentBestEdge);
    auto &bestVertexRef = currentMap.getPoint(currentBestVertex);
    auto otherVertex = bestEdgeRef.getOtherVertex(currentBestVertex);

    if (bestVertexRef.edgeList.back() == currentBestEdge &&
        (currentMap.getPoint(otherVertex).getCoordinates() - scanPoint.getCoordinates()).norm() <
            buildingQueryRadius_) {
        currentBestVertex = otherVertex;
    }

    int trianglesBuilt = 0;
    std::vector<std::tuple<size_t, double>> nonCompletedVertsSorted;
    nonCompletedVertsSorted = sortVertices(scanPoint.getCoordinates(), -referenceNormal,
                                           currentBestVertex, nonCompletedVerts, currentMap);
    if (nonCompletedVertsSorted.empty()) return false;

    if (sortedEdgeFlippedOnTheOtherSide(nonCompletedVertsSorted, scanPoint, referenceNormal,
                                        currentMap, buildingQueryRadius_))
        return false;

    auto lastVertex = iterateClockwise(scanPoint, referenceNormal, scannerReferencePosition,
                                       nonCompletedVertsSorted, trianglesBuilt);
    if (trianglesBuilt != 0) {
        lastVertex = iterateCounterClockwise(scanPoint, referenceNormal, scannerReferencePosition,
                                             nonCompletedVertsSorted, trianglesBuilt, lastVertex);
        tryHoleClosing(lastVertex, scannerReferencePosition);
    }
    currentMap.finalizeTriangleRemoval();
    return trianglesBuilt != 0;
}

bool MapBuilder::isAngleNotFitting(Scalar angle) const {
    return angleTooLarge(angle) || angleTooSmall(angle);
}

bool MapBuilder::angleTooLarge(Scalar angle) const { return angle > tooLargeAngle_; }

bool MapBuilder::angleTooSmall(Scalar angle) const { return angle < tooSmallAngle_; }

bool MapBuilder::triangleQualityNotFitting(const Vec3 & /*v0*/,
                                           const Vec3 & /*v1*/,
                                           const Vec3 & /*v2*/) const {
    // No triangle-quality criteria are currently applied.
    return false;
}

bool MapBuilder::triangleQualityNotFitting(const Point &p0,
                                           const Point &p1,
                                           const Point &p2) const {
    return triangleQualityNotFitting(p0.getCoordinates(), p1.getCoordinates(),
                                     p2.getCoordinates());
}

bool MapBuilder::commonEdgeExists(size_t fst, size_t second, [[maybe_unused]] bool debug) {
    Point &pt = currentMap.getPoint(fst);
    size_t edge = pt.findCommonEdge(currentMap.getPoint(second));
    if (edge != static_cast<size_t>(-1)) {
        return true;
    }
    return false;
}

bool MapBuilder::verticesJoin(size_t first, size_t second, bool clockwise) {
    auto &firstVertex = currentMap.getPoint(first);
    auto &secondVertex = currentMap.getPoint(second);
    auto firstEdgeIndex = firstVertex.findCommonEdge(secondVertex);
    if (firstEdgeIndex == static_cast<size_t>(-1)) return false;

    auto &firstEdge = currentMap.getEdge(firstEdgeIndex);
    if (firstEdge.faces.size() != 1) return false;

    auto triangleToRemoveIndex = firstEdge.faces[0];
    auto &triangleToRemove = currentMap.getTriangle(triangleToRemoveIndex);
    auto third = triangleToRemove.getThirdVertex(first, second);
    auto &thirdVertex = currentMap.getPoint(third);
    auto secondEdgeIndex = thirdVertex.findCommonEdge(secondVertex);
    auto thirdEdgeIndex = thirdVertex.findCommonEdge(firstVertex);

    if (secondEdgeIndex == static_cast<size_t>(-1) || thirdEdgeIndex == static_cast<size_t>(-1))
        return false;

    auto &secondEdge = currentMap.getEdge(secondEdgeIndex);
    auto &thirdEdge = currentMap.getEdge(thirdEdgeIndex);

    if (thirdEdge.faces.size() != 2 || firstVertex.edgeList.size() < 3) return false;

    auto faceToSwapId = thirdEdge.getOtherFace(triangleToRemoveIndex);
    if (faceToSwapId == static_cast<size_t>(-1)) return false;

    auto &faceToSwap = currentMap.getTriangle(faceToSwapId);

    // Check if the join would create invalid triangles
    for (auto &e : firstVertex.edgeList) {
        auto &copyEdge = currentMap.getEdge(e);
        for (auto f : copyEdge.faces) {
            auto &tri = currentMap.getTriangle(f);
            if (tri.vertexIsPartOfTriangle(first)) {
                size_t tmpVertices[3] = {tri.verticesID[0], tri.verticesID[1], tri.verticesID[2]};
                tmpVertices[tri.getVertexIndex(first)] = second;
                if (currentMap.triangleEdgesNotFitting(tmpVertices) ||
                    anglesNotFitting(
                        currentMap.getPoint(tmpVertices[0]), currentMap.getPoint(tmpVertices[1]),
                        currentMap.getPoint(tmpVertices[2]),
                        std::bind(&MapBuilder::isAngleNotFitting, this, std::placeholders::_1)))
                    return false;
            }
        }
    }

    // Perform the vertex join
    if (firstVertex.edgeList.back() == firstEdgeIndex &&
        secondVertex.edgeList.front() == firstEdgeIndex) {
        firstVertex.edgeList.pop_back();
        firstVertex.edgeList.pop_back();
        secondVertex.edgeList.pop_front();
        while (firstVertex.edgeList.size() != 0) {
            auto copyEdgeIndex = firstVertex.edgeList.back();
            auto &copyEdge = currentMap.getEdge(copyEdgeIndex);
            copyEdge.verticesID[copyEdge.getVertexIndex(first)] = second;
            for (auto copyFace : copyEdge.faces) {
                auto &copyTri = currentMap.getTriangle(copyFace);
                if (copyTri.vertexIsPartOfTriangle(first)) {
                    copyTri.verticesID[copyTri.getVertexIndex(first)] = second;
                    copyTri.origin = TriangleOrigin::vertexReduction;
                    copyTri.resetInnovation();  // geometry changed in place → drop stale stats
#ifdef KISS_ICP_DEBUG_MESH
                    history.modify(copyTri);
#endif
                }
            }
            secondVertex.edgeList.push_front(copyEdgeIndex);
            firstVertex.edgeList.pop_back();
        }
    } else if (firstVertex.edgeList.front() == firstEdgeIndex &&
               secondVertex.edgeList.back() == firstEdgeIndex) {
        firstVertex.edgeList.pop_front();
        firstVertex.edgeList.pop_front();
        secondVertex.edgeList.pop_back();
        while (firstVertex.edgeList.size() != 0) {
            auto copyEdgeIndex = firstVertex.edgeList.front();
            auto &copyEdge = currentMap.getEdge(copyEdgeIndex);
            copyEdge.verticesID[copyEdge.getVertexIndex(first)] = second;
            for (auto copyFace : copyEdge.faces) {
                auto &copyTri = currentMap.getTriangle(copyFace);
                if (copyTri.vertexIsPartOfTriangle(first)) {
                    copyTri.verticesID[copyTri.getVertexIndex(first)] = second;
                    copyTri.origin = TriangleOrigin::vertexReduction;
                    copyTri.resetInnovation();  // geometry changed in place → drop stale stats
#ifdef KISS_ICP_DEBUG_MESH
                    history.modify(copyTri);
#endif
                }
            }
            secondVertex.edgeList.push_back(copyEdgeIndex);
            firstVertex.edgeList.pop_front();
        }
    } else {
        return false;
    }

    faceToSwap.edgesID[faceToSwap.getNewEdgeIndex(&secondEdge)] = secondEdgeIndex;
    faceToSwap.origin = TriangleOrigin::vertexReduction;
    faceToSwap.resetInnovation();  // geometry changed in place → drop stale stats
#ifdef KISS_ICP_DEBUG_MESH
    history.modify(faceToSwap);
#endif

    auto faceIndex = secondEdge.getFaceIndex(triangleToRemoveIndex);
    if (faceIndex != static_cast<size_t>(-1)) {
        secondEdge.faces[faceIndex] = faceToSwapId;
    } else {
        throw std::runtime_error("Face is not part of edge: " +
                                 std::to_string(triangleToRemoveIndex));
    }

    thirdVertex.edgeList.removeValue(thirdEdgeIndex);
    currentMap.removeEdge(thirdEdgeIndex, false);
    currentMap.removeEdge(firstEdgeIndex, false);
    currentMap.removeTriangle(triangleToRemoveIndex);
    currentMap.removePoint(first);
    return true;
}

size_t MapBuilder::iterateClockwise(
    Point &scanPoint,
    Vec3 &referenceNormal,
    Vec3 &scannerReferencePosition,
    std::vector<std::tuple<size_t, double>> &nonCompletedVertsSorted,
    int &trianglesBuilt) {
    bool mergeDetected = false;
    size_t meshMergeVertex = static_cast<size_t>(-1);
    size_t currentBuildingIndex = 0;
    size_t currentBuildingVertexId;
    double currentBuildingVertexAngle;
    std::tie(currentBuildingVertexId, currentBuildingVertexAngle) =
        nonCompletedVertsSorted[currentBuildingIndex];

    for (size_t v = 1; v < nonCompletedVertsSorted.size(); ++v) {
        auto &buildPoint = currentMap.getPoint(currentBuildingVertexId);
        auto v_index = std::get<0>(nonCompletedVertsSorted[v]);
        if (v_index == static_cast<size_t>(-1)) continue;
        auto &v_point = currentMap.getPoint(v_index);
        auto buildEdge = buildPoint.edgeList.front();
        auto otherBuildVertex =
            currentMap.getEdge(buildEdge).getOtherVertex(currentBuildingVertexId);
        auto &otherBuildPoint = currentMap.getPoint(otherBuildVertex);

        auto angleBetween =
            std::abs(std::get<1>(nonCompletedVertsSorted[v]) - currentBuildingVertexAngle);
        if (angleBetween > M_PI || angleBetween < 0.) break;

        if (v_index == otherBuildVertex) {
            // Check cross product orientation
            Vec3 scanToBuild = scanPoint.getCoordinates() - buildPoint.getCoordinates();
            Vec3 buildToOther = otherBuildPoint.getCoordinates() - buildPoint.getCoordinates();
            if (scanToBuild.cross(buildToOther).dot(referenceNormal) <= 0) {
                break;
            }

            size_t vertices[3] = {scanPoint.getId(), otherBuildVertex, currentBuildingVertexId};
            if (currentMap.triangleEdgesNotFitting(vertices) ||
                triangleQualityNotFitting(scanPoint, otherBuildPoint,
                                          currentMap.getPoint(currentBuildingVertexId)))
                break;

            if (mergeDetected) {
                size_t vertices2[3] = {scanPoint.getId(), currentBuildingVertexId, meshMergeVertex};
                if (currentMap.triangleEdgesNotFitting(vertices2) ||
                    anglesNotFitting(
                        scanPoint, buildPoint, currentMap.getPoint(meshMergeVertex),
                        std::bind(&MapBuilder::isAngleNotFitting, this, std::placeholders::_1)) ||
                    anglesNotFitting(
                        scanPoint, buildPoint, otherBuildPoint,
                        std::bind(&MapBuilder::isAngleNotFitting, this, std::placeholders::_1)) ||
                    triangleQualityNotFitting(scanPoint, buildPoint,
                                              currentMap.getPoint(meshMergeVertex)) ||
                    triangleQualityNotFitting(scanPoint, buildPoint, otherBuildPoint)) {
                    iterateBrokenTriangles(v_index, currentMap);
                    iterateBrokenTriangles(buildPoint.getId(), currentMap);
                    iterateBrokenTriangles(meshMergeVertex, currentMap);
                    break;
                }
                if (commonEdgeExists(meshMergeVertex, currentBuildingVertexId, false)) break;
                if (!triangleCanBeBuilt(vertices, referenceNormal, currentMap) ||
                    !triangleCanBeBuilt(vertices2, referenceNormal, currentMap))
                    break;

                auto indE1 = currentMap.addEdge(meshMergeVertex, currentBuildingVertexId);
                auto indE2 = currentMap.addEdge(scanPoint.getId(), currentBuildingVertexId);
                auto indE3 = currentMap.addEdge(scanPoint.getId(), otherBuildVertex);

                size_t edges2[3] = {scanPoint.edgeList.front(), indE1, indE2};
                currentMap.addTriangle(vertices2, edges2, scannerReferencePosition, false,
                                       TriangleOrigin::meshMerge);

                scanPoint.addEdge(indE2);
                scanPoint.addEdge(indE3);
                buildPoint.addEdge(indE2);
                buildPoint.addEdge(indE1);
                otherBuildPoint.addEdge(indE3, true);
                currentMap.getPoint(meshMergeVertex).addEdge(indE1, true);

                size_t edges[3] = {indE2, buildEdge, indE3};
                currentMap.addTriangle(vertices, edges, scannerReferencePosition, false,
                                       TriangleOrigin::meshMerge);
                trianglesBuilt += 2;
                tryHoleClosing(meshMergeVertex, scannerReferencePosition);
                mergeDetected = false;
                meshMergeVertex = static_cast<size_t>(-1);
                currentBuildingIndex = v;
                std::tie(currentBuildingVertexId, currentBuildingVertexAngle) =
                    nonCompletedVertsSorted[currentBuildingIndex];
            } else {
                if (trianglesBuilt > 0 && angleTooSmall(angleBetween) &&
                    !anglesNotFitting(
                        scanPoint, buildPoint, otherBuildPoint,
                        std::bind(&MapBuilder::angleTooLarge, this, std::placeholders::_1))) {
                    if (verticesJoin(buildPoint.getId(), otherBuildVertex, true)) {
                        nonCompletedVertsSorted[currentBuildingIndex] = {
                            static_cast<size_t>(-1), currentBuildingVertexAngle};
                        currentBuildingIndex = v;
                        std::tie(currentBuildingVertexId, currentBuildingVertexAngle) =
                            nonCompletedVertsSorted[currentBuildingIndex];
                        continue;
                    }
                }
                if (edgeFlipBuildEdge(scannerReferencePosition, static_cast<size_t>(-1), false,
                                      scanPoint, buildPoint, otherBuildPoint, currentMap)) {
                    trianglesBuilt += 1;
                    currentBuildingIndex = v;
                    std::tie(currentBuildingVertexId, currentBuildingVertexAngle) =
                        nonCompletedVertsSorted[currentBuildingIndex];
                    continue;
                }
                if (!triangleCanBeBuilt(vertices, referenceNormal, currentMap) ||
                    anglesNotFitting(
                        scanPoint, buildPoint, otherBuildPoint,
                        std::bind(&MapBuilder::isAngleNotFitting, this, std::placeholders::_1))) {
                    if (trianglesBuilt != 0 &&
                        edgeFlipScanEdge(scannerReferencePosition, static_cast<size_t>(-1), false,
                                         false, scanPoint, buildPoint, otherBuildPoint,
                                         currentMap)) {
                        ++trianglesBuilt;
                        currentBuildingIndex = v;
                        std::tie(currentBuildingVertexId, currentBuildingVertexAngle) =
                            nonCompletedVertsSorted[currentBuildingIndex];
                        continue;
                    } else {
                        iterateBrokenTriangles(v_index, currentMap);
                        iterateBrokenTriangles(buildPoint.getId(), currentMap);
                        break;
                    }
                }
                if (trianglesBuilt == 0) {
                    auto tmp = currentMap.addEdge(scanPoint.getId(), currentBuildingVertexId);
                    buildPoint.addEdge(tmp);
                    scanPoint.addEdge(tmp, true);
                } else {
                    buildPoint.setComplete();
                }
                auto ind = currentMap.addEdge(scanPoint.getId(), otherBuildVertex);
                otherBuildPoint.addEdge(ind, true);

                size_t edges[3] = {ind, buildEdge, scanPoint.edgeList.front()};
                scanPoint.addEdge(ind);
                currentMap.addTriangle(vertices, edges, scannerReferencePosition, false,
                                       TriangleOrigin::expansion);
                currentBuildingIndex = v;
                std::tie(currentBuildingVertexId, currentBuildingVertexAngle) =
                    nonCompletedVertsSorted[currentBuildingIndex];
                ++trianglesBuilt;
            }
        } else {
            const Vec3 &_v = v_point.getCoordinates();
            const Vec3 &buildCoords = buildPoint.getCoordinates();
            const Vec3 &otherBuildCoords = otherBuildPoint.getCoordinates();

            if ((_v - scanPoint.getCoordinates())
                    .cross(otherBuildCoords - _v)
                    .dot(referenceNormal) >= 0) {
                auto tmp =
                    (buildCoords - _v).cross(otherBuildCoords - buildCoords).dot(referenceNormal);
                auto tmp2 = (buildCoords - scanPoint.getCoordinates())
                                .cross(otherBuildCoords - buildCoords)
                                .dot(referenceNormal);
                if (std::abs(tmp) > 0.0001 && tmp > 0 && tmp2 <= 0) {
                    iterateBrokenTriangles(v_index, currentMap);
                    iterateBrokenTriangles(buildPoint.getId(), currentMap);
                    break;
                }
            } else {
                if ((_v - buildCoords).cross(otherBuildCoords - _v).dot(referenceNormal) <= 0) {
                    continue;
                }
            }
            if (mergeDetected || trianglesBuilt == 0) {
                iterateBrokenTriangles(v_index, currentMap);
                iterateBrokenTriangles(buildPoint.getId(), currentMap);
                break;
            } else {
                mergeDetected = true;
                meshMergeVertex = currentBuildingVertexId;
                currentBuildingIndex = v;
                std::tie(currentBuildingVertexId, currentBuildingVertexAngle) =
                    nonCompletedVertsSorted[currentBuildingIndex];
            }
        }
    }
    return mergeDetected ? meshMergeVertex : currentBuildingVertexId;
}

size_t MapBuilder::iterateCounterClockwise(
    Point &scanPoint,
    Vec3 &referenceNormal,
    Vec3 &scannerReferencePosition,
    std::vector<std::tuple<size_t, double>> &nonCompletedVertsSorted,
    int &trianglesBuilt,
    size_t &lastBuiltVertex) {
    bool mergeDetected = false;
    size_t currentBuildingIndex = 0;

    size_t currentBuildingVertexId = std::get<0>(nonCompletedVertsSorted[currentBuildingIndex]);
    double currentBuildingVertexAngle = 2 * M_PI;

    while (currentBuildingVertexId == static_cast<size_t>(-1) ||
           currentMap.getPoint(currentBuildingVertexId).isRemoved) {
        ++currentBuildingIndex;
        currentBuildingVertexId = std::get<0>(nonCompletedVertsSorted[currentBuildingIndex]);
        currentBuildingVertexAngle =
            2 * M_PI + std::get<1>(nonCompletedVertsSorted[currentBuildingIndex]);
    }

    const auto lastIndex = currentBuildingIndex;
    size_t meshMergeVertex = static_cast<size_t>(-1);

    for (int v = static_cast<int>(nonCompletedVertsSorted.size()) - 1;
         v >= static_cast<int>(lastIndex); --v) {
        if (currentBuildingVertexId == lastBuiltVertex && trianglesBuilt != 0) break;
        if (currentBuildingVertexId == static_cast<size_t>(-1)) {
            currentBuildingIndex = v;
            std::tie(currentBuildingVertexId, currentBuildingVertexAngle) =
                nonCompletedVertsSorted[currentBuildingIndex];
            continue;
        }

        auto &buildPoint = currentMap.getPoint(currentBuildingVertexId);
        auto v_index = std::get<0>(nonCompletedVertsSorted[v]);
        if (v_index == static_cast<size_t>(-1)) continue;
        auto &v_point = currentMap.getPoint(v_index);
        if (v_point.isRemoved) continue;

        auto buildEdge = buildPoint.edgeList.back();
        auto otherBuildVertex =
            currentMap.getEdge(buildEdge).getOtherVertex(currentBuildingVertexId);
        auto &otherBuildPoint = currentMap.getPoint(otherBuildVertex);

        auto angleBetween =
            std::abs(currentBuildingVertexAngle - std::get<1>(nonCompletedVertsSorted[v]));
        if (angleBetween > M_PI || angleBetween < 0.) break;

        if (v_index == otherBuildVertex) {
            Vec3 scanToBuild = scanPoint.getCoordinates() - buildPoint.getCoordinates();
            Vec3 buildToOther = otherBuildPoint.getCoordinates() - buildPoint.getCoordinates();
            if (scanToBuild.cross(buildToOther).dot(referenceNormal) >= 0) {
                break;
            }

            size_t vertices[3] = {scanPoint.getId(), currentBuildingVertexId, otherBuildVertex};
            if (currentMap.triangleEdgesNotFitting(vertices) ||
                triangleQualityNotFitting(scanPoint,
                                          currentMap.getPoint(currentBuildingVertexId),
                                          otherBuildPoint))
                break;

            if (mergeDetected) {
                size_t vertices2[3] = {scanPoint.getId(), meshMergeVertex, currentBuildingVertexId};
                if (currentMap.triangleEdgesNotFitting(vertices2) ||
                    anglesNotFitting(
                        scanPoint, buildPoint, currentMap.getPoint(meshMergeVertex),
                        std::bind(&MapBuilder::isAngleNotFitting, this, std::placeholders::_1)) ||
                    anglesNotFitting(
                        scanPoint, buildPoint, otherBuildPoint,
                        std::bind(&MapBuilder::isAngleNotFitting, this, std::placeholders::_1)) ||
                    triangleQualityNotFitting(scanPoint, buildPoint,
                                              currentMap.getPoint(meshMergeVertex)) ||
                    triangleQualityNotFitting(scanPoint, buildPoint, otherBuildPoint) ||
                    commonEdgeExists(meshMergeVertex, currentBuildingVertexId, false) ||
                    !triangleCanBeBuilt(vertices, referenceNormal, currentMap) ||
                    !triangleCanBeBuilt(vertices2, referenceNormal, currentMap)) {
                    iterateBrokenTriangles(v_index, currentMap);
                    iterateBrokenTriangles(buildPoint.getId(), currentMap);
                    iterateBrokenTriangles(meshMergeVertex, currentMap);
                    break;
                }

                auto indE1 = currentMap.addEdge(meshMergeVertex, currentBuildingVertexId);
                auto indE2 = currentMap.addEdge(scanPoint.getId(), currentBuildingVertexId);
                size_t indE3 = static_cast<size_t>(-1);
                if (lastBuiltVertex == otherBuildVertex) {
                    indE3 = scanPoint.edgeList.front();
                } else {
                    indE3 = currentMap.addEdge(scanPoint.getId(), otherBuildVertex);
                    otherBuildPoint.addEdge(indE3);
                }

                size_t edges2[3] = {scanPoint.edgeList.back(), indE1, indE2};
                currentMap.addTriangle(vertices2, edges2, scannerReferencePosition, false,
                                       TriangleOrigin::meshMerge);

                scanPoint.addEdge(indE2, true);
                if (lastBuiltVertex != otherBuildVertex) scanPoint.addEdge(indE3, true);
                buildPoint.addEdge(indE2, true);
                buildPoint.addEdge(indE1, true);
                currentMap.getPoint(meshMergeVertex).addEdge(indE1);

                size_t edges[3] = {indE2, buildEdge, indE3};
                currentMap.addTriangle(vertices, edges, scannerReferencePosition, false,
                                       TriangleOrigin::meshMerge);
                trianglesBuilt += 2;
                tryHoleClosing(meshMergeVertex, scannerReferencePosition);
                mergeDetected = false;
                meshMergeVertex = static_cast<size_t>(-1);
                currentBuildingIndex = v;
                std::tie(currentBuildingVertexId, currentBuildingVertexAngle) =
                    nonCompletedVertsSorted[currentBuildingIndex];
            } else {
                if (trianglesBuilt > 0 && angleTooSmall(angleBetween) &&
                    !anglesNotFitting(
                        scanPoint, buildPoint, otherBuildPoint,
                        std::bind(&MapBuilder::angleTooLarge, this, std::placeholders::_1))) {
                    if (verticesJoin(buildPoint.getId(), otherBuildVertex, false)) {
                        if (otherBuildVertex == lastBuiltVertex) {
                            auto &edgeToRemove = currentMap.getEdge(scanPoint.edgeList.front());
                            auto &edgeToKeep = currentMap.getEdge(scanPoint.edgeList.back());
                            auto &triangleToSwap = currentMap.getTriangle(edgeToRemove.faces[0]);
                            edgeToKeep.addFace(triangleToSwap.getId());
                            triangleToSwap.edgesID[triangleToSwap.getNewEdgeIndex(&edgeToKeep)] =
                                edgeToKeep.getId();
                            scanPoint.edgeList.pop_front();
                            otherBuildPoint.edgeList.removeValue(edgeToRemove.getId());
                            currentMap.removeEdge(edgeToRemove.getId(), false);
                            scanPoint.setComplete();
                            otherBuildPoint.setComplete();
                            break;
                        }
                        nonCompletedVertsSorted[currentBuildingIndex] = {
                            static_cast<size_t>(-1), currentBuildingVertexAngle};
                        currentBuildingIndex = v;
                        std::tie(currentBuildingVertexId, currentBuildingVertexAngle) =
                            nonCompletedVertsSorted[currentBuildingIndex];
                        continue;
                    }
                }
                if (edgeFlipBuildEdge(scannerReferencePosition, lastBuiltVertex, true, scanPoint,
                                      buildPoint, otherBuildPoint, currentMap)) {
                    trianglesBuilt += 1;
                    currentBuildingIndex = v;
                    std::tie(currentBuildingVertexId, currentBuildingVertexAngle) =
                        nonCompletedVertsSorted[currentBuildingIndex];
                    continue;
                }
                if (!triangleCanBeBuilt(vertices, referenceNormal, currentMap) ||
                    anglesNotFitting(
                        scanPoint, buildPoint, otherBuildPoint,
                        std::bind(&MapBuilder::isAngleNotFitting, this, std::placeholders::_1))) {
                    if (trianglesBuilt != 0 &&
                        edgeFlipScanEdge(scannerReferencePosition, lastBuiltVertex, true, false,
                                         scanPoint, buildPoint, otherBuildPoint, currentMap)) {
                        ++trianglesBuilt;
                        currentBuildingIndex = v;
                        std::tie(currentBuildingVertexId, currentBuildingVertexAngle) =
                            nonCompletedVertsSorted[currentBuildingIndex];
                        continue;
                    } else {
                        iterateBrokenTriangles(v_index, currentMap);
                        iterateBrokenTriangles(buildPoint.getId(), currentMap);
                        break;
                    }
                }
                if (trianglesBuilt == 0) {
                    auto ind = currentMap.addEdge(scanPoint.getId(), currentBuildingVertexId);
                    buildPoint.addEdge(ind, true);
                    scanPoint.addEdge(ind);
                } else {
                    buildPoint.setComplete();
                }
                size_t ind;
                if (lastBuiltVertex == otherBuildVertex) {
                    ind = scanPoint.edgeList.front();
                } else {
                    ind = currentMap.addEdge(scanPoint.getId(), otherBuildVertex);
                    otherBuildPoint.addEdge(ind);
                }
                size_t edges[3] = {ind, buildEdge, scanPoint.edgeList.back()};
                if (lastBuiltVertex != otherBuildVertex) scanPoint.addEdge(ind, true);
                currentMap.addTriangle(vertices, edges, scannerReferencePosition, false,
                                       TriangleOrigin::expansion);
                currentBuildingIndex = v;
                std::tie(currentBuildingVertexId, currentBuildingVertexAngle) =
                    nonCompletedVertsSorted[currentBuildingIndex];
                ++trianglesBuilt;
            }
            if (lastBuiltVertex == otherBuildVertex) {
                scanPoint.setComplete();
                otherBuildPoint.setComplete();
                break;
            }
        } else {
            const Vec3 &_v = v_point.getCoordinates();
            const Vec3 &buildCoords = buildPoint.getCoordinates();
            const Vec3 &otherBuildCoords = otherBuildPoint.getCoordinates();

            if ((_v - scanPoint.getCoordinates())
                    .cross(otherBuildCoords - _v)
                    .dot(referenceNormal) <= 0) {
                auto tmp =
                    (buildCoords - _v).cross(otherBuildCoords - buildCoords).dot(referenceNormal);
                auto tmp2 = (buildCoords - scanPoint.getCoordinates())
                                .cross(otherBuildCoords - buildCoords)
                                .dot(referenceNormal);
                if (std::abs(tmp) > 0.0001 && tmp < 0 && tmp2 >= 0) {
                    iterateBrokenTriangles(v_index, currentMap);
                    iterateBrokenTriangles(buildPoint.getId(), currentMap);
                    break;
                }
            } else {
                if ((_v - buildCoords).cross(otherBuildCoords - _v).dot(referenceNormal) >= 0) {
                    continue;
                }
            }

            size_t vertices[3] = {scanPoint.getId(), buildPoint.getId(), v_index};
            if (mergeDetected || trianglesBuilt == 0) {
                iterateBrokenTriangles(v_index, currentMap);
                iterateBrokenTriangles(buildPoint.getId(), currentMap);
                break;
            } else if (v_index == lastBuiltVertex) {
                if (!currentMap.triangleEdgesNotFitting(vertices) &&
                    verticesFacingNormal(vertices, currentMap, referenceNormal) &&
                    !anglesNotFitting(
                        scanPoint, buildPoint, v_point,
                        std::bind(&MapBuilder::isAngleNotFitting, this, std::placeholders::_1)) &&
                    !triangleQualityNotFitting(scanPoint, buildPoint, v_point)) {
                    auto ind = currentMap.addEdge(buildPoint.getId(), v_index);
                    buildPoint.addEdge(ind);
                    v_point.addEdge(ind, true);
                    size_t edges[3] = {ind, scanPoint.edgeList.front(), scanPoint.edgeList.back()};
                    currentMap.addTriangle(vertices, edges, scannerReferencePosition, false,
                                           TriangleOrigin::mapClosing);
                    ++trianglesBuilt;
                    scanPoint.setComplete();
                    break;
                } else if (edgeFlipScanEdge(scannerReferencePosition, lastBuiltVertex, true, true,
                                            scanPoint, buildPoint, otherBuildPoint, currentMap)) {
                    ++trianglesBuilt;
                    currentBuildingIndex = v;
                    std::tie(currentBuildingVertexId, currentBuildingVertexAngle) =
                        nonCompletedVertsSorted[currentBuildingIndex];
                } else {
                    iterateBrokenTriangles(v_index, currentMap);
                    iterateBrokenTriangles(buildPoint.getId(), currentMap);
                    break;
                }
            } else {
                mergeDetected = true;
                meshMergeVertex = currentBuildingVertexId;
                currentBuildingIndex = v;
                std::tie(currentBuildingVertexId, currentBuildingVertexAngle) =
                    nonCompletedVertsSorted[currentBuildingIndex];
            }
        }
    }
    return mergeDetected ? meshMergeVertex : currentBuildingVertexId;
}

void MapBuilder::tryHoleClosing(size_t &mergeVertex, Vec3 &referencePosition) {
    if (mergeVertex == static_cast<size_t>(-1) || currentMap.pointOutOfRange(mergeVertex)) return;
    if (currentMap.getPoint(mergeVertex).isComplete()) {
        for (auto &edge : currentMap.getPoint(mergeVertex).edgeList) {
            if (!currentMap.getEdge(edge).isComplete()) {
                // Topological inconsistency: vertex marked complete but has incomplete edges.
                // Fix the state by unmarking and let a future pass re-close the hole.
                currentMap.getPoint(mergeVertex).setComplete(false);
                return;
            }
        }
        return;
    }
    if (currentMap.getPoint(mergeVertex).isRemoved) return;

    size_t currentVertex = mergeVertex;
    std::vector<size_t> vertices;
    std::vector<size_t> edges;
    Vec3 centroid = Vec3::Zero();

    for (size_t i = 0; i < 12; i++) {
        size_t backEdge = currentMap.getPoint(currentVertex).edgeList.back();
        vertices.push_back(currentVertex);
        edges.push_back(backEdge);
        if (i > 0) {
            auto &e1 = currentMap.getEdge(edges[i]);
            auto &e2 = currentMap.getEdge(edges[i - 1]);
            if (e1.faces[0] == e2.faces[0]) return;
        }
        if (currentMap.getEdge(backEdge).isComplete()) return;
        auto otherVertex = currentMap.getEdge(backEdge).getOtherVertex(currentVertex);
        if (otherVertex == mergeVertex) {
            edges.push_back(backEdge);
            if (vertices.size() == 3) {
                // Close triangular hole
                const Vec3 &a = currentMap.getPoint(vertices[0]).getCoordinates();
                const Vec3 &b = currentMap.getPoint(vertices[1]).getCoordinates();
                const Vec3 &c = currentMap.getPoint(vertices[2]).getCoordinates();
                auto n1 = currentMap.getTriangle(currentMap.getEdge(edges[0]).faces[0])
                              .getNormal(currentMap.getMeshVertices());
                auto n2 = currentMap.getTriangle(currentMap.getEdge(edges[1]).faces[0])
                              .getNormal(currentMap.getMeshVertices());
                auto n3 = currentMap.getTriangle(currentMap.getEdge(edges[2]).faces[0])
                              .getNormal(currentMap.getMeshVertices());
                Vec3 tmp = (b - a).cross(c - b);
                if (n1.dot(tmp) > 0 || n2.dot(tmp) > 0 || n3.dot(tmp) > 0) {
                    currentMap.addTriangle(vertices.data(), edges.data(), referencePosition, false,
                                           TriangleOrigin::holeClosing);
                } else {
                    return;
                }
            } else if (vertices.size() == 4) {
                // Close quadrilateral hole
                auto &a = currentMap.getPoint(vertices[0]);
                auto &b = currentMap.getPoint(vertices[1]);
                auto &c = currentMap.getPoint(vertices[2]);
                auto &d = currentMap.getPoint(vertices[3]);
                Vec3 ab = safeNormalize(b.getCoordinates() - a.getCoordinates());
                Vec3 bc = safeNormalize(c.getCoordinates() - b.getCoordinates());
                Vec3 cd = safeNormalize(d.getCoordinates() - c.getCoordinates());
                Vec3 da = safeNormalize(a.getCoordinates() - d.getCoordinates());
                auto n1 = currentMap.getTriangle(currentMap.getEdge(edges[0]).faces[0])
                              .getNormal(currentMap.getMeshVertices());
                auto n2 = currentMap.getTriangle(currentMap.getEdge(edges[1]).faces[0])
                              .getNormal(currentMap.getMeshVertices());
                auto n3 = currentMap.getTriangle(currentMap.getEdge(edges[2]).faces[0])
                              .getNormal(currentMap.getMeshVertices());
                auto n4 = currentMap.getTriangle(currentMap.getEdge(edges[3]).faces[0])
                              .getNormal(currentMap.getMeshVertices());

                if (ab.cross(bc).dot(n2) < 0) {
                    currentMap.scheduleVertexRemoval(b.getId());
                    return;
                }
                if (bc.cross(cd).dot(n3) < 0) {
                    currentMap.scheduleVertexRemoval(c.getId());
                    return;
                }
                if (cd.cross(da).dot(n4) < 0) {
                    currentMap.scheduleVertexRemoval(d.getId());
                    return;
                }
                if (da.cross(ab).dot(n1) < 0) {
                    currentMap.scheduleVertexRemoval(a.getId());
                    return;
                }

                Scalar alphaAngle =
                    ab.cross(bc).dot(n1) > 0 ? std::acos(ab.dot(bc)) : static_cast<Scalar>(M_PI);
                Scalar betaAngle =
                    bc.cross(cd).dot(n2) > 0 ? std::acos(bc.dot(cd)) : static_cast<Scalar>(M_PI);
                Scalar gammaAngle =
                    cd.cross(da).dot(n3) > 0 ? std::acos(cd.dot(da)) : static_cast<Scalar>(M_PI);
                Scalar deltaAngle =
                    da.cross(ab).dot(n4) > 0 ? std::acos(da.dot(ab)) : static_cast<Scalar>(M_PI);

                if (alphaAngle + gammaAngle > M_PI) {
                    if (n1.dot((b.getCoordinates() - a.getCoordinates())
                                   .cross(c.getCoordinates() - b.getCoordinates())) < 0 &&
                        n3.dot((c.getCoordinates() - a.getCoordinates())
                                   .cross(d.getCoordinates() - c.getCoordinates())) < 0) {
                        return;
                    } else if (distance(a.getCoordinates(), c.getCoordinates()) >
                               buildingQueryRadius_) {
                        centroid = (a.getCoordinates() + c.getCoordinates()) / 2.0;
                        closeHoleWithCentroid(centroid, referencePosition, vertices, edges);
                    } else {
                        size_t ac = currentMap.addEdge(a.getId(), c.getId());
                        a.addEdge(ac);
                        c.addEdge(ac);
                        size_t vertices1[3] = {a.getId(), b.getId(), c.getId()};
                        size_t vertices2[3] = {a.getId(), c.getId(), d.getId()};
                        size_t edges1[3] = {edges[0], edges[1], ac};
                        size_t edges2[3] = {edges[2], edges[3], ac};
                        currentMap.addTriangle(vertices1, edges1, referencePosition, false,
                                               TriangleOrigin::holeClosing);
                        currentMap.addTriangle(vertices2, edges2, referencePosition, false,
                                               TriangleOrigin::holeClosing);
                    }
                } else if (betaAngle + deltaAngle > M_PI) {
                    if (n2.dot((b.getCoordinates() - a.getCoordinates())
                                   .cross(d.getCoordinates() - b.getCoordinates())) < 0 &&
                        n4.dot((d.getCoordinates() - c.getCoordinates())
                                   .cross(b.getCoordinates() - d.getCoordinates())) < 0) {
                        return;
                    } else if (distance(b.getCoordinates(), d.getCoordinates()) >
                               buildingQueryRadius_) {
                        centroid = (b.getCoordinates() + d.getCoordinates()) / 2.0;
                        closeHoleWithCentroid(centroid, referencePosition, vertices, edges);
                    } else {
                        size_t bd = currentMap.addEdge(b.getId(), d.getId());
                        b.addEdge(bd);
                        d.addEdge(bd);
                        size_t vertices1[3] = {a.getId(), b.getId(), d.getId()};
                        size_t vertices2[3] = {c.getId(), d.getId(), b.getId()};
                        size_t edges1[3] = {edges[0], edges[3], bd};
                        size_t edges2[3] = {edges[1], edges[2], bd};
                        currentMap.addTriangle(vertices1, edges1, referencePosition, false,
                                               TriangleOrigin::holeClosing);
                        currentMap.addTriangle(vertices2, edges2, referencePosition, false,
                                               TriangleOrigin::holeClosing);
                    }
                } else {
                    return;
                }
            } else {
                // General polygon hole
                bool vertexScheduledForRemoval = false;
                for (size_t j = 0; j < vertices.size(); j++) {
                    auto &va = currentMap.getPoint(vertices[j]);
                    auto &vb = currentMap.getPoint(vertices[(j + 1) % vertices.size()]);
                    auto &vc = currentMap.getPoint(vertices[(j + 2) % vertices.size()]);
                    Vec3 abDir = safeNormalize(vb.getCoordinates() - va.getCoordinates());
                    Vec3 bcDir = safeNormalize(vc.getCoordinates() - vb.getCoordinates());
                    auto n1 = currentMap.getTriangle(currentMap.getEdge(edges[j]).faces[0])
                                  .getNormal(currentMap.getMeshVertices());
                    if (abDir.cross(bcDir).dot(n1) < 0) {
                        currentMap.scheduleVertexRemoval(vb.getId());
                        vertexScheduledForRemoval = true;
                    }
                    centroid = centroid + va.getCoordinates();
                }
                if (vertexScheduledForRemoval) {
                    return;
                }
                centroid /= static_cast<Scalar>(vertices.size());
                closeHoleWithCentroid(centroid, referencePosition, vertices, edges);
            }
            for (auto v : vertices) {
                currentMap.getPoint(v).setComplete();
            }
            break;
        } else {
            currentVertex = otherVertex;
        }
    }
}

void MapBuilder::closeHoleWithCentroid(Vec3 &centroid,
                                       Vec3 &referencePosition,
                                       std::vector<size_t> &vertices,
                                       std::vector<size_t> &edges) {
    auto centroidID = currentMap.addPoint(centroid);
    size_t firstBuiltEdgeID = currentMap.addEdge(centroidID, vertices[0]);
    size_t lastBuiltEdgeID = firstBuiltEdgeID;
    currentMap.getPoint(centroidID).addEdge(firstBuiltEdgeID, true);
    currentMap.getPoint(vertices[0]).addEdge(firstBuiltEdgeID);

    // Hole-closing fan is NOT subject to the area/aspect quality gate:
    // setComplete() below assumes every centroid edge is face-backed, and
    // skipping a fan slice breaks that invariant. The hole is fully determined
    // by the surrounding ring, so the only sensible outcome is "close it all".
    for (size_t i = 1; i < vertices.size(); i++) {
        size_t nextEdge = currentMap.addEdge(vertices[i], centroidID);
        currentMap.getPoint(vertices[i]).addEdge(nextEdge);
        currentMap.getPoint(centroidID).addEdge(nextEdge, true);
        size_t tri_vertices[3] = {vertices[i - 1], vertices[i], centroidID};
        size_t tri_edges[3] = {lastBuiltEdgeID, edges[i - 1], nextEdge};
        currentMap.addTriangle(tri_vertices, tri_edges, referencePosition, false,
                               TriangleOrigin::holeClosing);
        lastBuiltEdgeID = nextEdge;
    }

    size_t tri_vertices[3] = {vertices[vertices.size() - 1], vertices[0], centroidID};
    size_t tri_edges[3] = {firstBuiltEdgeID, edges[vertices.size() - 1], lastBuiltEdgeID};
    currentMap.addTriangle(tri_vertices, tri_edges, referencePosition, false,
                           TriangleOrigin::holeClosing);
    currentMap.getPoint(centroidID).setComplete();
}

}  // namespace kiss_icp::mesh
