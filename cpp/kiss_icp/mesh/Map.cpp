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

#include "Map.hpp"

#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace kiss_icp::mesh {

// ========== Query Methods ==========

TriangleQueryResult Map::getClosestTriangle(const Vec3 &scannedPosition,
                                            Scalar radius,
                                            const Vec3 &shootingPosition) const {
    auto results = grid_->getNeighbours(scannedPosition, radius, numberOfNeighboursToSearch_,
                                        getMeshVertices());
    TriangleQueryResult bestResult;

    // View direction from scanner to scanned point (for back-face culling)
    const Vec3 viewDirection = scannedPosition - shootingPosition;

    // Iterate through all triangles connected to nearby points
    for (auto pointId : results) {
        const auto &pt = getPoint(pointId);
        for (auto edgeID : pt.edgeList) {
            const auto &e = getEdge(edgeID);
            for (const auto triangleID : e.faces) {
                const auto &triangle = getTriangle(triangleID);

                // Back-face culling: reject triangles facing away from the scanner.
                // If normal · viewDirection > 0, the triangle faces the same direction
                // as the viewing ray, meaning we're seeing its back side.
                const Vec3 normal = triangle.getNormal(getMeshVertices());
                if (normal.dot(viewDirection) > 0) {
                    continue;
                }

                // Early rejection based on plane distance
                if (triangle.getDistanceToPlane(scannedPosition, getMeshVertices()) >
                    bestResult.distance) {
                    continue;
                }

                auto distanceRelation =
                    triangle.getDistanceToPoint(scannedPosition, getMeshVertices());
                if (distanceRelation.distance < bestResult.distance) {
                    bestResult.distance = distanceRelation.distance;
                    bestResult.relation = distanceRelation.relation;
                    bestResult.triangle = &triangle;
                }
            }
        }
    }

    return bestResult;
}

std::vector<size_t> Map::getNonCompletedVertices(const Vec3 &scannedPosition,
                                                 Scalar radius,
                                                 const Vec3 &shootingPosition) const {
    std::vector<size_t> nonCompletedVerts;
    auto results = grid_->getNeighbours(scannedPosition, radius, 800, getMeshVertices());

    for (auto pointId : results) {
        const auto &pt = getPoint(pointId);
        if (!pt.isComplete()) {
            // Check triangle normals to ensure they face the sensor
            if (pt.edgeList.size() > 0) {
                const auto &frontTriangle = getTriangle(getEdge(pt.edgeList.front()).faces[0]);
                const auto &backTriangle = getTriangle(getEdge(pt.edgeList.back()).faces[0]);

                Vec3 viewDirection = shootingPosition - scannedPosition;
                if (frontTriangle.getNormal(getMeshVertices()).dot(viewDirection) > 0 ||
                    backTriangle.getNormal(getMeshVertices()).dot(viewDirection) > 0) {
                    nonCompletedVerts.push_back(pointId);
                }
            }
        }
    }
    return nonCompletedVerts;
}

// ========== Accessors ==========

Point &Map::getPoint(size_t id) { return mapData_->mainPointList.at(id); }

const Point &Map::getPoint(size_t id) const { return mapData_->mainPointList.at(id); }

bool Map::pointOutOfRange(size_t id) const { return id >= mapData_->mainPointList.size(); }

Edge &Map::getEdge(size_t id) { return mapData_->mainEdgeList.at(id); }

const Edge &Map::getEdge(size_t id) const { return mapData_->mainEdgeList.at(id); }

Triangle &Map::getTriangle(size_t id) { return mapData_->mainTriangleList.at(id); }

const Triangle &Map::getTriangle(size_t id) const { return mapData_->mainTriangleList.at(id); }

bool Map::triangleOutOfRange(size_t id) const { return id >= mapData_->mainTriangleList.size(); }

Triangle &Map::getNewestTriangle() { return mapData_->mainTriangleList.back(); }

const Triangle &Map::getNewestTriangle() const { return mapData_->mainTriangleList.back(); }

Point *Map::getMeshVertices() { return mapData_->mainPointList.data(); }

const Point *Map::getMeshVertices() const { return mapData_->mainPointList.data(); }

Edge *Map::getMeshEdges() { return mapData_->mainEdgeList.data(); }

const Edge *Map::getMeshEdges() const { return mapData_->mainEdgeList.data(); }

Triangle *Map::getMeshTriangles() { return mapData_->mainTriangleList.data(); }

const Triangle *Map::getMeshTriangles() const { return mapData_->mainTriangleList.data(); }

// ========== Modification Methods ==========

size_t Map::addPoint(Scalar x, Scalar y, Scalar z, const Mat3 &pointCovariance) {
    size_t index;
    if (mapData_->emptyPointIndexes.empty()) {
        index = mapData_->mainPointList.size();
        mapData_->mainPointList.emplace_back(x, y, z, index, pointCovariance);
        grid_->addPoint(mapData_->mainPointList.back());
    } else {
        index = mapData_->emptyPointIndexes.back();
        mapData_->emptyPointIndexes.pop_back();
        // Note: The old point was already removed from the grid in removePoint()
        mapData_->mainPointList[index] = Point(x, y, z, index, pointCovariance);
        grid_->addPoint(mapData_->mainPointList[index]);
    }

#ifdef KISS_ICP_DEBUG_MESH
    if (history_) history_->add(getPoint(index));
#endif

    return index;
}

size_t Map::addPoint(const Vec3 &pos) { return addPoint(pos.x(), pos.y(), pos.z()); }

void Map::removePoint(size_t index) {
    auto &pt = getPoint(index);
    if (pt.isRemoved) return;

    grid_->removePoint(pt);

#ifdef KISS_ICP_DEBUG_MESH
    if (history_) history_->remove(pt);
#endif

    pt.isRemoved = true;
    pt.reassignCoordinates(std::numeric_limits<Scalar>::max(), std::numeric_limits<Scalar>::max(),
                           std::numeric_limits<Scalar>::max());

    if (index == mapData_->mainPointList.size() - 1) {
        mapData_->mainPointList.pop_back();
    } else {
        mapData_->emptyPointIndexes.push_back(index);
    }
}

size_t Map::addEdge(size_t firstPoint, size_t secondPoint) {
    size_t index;
    if (mapData_->emptyEdgeIndexes.empty()) {
        index = mapData_->mainEdgeList.size();
        mapData_->mainEdgeList.emplace_back(firstPoint, secondPoint, index);
    } else {
        index = mapData_->emptyEdgeIndexes.back();
        mapData_->emptyEdgeIndexes.pop_back();
        mapData_->mainEdgeList[index] = Edge(firstPoint, secondPoint, index);
    }
    return index;
}

size_t Map::addTriangle(const size_t trianglePoints[3],
                        const size_t givenEdges[3],
                        const Vec3 &referencePoint,
                        bool flipNormal,
                        TriangleOrigin origin) {
    size_t index;
    if (mapData_->emptyTriangleIndexes.empty()) {
        index = mapData_->mainTriangleList.size();
        mapData_->mainTriangleList.emplace_back(trianglePoints, givenEdges, referencePoint, index,
                                                *this, flipNormal, false, origin);
    } else {
        index = mapData_->emptyTriangleIndexes.back();
        mapData_->emptyTriangleIndexes.pop_back();
        mapData_->mainTriangleList[index] = Triangle(trianglePoints, givenEdges, referencePoint,
                                                     index, *this, flipNormal, false, origin);
    }

#ifdef KISS_ICP_DEBUG_MESH
    if (history_) history_->add(getTriangle(index));
#endif

    return index;
}

void Map::removeEdge(size_t index, bool removeRefs) {
    auto &edge = getEdge(index);
    if (removeRefs) {
        getPoint(edge.verticesID[0]).edgeList.removeValue(index);
        getPoint(edge.verticesID[1]).edgeList.removeValue(index);
    }
    edge.isRemoved = true;
    mapData_->emptyEdgeIndexes.push_back(index);
}

bool Map::addTriangleAndEdges(std::array<size_t, 3> &points, const Vec3 &referencePoint) {
    constexpr int numberOfIndexes = 3;
    size_t edges[numberOfIndexes];

    for (size_t i = 0; i < numberOfIndexes; i++) {
        const auto nextVertexIndex = (i + 1) % numberOfIndexes;

        // Check edge length constraint
        if (distance(getPoint(points[i]).getCoordinates(),
                     getPoint(points[nextVertexIndex]).getCoordinates()) > maxEdgeLength_) {
            // Rollback edges created so far
            while (i > 0) {
                --i;
                if (getEdge(edges[i]).faces.empty()) {
                    removeEdge(edges[i]);
                }
            }
            return false;
        }

        // Check for existing edge
        const auto commonEdge =
            getPoint(points[i]).findCommonEdge(getPoint(points[nextVertexIndex]));
        if (commonEdge == static_cast<size_t>(-1)) {
            // Create new edge
            edges[i] = addEdge(points[i], points[nextVertexIndex]);
            getPoint(points[i]).addEdge(edges[i], false);
            getPoint(points[nextVertexIndex]).addEdge(edges[i], false);
        } else {
            // Use existing edge
            if (getEdge(commonEdge).faces.size() == 2) {
                std::cerr << "Edge already has two faces" << std::endl;
                // Rollback
                while (i > 0) {
                    --i;
                    if (getEdge(edges[i]).faces.empty()) {
                        removeEdge(edges[i]);
                    }
                }
                return false;
            }
            edges[i] = commonEdge;
        }
    }

    size_t trianglePoints[3] = {points[0], points[1], points[2]};
    addTriangle(trianglePoints, edges, referencePoint, false);
    return true;
}

bool Map::triangleEdgesNotFitting(const size_t vertices[3]) const {
    auto a =
        distance(getPoint(vertices[0]).getCoordinates(), getPoint(vertices[1]).getCoordinates());
    auto b =
        distance(getPoint(vertices[1]).getCoordinates(), getPoint(vertices[2]).getCoordinates());
    auto c =
        distance(getPoint(vertices[2]).getCoordinates(), getPoint(vertices[0]).getCoordinates());

    return a > maxEdgeLength_ || a < minEdgeLength_ || b > maxEdgeLength_ || b < minEdgeLength_ ||
           c > maxEdgeLength_ || c < minEdgeLength_;
}

void Map::removeTriangle(size_t index) {
    auto &triangle = getTriangle(index);
    if (triangle.isRemoved) return;

#ifdef KISS_ICP_DEBUG_MESH
    if (history_) history_->remove(triangle);
#endif

    triangle.isRemoved = true;
    mapData_->emptyTriangleIndexes.push_back(index);
}

void Map::removeTriangleAndLooseData(size_t index) {
    if (triangleOutOfRange(index)) return;
    auto &victim = getTriangle(index);
    if (victim.isRemoved) return;

    std::vector<size_t> failedVertices;

    // Handle vertex topology updates
    for (auto vertexID : victim.verticesID) {
        auto &victimsVertex = getPoint(vertexID);
        if (victimsVertex.isComplete()) {
            // Find the counter-clockwise edge for this vertex
            auto e = victim.edgesID[victim.getVertexIndex(vertexID)];
            victimsVertex.openVertexInEdge(e);
        } else if (victimsVertex.edgeList.front() != victim.edgesID[0] &&
                   victimsVertex.edgeList.front() != victim.edgesID[1] &&
                   victimsVertex.edgeList.front() != victim.edgesID[2] &&
                   victimsVertex.edgeList.back() != victim.edgesID[0] &&
                   victimsVertex.edgeList.back() != victim.edgesID[1] &&
                   victimsVertex.edgeList.back() != victim.edgesID[2]) {
            failedVertices.push_back(vertexID);
        }
    }

    // Update edge face references
    for (auto edgeId : victim.edgesID) {
        auto &victimsEdge = getEdge(edgeId);
        victimsEdge.removeFace(index);
        if (victimsEdge.faces.empty()) {
            removeEdge(edgeId);
        }
    }

    // Remove orphaned vertices
    for (auto &v : victim.verticesID) {
        if (getPoint(v).edgeList.size() == 0) {
            removePoint(v);
        }
    }

    removeTriangle(index);

    // Clean up failed vertices (propagate removal)
    for (auto &v : failedVertices) {
        removeAllTriangles(v);
    }
}

void Map::removeAllTriangles(size_t point) {
    std::set<size_t> triangleIDs;
    if (pointOutOfRange(point) || getPoint(point).isRemoved) return;

    for (auto edgeIndex : getPoint(point).edgeList) {
        for (auto &face : getEdge(edgeIndex).faces) {
            triangleIDs.insert(face);
        }
    }
    for (auto t : triangleIDs) {
        removeTriangleAndLooseData(t);
    }
}

// ========== Scheduled Removal ==========

void Map::scheduleTriangleRemoval(size_t id) { trianglesScheduledForRemoval_.insert(id); }

void Map::scheduleVertexRemoval(size_t id) {
    for (auto edgeIndex : getPoint(id).edgeList) {
        for (auto &face : getEdge(edgeIndex).faces) {
            trianglesScheduledForRemoval_.insert(face);
        }
    }
}

void Map::finalizeTriangleRemoval() {
    for (auto &t : trianglesScheduledForRemoval_) {
        removeTriangleAndLooseData(t);
    }
    trianglesScheduledForRemoval_.clear();
}

// ========== Debug/IO Methods ==========

#ifdef KISS_ICP_DEBUG_MESH
void Map::dumpMapToFile(const std::string &path) {
    std::ofstream outFilePoints(path + "pts.txt");
    if (!outFilePoints.is_open()) {
        std::cerr << path << " cannot dump points" << std::endl;
        return;
    }
    for (const auto &e : mapData_->mainPointList) {
        if (e.isRemoved)
            outFilePoints << 0 << "," << 0 << "," << 0 << "\n";
        else
            outFilePoints << e.getX() << "," << e.getY() << "," << e.getZ() << "\n";
    }

    std::ofstream outFileTriangles(path + "triangles.txt");
    if (!outFileTriangles.is_open()) {
        std::cerr << path << " cannot dump triangles" << std::endl;
        return;
    }
    for (const auto &e : mapData_->mainTriangleList) {
        if (!e.isRemoved)
            outFileTriangles << e.verticesID[0] + 1 << "," << e.verticesID[1] + 1 << ","
                             << e.verticesID[2] + 1 << "," << static_cast<int>(e.origin) << "\n";
    }

    if (history_) {
        history_->dumpHistoryToTextFile(path + "history.txt");
    }
}
#endif

void Map::dumpCovariancesToFile(const std::string &path) {
    std::ofstream cov(path, std::ios::binary | std::ios::out);
    if (!cov) {
        std::cerr << "Couldn't open covariances dump file: " << path << std::endl;
        return;
    }

    uint64_t pointListSize = mapData_->mainPointList.size();
    cov.write(reinterpret_cast<char *>(&pointListSize), sizeof(uint64_t));
    uint64_t edgeListSize = mapData_->mainEdgeList.size();
    cov.write(reinterpret_cast<char *>(&edgeListSize), sizeof(uint64_t));
    uint64_t triangleListSize = mapData_->mainTriangleList.size();
    cov.write(reinterpret_cast<char *>(&triangleListSize), sizeof(uint64_t));

    for (size_t i = 0; i < pointListSize; i++) {
        const auto &coords = mapData_->mainPointList[i].getCoordinates();
        cov.write(reinterpret_cast<const char *>(coords.data()), sizeof(Scalar) * 3);

        const Scalar *pointCovariance = mapData_->mainPointList[i].covariance.data();
        cov.write(reinterpret_cast<const char *>(pointCovariance), sizeof(Scalar) * 9);
    }

    for (size_t i = 0; i < edgeListSize; i++) {
        uint64_t edgeVertex1 = mapData_->mainEdgeList[i].verticesID[0];
        cov.write(reinterpret_cast<char *>(&edgeVertex1), sizeof(uint64_t));
        uint64_t edgeVertex2 = mapData_->mainEdgeList[i].verticesID[1];
        cov.write(reinterpret_cast<char *>(&edgeVertex2), sizeof(uint64_t));

        const Scalar *edgeCovariance = mapData_->mainEdgeList[i].covariance.data();
        cov.write(reinterpret_cast<const char *>(edgeCovariance), sizeof(Scalar) * 9);
    }

    for (size_t i = 0; i < triangleListSize; i++) {
        uint64_t verts[3] = {mapData_->mainTriangleList[i].verticesID[0],
                             mapData_->mainTriangleList[i].verticesID[1],
                             mapData_->mainTriangleList[i].verticesID[2]};
        cov.write(reinterpret_cast<char *>(verts), sizeof(uint64_t) * 3);
    }
}

void Map::dumpVertexCovarianceToFile(const std::string &path) {
    std::ofstream outFilePoints(path);
    if (!outFilePoints.is_open()) {
        std::cerr << path << " cannot dump point covariances" << std::endl;
        return;
    }
    for (const auto &e : mapData_->mainPointList) {
        if (e.isRemoved) {
            outFilePoints << 0 << "\n";
        } else {
            for (size_t i = 0; i < 9; i++) {
                outFilePoints << e.covariance.data()[i] << ",";
            }
            outFilePoints << "\n";
        }
    }
}

void Map::readCovariancesFromFile(const std::string &path) {
    std::ifstream cov(path, std::ios::binary | std::ios::in);
    if (!cov) {
        std::cerr << "Couldn't open covariances read file: " << path << std::endl;
        return;
    }

    mapData_->mainPointList.clear();
    mapData_->mainEdgeList.clear();
    mapData_->mainTriangleList.clear();
    grid_->clear();

    uint64_t pointListSize;
    cov.read(reinterpret_cast<char *>(&pointListSize), sizeof(uint64_t));
    uint64_t edgeListSize;
    cov.read(reinterpret_cast<char *>(&edgeListSize), sizeof(uint64_t));
    uint64_t triangleListSize;
    cov.read(reinterpret_cast<char *>(&triangleListSize), sizeof(uint64_t));

    for (size_t i = 0; i < pointListSize; i++) {
        Vec3 pos;
        cov.read(reinterpret_cast<char *>(pos.data()), sizeof(Scalar) * 3);
        auto ind = addPoint(pos);

        Scalar pointCovariance[9];
        cov.read(reinterpret_cast<char *>(pointCovariance), sizeof(Scalar) * 9);
        mapData_->mainPointList[ind].covariance = Eigen::Map<Mat3>(pointCovariance);
    }

    for (size_t i = 0; i < edgeListSize; i++) {
        uint64_t edgeVertex1, edgeVertex2;
        cov.read(reinterpret_cast<char *>(&edgeVertex1), sizeof(uint64_t));
        cov.read(reinterpret_cast<char *>(&edgeVertex2), sizeof(uint64_t));

        auto ind = addEdge(edgeVertex1, edgeVertex2);
        mapData_->mainPointList[edgeVertex1].addEdge(ind);
        mapData_->mainPointList[edgeVertex2].addEdge(ind);

        Scalar edgeCovariance[9];
        cov.read(reinterpret_cast<char *>(edgeCovariance), sizeof(Scalar) * 9);
        mapData_->mainEdgeList[ind].covariance = Eigen::Map<Mat3>(edgeCovariance);
    }

    for (size_t i = 0; i < triangleListSize; i++) {
        uint64_t tmp[3];
        cov.read(reinterpret_cast<char *>(tmp), sizeof(uint64_t) * 3);

        size_t trianglePoints[3];
        size_t givenEdges[3];
        Vec3 dummyRef = Vec3::Zero();

        for (size_t j = 0; j < 3; j++) {
            trianglePoints[j] = tmp[j];
            size_t commonEdge = mapData_->mainPointList[tmp[j]].findCommonEdge(
                mapData_->mainPointList[tmp[(j + 1) % 3]]);
            if (commonEdge != static_cast<size_t>(-1)) {
                givenEdges[j] = commonEdge;
            }
        }
        addTriangle(trianglePoints, givenEdges, dummyRef, false);
    }
}

}  // namespace kiss_icp::mesh
