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

#include "Edge.hpp"

#include <stdexcept>
#include <string>

#include "Point.hpp"

namespace kiss_icp::mesh {

Edge::Edge() : id_(static_cast<size_t>(-1)) {}

Edge::Edge(size_t firstPoint, size_t secondPoint, const size_t id) : id_(id) {
    verticesID[0] = firstPoint;
    verticesID[1] = secondPoint;
}

void Edge::addFace(size_t faceID) {
    if (faces.size() < 2) {
        faces.push_back(faceID);
    }
    // Silently ignore if edge already has two faces - this can happen
    // during mesh construction edge cases
}

void Edge::removeFace(size_t faceID) {
    if (faces.size() >= 1 && faces[0] == faceID) {
        faces.erase(faces.begin());
    } else if (faces.size() >= 2 && faces[1] == faceID) {
        faces.pop_back();
    }
    // Silently ignore if face not found - can happen during edge cases in mesh cleanup
}

Mat3 Edge::getEdgeCorrelation(size_t ind1, size_t ind2) const {
    if (ind1 == verticesID[0])
        return covariance;
    else
        return covariance.transpose();
}

void Edge::applyEdgeCorrelation(size_t ind1, size_t ind2, const Mat3 &cor) {
    if (ind1 == verticesID[0])
        covariance = cor;
    else
        covariance = cor.transpose();
}

size_t Edge::getVertexIndex(size_t current) const {
    if (current != verticesID[0] && current != verticesID[1]) {
        throw std::runtime_error("Edge::getVertexIndex: vertex " + std::to_string(current) +
                                 " is not part of edge " + std::to_string(id_));
    }
    return (current == verticesID[0]) ? 0 : 1;
}

size_t Edge::getOtherFace(size_t current) const {
    if (!isComplete()) return static_cast<size_t>(-1);
    if (current == faces[0]) {
        return faces[1];
    } else if (current == faces[1]) {
        return faces[0];
    }
    return static_cast<size_t>(-1);
}

size_t Edge::getFaceIndex(size_t current) const {
    if (faces.size() >= 1 && current == faces[0]) {
        return 0;
    } else if (faces.size() >= 2 && current == faces[1]) {
        return 1;
    }
    return static_cast<size_t>(-1);
}

Scalar Edge::getDistanceToPointProjected(const Vec3 &point,
                                         const Vec3 &planeNormal,
                                         const Point *pointList) const {
    const Vec3 &v1 = pointList[verticesID[0]].getCoordinates();
    const Vec3 &v2 = pointList[verticesID[1]].getCoordinates();

    // Vectors from point to vertices
    Vec3 v1_to_point = v1 - point;
    Vec3 v2_to_point = v2 - point;
    Vec3 v2_to_v1 = v2 - v1;
    Vec3 v1_to_v2 = v1 - v2;

    Scalar dot1 = v1_to_point.dot(v2_to_v1);
    Scalar dot2 = v2_to_point.dot(v1_to_v2);

    if (dot1 >= 0) {
        // Point projects beyond v1 - return perpendicular distance to v1
        return perpendicularProjection(v1_to_point, planeNormal).norm();
    } else if (dot2 >= 0) {
        // Point projects beyond v2 - return perpendicular distance to v2
        return perpendicularProjection(v2_to_point, planeNormal).norm();
    } else {
        // Point projects onto the edge segment
        // Distance formula: ||(v2-v1) x (v1-point)|| / ||v2-v1||
        // But we need the perpendicular projection version
        Vec3 edge_perp = perpendicularProjection(v2_to_v1, planeNormal);
        Vec3 v1_point_perp = perpendicularProjection(v1_to_point, planeNormal);
        return edge_perp.cross(v1_point_perp).norm() / edge_perp.norm();
    }
}

Scalar Edge::getDistanceToVector(const Vec3 &otherVertex, const Point *pointList) const {
    const Vec3 &v1 = pointList[verticesID[0]].getCoordinates();
    const Vec3 &v2 = pointList[verticesID[1]].getCoordinates();

    Vec3 v1_to_point = v1 - otherVertex;
    Vec3 v2_to_point = v2 - otherVertex;
    Vec3 v2_to_v1 = v2 - v1;
    Vec3 v1_to_v2 = v1 - v2;

    Scalar dot1 = v1_to_point.dot(v2_to_v1);
    Scalar dot2 = v2_to_point.dot(v1_to_v2);

    if (dot1 >= 0) {
        // Closest point is v1
        return distance(otherVertex, v1);
    } else if (dot2 >= 0) {
        // Closest point is v2
        return distance(otherVertex, v2);
    } else {
        // Closest point is on the edge segment
        // Distance = ||(v2-v1) x (v1-point)|| / ||v2-v1||
        return v2_to_v1.cross(v1_to_point).norm() / v2_to_v1.norm();
    }
}

std::ostream &operator<<(std::ostream &strm, const Edge &a) {
    return strm << " ( " << a.verticesID[0] << ", " << a.verticesID[1] << " ) ";
}

}  // namespace kiss_icp::mesh
