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

// This file is only compiled when KISS_ICP_DEBUG_MESH is defined
#ifdef KISS_ICP_DEBUG_MESH

#include <fstream>
#include <string>
#include <vector>

#include "MeshTypes.hpp"
#include "Point.hpp"
#include "Triangle.hpp"

namespace kiss_icp::mesh {

/// Operation types for history tracking
enum class Operation {
    triangleAdd,
    triangleModify,
    triangleRemove,
    pointAdd,
    pointModify,
    pointRemove,
    pointLookup
};

/// Data for triangle operations
struct TriangleData {
    size_t vertices[3];
    TriangleOrigin origin;
};

/// Single history entry
struct MapHistoryCell {
    size_t id;
    Operation op;
    Vec3 pointCoords;
    Scalar timestamp;
    TriangleData triangle;
};

/// Debug helper class that tracks all map modifications.
/// This is compiled out when KISS_ICP_DEBUG_MESH is not defined.
class MapHistoryManager {
    std::vector<MapHistoryCell> history_;
    Scalar timestamp_ = -1.0;

public:
    /// Set the current timestamp for subsequent operations
    void setTimestamp(Scalar newTimestamp) { timestamp_ = newTimestamp; }

    /// Record triangle addition
    void add(const Triangle &t) {
        history_.push_back({t.getId(),
                            Operation::triangleAdd,
                            Vec3::Zero(),
                            timestamp_,
                            {{t.verticesID[0], t.verticesID[1], t.verticesID[2]}, t.origin}});
    }

    /// Record triangle modification
    void modify(const Triangle &t) {
        history_.push_back({t.getId(),
                            Operation::triangleModify,
                            Vec3::Zero(),
                            timestamp_,
                            {{t.verticesID[0], t.verticesID[1], t.verticesID[2]}, t.origin}});
    }

    /// Record triangle removal
    void remove(const Triangle &t) {
        history_.push_back({t.getId(),
                            Operation::triangleRemove,
                            Vec3::Zero(),
                            timestamp_,
                            {{t.verticesID[0], t.verticesID[1], t.verticesID[2]}, t.origin}});
    }

    /// Record point addition
    void add(const Point &p) {
        history_.push_back({p.getId(), Operation::pointAdd, p.getCoordinates(), timestamp_, {}});
    }

    /// Record point modification
    void modify(const Point &p) {
        history_.push_back({p.getId(), Operation::pointModify, p.getCoordinates(), timestamp_, {}});
    }

    /// Record point removal
    void remove(const Point &p) {
        history_.push_back({p.getId(), Operation::pointRemove, p.getCoordinates(), timestamp_, {}});
    }

    /// Record a lookup operation (for debugging scan patterns)
    void lookup(const Vec3 &p) {
        history_.push_back({static_cast<size_t>(-1), Operation::pointLookup, p, timestamp_, {}});
    }

    /// Dump history to a text file for visualization/analysis
    void dumpHistoryToTextFile(const std::string &path) {
        std::ofstream histFile(path);
        if (!histFile.is_open()) return;

        for (const auto &data : history_) {
            switch (data.op) {
                case Operation::pointAdd:
                    histFile << "va," << data.id << "," << data.pointCoords.x() << ","
                             << data.pointCoords.y() << "," << data.pointCoords.z() << ","
                             << data.timestamp << '\n';
                    break;
                case Operation::pointModify:
                    histFile << "vm," << data.id << "," << data.pointCoords.x() << ","
                             << data.pointCoords.y() << "," << data.pointCoords.z() << ","
                             << data.timestamp << '\n';
                    break;
                case Operation::pointRemove:
                    histFile << "vd," << data.id << "," << data.timestamp << '\n';
                    break;
                case Operation::pointLookup:
                    // Lookup operations not written by default
                    break;
                case Operation::triangleAdd:
                    histFile << "ta," << data.id << ",";
                    for (const auto i : data.triangle.vertices) histFile << i << ',';
                    histFile << static_cast<unsigned>(data.triangle.origin) << "," << data.timestamp
                             << '\n';
                    break;
                case Operation::triangleModify:
                    histFile << "tm," << data.id << ",";
                    for (const auto i : data.triangle.vertices) histFile << i << ',';
                    histFile << static_cast<unsigned>(data.triangle.origin) << "," << data.timestamp
                             << '\n';
                    break;
                case Operation::triangleRemove:
                    histFile << "td," << data.id << "," << data.timestamp << '\n';
                    break;
                default:
                    break;
            }
        }
    }

    /// Get the number of history entries
    size_t size() const { return history_.size(); }

    /// Clear all history
    void clear() { history_.clear(); }
};

}  // namespace kiss_icp::mesh

#endif  // KISS_ICP_DEBUG_MESH
