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

#include <tsl/robin_map.h>

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

#include "MeshTypes.hpp"
#include "Point.hpp"

namespace kiss_icp::mesh {

/// Simple 3D voxel index for mesh grid (distinct from core Voxel to avoid hash conflicts)
struct MeshVoxel {
    int32_t x, y, z;

    MeshVoxel() : x(0), y(0), z(0) {}
    MeshVoxel(int32_t x_, int32_t y_, int32_t z_) : x(x_), y(y_), z(z_) {}

    bool operator==(const MeshVoxel &o) const { return x == o.x && y == o.y && z == o.z; }

    MeshVoxel operator+(const MeshVoxel &o) const { return MeshVoxel(x + o.x, y + o.y, z + o.z); }
};

inline MeshVoxel PointToMeshVoxel(const Vec3 &point, Scalar voxel_size) {
    return MeshVoxel(static_cast<int32_t>(std::floor(point.x() / voxel_size)),
                     static_cast<int32_t>(std::floor(point.y() / voxel_size)),
                     static_cast<int32_t>(std::floor(point.z() / voxel_size)));
}

}  // namespace kiss_icp::mesh

// Hash function for MeshVoxel (same algorithm as VoxelHashMap)
template <>
struct std::hash<kiss_icp::mesh::MeshVoxel> {
    std::size_t operator()(const kiss_icp::mesh::MeshVoxel &voxel) const {
        const uint32_t *vec = reinterpret_cast<const uint32_t *>(&voxel.x);
        return (vec[0] * 73856093 ^ vec[1] * 19349669 ^ vec[2] * 83492791);
    }
};

namespace kiss_icp::mesh {

// Precomputed 27-neighbor offsets (same pattern as VoxelHashMap)
namespace {
static const std::array<MeshVoxel, 27> voxel_shifts{{
    MeshVoxel(0, 0, 0),   MeshVoxel(1, 0, 0),   MeshVoxel(-1, 0, 0),   MeshVoxel(0, 1, 0),
    MeshVoxel(0, -1, 0),  MeshVoxel(0, 0, 1),   MeshVoxel(0, 0, -1),   MeshVoxel(1, 1, 0),
    MeshVoxel(1, -1, 0),  MeshVoxel(-1, 1, 0),  MeshVoxel(-1, -1, 0),  MeshVoxel(1, 0, 1),
    MeshVoxel(1, 0, -1),  MeshVoxel(-1, 0, 1),  MeshVoxel(-1, 0, -1),  MeshVoxel(0, 1, 1),
    MeshVoxel(0, 1, -1),  MeshVoxel(0, -1, 1),  MeshVoxel(0, -1, -1),  MeshVoxel(1, 1, 1),
    MeshVoxel(1, 1, -1),  MeshVoxel(1, -1, 1),  MeshVoxel(1, -1, -1),  MeshVoxel(-1, 1, 1),
    MeshVoxel(-1, 1, -1), MeshVoxel(-1, -1, 1), MeshVoxel(-1, -1, -1),
}};
}  // namespace

/// Sparse 3D spatial hash grid for efficient neighbor queries on mesh points.
/// Follows the same design patterns as VoxelHashMap:
/// - Uses precomputed voxel_shifts for 27-neighbor search
/// - Uses std::for_each with lambdas for iteration
/// - Uses tsl::robin_map for O(1) lookup
class SparseGrid3D {
public:
    explicit SparseGrid3D(Scalar voxel_size) : voxel_size_(voxel_size) {}

    void clear() {
        map_.clear();
        point_to_voxel_.clear();
    }

    bool empty() const { return map_.empty(); }

    size_t numCells() const { return map_.size(); }

    void addPoint(Point &pt) {
        const auto voxel = PointToMeshVoxel(pt.getCoordinates(), voxel_size_);
        map_[voxel].push_back(pt.getId());
        point_to_voxel_[pt.getId()] = voxel;
    }

    void removePoint(Point &pt) {
        auto voxel_it = point_to_voxel_.find(pt.getId());
        if (voxel_it == point_to_voxel_.end()) return;

        const MeshVoxel voxel = voxel_it->second;
        point_to_voxel_.erase(voxel_it);

        auto cell_it = map_.find(voxel);
        if (cell_it != map_.end()) {
            auto &ids = cell_it.value();
            ids.erase(std::remove(ids.begin(), ids.end(), pt.getId()), ids.end());
            if (ids.empty()) {
                map_.erase(cell_it);
            }
        }
    }

    std::vector<size_t> getNeighbours(const Vec3 &query,
                                      Scalar radius,
                                      int max_neighbours,
                                      const Point *point_list) const {
        const auto voxel = PointToMeshVoxel(query, voxel_size_);
        const Scalar radius_sq = radius * radius;

        // Collect candidates with distances
        std::vector<std::pair<size_t, Scalar>> candidates;
        candidates.reserve(static_cast<size_t>(max_neighbours) * 2);

        std::for_each(voxel_shifts.cbegin(), voxel_shifts.cend(), [&](const auto &shift) {
            const auto query_voxel = voxel + shift;
            auto search = map_.find(query_voxel);
            if (search != map_.end()) {
                std::for_each(search->second.cbegin(), search->second.cend(), [&](size_t id) {
                    const Scalar dist_sq = (point_list[id].getCoordinates() - query).squaredNorm();
                    if (dist_sq < radius_sq) {
                        candidates.emplace_back(id, dist_sq);
                    }
                });
            }
        });

        // Sort by distance and take closest
        if (static_cast<int>(candidates.size()) > max_neighbours) {
            std::partial_sort(candidates.begin(), candidates.begin() + max_neighbours,
                              candidates.end(),
                              [](const auto &a, const auto &b) { return a.second < b.second; });
            candidates.resize(static_cast<size_t>(max_neighbours));
        }

        // Extract IDs
        std::vector<size_t> results;
        results.reserve(candidates.size());
        std::transform(candidates.cbegin(), candidates.cend(), std::back_inserter(results),
                       [](const auto &pair) { return pair.first; });
        return results;
    }

private:
    Scalar voxel_size_;
    tsl::robin_map<MeshVoxel, std::vector<size_t>> map_;
    tsl::robin_map<size_t, MeshVoxel> point_to_voxel_;  // Track point -> voxel for reliable removal
};

}  // namespace kiss_icp::mesh
