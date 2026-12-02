# Mesh SLAM

This repository contains a mesh-based LiDAR odometry project built on the
KISS-ICP pipeline. It incrementally builds a triangular surface mesh from real
scans and uses mesh face correspondences for scan registration.

The implementation is mesh-only from the first frame; it does not use a
voxel-map fallback. The Python package provides the pipeline and dataset
loaders, while the C++ sources implement the mapping and mesh operations.

## Build

Build from Linux or WSL with Python, a C++ compiler, and the usual CMake build
tools installed:

```sh
make editable
```

This installs the package in editable mode and builds its C++ extension. To see
available pipeline options:

```sh
kiss_icp_pipeline --help
```

For example, to run KITTI odometry sequence 00:

```sh
kiss_icp_pipeline --dataloader kitti --sequence 00 /path/to/kitti/dataset
```

## Repository layout

- `python/` — Python package, command-line pipeline, dataset loaders, and tests
- `cpp/` — C++ mapping, mesh, registration, and Python binding sources
- `ros/` — optional ROS 2 wrapper
- `docs/` — current mesh-ICP design overview

## Attribution

This project is an independent mesh-based extension built on the odometry
pipeline and codebase of the original
[KISS-ICP repository](https://github.com/PRBonn/kiss-icp). It is not the
official KISS-ICP project and is not affiliated with or endorsed by its
original authors.

Many thanks to the KISS-ICP authors — Ignacio Vizzo, Tiziano Guadagnino,
Benedikt Mersch, Louis Wiesmann, Jens Behley, and Cyrill Stachniss — for their
excellent work and for making the project available. Please see their
[repository](https://github.com/PRBonn/kiss-icp) and
[original paper](https://doi.org/10.1109/LRA.2023.3236571).

See [LICENSE](LICENSE) for license terms and [CITATION.cff](CITATION.cff) for
citation details.
