# Mesh ICP overview

Mesh SLAM uses the KISS-ICP Python odometry pipeline with an incremental
triangle mesh as its map. The mesh is used from the first frame; there is no
voxel-map correspondence fallback.

## Mapping and registration

Incoming LiDAR scans update a local triangle mesh. For registration, each
eligible scan point is matched to a nearby triangle. Only projections onto a
triangle's face are used; edge and vertex matches are rejected. Triangles must
also pass the configured precision threshold.

The optimizer minimizes a robust, weighted point-to-point residual between the
transformed scan point and its triangle-face projection. Confidence weights
reflect the triangle's measured along-normal innovation variance, with a prior
and variance floor. A frame-level directional balance reduces the influence
of over-represented surface orientations without boosting rare directions.

Triangle vertices are updated with a Kalman filter. Each triangle is limited to
one Kalman update per frame to reduce update-order sensitivity. The optional
`mesh_deterministic_reduce` setting makes the parallel reduction deterministic;
it is off by default.

## Relevant settings

The Python defaults are defined in
[`python/kiss_icp/config/config.py`](../python/kiss_icp/config/config.py).
Notable mesh settings include:

| Setting | Default | Purpose |
|---|---:|---|
| `mesh_precision_threshold` | `1.0` | Maximum vertex uncertainty for a usable triangle |
| `mesh_freeze_covariance_threshold` | `0.005` | Freeze triangles after their covariance becomes sufficiently small; `0` disables freezing |
| `mesh_confidence_prior_var` | `0.01` | Prior variance for the triangle confidence weight |
| `mesh_confidence_prior_strength` | `12.0` | Strength of the confidence prior |
| `mesh_confidence_variance_floor` | `0.00125` | Lower bound on confidence variance |
| `mesh_confidence_normal_balance` | `1.0` | Strength of directional balancing; `0` disables it |
| `mesh_deterministic_reduce` | `false` | Use deterministic parallel reduction |

Use the pipeline's `--config` option to supply a YAML configuration. See the
[project README](../README.md) for installation and run instructions.
