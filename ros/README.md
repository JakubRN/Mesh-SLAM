# Mesh SLAM ROS 2 Wrapper

This optional package exposes the Mesh SLAM odometry pipeline as a ROS 2 node.
It is included for users who want to integrate the project with ROS 2; the
Python command-line pipeline can be used without ROS.

Build this repository in a ROS 2 workspace with `colcon`:

```sh
colcon build --packages-select kiss_icp
source install/setup.bash
```

The launch file and example ROS configuration are in `launch/` and `config/`.
The package retains the `kiss_icp` ROS package name for compatibility with the
underlying KISS-ICP integration.
