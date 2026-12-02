# Mesh SLAM C++ Core

This directory contains the C++ mapping, mesh, registration, and metrics
implementation used by the Mesh SLAM Python package.

Build the Python package and its C++ extension from the repository root:

```sh
make editable
```

The C++ core is derived from [KISS-ICP](https://github.com/PRBonn/kiss-icp);
see the repository [license](../../LICENSE) and [attribution](../../README.md).
