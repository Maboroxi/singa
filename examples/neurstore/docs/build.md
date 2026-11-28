# Building the local storage example

Build from the SINGA source tree with your own toolchain. No particular
container image or separate NeurStore checkout is required. Once the build
dependencies are installed, the commands below do not download anything.

## Prerequisites

- The [SINGA CPU build dependencies](../../../README.md#quick-start),
  including a C++17 compiler, CMake 3.15 or newer for the commands below, SWIG,
  and the native Protobuf library and `protoc`. The commands enable oneDNN.
- Eigen headers (`Eigen/Core`) and an x86-64 CPU with AVX2 and FMA. The storage
  target uses those instructions without adding them to the rest of SINGA.
- Python 3 with matching development headers and libraries, and NumPy and ONNX
  installed for that interpreter.

The example was validated with CPython 3.9.25, NumPy 1.23.5, ONNX 1.6.0,
Protobuf 3.9.2, SWIG 3.0.12 and oneDNN 1.1.0. Use matching native Protobuf
versions for the ONNX and SINGA builds, including the `protoc` used to generate
NeurStore's bundled ONNX schema.

## Enabled build

Run these commands from the SINGA repository root. Use a fresh build directory
when changing the toolchain. Set `PYTHON_BIN` to your chosen Python interpreter
if it is not the `python3` on your `PATH`. Put the corresponding `swig` on
`PATH` as well.

```bash
python_bin=$(command -v "${PYTHON_BIN:-python3}")
build="$PWD/build/neurstore-storage-on"

cmake -S . -B "$build" \
  -DUSE_ONNX_STORAGE=ON -DENABLE_TEST=OFF \
  -DUSE_PYTHON=ON -DUSE_PYTHON3=ON -DPYTHON_EXECUTABLE="$python_bin" \
  -DUSE_CUDA=OFF -DUSE_DNNL=ON -DUSE_MODULES=OFF &&
cmake --build "$build" --target _singa_wrap _neurstore_wrap -j1
```

If CMake cannot find a dependency, use `CMAKE_PREFIX_PATH` for your installation
prefixes or pass the relevant paths as `-D` options. For example,
`NEURSTORE_EIGEN_INCLUDE_DIR` is the directory that contains `Eigen/Core`;
`Protobuf_PROTOC_EXECUTABLE`, `Protobuf_INCLUDE_DIR`, and `Protobuf_LIBRARY`
select a matching Protobuf installation. For oneDNN, set `DNNL_ROOT` in the
shell or pass `DNNL_INCLUDE_DIR` and `DNNL_LIBRARIES` to CMake. If multiple
Python versions are installed, check that `PYTHON_INCLUDE_DIR` and
`PYTHON_LIBRARY` match the selected interpreter.

`USE_ONNX_STORAGE` defaults to OFF and does not depend on `ENABLE_TEST`. When
it is ON, use the same Python interpreter with `PYTHONPATH="$build/python"`
as shown in [the run and test instructions](test.md). The feature is supported
in the out-of-source CMake build tree, not through `cmake --install`, wheels
or Conda packages.

## Disabled build

To verify the default build, repeat configuration with the same toolchain
options in a different build directory, for example
`build="$PWD/build/neurstore-storage-off"`, and set `USE_ONNX_STORAGE=OFF` and
`ENABLE_TEST=ON`. Then run:

```bash
cmake --build "$build" --target _singa_wrap test_singa -j1 &&
"$build/bin/test_singa"
```

A fresh OFF build does not produce `_neurstore_wrap`. When building Python 3
from the full source tree, importing `singa.storage` works, but constructing
`Neurstore` reports that `USE_ONNX_STORAGE=ON` is required. See the
[disabled-build check](test.md#disabled-build).
