# NeurStore local ONNX storage example

This optional example keeps a small ONNX model in a local directory using
NeurStore's shared UINT8 bases and quantized residuals. It is a source snapshot
adapted from the local NeurStore checkout; it does not use a sibling checkout,
submodule, network download, PostgreSQL or ONNX Runtime.

The CMake option `USE_ONNX_STORAGE` defaults to **OFF** and is independent of
`ENABLE_TEST`. When enabled it builds `singa_onnx_storage` and, for Python 3, a
separate `_neurstore_wrap` extension. The Python entry point stays
`from singa.storage import Neurstore`.

Only the out-of-source CMake build-tree package is supported through
`PYTHONPATH`. `cmake --install`, wheels and Conda packages do not provide this
feature. The storage core requires an AVX2/FMA CPU.

- [Build from source](docs/build.md): dependencies and CMake commands for a local SINGA checkout.
- [Run the example and tests](docs/test.md): model save/load, regression tests and legacy stores.
- [Provenance](docs/ORIGIN.md): source snapshot, licenses and local adaptations.
