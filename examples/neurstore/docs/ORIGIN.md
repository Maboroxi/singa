# NeurStore storage core provenance

Copied from the local NeurStore checkout, Git HEAD `7f16d7516764205a7d7f04f912a4f68661c20b81`, including its existing
uncommitted compressor changes. This is a source snapshot, not a pristine release.
The source checkout has no top-level license file; no additional license grant
is inferred. Keep upstream attribution and resolve distribution licensing before
an upstream Apache release. Custom HNSW files retain their bundled license.
The ONNX schema is from the checkout's external/onnx/onnx_protobuf/onnx/onnx.proto
and retains its original header.

Local adaptations: storage-only build; sequential tensor codec entry point;
checked facade deserialization and input validation; atomic index/router writes;
router and HNSW header checks; safe logarithm/UINT32 quantization arithmetic.
The residual codec's known tolerance limitation is retained.

2026-11-13: make HNSW cleanup tolerate partially initialized stream loads,
zero-initialize upper-link pointer slots, and reset loaded metadata on clear.
The disk format and empty-constructor loading path are retained. Regression
coverage includes truncated/corrupt indexes in isolated Python subprocesses.

2026-11-28: imported the same source snapshot into `examples/neurstore/` from
SINGA branch commit `020d518`, replacing the earlier `third_party/neurstore/`
layout. The custom HNSW headers and `include/hnswlib/LICENSE` are copied byte for
byte. Only storage-core build pruning was applied: the unused `Timer`,
`DistanceStrategy`, OpenMP include/link and non-quantized adapter headers are not
carried over, and the checked facade is used instead of PostgreSQL entry points.
The ONNX schema and this provenance record are retained.
