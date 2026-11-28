# Testing and using the example

Run from the SINGA repository root with the same Python interpreter and build
directory as in [the build instructions](build.md). If you set `PYTHON_BIN`
when configuring, use the same value here.

## Storage tests

```bash
python_bin=$(command -v "${PYTHON_BIN:-python3}")
build="$PWD/build/neurstore-storage-on"
export PYTHONPATH="$build/python"

"$python_bin" -c 'import singa.neurstore_wrap; from singa._storage_config import enabled; assert enabled is True' &&
"$python_bin" -m unittest discover -s examples/neurstore/tests -v
```

The import check confirms that storage is enabled and the native extension
loads, so a missing extension cannot make the storage cases silently skip.

The suite defines 18 cases: 17 storage behavior checks plus one diagnostic for a
package without the native extension. Coverage includes save/load round trips,
restoration from a new process, shared bases and routing state, mixed dtypes,
ONNX checker validation, SINGA CPU inference before and after restoration,
duplicate and invalid names, missing or truncated files, corrupt/truncated
indexes in isolated subprocesses, and the disabled-build message. The
write-failure case changes directory permissions, so run it as a non-root user.
These tests use small fixtures created at run time; no model or dataset download
is required.

## Example script

```bash
python_bin=$(command -v "${PYTHON_BIN:-python3}")
build="$PWD/build/neurstore-storage-on"
PYTHONPATH="$build/python" "$python_bin" examples/neurstore/model_save_load.py
```

The script runs a two-layer SINGA MLP (`Linear(5) -> ReLU -> Linear(3)`) on the
CPU with fixed parameters and four input features. It exports the model with
`sonnx.to_onnx()` and passes the in-memory result to `Neurstore.saveModel()`
with `tolerance=1e-6`. A new `Neurstore` instance loads and validates the
restored ONNX model. The script runs it with `sonnx.SONNXModel` on the same
inputs and checks the results against the original SINGA outputs with
`rtol=1e-5` and `atol=1e-5`.

It writes `original.onnx` and `restored.onnx` for inspection. The `store/`
directory contains the `.structure`, `.tensors` and shared `.index` files, as
well as `router/` state. Use a fresh `--output-dir` per run because duplicate
model names are rejected.

The tolerance is a quantization parameter and not an unconditional maximum
weight-error guarantee. The script's output comparison is a separate check on
its own model.

## Disabled build

With the disabled build from [build.md](build.md), the storage behavior cases are
skipped and reported separately; they must not be counted as passing cases. The
disabled-build diagnostic still runs. To check the Python message directly:

```bash
python_bin=$(command -v "${PYTHON_BIN:-python3}")
build="$PWD/build/neurstore-storage-off"
PYTHONPATH="$build/python" "$python_bin" - <<'PY'
from singa.storage import Neurstore
try:
    Neurstore('/tmp/unused-store')
except ImportError as exc:
    assert 'USE_ONNX_STORAGE=ON' in str(exc), exc
else:
    raise SystemExit('expected storage to be disabled')
PY
```

The snippet succeeds only when construction raises an `ImportError` that
mentions `USE_ONNX_STORAGE=ON` and the native storage extension.

## Legacy stores

A complete store directory written by the earlier NeurStore binding keeps the
same layout: `<model>.structure`, `<model>.tensors`, the referenced
`<element_count>_<index_id>.index` files and `router/`. Keep the whole directory
together when moving or copying it; model files alone cannot restore shared
bases.

Legacy stores that lack dtype metadata cannot recover it. New stores containing
mixed dtypes are not promised to be readable by the old reader, which clears
retained initializers. The example source does not include binary fixtures; a
legacy store is supplied separately for interoperability checks.
