# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

"""Export a SINGA model to ONNX and verify a NeurStore save/load round trip."""
import argparse
from pathlib import Path
import tempfile

import numpy as np
from singa import layer, model, sonnx, tensor
from singa.storage import Neurstore


class DemoMLP(model.Model):
    """Map inputs to three outputs through a five-unit hidden layer."""

    def __init__(self):
        super().__init__()
        self.hidden_layer = layer.Linear(5)
        self.relu = layer.ReLU()
        self.output_layer = layer.Linear(3)

    def forward(self, inputs):
        """Apply the two linear layers with ReLU in between."""
        hidden = self.relu(self.hidden_layer(inputs))
        return self.output_layer(hidden)


def make_model(inputs):
    """Return a two-layer MLP with fixed parameters for the input tensor."""
    network = DemoMLP()
    # Compile to initialize both linear layers from the input shape.
    network.compile([inputs], is_train=False)
    for linear_layer in (network.hidden_layer, network.output_layer):
        weight = np.linspace(-0.4, 0.7, linear_layer.W.size(), dtype=np.float32)
        bias = np.linspace(0.2, -0.3, linear_layer.b.size(), dtype=np.float32)
        linear_layer.W.copy_from_numpy(weight.reshape(linear_layer.W.shape))
        linear_layer.b.copy_from_numpy(bias)
    return network


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path,
                        help='Artifact directory; use a fresh directory per run.')
    args = parser.parse_args()
    output_dir = (args.output_dir if args.output_dir is not None else
                  Path(tempfile.mkdtemp(prefix='singa-neurstore-example-')))
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    input_values = np.linspace(-1, 1, 8, dtype=np.float32).reshape(2, 4)
    inputs = tensor.from_numpy(input_values)
    network = make_model(inputs)
    original_output = network(inputs)
    expected = tensor.to_numpy(original_output)
    exported = sonnx.to_onnx([inputs], [original_output])

    store_path = output_dir / 'store'
    store = Neurstore(store_path)
    store.saveModel('demo', exported, tolerance=1e-6)
    sonnx.save(exported, str(output_dir / 'original.onnx'))

    # Reopen the persisted store and recover an ONNX ModelProto.
    restored = Neurstore(store_path).loadModel('demo')
    sonnx.save(restored, str(output_dir / 'restored.onnx'))
    runtime = sonnx.SONNXModel(restored)
    runtime.eval()
    actual = tensor.to_numpy(runtime(inputs)[0])
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)

    print('Restored model output:')
    print(actual)
    print('Maximum output error: %.8g' % np.max(np.abs(actual - expected)))
    print('Artifacts: %s' % output_dir)
    print('Save, load, ONNX validation and SINGA inference passed.')


if __name__ == '__main__':
    main()
