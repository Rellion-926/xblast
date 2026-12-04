from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.export_qnn.mtp.stabilize_mtp_norm import transform
from scripts.export_qnn.mtp.graph_reference import evaluate, parse_graph


class StableNormalizationTest(unittest.TestCase):
    def test_preserves_norm_zero_and_small_values_without_changing_weights(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / 'source'
            destination = Path(temporary) / 'fixed'
            source.mkdir()
            original_weights = np.array([1 / np.sqrt(128), 1e-6, *np.linspace(.1, 2, 128)], dtype=np.float16).tobytes()
            (source / 'weights.bin').write_bytes(original_weights)
            (source / 'mtp_layer.graph').write_text(
                'input embedding 4 1 16 1 128\n'
                'weight factor 1 1 0 2\n'
                'weight epsilon 1 1 2 2\n'
                'weight layers_0_linear_attn_norm_weight 1 128 4 256\n'
                'node scaled ElementWiseMultiply 0 4 1 16 1 128 2 embedding factor 0\n'
                'node square ElementWiseMultiply 0 4 1 16 1 128 2 scaled scaled 0\n'
                'node reduced ReduceSum 0 4 1 16 1 1 1 square 2 axes U 1 1 3 keep_dims b 1\n'
                'node denominator ElementWiseAdd 0 4 1 16 1 1 2 reduced epsilon 0\n'
                'node inverse ElementWiseRsqrt 0 4 1 16 1 1 1 denominator 0\n'
                'node normalized ElementWiseMultiply 0 4 1 16 1 128 2 embedding inverse 0\n'
                'node hidden ElementWiseMultiply 1 4 1 16 1 128 2 normalized layers_0_linear_attn_norm_weight 0\n')
            transform(source, destination, 'mtp_layer')
            self.assertEqual((source / 'weights.bin').read_bytes(), original_weights)
            self.assertTrue((destination / 'weights.bin').read_bytes().startswith(original_weights))
            random = np.random.default_rng(42)
            for amplitude in (0, 1e-7, 1e-5, .01, 1):
                values = (random.normal(size=(1, 16, 1, 128)) * amplitude).astype(np.float16).astype(np.float64)
                outputs = []
                for directory in (source, destination):
                    weights = (directory / 'weights.bin').read_bytes()
                    tensors = {}
                    for record in parse_graph(directory / 'mtp_layer.graph'):
                        if record['kind'] == 'input':
                            value = values
                        elif record['kind'] == 'weight':
                            value = np.frombuffer(weights, dtype=np.float16, offset=record['offset'],
                                                  count=int(np.prod(record['shape']))).astype(np.float64).reshape(record['shape'])
                        else:
                            value = evaluate(record, tensors)
                        tensors[record['name']] = value
                    outputs.append(tensors['hidden'])
                self.assertTrue(np.isfinite(outputs[1]).all())
                np.testing.assert_allclose(outputs[1], outputs[0], rtol=1e-12, atol=1e-12)


if __name__ == '__main__':
    unittest.main()
