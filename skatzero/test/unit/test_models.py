import contextlib
import importlib.util
import io
import os
import shutil
import tempfile
import unittest
import warnings

import torch

from build import convert_onnx
from skatzero.env.skat import SkatEnv
from skatzero.evaluation.simulation import load_model

MODELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'models', 'latest')

class TestLoadModel(unittest.TestCase):
    def test_play_with_latest_models(self):
        for gametype in ['D', 'G', 'N']:
            env = SkatEnv(seed=0, gametype=gametype)
            env.set_agents([load_model(os.path.join(MODELS, f'{gametype}_{i}.pth')) for i in range(3)])
            _, payoffs = env.run(is_training=False)
            self.assertGreaterEqual(abs(payoffs[0]), 70)
            self.assertEqual(payoffs[1:].tolist(), [-payoffs[0] / 4] * 2)

class TestExport(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec('onnxruntime'), 'onnxruntime is not installed')
    def test_same_values(self):
        import onnxruntime

        with tempfile.TemporaryDirectory() as folder: # convert_onnx uses the current folder
            os.makedirs(os.path.join(folder, 'models', 'checkpoints', 'skat_lstm_N'))
            os.makedirs(os.path.join(folder, 'models', 'onnx'))
            shutil.copy(os.path.join(MODELS, 'N_1.pth'), os.path.join(folder, 'models', 'checkpoints', 'skat_lstm_N', '1_10.pth'))
            old_folder = os.getcwd()
            os.chdir(folder)
            try:
                with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
                    warnings.simplefilter('ignore')
                    convert_onnx(1, 364, 'N', '10')
                with open('models/onnx/N_1.onnx', 'rb') as file:
                    session = onnxruntime.InferenceSession(file.read(), providers=['CPUExecutionProvider'])
            finally:
                os.chdir(old_folder)

        net = load_model(os.path.join(MODELS, 'N_1.pth')).net
        torch.manual_seed(0)
        for batch_size in [1, 2, 10]:
            inputs = [(torch.rand(batch_size, *shape) < 0.1).float() for shape in [(364,), (10, 105), (32,)]]
            with torch.no_grad():
                expected = net(*inputs)
            values = session.run(None, {name: x.numpy() for name, x in zip(['obs', 'history', 'actions'], inputs)})[0]
            self.assertEqual(values.shape, (batch_size,))
            self.assertTrue(torch.allclose(torch.from_numpy(values), expected, atol=1e-3))

if __name__ == '__main__':
    unittest.main()
