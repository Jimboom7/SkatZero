import contextlib
import io
import logging
import multiprocessing
import os
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import torch

from skatzero.dmc.trainer import DMCTrainer
from skatzero.dmc.utils import log, save_checkpoint
from skatzero.env.skat import SkatEnv
from skatzero.evaluation.simulation import load_model

class TestOldTrainer(unittest.TestCase):
    """ Short trainings with one actor process """
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.old_folder = os.getcwd()
        os.chdir(self.folder.name) # The file ./done stops the training
        log.setLevel('CRITICAL')

    def tearDown(self):
        log.setLevel('INFO')
        self.close_logs()
        os.chdir(self.old_folder)
        self.folder.cleanup()

    @staticmethod
    def close_logs(): # The FileWriter keeps its file open, on Windows it could not be deleted
        logger = logging.getLogger('skat/out')
        for handler in list(logger.handlers):
            handler.close()
            logger.removeHandler(handler)

    def train(self, total_frames, save_interval=1000):
        self.close_logs()
        threads, sleep = threading.active_count(), time.sleep
        with contextlib.redirect_stderr(io.StringIO()): # Messages of the FileWriter
            trainer = DMCTrainer(SkatEnv(gametype='D'), cuda='', load_model=True, xpid='test', savedir='.', save_interval=save_interval, num_actors=1,
                                 training_device='cpu', total_frames=total_frames, batch_size=2, unroll_length=10, num_buffers=5, num_threads=1)
        with patch('skatzero.dmc.trainer.time.sleep', lambda seconds: sleep(seconds / 50)):
            trainer.start()
        self.assertEqual(threading.active_count(), threads) # No learner thread is left
        for process in multiprocessing.active_children():
            self.assertTrue(process.daemon) # Otherwise the program would never end
            process.terminate()
            process.join()
        return torch.load('test/model.tar', weights_only=False)

    def test_save_and_continue(self):
        first = self.train(200)
        self.assertGreaterEqual(first['frames'], 200)
        for position in range(3):
            agent = load_model(f'test/{position}_0.pth')
            self.assertTrue(all(torch.equal(agent.net.state_dict()[key], value) for key, value in first['model_state_dict'][position].items()))

        open('done', 'w', encoding='utf-8').close() # Stops the second training after a moment
        second = self.train(10**9)
        self.assertGreaterEqual(second['frames'], first['frames'])
        steps = [[int(states['state'][0]['step']) for states in checkpoint['optimizer_state_dict']] for checkpoint in (first, second)]
        self.assertTrue(all(0 < a <= b for a, b in zip(*steps)))
        agent = load_model('test/0_0.pth') # The existing checkpoint with the same number is not replaced
        self.assertTrue(torch.equal(agent.net.fc_layers[0].weight, first['model_state_dict'][0]['fc_layers.0.weight']))

class TestSaveCheckpoint(unittest.TestCase):
    def test_file_in_use(self):
        with tempfile.TemporaryDirectory() as folder, patch('skatzero.dmc.utils.time.sleep'):
            path = os.path.join(folder, 'model.tar')
            save_checkpoint({'frames': 1}, path)
            replace, errors = os.replace, [PermissionError, PermissionError]
            def busy_replace(source, target): # Windows: Another program has the file open
                if errors:
                    raise errors.pop()
                replace(source, target)
            with patch('skatzero.dmc.utils.os.replace', busy_replace):
                save_checkpoint({'frames': 2}, path)
                self.assertEqual(torch.load(path)['frames'], 2)
                errors += [PermissionError] * 3
                with self.assertRaises(PermissionError):
                    save_checkpoint({'frames': 3}, path, max_tries=3)
            self.assertEqual(torch.load(path)['frames'], 2) # The old file is still there

if __name__ == '__main__':
    unittest.main()
