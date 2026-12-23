import hashlib
import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import numpy as np
import torch

import average_checkpoints
from skatzero.agents.deep_agent import DMCAgent
from skatzero.evaluation import duel, vec_engine
from skatzero.test.unit.test_duel import get_old_soloplayer, load_agent, save_checkpoint

def get_hashes(folder):
    hashes = {}
    for name in os.listdir(folder):
        with open(f'{folder}/{name}', 'rb') as file:
            hashes[name] = hashlib.sha256(file.read()).hexdigest()
    return hashes

class TestAverage(unittest.TestCase):
    def run_main(self, folder, *args):
        output = io.StringIO()
        with patch.object(average_checkpoints, 'CHECKPOINT_FOLDER', folder), patch.object(vec_engine, 'CHECKPOINT_FOLDER', folder), \
             patch.object(duel, 'RESULT_FILE', f'{folder}/duels.csv'), patch('sys.argv', ['average_checkpoints.py', *args]), redirect_stdout(output):
            average_checkpoints.main()
        return output.getvalue()

    def test_average(self):
        original = [load_agent(position).state_dict() for position in range(3)]
        with tempfile.TemporaryDirectory() as folder:
            os.makedirs(f'{folder}/test_D')
            for i in range(1, 8):
                save_checkpoint(f'{folder}/test_D', i * 10, noise=0.02, seed=i)
            os.remove(f'{folder}/test_D/1_50.pth') # Incomplete
            save_checkpoint(f'{folder}/test_D', 70, noise=1) # Newer than the last one
            optimizer = {'state': {0: {'square_avg': torch.ones(3)}}, 'param_groups': [{'lr': 1e-4}]}
            torch.save({'model_state_dict': original, 'optimizer_state_dict': [optimizer] * 3, 'stats': {'loss_0': 2.5}, 'frames': 75000000}, f'{folder}/test_D/model.tar')
            hashes = get_hashes(f'{folder}/test_D')

            output = self.run_main(folder, 'D', 'test_D:60', '--last', '2', '5', '6', '--deals', '10', '--processes', '1')
            self.assertIn('50 is skipped', output)
            self.assertIn('only 5 complete', output)
            self.assertFalse(os.path.exists(f'{folder}/test_D_avg6'))
            for count in [2, 5]:
                checkpoint = torch.load(f'{folder}/test_D_avg{count}/model.tar', weights_only=False)
                self.assertEqual((checkpoint['frames'], checkpoint['stats'], checkpoint['optimizer_state_dict'][2]['param_groups']), (75000000, {'loss_0': 2.5}, optimizer['param_groups']))
                self.assertTrue(checkpoint['optimizer_state_dict'][1]['state'][0]['square_avg'].equal(torch.ones(3)))
                for position in range(3):
                    agent = torch.load(f'{folder}/test_D_avg{count}/{position}_60.pth', weights_only=False)
                    self.assertIsInstance(agent, DMCAgent)
                    weights = agent.state_dict()
                    self.assertTrue(all(weights[name].equal(value) for name, value in checkpoint['model_state_dict'][position].items()))
                    noise = torch.cat([(weights[name] - value).flatten() for name, value in original[position].items()])
                    self.assertAlmostEqual(noise.std().item(), 0.02 / count ** 0.5, 3) # Smaller than the noise of one checkpoint
            for text in ['No average of 6', 'as soloplayer', 'can be chosen separately', f'python duel.py D {folder}/test_D_avg']:
                self.assertIn(text, output)
            self.assertEqual(get_hashes(f'{folder}/test_D'), hashes) # The original folder is unchanged

            # A second start uses the saved averages, other versions are never mixed with them
            torch.save('continued training', f'{folder}/test_D_avg2/model.tar')
            self.assertIn('already exists', self.run_main(folder, 'D', 'test_D:60', '--last', '2', '--deals', '10', '--processes', '1'))
            self.assertEqual(torch.load(f'{folder}/test_D_avg2/model.tar', weights_only=False), 'continued training')
            os.makedirs(f'{folder}/other/test_D')
            for version in [50, 60]:
                save_checkpoint(f'{folder}/other/test_D', version)
            os.remove(f'{folder}/test_D_avg5/average.txt') # Stopped before the end
            for source, count in [('test_D:40', '2'), (f'{folder}/other/test_D:60', '2'), ('test_D:60', '5')]:
                with self.assertRaisesRegex(SystemExit, 'is incomplete or contains other checkpoints'):
                    self.run_main(folder, 'D', source, '--last', count, '--deals', '10', '--processes', '1')

    def test_ema_versions(self):
        with tempfile.TemporaryDirectory() as folder:
            os.makedirs(f'{folder}/test_D')
            for version in ['10_ema', '20_ema', '20', '30']:
                save_checkpoint(f'{folder}/test_D', version)
            self.assertIn('from 10_ema to 20_ema', self.run_main(folder, 'D', 'test_D:last_ema', '--last', '2', '--deals', '3', '--processes', '1'))
            self.assertEqual(sorted(os.listdir(f'{folder}/test_D_ema_avg2')), ['0_20_ema.pth', '1_20_ema.pth', '2_20_ema.pth', 'average.txt'])

    def test_old_networks(self):
        # 4 inputs are missing in the last versions before 22 September 2024, first the discard features and then 117-120 points
        with tempfile.TemporaryDirectory() as folder:
            files = [f'{folder}/{i}.pth' for i in range(3)]
            weight = load_agent(0).net.fc_layers[0].weight
            for file, agent in zip(files, [get_old_soloplayer(530), get_old_soloplayer(526), load_agent(0)]):
                torch.save(agent, file)
            average = average_checkpoints.average_networks(files).fc_layers[0].weight
            torch.testing.assert_close(average[:, 654:662], weight[:, 654:662] * 2 / 3)
            torch.testing.assert_close(average[:, :654], weight[:, :654])
            torch.testing.assert_close(average[:, 662:], weight[:, 662:])

    def test_table(self):
        def get_rewards(solo, opponents): # Results of 4 deals with these gains, the difference between the deals gives an error
            against_itself = np.array([70, -130, 70, -130])
            noise = np.array([1, -1, 1, -1])
            return np.stack((against_itself + solo + noise, against_itself - opponents, against_itself), 1)
        results = {10: get_rewards(9, 0), 20: get_rewards(5, 7), 50: get_rewards(1, 1)}
        output = io.StringIO()
        with redirect_stdout(output):
            average_checkpoints.print_table(results, 'D', {count: f'avg{count}:5' for count in results}, 'models/latest', 4)
        for text in ['Best average: N = 20, avg20:5 is stronger', 'N = 20 compared to N = 10: +3.00', 'Best soloplayer: N = 10 (+9.00', 'Best opponents:  N = 20 (+7.00',
                     'python duel.py D avg20:5 models/latest --test']:
            self.assertIn(text, output.getvalue())

if __name__ == '__main__':
    unittest.main()
