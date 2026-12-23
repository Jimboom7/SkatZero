import copy
import hashlib
import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import torch

import average_checkpoints
from skatzero.agents.deep_agent import DMCAgent
from skatzero.evaluation import duel, vec_engine
from skatzero.test.unit.test_duel import forget_discard, load_agent, save_checkpoint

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
            with self.assertRaisesRegex(SystemExit, 'already exists without the version 40'):
                self.run_main(folder, 'D', 'test_D:40', '--last', '2', '--deals', '10', '--processes', '1')

    def test_ema_versions(self):
        with tempfile.TemporaryDirectory() as folder:
            os.makedirs(f'{folder}/test_D')
            for version in ['10_ema', '20_ema', '20', '30']:
                save_checkpoint(f'{folder}/test_D', version)
            self.assertIn('from 10_ema to 20_ema', self.run_main(folder, 'D', 'test_D:last_ema', '--last', '2', '--deals', '3', '--processes', '1'))
            self.assertEqual(sorted(os.listdir(f'{folder}/test_D_ema_avg2')), ['0_20_ema.pth', '1_20_ema.pth', '2_20_ema.pth'])

    def test_old_networks(self):
        # In the last versions before September 2024 the discard features are missing
        with tempfile.TemporaryDirectory() as folder:
            files = [f'{folder}/{i}.pth' for i in range(2)]
            agent = load_agent(0)
            torch.save(agent, files[1])
            torch.save(forget_discard(copy.deepcopy(agent)), files[0])
            weight, average = agent.net.fc_layers[0].weight, average_checkpoints.average_networks(files).fc_layers[0].weight
            torch.testing.assert_close(average[:, 658:662], weight[:, 658:662] / 2)
            torch.testing.assert_close(average[:, :658], weight[:, :658])
            torch.testing.assert_close(average[:, 662:], weight[:, 662:])

if __name__ == '__main__':
    unittest.main()
