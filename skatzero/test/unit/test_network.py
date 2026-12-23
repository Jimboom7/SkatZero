import unittest

import torch

from skatzero.dmc.neural_net import DMCNet

class TestActionValues(unittest.TestCase):
    def test_same_as_forward(self):
        torch.manual_seed(0)
        net = DMCNet([573], [32])
        obs, history = (torch.rand(4, 573) < 0.2).float(), (torch.rand(4, 10, 105) < 0.1).float()
        rows = torch.tensor([0, 0, 0, 1, 3, 3]) # The third state has no action
        cards = torch.tensor([[0, 5], [7, 31], [31, 2], [8, 9], [4, 3], [30, 1]])
        with torch.no_grad():
            for count in (1, 2): # Card play and discards
                actions = torch.zeros(6, 32).scatter_(1, cards[:, :count], 1)
                expected = net(obs[rows], history[rows], actions)
                values = net.action_values(obs, history, rows, *cards[:, :count].unbind(1))
                self.assertTrue(torch.allclose(values, expected, atol=1e-5))
                half = net.action_values(obs, history, rows, *cards[:, :count].unbind(1), amp=True)
                self.assertEqual(half.dtype, torch.float32)
                self.assertTrue(torch.allclose(half, expected, atol=1e-3))
                self.assertGreater(expected.std(), 1e-3) # The test would be useless with constant values

if __name__ == '__main__':
    unittest.main()
