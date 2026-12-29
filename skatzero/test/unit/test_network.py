import unittest

import torch

from skatzero.dmc.neural_net import DMCNet, DMCNetGrown

HALF_PRECISION = tuple(int(number) for number in torch.__version__.split('.')[:2]) >= (2, 2) # For the CPU, the GPU also works with older versions

class TestActionValues(unittest.TestCase):
    def test_same_as_forward(self):
        torch.manual_seed(0)
        self.compare(DMCNet([573], [32]))
        grown = DMCNetGrown([573], [32], width=64, blocks=2)
        torch.nn.init.normal_(grown.blocks[-1].weight, 0, 0.1)
        self.compare(grown)

    def compare(self, net):
        obs, history = (torch.rand(4, 573) < 0.2).float(), (torch.rand(4, 10, 105) < 0.1).float()
        rows = torch.tensor([0, 0, 0, 1, 3, 3]) # The third state has no action
        cards = torch.tensor([[0, 5], [7, 31], [31, 2], [8, 9], [4, 3], [30, 1]])
        with torch.no_grad():
            for count in (1, 2): # Card play and discards
                actions = torch.zeros(6, 32).scatter_(1, cards[:, :count], 1)
                expected = net(obs[rows], history[rows], actions)
                values = net.action_values(obs, history, rows, *cards[:, :count].unbind(1))
                self.assertTrue(torch.allclose(values, expected, atol=1e-5))
                self.assertGreater(expected.std(), 1e-3) # The test would be useless with constant values
                if HALF_PRECISION:
                    half = net.action_values(obs, history, rows, *cards[:, :count].unbind(1), amp=True)
                    self.assertEqual(half.dtype, torch.float32)
                    self.assertTrue(torch.allclose(half, expected, atol=1e-3))
            actions = torch.zeros(3, 32).scatter_(1, cards[:3, :1], 1) # Several actions of one state, used by the agent
            self.assertTrue(torch.allclose(net(obs[:1].expand(3, -1), history[0], actions), net.action_values(obs, history, rows[:3], cards[:3, 0]), atol=1e-5))

    def test_grown_network(self):
        torch.manual_seed(0)
        old, grown = DMCNet([555], [32]), DMCNetGrown([555], [32], width=48, blocks=3)
        self.assertIsNone(DMCNetGrown.get_size(old.state_dict()))
        self.assertEqual(DMCNetGrown.get_size(grown.state_dict()), (48, 3))
        self.assertEqual(list(grown.state_dict())[:len(old.state_dict())], list(old.state_dict())) # The optimizer needs the same order
        grown.load_state_dict({**grown.state_dict(), **old.state_dict()})
        obs, history, rows, cards = torch.rand(5, 555), torch.rand(5, 10, 105), torch.arange(5), torch.arange(5) * 6
        values = grown.action_values(obs, history, rows, cards)
        self.assertTrue(torch.equal(values, old.action_values(obs, history, rows, cards)))
        # The last layer learns first, then all blocks do
        (values ** 2).sum().backward()
        self.assertGreater(grown.blocks[-1].weight.grad.abs().max(), 0)
        with torch.no_grad():
            grown.blocks[-1].weight -= grown.blocks[-1].weight.grad
        (grown.action_values(obs, history, rows, cards) ** 2).sum().backward()
        self.assertGreater(grown.blocks[0].weight.grad.abs().max(), 0)

    @unittest.skipUnless(HALF_PRECISION, 'float16 on the CPU needs PyTorch 2.2')
    def test_large_values_in_half_precision(self):
        net = DMCNet([573], [32])
        with torch.no_grad():
            net.fc_layers[0].weight *= 100
            net.fc_layers[0].bias += 90000 # More than the highest number of float16
            obs, history, rows, cards = torch.ones(2, 573), torch.zeros(2, 10, 105), torch.tensor([0, 1]), torch.tensor([3, 4])
            expected = net.action_values(obs, history, rows, cards)
            self.assertTrue(torch.allclose(net.action_values(obs, history, rows, cards, amp=True), expected, rtol=0.01))

if __name__ == '__main__':
    unittest.main()
