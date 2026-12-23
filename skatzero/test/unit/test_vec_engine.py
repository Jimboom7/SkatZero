import unittest

import numpy as np
import torch

from skatzero.agents.deep_agent import DMCAgent
from skatzero.env.skat import SkatEnv
from skatzero.evaluation.vec_engine import VecGames, check, choose_discards, deal_cards, get_values, load_nets

class TestVecGames(unittest.TestCase):
    def test_random_games(self):
        for gametype in ['D', 'G']:
            self.assertTrue(check(gametype, 40, 5))

    def test_games_with_networks(self):
        # Discards and cards of the networks from the deal to the result. In these deals no decision is so close that rounding matters.
        for gametype in ['D', 'G']:
            nets = load_nets('models/latest', gametype)
            agents = [DMCAgent([555 if position == 0 else 573], [32], device='cpu') for position in range(3)]
            for agent, net in zip(agents, nets):
                agent.net = net
            env = SkatEnv(seed=800, gametype=gametype)
            env.set_agents(agents)
            expected = [env.run()[1][0] for _ in range(10)]
            games = VecGames(gametype, deal_cards(gametype, range(801, 811)))
            self.assertEqual(games.play(nets).tolist(), expected)
            self.assertGreater(len(set(expected)), 1)

    def test_deals_are_not_changed(self):
        # The same deals are used for several games
        nets = load_nets('models/latest', 'D')
        deals = deal_cards('D', range(10))
        before = {key: value.copy() for key, value in deals.items()}
        after_discard = choose_discards('D', deals, nets[0])
        self.assertEqual(VecGames('D', after_discard).play(nets).tolist(), VecGames('D', after_discard).play(nets).tolist())
        for key, value in deals.items():
            np.testing.assert_array_equal(value, before[key])
        hands = before['blind_hand'] # Their skat was already there
        np.testing.assert_array_equal(after_discard['skat'][hands], before['skat'][hands])
        self.assertTrue((after_discard['hands'].sum(2) == 10).all() and (after_discard['skat'].sum(1) == 2).all())

class TestNetworks(unittest.TestCase):
    def test_values_of_batches(self):
        # The states are divided into batches, one of them starts in the middle of a state
        net = load_nets('models/latest', 'G')[0]
        rng = np.random.default_rng(0)
        obs, history = rng.random((5, 555)) < 0.2, rng.random((5, 10, 105)) < 0.1
        rows, cards = np.repeat(np.arange(5), 7), np.array([rng.choice(32, 2, replace=False) for _ in range(35)])
        actions = np.zeros((35, 32))
        np.put_along_axis(actions, cards, 1, 1)
        with torch.no_grad():
            expected = net(*(torch.from_numpy(x).float() for x in (obs[rows], history[rows], actions))).numpy()
        for batch_size in [3, 7, 1024]:
            np.testing.assert_allclose(get_values(net, obs, history, rows, cards, batch_size), expected, rtol=1e-5)

if __name__ == '__main__':
    unittest.main()
