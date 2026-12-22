import unittest

import numpy as np

from bidding.bidder import calibrate_null_value
from bidding.bidder_simulated_data import SimulatedDataBidder
from skatzero.agents.deep_agent import DMCAgent
from skatzero.agents.random_agent import RandomAgent
from skatzero.env.feature_transformations import calculate_missing_cards

ENCODING = {'D': 0, 'H': 1, 'S': 2, 'C': 3}

def get_missing(trace, trump, player=1):
    matrix = calculate_missing_cards(player, trace, trump, ENCODING).reshape(4, 8)
    return [suit for suit, i in ENCODING.items() if matrix[i, :7].all()] + (['J'] if matrix[:, 7].all() else [])

class TestMissingCards(unittest.TestCase):
    def test_jack_is_trump(self):
        self.assertEqual(get_missing([(0, 'H7'), (1, 'HJ'), (2, 'HA')], 'D'), ['H']) # Printed suit is the same, but hearts are missing
        self.assertEqual(get_missing([(0, 'HJ'), (1, 'H7'), (2, 'DA')], 'D'), ['D', 'J'])
        self.assertEqual(get_missing([(0, 'HJ'), (1, 'H7'), (2, 'CJ')], 'J'), ['J'])

    def test_unchanged_cases(self):
        self.assertEqual(get_missing([(0, 'H7'), (1, 'H8'), (2, 'HA')], 'D'), [])
        self.assertEqual(get_missing([(0, 'D7'), (1, 'CJ'), (2, 'DA')], 'D'), [])
        self.assertEqual(get_missing([(0, 'H7'), (1, 'HJ'), (2, 'HA')], None), []) # Null: The jack belongs to its suit
        self.assertEqual(get_missing([(0, 'H7'), (1, 'S8'), (2, 'HA')], 'D'), ['H'])

class TestBidding(unittest.TestCase):
    def test_overbid_loss(self):
        # Only a normal win is not enough: Counts as a loss of this game type, not always -130
        bidder = SimulatedDataBidder({})
        hand = ['CJ', 'HJ', 'DA', 'DT', 'HA', 'HT', 'SA', 'ST', 'CA', 'CT', 'C7', 'C8'] # with 1: Grand is worth 48, 72 with Schneider
        for game_mode in ['G', 'GH']:
            value = 100
            wins = [np.interp(value, bidder.values[game_mode], bidder.dists[game_mode][:, i]) for i in range(6)]
            rewards = bidder.rewards[game_mode].copy()
            rewards[3] = rewards[2]
            table = dict(zip(bidder.bids, bidder.get_bid_value_table({'current_hand': hand}, game_mode, value)))
            bid = 50 if game_mode == 'G' else 77
            self.assertAlmostEqual(table[bid], sum(w * r for w, r in zip(wins, rewards)))

    def test_null_calibration(self):
        self.assertEqual(calibrate_null_value('G', 12.5), 12.5)
        for game_mode, worst, best in [('N', -136, 73), ('NO', -182, 96)]:
            values = [calibrate_null_value(game_mode, value) for value in range(-250, 150, 5)]
            self.assertEqual(values, sorted(values))
            self.assertEqual((values[0], values[-1]), (worst, best))

class TestDiscardActions(unittest.TestCase):
    def test_discard_can_be_evaluated(self):
        state = {'raw_legal_actions': [['CJ', 'D7'], ['CJ', 'H7']], 'legal_actions': {832: None, 840: None}}
        agent = DMCAgent.__new__(DMCAgent)
        agent.predict = lambda state, raw: (np.array([832, 840]), np.array([1.0, 2.0]))
        action, info = agent.eval_step(state)
        self.assertEqual((action, info['values']), (840, {('CJ', 'D7'): 1.0, ('CJ', 'H7'): 2.0}))
        self.assertEqual(RandomAgent(32).eval_step(state)[1]['probs'], {('CJ', 'D7'): 0.5, ('CJ', 'H7'): 0.5})

if __name__ == '__main__':
    unittest.main()
