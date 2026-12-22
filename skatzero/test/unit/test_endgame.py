import unittest

from skatzero.evaluation.endgame import DealSolver, deal_hidden_cards, get_trick_winner, get_voids, search_endgame


def get_state(**changes):
    # Soloplayer with 2 cards, leads. Everything except the last 2 tricks is irrelevant for the search, so the trace is empty.
    state = {'self': 0, 'trump': 'D', 'current_hand': ['HA', 'H7'], 'others_hand': ['HT', 'S7', 'S8', 'C7'], 'trick': [], 'trace': [],
             'points': [60, 25], 'blind_hand': False, 'open_hand': False, 'soloplayer_open_cards': []}
    state.update(changes)
    return state

class TestEndgame(unittest.TestCase):
    def test_trick_winner(self):
        self.assertEqual(get_trick_winner([(0, 'H7'), (1, 'HJ'), (2, 'HA')], 'D'), 1) # Jack is trump
        self.assertEqual(get_trick_winner([(0, 'H7'), (1, 'D7'), (2, 'HA')], 'D'), 1)
        self.assertEqual(get_trick_winner([(0, 'H7'), (1, 'D7'), (2, 'HA')], 'J'), 2) # Grand: D is no trump
        self.assertEqual(get_trick_winner([(2, 'DJ'), (0, 'CJ'), (1, 'DA')], 'D'), 0)

    def test_voids(self):
        self.assertEqual(get_voids([(0, 'H7'), (1, 'HJ'), (2, 'HA'), (1, 'DA'), (2, 'S7')], 'D'), [set(), {'H'}, {'trump'}])

    def test_deal_respects_voids(self):
        import random
        for seed in range(20):
            hands = deal_hidden_cards(['H7', 'H8', 'S7', 'S8', 'C7', 'C8'], [0, 2, 2, 2], [set(), {'H'}, {'S'}], 'D', random.Random(seed))
            self.assertEqual([len(hand) for hand in hands], [0, 2, 2, 2])
            self.assertFalse(any(card[0] == 'H' for card in hands[1]))
            self.assertFalse(any(card[0] == 'S' for card in hands[2]))

    def test_solver_value(self):
        # Soloplayer makes both tricks: 60 + 11 + 0 points, no Schneider (opponents have a trick)
        solver = DealSolver('D', False)
        value = solver.play((('HA', 'H7'), ('S7', 'S8'), ('C7', 'C8')), (), 0, 'HA', 60, True, True)
        self.assertAlmostEqual(value, 70 + 71 / 30)

    def test_search_prefers_points(self):
        # Both cards win the game, but only the ace is safe
        result = search_endgame(get_state(points=[70, 25]), {'HA': 70.0, 'H7': 70.2})
        self.assertGreater(result['HA'], result['H7'])

    def test_network_decides_clear_cases(self):
        self.assertIsNone(search_endgame(get_state(), {'HA': 70.0, 'H7': 60.0}))
        self.assertIsNone(search_endgame(get_state(self=1), {'HA': -10.0, 'H7': -11.0})) # Smaller margin for opponents

    def test_no_search(self):
        self.assertIsNone(search_endgame(get_state(trump=None), {'HA': 1.0, 'H7': 1.0})) # Null
        self.assertIsNone(search_endgame(get_state(current_hand=['HA', 'H7', 'S9', 'C8', 'C9']), {'HA': 1.0, 'H7': 1.0})) # Too early

if __name__ == '__main__':
    unittest.main()
