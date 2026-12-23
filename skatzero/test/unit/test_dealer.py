import hashlib
import unittest

import numpy as np

from skatzero.game.dealer import Dealer
from skatzero.game.player import Player
from skatzero.game.utils import evaluate_hand_strength, evaluate_null_strength, init_32_deck

# Created with the code of commit 7773e84, before it was made faster. Game type: Number of deals, fingerprints for the seeds 0, 1 and 2
FINGERPRINTS = {'D': (150, ['5e996b143b553c82', 'df9dc11e4a214551', 'cdbd68d5349db111']),
                'G': (100, ['b200dd921a89e09b', '675fdea566700b95', 'b07790ac4fa7d96f']),
                'N': (20, ['232a28e9d42fb83f', '738370cf26558825', '936b6dfbf351f8e3'])}
STRENGTHS = '7d4b071b3b3c6181'

def get_fingerprint(values):
    return hashlib.sha256(repr(values).encode()).hexdigest()[:16]

def get_deals(gametype, n, seed):
    np_random = np.random.RandomState(seed)
    deals = []
    for _ in range(n):
        dealer, players = Dealer(np_random), [Player(i) for i in range(3)]
        dealer.deal_cards(players, gametype)
        deals.append(([player.current_hand for player in players], dealer.skat, dealer.bids, dealer.bid_jacks, dealer.max_bids, dealer.is_hand,
                      dealer.blind_hand, dealer.open_hand, dealer.starting_player))
    return deals, np_random.randint(1000000) # The random generator has to be in the same state too

def get_strengths(n, seed):
    """ The last digit is important: It decides between equal hands in druecken_null """
    np_random, deck, strengths = np.random.RandomState(seed), init_32_deck(), []
    for _ in range(n):
        np_random.shuffle(deck)
        for cards in (deck[:10], deck[:12]):
            strengths += [evaluate_hand_strength(cards), evaluate_hand_strength(cards, 'G'), evaluate_hand_strength(cards, 'G', is_FH=True)]
        strengths += [evaluate_null_strength(deck[:10]), evaluate_null_strength(deck[:10], deck[10:12])]
    return strengths


class TestDealer(unittest.TestCase):
    def test_same_deals_as_before(self):
        for gametype, (n, fingerprints) in FINGERPRINTS.items():
            with self.subTest(gametype=gametype):
                self.assertEqual([get_fingerprint(get_deals(gametype, n, seed)) for seed in range(3)], fingerprints)

    def test_same_strengths_as_before(self):
        self.assertEqual(get_fingerprint(get_strengths(500, seed=0)), STRENGTHS)


if __name__ == '__main__':
    unittest.main()
