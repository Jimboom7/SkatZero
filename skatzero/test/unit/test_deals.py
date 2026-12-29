import sys
import unittest

import numpy as np
import torch

from skatzero.fast.deals import DealGenerator
from skatzero.game.dealer import Dealer
from skatzero.game.player import Player
from skatzero.game.utils import calculate_bidding_value, card_point_value, evaluate_hand_strength, evaluate_null_strength, init_32_deck

CARDS = init_32_deck()
SUITS = ['D', 'H', 'S', 'C', 'N']
GAMES = ['D', 'H', 'S', 'C', 'G', 'N', ''] # Same order as in deals.py
BIDS = [0] * 10 + [23, 35, 46, 59] * 4 + [18, 20, 22, 24, 27, 30, 33, 36, 40, 44, 45, 48, 50, 55, 60, 72, 96, 120, 144]
DEVICES = ['cpu', 'cuda'] if torch.cuda.is_available() else ['cpu']


class Recorder:
    """ Random numbers for the dealer. Remembers all of them together with the place in the source where they are used. """
    def __init__(self, np_random, n):
        self.np_random, self.n, self.deck = np_random, n, 0
        self.numbers = {} # For every place (deck, player, suit), -1: The dealer did not need a number

    def rand(self):
        return self.record(1)[0]

    def uniform(self, low, high, size=None):
        numbers = low + (high - low) * self.record(size or 1)
        return numbers if size else numbers[0]

    def record(self, size):
        numbers, extreme = self.np_random.rand(size), self.np_random.rand(size) # Many extreme numbers, so that rare cases are tested too
        numbers = np.where(extreme < 0.2, numbers ** 8, np.where(extreme < 0.4, 1 - numbers ** 8, numbers))
        place, player, suits, frame = (), 0, range(size), sys._getframe(2)
        while frame.f_code is not play_deck.__code__: # All calls from simulate_bidding to the random number
            place = (frame.f_lasti,) + place
            if frame.f_code is Dealer.set_bids.__code__:
                player = frame.f_locals['player'].player_id
            elif frame.f_code is Dealer.check_game_to_play_after_skat.__code__ and 'hand_val' in frame.f_locals:
                suits = [SUITS.index(frame.f_locals['hand_val'][0])]
            frame = frame.f_back
        if place not in self.numbers:
            self.numbers[place] = np.full((self.n, 3, 4), -1.0)
        self.numbers[place][self.deck, player, suits] = numbers
        return numbers


class RecordingDealer(Dealer):
    game = random_bids = None

    def set_bids(self, players):
        if self.random_bids: # More combinations for the decisions of the soloplayer
            self.reset_bids()
            bids = sorted(self.np_random.np_random.choice(BIDS, 3).tolist())
            self.max_bids = [bids.pop()] + self.np_random.np_random.permutation(bids).tolist()
            self.is_hand[0] = self.np_random.np_random.rand() < 0.5
        else:
            super().set_bids(players)

    def decide_skat_or_hand(self, *args):
        self.game = super().decide_skat_or_hand(*args)
        return self.game

    def check_game_to_play_after_skat(self, *args):
        self.game = super().check_game_to_play_after_skat(*args)
        return self.game


def play_deck(recorder, gametype, deck, start, random_bids):
    dealer = RecordingDealer(recorder)
    dealer.deck, dealer.starting_player, dealer.random_bids = deck, start, random_bids
    players = [Player(i) for i in range(3)]
    dealer.set_player_hands(players)
    dealer.valid = dealer.simulate_bidding(players, gametype)
    dealer.hands = [player.current_hand for player in players]
    recorder.deck += 1
    return dealer

def shuffle(np_random, i):
    """ In some decks one hand has many high or low cards """
    favorites = ['', 'JAT', '789'][i % 3]
    return [CARDS[card] for card in np.argsort(np_random.rand(32) - [0.4 * (card[1] in favorites) for card in CARDS])]

def record_dealer(gametype, start, random_bids, n, seed):
    """ Every hand of the n decks is player 0 once """
    np_random = np.random.RandomState(seed)
    decks = [shuffle(np_random, i) for i in range(n)]
    decks = [deck[i:30] + deck[:i] + deck[30:] for deck in decks for i in (0, 10, 20)]
    recorder = Recorder(np_random, len(decks))
    return decks, [play_deck(recorder, gametype, deck, start, random_bids) for deck in decks], recorder.numbers

def get_places(recordings):
    """ Places in the order of the source, for the bidding and for the soloplayer """
    places = sorted(set().union(*[numbers for _, _, numbers in recordings]))
    solo_places = [place for place in places if place[0] != places[0][0]]
    return places[:-len(solo_places)], solo_places[1:] # The dealer does not use the first evaluation in decide_skat_or_hand


class Replay:
    """ Replaces DealGenerator.rand: The i-th call returns the i-th recorded numbers, and any numbers where the dealer did not need one (-1) """
    def __init__(self, numbers, device, seed):
        self.numbers, self.device, self.np_random = list(numbers), device, np.random.RandomState(seed)

    def __call__(self, *shape):
        numbers = self.numbers.pop(0)
        if numbers is None: # Place was not reached in this recording
            numbers = np.full(shape, -1)
        elif numbers.shape != shape: # Does not depend on the suit
            numbers = numbers.max(-1)
        assert numbers.shape == shape
        return torch.tensor(np.where(numbers < 0, self.np_random.rand(*shape), numbers), device=self.device)


class TestSameAsDealer(unittest.TestCase):
    """ The dealer and the DealGenerator get the same decks and random numbers """
    def compare_deals(self, deals, dealers, start):
        cards = torch.cat((deals['hands'], deals['skat'][:, None]), 1)
        self.assertEqual(cards.tolist(), [[[card in hand for card in CARDS] for hand in dealer.hands + [dealer.skat]] for dealer in dealers])
        self.assertEqual(deals['bids'].tolist(), [[[bid[suit] == 1 for suit in SUITS] for bid in dealer.bids] for dealer in dealers])
        self.assertEqual(deals['bid_jacks'].tolist(), [dealer.bid_jacks for dealer in dealers])
        self.assertEqual(deals['blind_hand'].tolist(), [dealer.blind_hand for dealer in dealers])
        self.assertEqual(deals['open_hand'].tolist(), [dealer.open_hand for dealer in dealers])
        self.assertEqual(deals['start'].tolist(), [start] * len(dealers))
        levels = [(level, dealer.get_level()) for level, dealer in zip(deals['level'].tolist(), dealers) if dealer.valid]
        self.assertTrue(all(level == expected for level, expected in levels))

    def compare(self, generator, start, random_bids, recording, places, seed):
        decks, dealers, numbers = recording
        device = generator.device
        rows = [i for i, dealer in enumerate(dealers) if dealer.game is not None] # Player 0 wins the bidding
        played, valid = [dealers[i] for i in rows], [dealer for dealer in dealers if dealer.valid]
        bidding_numbers = [numbers.get(place) for place in places[0]]
        solo_numbers = [numbers[place][rows, 0] if place in numbers else None for place in places[1]]
        deck = torch.tensor([[CARDS.index(card) for card in deck] for deck in decks], device=device)
        max_bids = torch.tensor([dealer.max_bids for dealer in dealers], device=device)
        is_hand = torch.tensor([dealer.is_hand[0] for dealer in dealers], device=device)
        if not random_bids:
            generator.rand = Replay(bidding_numbers, device, seed)
            new_max_bids, new_is_hand, won = generator.simulate_bidding(deck, start)
            self.assertEqual(new_max_bids.tolist(), max_bids.tolist())
            self.assertEqual(new_is_hand.tolist(), is_hand.tolist())
            self.assertEqual(won.nonzero()[:, 0].tolist(), rows)
            self.assertEqual(generator.rand.numbers, []) # One call for every place

        generator.rand = Replay(solo_numbers, device, seed)
        game, blind_hand, open_hand = generator.choose_game(deck[rows], start, max_bids[rows], is_hand[rows])
        self.assertEqual([GAMES[i] for i in game.tolist()], [dealer.game for dealer in played])
        self.assertEqual(generator.rand.numbers, [])
        is_valid = torch.tensor([dealer.valid for dealer in played], device=device) # The dealer only swaps the suits of valid deals
        self.compare_deals(generator.create_deals(deck[rows], start, max_bids[rows], torch.where(is_valid, game, 0), blind_hand, open_hand), played, start)

        if not random_bids: # Everything together, returns only the valid deals
            generator.shuffles = len(decks) // 3
            generator.rand = Replay([deck[::3].argsort(1).cpu().numpy() / 32] + bidding_numbers + solo_numbers, device, seed)
            self.compare_deals(generator.new_deals(start), valid, start)
        return len(decks), len(played), len(valid)

    def test_bidding(self):
        cases = [(gametype, start, random_bids) for gametype in 'DGN' for start in range(3) for random_bids in (False, True)]
        recordings = [record_dealer(*case, 140, seed) for seed, case in enumerate(cases)]
        places = get_places(recordings)
        self.assertEqual([len(stage) for stage in places], [21, 14]) # All places in the source were reached, otherwise more decks are necessary
        for device in DEVICES:
            generators = {gametype: DealGenerator(gametype, device, seed=1, shuffles=64) for gametype in 'DGN'}
            for (gametype, start, random_bids), recording in zip(cases, recordings):
                for seed in range(2):
                    with self.subTest(device=device, gametype=gametype, start=start, random_bids=random_bids, seed=seed):
                        self.compare(generators[gametype], start, random_bids, recording, places, seed)

    def test_evaluation(self):
        np_random = np.random.RandomState(1)
        hands = [shuffle(np_random, i)[:12] for i in range(600)]
        for device in DEVICES:
            generator = DealGenerator('D', device, seed=1, shuffles=64)
            for size, forehand in [(10, False), (10, True), (12, False), (12, True)]:
                cards = torch.tensor([[1 << CARDS.index(card) for card in hand[:size]] for hand in hands], device=device)
                suits, grand, bidding_value = generator.evaluate(cards.sum(1), forehand)
                np.testing.assert_allclose(suits.tolist(), [list(evaluate_hand_strength(hand[:size]).values()) for hand in hands], atol=1e-9)
                np.testing.assert_allclose(grand.tolist(), [evaluate_hand_strength(hand[:size], 'G', forehand)['G'] for hand in hands], atol=1e-9)
                self.assertEqual(bidding_value.tolist(), [calculate_bidding_value(hand[:size]) for hand in hands])
                self.assertEqual(generator.evaluate_null(cards.sum(1)).tolist(), [evaluate_null_strength(hand[:size]) for hand in hands])
            self.assertEqual(generator.evaluate_null(cards[:, :10].sum(1), cards[:, 10:].sum(1)).tolist(), [evaluate_null_strength(hand[:10], hand[10:]) for hand in hands])
            player = Player(0)
            for hand, best_cards in zip(hands, generator.druecken_null(cards).tolist()): # Often several pairs are equally good
                player.current_hand = hand
                self.assertEqual(best_cards, sum(1 << CARDS.index(card) for card in Dealer(None).druecken_null([player])))


def deal_with_dealer(gametype, n, seed):
    """ Same format as DealGenerator.deal """
    np_random = np.random.RandomState(seed)
    deals = []
    for _ in range(n):
        dealer, players = Dealer(np_random), [Player(i) for i in range(3)]
        dealer.deal_cards(players, gametype)
        deals.append(([[card in player.current_hand for card in CARDS] for player in players], [card in dealer.skat for card in CARDS], dealer.starting_player,
                      dealer.blind_hand, dealer.open_hand, [[bid[suit] == 1 for suit in SUITS] for bid in dealer.bids], dealer.bid_jacks))
    return {key: torch.tensor(values) for key, values in zip(('hands', 'skat', 'start', 'blind_hand', 'open_hand', 'bids', 'bid_jacks'), zip(*deals))}

def get_features(gametype, deals):
    """ Name: One number for every deal """
    ranks = deals['hands'][:, 0].view(-1, 4, 8).int() # Soloplayer
    side_suits = ranks[:, 1:, :7] if gametype == 'D' else ranks[:, :, :7] if gametype == 'G' else ranks
    features = {'starting player': deals['start'], 'hand game': deals['blind_hand'], 'ouvert': deals['open_hand']}
    for player in range(3):
        features[f'bid of player {player} (D H S C N -)'] = torch.where(deals['bids'][:, player].any(1), deals['bids'][:, player].int().argmax(1), 5)
        features[f'bid jacks of player {player}'] = deals['bid_jacks'][:, player]
    if gametype != 'N':
        features['trumps'] = ranks[:, :, 7].sum(1) + (ranks[:, 0, :7].sum(1) if gametype == 'D' else 0)
    features.update({'jacks': ranks[:, :, 7].sum(1), 'aces': ranks[:, :, 6].sum(1), 'tens': ranks[:, :, 5].sum(1), 'longest side suit': side_suits.sum(2).amax(1),
                     'points in the skat': (deals['skat'] * torch.tensor([card_point_value[card[1]] for card in CARDS])).sum(1)})
    return {name: values.int() for name, values in features.items()}

def compare_distributions(gametype, old, new):
    """ List of (feature, value, old share, new share, difference in standard errors). Values with less than 10 expected deals are left out. """
    result = []
    old, new = get_features(gametype, old), get_features(gametype, new)
    for name in old:
        n_old, n_new = len(old[name]), len(new[name])
        for value in torch.cat((old[name], new[name])).unique().tolist():
            count_old, count_new = int((old[name] == value).sum()), int((new[name] == value).sum())
            share = (count_old + count_new) / (n_old + n_new)
            if 10 < share * n_old < n_old - 10:
                error = (share * (1 - share) * (1 / n_old + 1 / n_new)) ** 0.5
                result.append((name, value, count_old / n_old, count_new / n_new, (count_new / n_new - count_old / n_old) / error))
    return result


class TestDeals(unittest.TestCase):
    def test_level(self):
        dealer = Dealer(None)
        for game, bids, level in [('C', (0, 0), 2), ('C', (24, 0), 2), ('C', (20, 27), 3), ('D', (18, 0), 2), ('D', (0, 20), 3), ('D', (36, 23), 4), ('H', (0, 46), 5),
                                  ('S', (22, 0), 2), ('S', (0, 23), 3), ('G', (0, 0), 1), ('G', (48, 24), 2), ('G', (50, 0), 3), ('N', (0, 23), 0)]:
            dealer.game, dealer.max_bids = game, [100, *bids] # The limit of the soloplayer is not known to the others
            self.assertEqual(dealer.get_level(), level)

    def test_deals(self):
        for device in DEVICES:
            for gametype in 'DGN':
                generator = DealGenerator(gametype, device, seed=1, shuffles=512)
                for n in [1, 0, 3000, 700]: # Also uses the rest of the last call
                    deals = {key: value.cpu() for key, value in generator.deal(n).items()}
                    self.assertEqual({key: tuple(value.shape) for key, value in deals.items()}, {'hands': (n, 3, 32), 'skat': (n, 32), 'start': (n,),
                                     'blind_hand': (n,), 'open_hand': (n,), 'bids': (n, 3, 5), 'bid_jacks': (n, 3), 'level': (n,)})
                    skat_cards = 2 * deals['blind_hand'].int()
                    self.assertTrue((deals['hands'].sum(1) + deals['skat'].int() == 1).all()) # Every card once
                    self.assertTrue((deals['hands'].sum(2) == torch.stack((12 - skat_cards, *[torch.full((n,), 10)] * 2), 1)).all())
                    self.assertTrue((deals['skat'].sum(1) == skat_cards).all())
                    self.assertTrue((deals['bids'].sum(2) <= 1).all())
                    if n == 3000:
                        self.assertTrue(all(900 < count < 1100 for count in torch.bincount(deals['start']).tolist()))
                        self.assertEqual(len(deals['hands'].flatten(1).unique(dim=0)), n)

    def test_stock(self):
        """ deal returns every deal of new_deals only once, mixed, and the tensors still belong together """
        def get_rows(deals):
            return torch.cat([torch.cat([value.reshape(len(value), -1).long() for value in part.values()], 1) for part in deals if len(part['start']) > 0])
        for device in DEVICES:
            for gametype, n in [('D', 1000), ('N', 200)]:
                generator = DealGenerator(gametype, device, seed=1, shuffles=256)
                created, new_deals = list(generator.stock), generator.new_deals
                generator.new_deals = lambda start: created.append(new_deals(start)) or created[-1] # pylint: disable=cell-var-from-loop
                returned = [generator.deal(i) for i in (n, 1, 0, n, n)]
                self.assertEqual(len(get_rows(returned).unique(dim=0)), 3 * n + 1)
                self.assertTrue(torch.equal(get_rows(returned + generator.stock).unique(dim=0), get_rows(created).unique(dim=0)))
                self.assertGreater(min(torch.bincount(returned[0]['start'][:n // 2], minlength=3).tolist()), n // 10)

    def test_seed(self):
        for device in DEVICES:
            generators = [DealGenerator('D', device, seed, shuffles=256) for seed in (1, 1, 2)]
            for n in (100, 500):
                first, same, other = [generator.deal(n) for generator in generators]
                self.assertTrue(all(torch.equal(first[key], same[key]) for key in first))
                self.assertFalse(torch.equal(first['hands'], other['hands']))

    def test_distribution(self):
        for gametype, n in [('D', 2000), ('G', 1200), ('N', 200)]:
            old_deals = deal_with_dealer(gametype, n, seed=1)
            for device in DEVICES:
                new_deals = {key: value.cpu() for key, value in DealGenerator(gametype, device, seed=1).deal(10 * n).items()}
                for name, value, old, new, difference in compare_distributions(gametype, old_deals, new_deals):
                    with self.subTest(device=device, gametype=gametype, name=name, value=value, old=old, new=new):
                        self.assertLess(abs(difference), 4.5)


if __name__ == '__main__':
    unittest.main()
