"""
Deals for the fast trainer: the bidding of skatzero/game/dealer.py for thousands of decks at once, on the CPU or the GPU.

The strength of the cards comes from lookup tables, which are created with the functions in skatzero/game/utils.py. All decisions
follow the methods of the dealer. test_deals.py gives the same decks and random numbers to both versions and compares the results.
"""
import itertools

import torch

from skatzero.evaluation.utils import swap_bids, swap_colors
from skatzero.game.dealer import Dealer
from skatzero.game.utils import calculate_bidding_value, card_ranks, card_suits, evaluate_hand_strength, evaluate_null_suit, init_32_deck

GRAND, NULL, NO_GAME = 4, 5, 6 # Games, 0-3 are the suits D, H, S, C


class DealGenerator:
    """
    deal(n) returns n deals before discarding, with the same distribution as the deals of the dealer. Player 0 is the soloplayer.
    shuffles: Number of decks at once. Higher values need fewer steps, but more memory.
    """
    def __init__(self, gametype, device='cpu', seed=None, shuffles=4096):
        self.gametype = gametype
        self.device = torch.device(device)
        self.shuffles = shuffles
        self.generator = torch.Generator(self.device)
        if seed is None:
            self.generator.seed()
        else:
            self.generator.manual_seed(seed)
        self.create_tables()
        self.stock = [self.new_deals(start) for start in range(3)] # Separate for every starting player

    def deal(self, n):
        """
        Dict of tensors as in vec_engine.py: hands (n, 3, 32), skat (n, 32), start (n), blind_hand (n), open_hand (n), bids (n, 3, 5), bid_jacks (n, 3), level (n).
        The starting player is drawn first, like in the dealer. All valid deals are used, the surplus is kept for the next call.
        """
        starts = torch.randint(3, (n,), generator=self.generator, device=self.device)
        deals = []
        for start, count in enumerate(torch.bincount(starts, minlength=3).tolist()):
            stock = self.stock[start]
            while len(stock['start']) < count:
                new_deals = self.new_deals(start)
                stock = {key: torch.cat((value, new_deals[key])) for key, value in stock.items()}
            deals.append({key: value[:count] for key, value in stock.items()})
            self.stock[start] = {key: value[count:] for key, value in stock.items()}
        order = torch.randperm(n, generator=self.generator, device=self.device)
        return {key: torch.cat([part[key] for part in deals])[order] for key in deals[0]}

    def new_deals(self, start):
        """ All valid deals of the next decks. Each of the three hands is player 0 once, with new random numbers for the bidding. """
        deck = self.rand(self.shuffles, 32).argsort(1)[:, self.rotations].flatten(0, 1)
        max_bids, is_hand, won = self.simulate_bidding(deck, start)
        rows = won.nonzero()[:, 0]
        deck, max_bids = deck[rows], max_bids[rows]
        game, blind_hand, open_hand = self.choose_game(deck, start, max_bids, is_hand[rows])
        rows = {'D': game < GRAND, 'G': game == GRAND, 'N': game == NULL}[self.gametype].nonzero()[:, 0]
        return self.create_deals(deck[rows], start, max_bids[rows], game[rows], blind_hand[rows], open_hand[rows])

    def rand(self, *shape):
        """ The bidding has one call for every place in the source of the dealer that uses a random number, in the same order """
        return torch.rand(shape, dtype=torch.float64, generator=self.generator, device=self.device)

    def noise(self, width, *shape):
        return 1 - width + 2 * width * self.rand(*shape)

    def simulate_bidding(self, deck, start):
        """ Dealer.set_bids and simulate_bidding. Returns max_bids (n, 3) and for player 0: is_hand (n), wins the bidding (n) """
        shape, opponent = (len(deck), 3), self.opponent
        cards = (1 << deck[:, :30]).reshape(-1, 3, 10).sum(2)
        suits, grand, factor = self.evaluate(cards, self.players == start)
        null = self.evaluate_null(cards)
        values, order = (suits * self.noise(0.1 + 0.1 * opponent[:, None], *shape, 4)).sort(dim=2, descending=True)
        best, second, third, _ = values.unbind(2)
        best_value, second_value = self.suit_values[order[..., 0]], self.suit_values[order[..., 1]]
        grand = grand * self.noise(0.2 + 0.1 * opponent, *shape)

        play_grand, grand_hand = self.rand(*shape) < grand - 6, self.rand(*shape) < grand - 8
        grand_bid = (factor + grand_hand) * 24

        suit_hand = (self.rand(*shape) > 4.0 - best / 3) & (factor <= 4)
        factor = factor + suit_hand
        play_suit = (self.rand(*shape) < best - 8) | (self.rand(*shape) < second - 7) | (self.rand(*shape) < third - 6.5)
        strong_second = ((self.rand(*shape) < second - 8) & (second_value > best_value) & (self.rand(*shape) < -3.5 + second / 2)
                         & ((self.rand(*shape) > 4.1 - second / 3) | ~suit_hand))
        weak_best = (self.rand(*shape) > best - 7.5) & (second_value < best_value) & (self.rand(*shape) < second - 7)
        use_second = strong_second | weak_best
        full_second, full_best = self.rand(*shape) < second / 2 - 3.5, self.rand(*shape) < best / 5 - 1.2
        suit_bid = torch.where(use_second, second_value, best_value) * torch.where(torch.where(use_second, full_second, full_best), factor, 2)
        bids = torch.where(play_suit, suit_bid, 0)

        play_null = null >= -55 - (10 + 20 * opponent) * self.rand(*shape)
        ouvert_hand = null >= -2 - 2.2 * self.rand(*shape)
        ouvert = null >= -25 - (5 + 10 * opponent) * self.rand(*shape)
        null_bid = torch.where(ouvert_hand, 59, torch.where(ouvert, torch.where(self.rand(*shape) < 0.15, 35, 46), 23))
        bids = torch.where(play_null, torch.maximum(bids, null_bid), bids)

        look = self.rand(*shape) < best - 7
        look_bid = torch.where(self.rand(*shape) > best - 7.25, 18, 2 * best_value)
        bids = torch.where(look, torch.maximum(bids, look_bid), bids)
        bids = torch.where(play_grand, grand_bid, bids)

        # The last player has to beat the lower bid of the others. The first player with the highest bid wins.
        first, second, last = bids.roll(-start, 1).unbind(1)
        lower_bid = torch.where(first > 0, torch.minimum(first, second), 18 * (second > 0))
        bids[:, start - 1] = torch.where(last > lower_bid, last, 0)
        is_earlier = [(player - start) % 3 < -start % 3 for player in (1, 2)]
        won = (bids[:, 0] > 0) & (bids[:, 0] >= bids[:, 1] + is_earlier[0]) & (bids[:, 0] >= bids[:, 2] + is_earlier[1])
        return bids, torch.where(play_grand, grand_hand, suit_hand)[:, 0], won

    def choose_game(self, deck, start, max_bids, is_hand):
        """ Dealer.decide_skat_or_hand and check_game_to_play_after_skat for player 0. Returns game, blind_hand and open_hand (n) """
        n, bid_to_beat = len(deck), max_bids[:, 1:].amax(1)
        cards = (1 << deck[:, :10]).sum(1)
        suits, grand, factor = self.evaluate(cards, start == 0)
        null = self.evaluate_null(cards)
        grand = grand * self.noise(0.2, n)
        grand_hand = (self.rand(n) < grand - 8) | ((factor == 2) & (bid_to_beat > 48))
        null_bid = self.bid_suits[0, max_bids[:, 0], 4]
        ouvert_hand = ((null >= -2 - 2.2 * self.rand(n)) | (bid_to_beat > 46)) & null_bid & ~grand_hand
        null_hand = ((null >= -25 - 5 * self.rand(n)) | (bid_to_beat > 23)) & null_bid & (self.rand(n) < 0.15)
        best, suit = (suits * self.noise(0.1, n, 4)).max(1)
        own_bid, hand_bid = factor * self.suit_values[suit], (factor + 1) * self.suit_values[suit]
        suit_hand = torch.where(own_bid < bid_to_beat, hand_bid > bid_to_beat, self.rand(n) < best / 2 - 5) & is_hand
        blind_hand = grand_hand | ouvert_hand | null_hand | suit_hand
        hand_game = torch.where(grand_hand, GRAND, torch.where(ouvert_hand | null_hand, NULL, suit))

        cards = 1 << torch.cat((deck[:, :10], deck[:, 30:]), 1)
        suits, grand, factor = self.evaluate(cards.sum(1), start == 0)
        values, grand = suits * self.noise(0.1, n, 4), grand * self.noise(0.2, n)
        good_grand = self.rand(n) < grand - 6.3 - (-0.2 if self.gametype == 'G' else 0.3)
        null = self.evaluate_null(self.druecken_null(cards))
        ouvert = (null >= -4 - 3 * self.rand(n)) & (bid_to_beat <= 46)
        play_null = (null >= -20 - 5 * self.rand(n)) & (bid_to_beat <= 23)
        play_suit = ((values > 5.5) | (self.rand(n, 4) < 0.01)) & (factor[:, None] * self.suit_values >= bid_to_beat[:, None])
        play_grand = (grand > 5.5) | (self.rand(n) < 0.01)
        game = torch.where(play_grand, GRAND, NO_GAME)
        game = torch.where(play_suit.any(1), torch.where(play_suit, values, -1).argmax(1), game)
        game = torch.where(ouvert | play_null, NULL, game)
        game = torch.where(good_grand, GRAND, game)
        return torch.where(blind_hand, hand_game, game), blind_hand, torch.where(blind_hand, ouvert_hand, ouvert & ~good_grand)

    def druecken_null(self, cards):
        """ cards: 12 cards as bits (n, 12). Returns the best 10 cards for Null, the first ones if there are several. """
        skat = cards[:, self.pairs].sum(2)
        hands = cards.sum(1, keepdim=True) - skat
        return hands.gather(1, self.evaluate_null(hands, skat).argmax(1, keepdim=True))[:, 0]

    def create_deals(self, deck, start, max_bids, game, blind_hand, open_hand):
        n = len(deck)
        trump = game if self.gametype == 'D' else torch.zeros_like(game) # Is swapped with diamonds
        bids = trump[:, None], max_bids
        bid_to_beat = max_bids[:, 1:].amax(1).clamp(min=18)
        place = torch.where((self.places < 3) | blind_hand[:, None], self.places, 0) # 0-2: Player, 3: Skat (only in hand games)
        cards = torch.zeros(n, 4 * 32, dtype=torch.bool, device=self.device)
        cards = cards.scatter_(1, place * 32 + self.swapped_cards[trump].gather(1, deck), True).view(n, 4, 32)
        return {'hands': cards[:, :3], 'skat': cards[:, 3], 'start': torch.full((n,), start, device=self.device), 'blind_hand': blind_hand,
                'open_hand': open_hand, 'bids': self.bid_suits[bids], 'bid_jacks': self.bid_jacks[bids], 'level': self.levels[game, bid_to_beat]}

    def evaluate(self, cards, forehand):
        """ evaluate_hand_strength without random numbers for the suits and Grand, calculate_bidding_value. cards: Hands with one bit per card """
        ranks = cards[..., None] >> self.shifts & 255
        jacks, ranks = ranks >> 7, ranks & 127
        trumps = jacks.sum(-1, keepdim=True) * 128 + ranks
        side_suits = self.side_strength[ranks]
        side_suits = side_suits.sum(-2, keepdim=True) - side_suits # Without the trump suit
        suits = self.trump_strength[trumps] + side_suits.gather(-1, self.trump_level[trumps][..., None])[..., 0]
        jacks = (jacks << self.jack_shifts).sum(-1)
        return suits, self.grand_strength[ranks].sum(-1) + self.grand_jacks[forehand * 16 + jacks], self.bidding_value[jacks]

    def evaluate_null(self, cards, skat=0):
        """ evaluate_null_strength with the same order of the additions, because the rounding decides between equal hands """
        strength = 0
        for shift in (0, 8, 16, 24):
            for weakness in self.null_weaknesses[(cards >> shift & 255) * 256 + (skat >> shift & 255)].unbind(-1):
                strength = strength + weakness
        return -strength

    @staticmethod
    def get_level(dealer, game, bid):
        dealer.game, dealer.max_bids = game, [0, bid, 0]
        return dealer.get_level()

    def create_tables(self):
        def tensor(values, dtype=torch.int64):
            return torch.tensor(values, dtype=dtype, device=self.device)
        def get_strength(cards):
            return evaluate_hand_strength(cards)['D']
        self.players, self.opponent = tensor([0, 1, 2]), tensor([0, 1, 1], torch.float64)
        self.shifts, self.jack_shifts = tensor([0, 8, 16, 24]), tensor([0, 1, 2, 3])
        self.places = tensor([i // 10 for i in range(32)])
        self.rotations = tensor([[(i + shift) % 30 for i in range(30)] + [30, 31] for shift in (0, 10, 20)])
        self.pairs = tensor(list(itertools.combinations(range(12), 2)))

        # Strength of the trump suit for the number of jacks, and of a side suit for the number of trumps (up to 4, 5, 6 or more)
        hands = [[rank for i, rank in enumerate(card_ranks) if bits >> i & 1] for bits in range(128)]
        jacks = [[suit + 'J' for i, suit in enumerate(card_suits) if bits >> i & 1] for bits in range(16)]
        trumps = ['D7', 'D8', 'D9', 'DQ', 'DK', 'DJ']
        self.trump_strength = tensor([get_strength(jacks[2 ** n - 1] + ['D' + rank for rank in ranks]) for n in range(5) for ranks in hands], torch.float64)
        self.trump_level = tensor([min(max(n + len(ranks), 4), 6) - 4 for n in range(5) for ranks in hands])
        self.side_strength = tensor([[get_strength(trumps[:n] + ['H' + rank for rank in ranks]) - get_strength(trumps[:n]) for n in (4, 5, 6)]
                                     for ranks in hands], torch.float64)
        self.grand_strength = tensor([evaluate_hand_strength(['D' + rank for rank in ranks], 'G')['G'] for ranks in hands], torch.float64)
        self.grand_jacks = tensor([evaluate_hand_strength(cards, 'G', forehand)['G'] for forehand in (False, True) for cards in jacks], torch.float64)
        self.bidding_value = tensor([calculate_bidding_value(cards) for cards in jacks])
        # Null: Up to 3 summands for the cards of a suit (8 bits) and the discarded cards of this suit (8 bits)
        weaknesses = [evaluate_null_suit(i >> 8, i & 255) if bin(i & 255).count('1') <= 2 else () for i in range(256 * 256)]
        self.null_weaknesses = tensor([(*summands, 0, 0, 0)[:3] for summands in weaknesses], torch.float64)

        dealer = Dealer(None)
        self.suit_values = tensor(dealer.suit_values)
        bid_suits, bid_jacks = [], []
        for suit in card_suits:
            for bid in range(6 * 24 + 1):
                dealer.reset_bids()
                dealer.max_bids[0] = bid
                dealer.parse_and_set_bid(0)
                bid_suits.append(list(swap_bids(dealer.bids[0], 'D', suit).values()))
                bid_jacks.append(dealer.bid_jacks[0])
        self.bid_suits, self.bid_jacks = tensor(bid_suits, torch.bool).view(4, -1, 5), tensor(bid_jacks).view(4, -1)
        self.levels = tensor([[self.get_level(dealer, game, bid) for bid in range(6 * 24 + 1)] for game in card_suits + ['G', 'N']])
        deck = init_32_deck()
        self.swapped_cards = tensor([[deck.index(card) for card in swap_colors(deck, 'D', suit)] for suit in card_suits])
