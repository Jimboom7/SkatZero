"""
Engine for suit games (D) and Grand (G) that plays many games at once on the GPU or CPU. Every tensor has one row per game.

Same rules, features and rewards as SkatEnv and VecGames, bit by bit (skatzero/test/unit/test_fast_engine.py). Null is not included yet.
Cards: suit (D, H, S, C) * 8 + rank (7, 8, 9, Q, K, T, A, J), trump of suit games is always D. Player 0 is the soloplayer.
"""
import torch

from skatzero.game.utils import card_point_value, card_ranks

TRUMP = 4 # Effective suits: 0-3 and trump
JACK, ACE = card_ranks.index('J'), card_ranks.index('A')


def one_hot(numbers, size):
    """ All False if the number is not in the range """
    return numbers[:, None] == torch.arange(size, device=numbers.device)

def encode_cards(encoding, rows, cards):
    """ Index of the cards for the network: The suits are sorted for every state, the jacks have fixed rows. """
    suits, ranks = cards // 8, cards % 8
    return torch.where(ranks == JACK, 3 - suits, encoding[rows, suits]) * 8 + ranks


class Games:
    """
    Many games in the same step. deals: dict of tensors before discarding (the soloplayer has 12 cards, except in hand games) or after it,
    they are not changed: hands (n, 3, 32), skat (n, 32), blind_hand (n) and bids (n, 3, 5) as bool, start (n) and bid_jacks (n, 3) as int64.
    level (n, int64) is only needed for the inputs of the new networks (inputs.py).
    """
    def __init__(self, gametype, deals):
        if gametype not in ('D', 'G'):
            raise ValueError('Only suit games (D) and Grand (G)')
        self.gametype = gametype
        self.hands, self.skat, self.start, self.blind_hand, self.bids, self.bid_jacks = (
            deals[key].clone() for key in ('hands', 'skat', 'start', 'blind_hand', 'bids', 'bid_jacks'))
        self.level = deals.get('level')
        self.device = self.hands.device
        n = self.n = len(self.hands)
        self.rows = torch.arange(n, device=self.device)

        self.player = self.start
        self.step_nr = 0 # Cards played so far
        self.played = torch.zeros_like(self.hands)
        self.voids = torch.zeros((n, 3, 5), dtype=torch.bool, device=self.device)
        self.last_cards = torch.full((n, 3), 32, device=self.device) # 32: none
        self.trace_cards = torch.zeros((n, 30), dtype=torch.int64, device=self.device)
        self.trace_players = torch.zeros((n, 30), dtype=torch.int64, device=self.device)
        self.solo_points = torch.zeros(n, dtype=torch.int64, device=self.device) # Without the skat
        self.opponent_points = torch.zeros(n, dtype=torch.int64, device=self.device)
        self.solo_has_trick = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.opponent_has_trick = torch.zeros(n, dtype=torch.bool, device=self.device)

        cards = torch.arange(32, device=self.device)
        suits, ranks = cards // 8, cards % 8
        self.is_jack = ranks == JACK
        self.points = torch.tensor([card_point_value[rank] for rank in card_ranks] * 4, device=self.device)
        self.suit = torch.where(self.is_jack | ((suits == 0) & (gametype == 'D')), TRUMP, suits)
        self.strength = ranks + 50 * (self.suit == TRUMP) + self.is_jack * (50 + suits)

    def discard(self, idx, cards):
        """ The soloplayers of the games idx put cards (n, 2) into the skat """
        self.hands[idx, 0] = self.hands[idx, 0].scatter(1, cards, False)
        self.skat[idx] = self.skat[idx].scatter(1, cards, True)

    def legal_cards(self):
        hand = self.hands[self.rows, self.player]
        if self.step_nr % 3 == 0:
            return hand
        follow = hand & (self.suit == self.lead_suit[:, None])
        return torch.where(follow.any(1, keepdim=True), follow, hand)

    def step(self, cards):
        """ Every game: the current player plays a card """
        suit, points = self.suit[cards], self.points[cards]
        self.hands[self.rows, self.player, cards] = False
        self.played[self.rows, self.player, cards] = True
        self.last_cards[self.rows, self.player] = cards
        self.trace_cards[:, self.step_nr] = cards
        self.trace_players[:, self.step_nr] = self.player
        if self.step_nr % 3 == 0:
            self.lead_suit = suit
            self.best = self.strength[cards]
            self.winner = self.player
            self.trick_points = points
        else:
            follows = suit == self.lead_suit
            self.voids[self.rows, self.player, self.lead_suit] |= ~follows
            value = torch.where(follows | (suit == TRUMP), self.strength[cards], -1)
            self.winner = torch.where(value > self.best, self.player, self.winner)
            self.best = torch.maximum(self.best, value)
            self.trick_points = self.trick_points + points
        self.step_nr += 1
        if self.step_nr % 3 == 0:
            solo = self.winner == 0
            self.solo_points += self.trick_points * solo
            self.opponent_points += self.trick_points * ~solo
            self.solo_has_trick |= solo
            self.opponent_has_trick |= ~solo
            self.player = self.winner
        else:
            self.player = (self.player + 1) % 3

    def rewards(self, is_training):
        """ Reward of the soloplayer as in Game.compute_rewards, float64. Every opponent gets the negative reward / 4. """
        points = self.solo_points + (self.skat * self.points).sum(1)
        level = torch.where(points <= 30, 3, 2)
        level = torch.where(self.solo_has_trick, level, 4)
        level = torch.where(points > 60, torch.where(points >= 90, 3, 2), level)
        level = torch.where(self.opponent_has_trick, level, 4) + self.blind_hand
        value = level * (24 if self.gametype == 'G' else 10)
        rewards = torch.where((points > 60) | ~self.opponent_has_trick, value + 50, -2 * value - 90).double()
        return rewards + (points - 60).double() / 30 if is_training else rewards

    def sort_suits(self, idx, player, own, others, is_unique):
        """
        Suits (n, 4) in the order of the network: sorted by the number of cards (without jacks), see get_card_encoding.
        Suits with the same value stay in the order D, H, S, C. is_unique: Then everything the player knows about them decides (own cards, other
        cards, played cards, voids, bids), so it does not matter which one of two suits is hearts and which one is spades.
        """
        def count(cards):
            return (cards & ~self.is_jack).reshape(-1, 4, 8).sum(2)
        value = 100 * count(own) - 10 * count(others) + own.reshape(-1, 4, 8)[:, :, ACE]
        if self.gametype == 'D':
            value[:, 0] = 10000
        if is_unique:
            a, b = (1, 2) if player == 0 else (0, 3 - player) # Opponents: first the soloplayer
            known_bids = (a, b) if player == 0 else (b,)
            cards = torch.stack((own, others, *(self.played[idx, p] for p in (player, a, b))), 2).reshape(-1, 4, 8, 5)[:, :, :JACK].transpose(2, 3).flatten(2)
            details = torch.cat((cards, *(self.voids[idx, p, :4, None] for p in (a, b)), *(self.bids[idx, p, :4, None] for p in known_bids)), 2)
            value = (value << details.shape[2]) + (details << torch.arange(details.shape[2], device=self.device).flip(0)).sum(2)
        return (value * 4 - torch.arange(4, device=self.device)).argsort(1, descending=True) # Same value: D, H, S, C

    def features(self, idx, player, discard=False, unique_suits=False):
        """
        Input of the network for the games idx, in all of them it is the turn of player (discard: of the soloplayer before the first card).
        Returns obs (n, 555 or 573), history (n, 10, 105) and the encoding (n, 4) for encode_cards. Layout: feature_transformations.py
        unique_suits: see sort_suits, not for the old networks
        """
        n, step_nr, in_trick = len(idx), self.step_nr, self.step_nr % 3
        is_solo, blind_hand = player == 0, self.blind_hand[idx, None]
        hands, skat, played, voids, last_cards = self.hands[idx], self.skat[idx], self.played[idx], self.voids[idx], self.last_cards[idx]
        trace_cards = self.trace_cards[idx, :step_nr]
        own = hands[:, player]
        others = hands[:, (player + 1) % 3] | hands[:, (player + 2) % 3] | (skat & blind_hand if is_solo else skat)

        order = self.sort_suits(idx, player, own, others, unique_suits)
        encoding = order.argsort(1) # Position of every suit

        def encode(planes): # (n, k, 32)
            planes = planes.reshape(n, planes.shape[1], 4, 8)
            result = planes.gather(2, order[:, None, :, None].expand(-1, planes.shape[1], -1, 8))
            result[..., JACK] = planes[..., JACK].flip(2) # C, S, H, D
            return result.flatten(2)

        def missing_cards(p):
            planes = voids[:, p, :4, None].repeat(1, 1, 8)
            planes[:, :, JACK] = voids[:, p, TRUMP, None]
            if self.gametype == 'D':
                planes[:, 0] = voids[:, p, TRUMP, None]
            return planes.flatten(1)

        def bid(p):
            suits = self.bids[idx, p]
            return torch.cat((suits.gather(1, order), suits[:, 4:]), 1)

        def bid_jacks(p):
            return one_hot(self.bid_jacks[idx, p], 5)

        nothing = torch.zeros((n, 32), dtype=torch.bool, device=self.device)
        trick1 = one_hot(trace_cards[:, step_nr - in_trick], 32) if in_trick >= 1 else nothing
        trick2 = one_hot(trace_cards[:, step_nr - 1], 32) if in_trick == 2 else nothing
        solo_points, opponent_points = self.solo_points[idx], one_hot(self.opponent_points[idx], 121)
        if is_solo: # Knows the skat, except in hand games
            skat = skat & ~blind_hand
            solo_points = one_hot(solo_points + (skat * self.points).sum(1), 121)
            position = one_hot(self.start[idx], 3) & discard
            planes = (own, others, trick1, trick2, skat, missing_cards(1), played[:, 1], missing_cards(2), played[:, 2])
            rest = (solo_points, opponent_points, torch.full_like(blind_hand, discard), position,
                    bid(1), bid(2), bid_jacks(1), bid_jacks(2), blind_hand)
        else:
            mate = 3 - player
            planes = (own, others, trick1, trick2, missing_cards(0), played[:, 0], missing_cards(mate), played[:, mate],
                      one_hot(last_cards[:, 0], 32), one_hot(last_cards[:, mate], 32))
            rest = (opponent_points, one_hot(solo_points, 121), bid(mate), bid_jacks(mate), blind_hand)
        obs = torch.cat((encode(torch.stack(planes, 1)).flatten(1),) + rest, 1)

        # Tricks are aligned to the end. In the current trick the players without a card are already marked.
        history = torch.zeros((n, 30, 35), dtype=torch.bool, device=self.device)
        if step_nr > 0:
            start = 30 - (step_nr + 2) // 3 * 3
            history[:, start:start+step_nr, :3] = self.trace_players[idx, :step_nr, None] == torch.arange(3, device=self.device)
            history[:, start:start+step_nr, 3:] = encode(trace_cards[:, :, None] == torch.arange(32, device=self.device))
            for i in range(-step_nr % 3):
                history[:, start+step_nr+i, (player + i) % 3] = True
        return obs, history.reshape(n, 10, 105), encoding
