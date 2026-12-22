"""
Endgame search for suit games and Grand, used as a tie-breaker for the neural network.

The network is trained on won/lost games, so cards that don't change the outcome get almost the same value and noise
decides between them. For the last cards we deal the hidden cards several times (respecting known voids), solve every
deal completely and pick the best of the cards the network considers (almost) equal.

The search must not decide alone: The network knows more about the hidden cards (bidding, previous plays) than a random
deal. Without the preselection by the network the opponents play worse than without a search.
"""
import random

from skatzero.env.feature_transformations import get_effective_suit
from skatzero.game.utils import card_rank_as_number, card_suit_as_number, get_points

MAX_CARDS = 4 # Search starts when the player has at most this many cards
NUM_DEALS = 60
MARGIN_SOLOPLAYER = 3 # Cards within this distance to the best network value are candidates
MARGIN_OPPONENT = 0.75 # Rewards of the opponents are divided by 4


def _get_strength(card, trump):
    """ Strength inside of the effective suit. """
    if card[1] == 'J':
        return 100 + card_suit_as_number[card[0]]
    return card_rank_as_number[card[1]]


def get_trick_winner(trick, trump):
    """ trick: list of (player_id, card). Only for suit games and Grand. """
    best = trick[0]
    for play in trick[1:]:
        suit = get_effective_suit(play[1], trump)
        best_suit = get_effective_suit(best[1], trump)
        if suit == best_suit:
            if _get_strength(play[1], trump) > _get_strength(best[1], trump):
                best = play
        elif suit == 'trump':
            best = play
    return best[0]


def get_voids(trace, trump):
    """ Suits every player can't have anymore. """
    voids = [set(), set(), set()]
    for i in range(0, len(trace), 3):
        suit = get_effective_suit(trace[i][1], trump)
        for player, card in trace[i+1:i+3]:
            if get_effective_suit(card, trump) != suit:
                voids[player].add(suit)
    return voids


class DealSolver:
    """ Solves a deal with open cards. Value from the view of the soloplayer: reward of the game + a bit for every point. """

    def __init__(self, trump, blind_hand):
        self.trump = trump
        self.base_value = 24 if trump == 'J' else 10
        self.blind_hand = int(blind_hand)
        self.cache = {}

    def get_final_value(self, solo_points, solo_has_trick, opponent_has_trick):
        # Same values as in Game.compute_rewards
        if not opponent_has_trick:
            reward = (4 + self.blind_hand) * self.base_value + 50
        elif solo_points >= 90:
            reward = (3 + self.blind_hand) * self.base_value + 50
        elif solo_points > 60:
            reward = (2 + self.blind_hand) * self.base_value + 50
        else:
            level = 4 if not solo_has_trick else 3 if solo_points <= 30 else 2
            reward = -(level + self.blind_hand) * 2 * self.base_value - 90
        return reward + solo_points / 30

    def solve(self, hands, trick, player, solo_points, solo_has_trick, opponent_has_trick):
        """ hands: tuple of 3 tuples with cards, trick: tuple of (player_id, card), player: next to play """
        if not trick:
            if not hands[player]:
                return self.get_final_value(solo_points, solo_has_trick, opponent_has_trick)
            key = (hands, player, solo_points, solo_has_trick, opponent_has_trick)
            if key in self.cache:
                return self.cache[key]

        cards = hands[player]
        if trick:
            suit = get_effective_suit(trick[0][1], self.trump)
            cards = [card for card in cards if get_effective_suit(card, self.trump) == suit] or cards
        values = [self.play(hands, trick, player, card, solo_points, solo_has_trick, opponent_has_trick) for card in cards]
        value = max(values) if player == 0 else min(values)

        if not trick:
            self.cache[key] = value
        return value

    def play(self, hands, trick, player, card, solo_points, solo_has_trick, opponent_has_trick):
        hands = tuple(tuple(c for c in hand if c != card) if i == player else hand for i, hand in enumerate(hands))
        trick = trick + ((player, card),)
        if len(trick) < 3:
            return self.solve(hands, trick, (player + 1) % 3, solo_points, solo_has_trick, opponent_has_trick)
        winner = get_trick_winner(trick, self.trump)
        if winner == 0:
            return self.solve(hands, (), 0, solo_points + sum(get_points(c) for _, c in trick), True, opponent_has_trick)
        return self.solve(hands, (), winner, solo_points, solo_has_trick, True)


def deal_hidden_cards(hidden_cards, sizes, voids, trump, rng, max_tries=50):
    """
    Deals the hidden cards to the players (index 0-2) and the skat (index 3).
    Returns None if no deal is possible with the known voids.
    """
    for _ in range(max_tries):
        hands = [[], [], [], []]
        cards = hidden_cards.copy()
        rng.shuffle(cards)
        # Cards that fit to fewer players first
        cards.sort(key=lambda card: sum(sizes[p] > 0 and get_effective_suit(card, trump) not in voids[p] for p in range(3)))
        for card in cards:
            suit = get_effective_suit(card, trump)
            free = [0 if p < 3 and suit in voids[p] else sizes[p] - len(hands[p]) for p in range(4)]
            if sum(free) == 0:
                break
            hands[rng.choices(range(4), weights=free)[0]].append(card)
        else:
            return hands
    return None


def search_endgame(raw_state, values, num_deals=NUM_DEALS):
    """
    raw_state: state as used for the feature transformation (trump of suit games is always D)
    values: dict of the network values for all legal cards
    Returns a dict with the search values of the candidates (higher is better for the player), or None if there is nothing to decide.
    """
    player = raw_state['self']
    trump = raw_state['trump']
    if trump is None or len(raw_state['current_hand']) > MAX_CARDS:
        return None

    margin = MARGIN_SOLOPLAYER if player == 0 else MARGIN_OPPONENT
    best_value = max(values.values())
    candidates = [card for card, value in values.items() if value >= best_value - margin]
    if len(candidates) < 2:
        return None

    own_size = len(raw_state['current_hand'])
    already_played = [p for p, _ in raw_state['trick']]
    sizes = [0 if p == player else own_size - (p in already_played) for p in range(3)]
    hidden_cards = list(raw_state['others_hand'])
    sizes.append(len(hidden_cards) - sum(sizes)) # Skat, if it is unknown
    known_solo_cards = []
    if player != 0 and raw_state.get('open_hand') and raw_state.get('soloplayer_open_cards'): # Ouvert
        known_solo_cards = [card for card in raw_state['soloplayer_open_cards'] if card in hidden_cards]
        hidden_cards = [card for card in hidden_cards if card not in known_solo_cards]
        sizes[0] -= len(known_solo_cards)
    if min(sizes) < 0:
        return None

    winners = [get_trick_winner(raw_state['trace'][i:i+3], trump) for i in range(0, len(raw_state['trace']) - 2, 3)]
    voids = get_voids(raw_state['trace'], trump)
    rng = random.Random(len(raw_state['trace'])) # Same position -> same result

    deals = {}
    for _ in range(num_deals):
        hands = deal_hidden_cards(hidden_cards, sizes, voids, trump, rng)
        if hands is None:
            return None
        hands[0] += known_solo_cards
        hands[player] = raw_state['current_hand']
        deal = (tuple(tuple(sorted(hand)) for hand in hands[:3]), sum(get_points(card) for card in hands[3]))
        deals[deal] = deals.get(deal, 0) + 1

    result = dict.fromkeys(candidates, 0)
    for (hands, skat_points), count in deals.items():
        solver = DealSolver(trump, raw_state['blind_hand'])
        for card in candidates:
            result[card] += count * solver.play(hands, tuple(raw_state['trick']), player, card, raw_state['points'][0] + skat_points,
                                                0 in winners, any(winner != 0 for winner in winners))
    sign = 1 if player == 0 else -1
    return {card: sign * value / num_deals for card, value in result.items()}
