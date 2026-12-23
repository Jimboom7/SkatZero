"""
Vectorized engine for suit games (D) and Grand (G): plays many games at once with numpy. Prototype for docs/VERBESSERUNGSPLAN.md.

Gives exactly the same legal cards, features and results as SkatEnv (see `check`). Null, bidding and discarding are not included,
the deals come from the existing dealer. The networks are ONNX files: a folder or a git commit (git:64dd1e3). Needs onnxruntime.

    python -m skatzero.evaluation.vec_engine check D
    python -m skatzero.evaluation.vec_engine speed D
    python -m skatzero.evaluation.vec_engine duel D models/onnx git:64dd1e3 --deals 2000
    python -m skatzero.evaluation.vec_engine coach D --deals 200
"""
import argparse
import subprocess
import time

import numpy as np

from skatzero.env.feature_transformations import convert_card_to_action_id, get_card_encoding
from skatzero.env.skat import SkatEnv
from skatzero.game.utils import card_point_value, card_ranks, card_suits

CARDS = [suit + rank for suit in card_suits for rank in card_ranks] # Index: suit (D, H, S, C) * 8 + rank (7, 8, 9, Q, K, T, A, J)
CARD_ID = {card: i for i, card in enumerate(CARDS)}
SUIT = np.arange(32) // 8
RANK = np.arange(32) % 8
IS_JACK = RANK == 7
POINTS = np.array([card_point_value[card[1]] for card in CARDS])
TRUMP = 4 # Effective suits: 0-3 and trump
MODEL_FOLDER = 'models/onnx'


def one_hot(numbers, size):
    return np.arange(size)[None] == numbers[:, None]

def to_mask(cards):
    return np.isin(np.arange(32), [CARD_ID[card] for card in cards])


class VecGames:
    """
    Many games in the same step of the card play. deals: dict of arrays with the first dimension n:
    hands (n, 3, 32), skat (n, 32), start (n), blind_hand (n), bids (n, 3, 5), bid_jacks (n, 3). Player 0 is the soloplayer.
    """
    def __init__(self, gametype, deals):
        self.gametype = gametype
        self.hands = deals['hands'].copy()
        self.skat = deals['skat']
        self.blind_hand = deals['blind_hand']
        self.bids = deals['bids']
        self.bid_jacks = deals['bid_jacks']
        self.player = deals['start'].copy()
        n = self.n = len(self.hands)
        self.rows = np.arange(n)
        self.step_nr = 0
        self.played = np.zeros((n, 3, 32), bool)
        self.voids = np.zeros((n, 3, 5), bool)
        self.trace_cards = np.zeros((n, 30), int)
        self.trace_players = np.zeros((n, 30), int)
        self.solo_points = np.zeros(n, int) # Without the skat
        self.opponent_points = np.zeros(n, int)
        self.solo_has_trick = np.zeros(n, bool)
        self.opponent_has_trick = np.zeros(n, bool)
        self.skat_points = (self.skat * POINTS).sum(1)
        self.suit = np.where(IS_JACK | ((SUIT == 0) & (gametype == 'D')), TRUMP, SUIT)
        self.strength = np.where(IS_JACK, 100 + SUIT, np.where(self.suit == TRUMP, 50 + RANK, RANK))

    def legal_cards(self):
        hand = self.hands[self.rows, self.player]
        if self.step_nr % 3 == 0:
            return hand
        follow = hand & (self.suit[None] == self.lead_suit[:, None])
        return np.where(follow.any(1)[:, None], follow, hand)

    def step(self, cards):
        suit = self.suit[cards]
        self.hands[self.rows, self.player, cards] = False
        self.played[self.rows, self.player, cards] = True
        self.trace_cards[:, self.step_nr] = cards
        self.trace_players[:, self.step_nr] = self.player
        if self.step_nr % 3 == 0:
            self.lead_suit = suit
            self.best = self.strength[cards]
            self.winner = self.player.copy()
            self.trick_points = POINTS[cards]
        else:
            missing = suit != self.lead_suit
            self.voids[self.rows[missing], self.player[missing], self.lead_suit[missing]] = True
            value = np.where((suit == self.lead_suit) | (suit == TRUMP), self.strength[cards], -1)
            self.winner = np.where(value > self.best, self.player, self.winner)
            self.best = np.maximum(self.best, value)
            self.trick_points = self.trick_points + POINTS[cards]
        self.step_nr += 1
        if self.step_nr % 3 == 0:
            solo = self.winner == 0
            self.solo_points += np.where(solo, self.trick_points, 0)
            self.opponent_points += np.where(solo, 0, self.trick_points)
            self.solo_has_trick |= solo
            self.opponent_has_trick |= ~solo
            self.player = self.winner.copy()
        else:
            self.player = (self.player + 1) % 3

    def rewards(self):
        """ Reward of the soloplayer as in Game.compute_rewards(is_training=False). """
        base, blind_hand, points = 24 if self.gametype == 'G' else 10, self.blind_hand.astype(int), self.solo_points + self.skat_points
        level = np.select([~self.opponent_has_trick, points >= 90, points > 60, ~self.solo_has_trick, points <= 30], [4, 3, 2, -4, -3], -2)
        return np.where(level > 0, (level + blind_hand) * base + 50, (level - blind_hand) * 2 * base - 90)

    def features(self, idx, player):
        """ Features of the games idx, in all of them it is the turn of player. Same layout as feature_transformations.py. """
        n, step_nr, in_trick = len(idx), self.step_nr, self.step_nr % 3
        is_solo, blind_hand = player == 0, self.blind_hand[idx]
        own = self.hands[idx, player]
        others = self.hands[idx, (player + 1) % 3] | self.hands[idx, (player + 2) % 3] | (self.skat[idx] & (blind_hand[:, None] | (not is_solo)))

        # Suit encoding (get_card_encoding): order[i] = suit at position i, encoding[suit] = position
        def count(cards):
            return (cards & ~IS_JACK).reshape(n, 4, 8).sum(2)
        value = 100 * count(own) - 10 * count(others) + own[:, RANK == 6]
        if self.gametype == 'D':
            value[:, 0] = 10000
        order = np.argsort(-value, axis=1, kind='stable')
        encoding = np.argsort(order, axis=1)

        def encode(planes): # (n, k, 32) in card order -> encoded suits, jacks have a fixed order
            planes = planes.reshape(n, -1, 4, 8)
            result = np.take_along_axis(planes, order[:, None, :, None], 2)
            result[..., 7] = planes[:, :, ::-1, 7]
            return result.reshape(n, -1, 32)

        def missing_cards(p):
            voids, planes = self.voids[idx, p], np.zeros((n, 4, 8), bool)
            planes[:, :, :7] = voids[:, :4, None]
            planes[:, :, 7] = voids[:, TRUMP, None]
            if self.gametype == 'D':
                planes[:, 0, :7] = voids[:, TRUMP, None]
            return planes.reshape(n, 32)

        def last_card(p):
            if step_nr == 0:
                return np.zeros((n, 32), bool)
            by_player = self.trace_players[idx, :step_nr] == p
            last = step_nr - 1 - np.argmax(by_player[:, ::-1], 1)
            return one_hot(self.trace_cards[idx, last], 32) & by_player.any(1)[:, None]

        def bid(p):
            return np.concatenate((np.take_along_axis(self.bids[idx, p, :4], order, 1), self.bids[idx, p, 4:]), 1)

        def jacks(p):
            return one_hot(self.bid_jacks[idx, p], 5)

        empty = np.zeros((n, 32), bool)
        trick1 = one_hot(self.trace_cards[idx, step_nr - in_trick], 32) if in_trick >= 1 else empty
        trick2 = one_hot(self.trace_cards[idx, step_nr - 1], 32) if in_trick == 2 else empty
        solo_points = one_hot(self.solo_points[idx] + (self.skat_points[idx] * ~blind_hand if is_solo else 0), 121)
        opponent_points = one_hot(self.opponent_points[idx], 121)
        if is_solo:
            planes = (own, others, trick1, trick2, self.skat[idx] & ~blind_hand[:, None],
                      missing_cards(1), self.played[idx, 1], missing_cards(2), self.played[idx, 2])
            rest = (solo_points, opponent_points, np.zeros((n, 4), bool), bid(1), bid(2), jacks(1), jacks(2), blind_hand[:, None]) # Zeros: discard features
        else:
            mate = 3 - player
            planes = (own, others, trick1, trick2, missing_cards(0), self.played[idx, 0],
                      missing_cards(mate), self.played[idx, mate], last_card(0), last_card(mate))
            rest = (opponent_points, solo_points, bid(mate), jacks(mate), blind_hand[:, None])
        obs = np.concatenate((encode(np.stack(planes, 1)).reshape(n, -1),) + rest, 1)

        history = np.zeros((n, 30, 35), bool) # Tricks are aligned to the end, players without a card are already marked in the current trick
        if step_nr > 0:
            start = 30 - (step_nr + 2) // 3 * 3
            history[:, start:start+step_nr, :3] = self.trace_players[idx, :step_nr, None] == np.arange(3)
            history[:, start:start+step_nr, 3:] = encode(self.trace_cards[idx, :step_nr, None] == np.arange(32))
            for i in range(-step_nr % 3):
                history[:, start+step_nr+i, (player + i) % 3] = True
        return obs, history.reshape(n, 10, 105), encoding

    def values(self, nets, player, idx, legal):
        """ Network values (n, 32) of all legal cards, -1e9 for the others """
        obs, history, encoding = self.features(idx, player)
        rows, cards = np.nonzero(legal[idx])
        positions = np.where(IS_JACK[cards], (3 - SUIT[cards]) * 8 + 7, encoding[rows, SUIT[cards]] * 8 + RANK[cards])
        result = np.full((len(idx), 32), -1e9, np.float32)
        result[rows, cards] = run_net(nets[player], obs[rows], history[rows], one_hot(positions, 32))
        return result

    def play(self, nets, choose=None):
        """ Plays all games to the end. choose(values, player, idx) returns the cards, default: best card """
        while self.step_nr < 30:
            legal = self.legal_cards()
            cards = np.argmax(legal, 1)
            for player in range(3):
                idx = np.nonzero((self.player == player) & (legal.sum(1) > 1))[0] # Forced cards need no network
                if len(idx):
                    values = self.values(nets, player, idx, legal)
                    cards[idx] = np.argmax(values, 1) if choose is None else choose(values, player, idx)
            self.step(cards)
        return self.rewards()


def load_nets(source, gametype):
    import onnxruntime # Only needed for the networks

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    nets = []
    for player in range(3):
        name = f'{gametype}_{player}.onnx'
        model = f'{source}/{name}'
        if source.startswith('git:'):
            model = subprocess.run(['git', 'show', f'{source[4:]}:{MODEL_FOLDER}/{name}'], capture_output=True, check=True).stdout
        nets.append(onnxruntime.InferenceSession(model, options, providers=['CPUExecutionProvider']))
    return nets

def run_net(net, obs, history, actions, batch_size=1024):
    if net.get_inputs()[0].shape[1] == 551: # Models before September 2024 don't have the 4 discard features
        obs = np.delete(obs, slice(530, 534), 1)
    values = [net.run(None, {name: x[i:i+batch_size].astype(np.float32) for name, x in (('obs', obs), ('history', history), ('actions', actions))})[0]
              for i in range(0, len(obs), batch_size)]
    return np.concatenate(values)

def choose_action(net, state):
    """ Index of the best action for a state of SkatEnv """
    actions = np.array(list(state['legal_actions'].values()))
    if len(actions) == 1:
        return 0
    n = len(actions)
    return int(np.argmax(run_net(net, np.repeat(state['obs'][None], n, 0), np.repeat(state['history'][None], n, 0), actions)))

def generate_deals(gametype, n, seed, choose_discard, play=None):
    """ Deals from the training dealer after discarding. play(env, state, player) can play the game with SkatEnv, its results are returned too. """
    env = SkatEnv(seed=seed, gametype=gametype)
    deals = {key: [] for key in ('hands', 'skat', 'start', 'blind_hand', 'bids', 'bid_jacks')}
    results = []
    for _ in range(n):
        state, player = env.reset()
        game = env.game
        if not game.round.blind_hand:
            game.state = game.get_state(0)
            discard_state = env.extract_state(game.state)
            state = env.extract_state(game.druecken(discard_state['raw_legal_actions'][choose_discard(discard_state)]))
        dealer = game.round.dealer
        deals['hands'].append([to_mask(p.current_hand) for p in game.players])
        deals['skat'].append(to_mask(dealer.skat))
        deals['start'].append(player)
        deals['blind_hand'].append(bool(game.round.blind_hand))
        deals['bids'].append([[bid[suit] == 1 for suit in 'DHSCN'] for bid in dealer.bids])
        deals['bid_jacks'].append(dealer.bid_jacks)
        if play is not None:
            results.append(play(env, state, player))
    return {key: np.array(value) for key, value in deals.items()}, results


def check(gametype, n, seed):
    """ Random games: compares player, legal cards, features and result of every step with SkatEnv """
    rng = np.random.default_rng(seed)

    def play(env, state, player):
        steps = []
        while not env.is_over():
            cards = state['raw_legal_actions']
            card = cards[rng.integers(len(cards))]
            steps.append((player, to_mask(cards), state['obs'], state['history'], CARD_ID[card]))
            state, player = env.step(convert_card_to_action_id(card, get_card_encoding(env.game.state)))
        return steps, env.get_rewards(False)[0]

    deals, results = generate_deals(gametype, n, seed, lambda state: rng.integers(len(state['legal_actions'])), play)
    games = VecGames(gametype, deals)
    errors = {'player': 0, 'legal cards': 0, 'features': 0, 'history': 0, 'result': 0}
    for step_nr in range(30):
        steps = [steps[step_nr] for steps, _ in results]
        players = np.array([step[0] for step in steps])
        errors['player'] += int((players != games.player).sum())
        errors['legal cards'] += int((games.legal_cards() != np.array([step[1] for step in steps])).any(1).sum())
        for player in range(3):
            idx = np.nonzero(players == player)[0]
            if len(idx):
                obs, history, _ = games.features(idx, player)
                errors['features'] += int((obs != np.array([steps[i][2] for i in idx])).any(1).sum())
                errors['history'] += int((history != np.array([steps[i][3] for i in idx])).any((1, 2)).sum())
        games.step(np.array([step[4] for step in steps]))
    errors['result'] = int((games.rewards() != np.array([reward for _, reward in results])).sum())
    print(f'{gametype}: {n} games, {n * 30} steps, differences to SkatEnv: {errors}')
    return not any(errors.values())

def speed(gametype, seed):
    """ Only card play, without dealing and discarding. One CPU core. """
    nets = load_nets(MODEL_FOLDER, gametype)
    seconds = []

    def play(env, state, player):
        start = time.perf_counter()
        while not env.is_over():
            state, player = env.step(list(state['legal_actions'])[choose_action(nets[player], state)])
        seconds.append(time.perf_counter() - start)
        return env.get_rewards(False)[0]

    deals, results = generate_deals(gametype, 200, seed, lambda state: choose_action(nets[0], state), play)
    many = {key: np.repeat(value, 5, 0) for key, value in deals.items()}
    start = time.perf_counter()
    rewards = VecGames(gametype, many).play(nets)
    vectorized = time.perf_counter() - start
    print(f'{gametype}: same results: {np.mean(rewards == np.repeat(results, 5)) * 100:.1f}% '
          f'| SkatEnv + networks {len(seconds) / sum(seconds):.0f} games/s | vectorized + networks {len(rewards) / vectorized:.0f} games/s')

    rng = np.random.default_rng(seed)
    many = {key: np.repeat(value, 20, 0) for key, value in deals.items()}
    for with_features in (False, True):
        games = VecGames(gametype, many)
        start = time.perf_counter()
        while games.step_nr < 30:
            legal = games.legal_cards()
            if with_features:
                for player in range(3):
                    games.features(np.nonzero(games.player == player)[0], player)
            games.step(np.argmax(np.where(legal, rng.random(legal.shape), -1), 1))
        print(f'   {"rules + features" if with_features else "rules only"}: {games.n * 30 / (time.perf_counter() - start) / 1000:.0f}k moves/s')

def duel(gametype, source1, source2, n, seed):
    """ Score like evaluate.py: result of source1 as soloplayer against source2 minus the other way round, on the same deals. Discards: models/onnx """
    discard_net = load_nets(MODEL_FOLDER, gametype)[0]
    nets1, nets2 = load_nets(source1, gametype), load_nets(source2, gametype)
    score, solo, opponents = [], [], []
    for start in range(0, n, 500):
        deals, _ = generate_deals(gametype, min(500, n - start), seed + start, lambda state: choose_action(discard_net, state))
        first_solo = VecGames(gametype, deals).play([nets1[0], nets2[1], nets2[2]])
        second_solo = VecGames(gametype, deals).play([nets2[0], nets1[1], nets1[2]])
        both_second = VecGames(gametype, deals).play(nets2)
        score.append(first_solo - second_solo)
        solo.append(first_solo - both_second)
        opponents.append(both_second - second_solo)
    texts = []
    for name, values in (('score', score), ('as soloplayer', solo), ('as opponents', opponents)):
        values = np.concatenate(values)
        texts.append(f'{name} {values.mean():+.2f} +- {values.std() / len(values) ** 0.5:.2f}')
    print(f'{gametype}: {source1} against {source2}, {n} deals (+- is one standard error): ' + ', '.join(texts))

def coach(gametype, n, seed, playouts=24, temperature=3.0):
    """
    Potential of coach-guided learning (DouZero+): how many deals of the training dealer are still open?
    Every deal is played several times with slightly varied cards (softmax of the values, temperature in points of the soloplayer).
    """
    nets = load_nets(MODEL_FOLDER, gametype)
    rng = np.random.default_rng(seed)

    def choose(values, player, _):
        noise = rng.gumbel(size=values.shape) * temperature / (1 if player == 0 else 4) # Rewards of the opponents are divided by 4
        return np.argmax(values + np.where(values > -1e8, noise, -1e9), 1)

    win_rates = []
    for start in range(0, n, 50):
        deals, _ = generate_deals(gametype, min(50, n - start), seed + start, lambda state: choose_action(nets[0], state))
        rewards = VecGames(gametype, {key: np.repeat(value, playouts, 0) for key, value in deals.items()}).play(nets, choose)
        win_rates.append((rewards > 0).reshape(-1, playouts).mean(1))
    p = np.concatenate(win_rates)
    print(f'{gametype}: {len(p)} deals, {playouts} playouts each, soloplayer wins {p.mean():.2f} | decided (<=5% or >=95%): '
          f'{((p <= 0.05) | (p >= 0.95)).mean():.2f} | between 10% and 90%: {((p >= 0.1) & (p <= 0.9)).mean():.2f} | between 30% and 70%: {((p >= 0.3) & (p <= 0.7)).mean():.2f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Vectorized engine for suit games and Grand')
    parser.add_argument('mode', choices=['check', 'speed', 'duel', 'coach'])
    parser.add_argument('gametype', choices=['D', 'G'])
    parser.add_argument('models', nargs='*', help='duel: two model folders or git commits (git:<commit>)')
    parser.add_argument('--deals', type=int, default=200)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.mode == 'check':
        raise SystemExit(0 if check(args.gametype, args.deals, args.seed) else 1)
    elif args.mode == 'speed':
        speed(args.gametype, args.seed)
    elif args.mode == 'coach':
        coach(args.gametype, args.deals, args.seed)
    elif len(args.models) == 2:
        duel(args.gametype, *args.models, args.deals, args.seed)
    else:
        parser.error('duel needs two models')
