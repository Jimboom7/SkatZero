"""
Vectorized engine for suit games (D) and Grand (G): plays many games at once with numpy. duel.py uses it to compare two models.

Gives exactly the same discards, legal cards, features and results as SkatEnv (see `check`). Null and bidding are not included,
the deals come from the existing dealer. speed and coach use the networks of models/latest.

    python -m skatzero.evaluation.vec_engine check D
    python -m skatzero.evaluation.vec_engine speed D
    python -m skatzero.evaluation.vec_engine coach D --deals 200
"""
import argparse
import io
import os
import re
import subprocess
import time

import numpy as np
import torch

from skatzero.env.skat import SkatEnv
from skatzero.fast import network, play
from skatzero.fast.engine import Games
from skatzero.game.utils import card_point_value, card_ranks, card_suits

CARDS = [suit + rank for suit in card_suits for rank in card_ranks] # Index: suit (D, H, S, C) * 8 + rank (7, 8, 9, Q, K, T, A, J)
CARD_ID = {card: i for i, card in enumerate(CARDS)}
SUIT = np.arange(32) // 8
RANK = np.arange(32) % 8
IS_JACK = RANK == 7
POINTS = np.array([card_point_value[card[1]] for card in CARDS])
TRUMP = 4 # Effective suits: 0-3 and trump
PAIRS = np.array([(i, j) for i in range(12) for j in range(i + 1, 12)]) # All discards of 12 cards
MODEL_FOLDER = 'models/latest'
CHECKPOINT_FOLDER = 'models/checkpoints'


def one_hot(numbers, size):
    return np.arange(size)[None] == numbers[:, None]

def to_mask(cards):
    return np.isin(np.arange(32), [CARD_ID[card] for card in cards])

def encode_cards(rows, cards, encoding):
    """ Positions of the cards in features and actions. encoding: positions of the suits for every state, rows: state of every card """
    return np.where(IS_JACK[cards], (3 - SUIT[cards]) * 8 + 7, encoding[rows, SUIT[cards]] * 8 + RANK[cards])


class VecGames:
    """
    Many games in the same step of the card play. deals: dict of arrays with the first dimension n:
    hands (n, 3, 32), skat (n, 32), start (n), blind_hand (n), bids (n, 3, 5), bid_jacks (n, 3). Player 0 is the soloplayer.
    Before the discard the soloplayer has 12 cards and the skat is empty. Hand games (blind_hand) have no discard.
    """
    def __init__(self, gametype, deals):
        self.gametype = gametype
        self.hands = deals['hands'].copy()
        self.skat = deals['skat'].copy()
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

    def before_discard(self):
        """ Indices of the games in which the soloplayer still has to discard """
        return np.nonzero(self.hands[:, 0].sum(1) == 12)[0]

    def legal_discards(self, idx):
        """ All 66 pairs of cards (n, 66, 2) """
        return np.nonzero(self.hands[idx, 0])[1].reshape(-1, 12)[:, PAIRS]

    def discard(self, idx, cards):
        """ The soloplayer puts two cards (n, 2) into the skat in the games idx """
        self.hands[idx[:, None], 0, cards] = False
        self.skat[idx[:, None], cards] = True
        self.skat_points = (self.skat * POINTS).sum(1)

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
        """ Features of the games idx, in all of them it is the turn of player (0 for the discard). Same layout as feature_transformations.py. """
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
            discard = own.sum(1)[:, None] == 12
            rest = (solo_points, opponent_points, discard, discard & one_hot(self.player[idx], 3), # The starting player is only a feature of the discard
                    bid(1), bid(2), jacks(1), jacks(2), blind_hand[:, None])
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
        result = np.full((len(idx), 32), -1e9, np.float32)
        result[rows, cards] = get_values(nets[player], obs, history, rows, encode_cards(rows, cards, encoding)[:, None])
        return result

    def discard_best(self, net):
        """ Best discard according to the network of the soloplayer in all games in which it is missing """
        idx = self.before_discard()
        if len(idx):
            obs, history, encoding = self.features(idx, 0)
            pairs, rows = self.legal_discards(idx), np.repeat(np.arange(len(idx)), len(PAIRS))
            values = get_values(net, obs, history, rows, encode_cards(rows[:, None], pairs.reshape(-1, 2), encoding))
            self.discard(idx, pairs[np.arange(len(idx)), np.argmax(values.reshape(-1, len(PAIRS)), 1)])

    def play(self, nets, choose=None):
        """ Discards (if this has not been done yet) and plays all games to the end. choose(values, player, idx) returns the cards, default: best card """
        self.discard_best(nets[0])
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


def split_source(source):
    """ <folder>:<version> -> (folder, version). The version is None for model folders, the colon in C:/models doesn't count. """
    folder, _, version = source.rpartition(':')
    if not folder or '/' in version or '\\' in version:
        return source, None
    return folder, version

def check_name(source, gametype):
    """ The names of the checkpoint folders contain the game type (skat_lstm_D, skat_lstm_D_avg20). The files don't, so a mistake would not be noticed. """
    match = re.search(r'_([DGN])(_|$)', os.path.basename(os.path.normpath(split_source(source)[0])))
    if match and match[1] != gametype:
        raise ValueError(f'{source} belongs to the game type {match[1]}, not to {gametype}')

def find_checkpoints(name):
    """ Folder with checkpoints: a path or a name below models/checkpoints """
    for folder in (name, f'{CHECKPOINT_FOLDER}/{name}'):
        if os.path.isdir(folder):
            return folder
    raise FileNotFoundError(f'Folder {name} not found, neither as a path nor below {CHECKPOINT_FOLDER}')

def get_versions(folder, suffix=''):
    """ Versions <number><suffix> of a checkpoint folder in ascending order: complete ones and ones without all three positions """
    files = set(os.listdir(folder))
    new_networks = [re.fullmatch(rf'net_(\d+){re.escape(suffix)}\.pth', file) for file in files] # All positions in one file
    if any(new_networks):
        return [f'{number}{suffix}' for number in sorted(int(match[1]) for match in new_networks if match)], []
    matches = [re.fullmatch(rf'[012]_(\d+){re.escape(suffix)}\.pth', file) for file in files]
    versions = [f'{number}{suffix}' for number in sorted({int(match[1]) for match in matches if match})]
    complete = [version for version in versions if all(f'{position}_{version}.pth' in files for position in range(3))]
    return complete, [version for version in versions if version not in complete]

def resolve_source(source):
    """ Replaces the versions last and first by the highest and lowest complete one. With suffix: last_ema is the highest version <number>_ema. """
    folder, version = split_source(source)
    match = re.fullmatch(r'(last|first)(_.+)?', version or '')
    if source.startswith('git:') or not match:
        return source
    complete, _ = get_versions(find_checkpoints(folder), match[2] or '')
    if not complete:
        raise FileNotFoundError(f'No version <number>{match[2] or ""} with all three positions in {find_checkpoints(folder)}')
    return f'{folder}:{complete[-1 if match[1] == "last" else 0]}'

def load_nets(source, gametype):
    """
    The three networks of a source, on the CPU. The new ones (network.py) are the same for both opponents.
        models/latest       Folder with <gametype>_<position>.pth. Without .pth files .onnx files are used, they need onnxruntime
        git:<commit>        models/latest of an older commit
        <folder>:<version>  Checkpoints <position>_<version>.pth or net_<version>.pth, folder is a path or a name below models/checkpoints.
                            Versions: 17200, 17200_ema, last, first, last_ema, first_ema
    """
    if source.startswith('git:'):
        files = [f'{MODEL_FOLDER}/{gametype}_{position}.pth' for position in range(3)]
        return check_nets([load_net(io.BytesIO(read_from_git(source[4:], file)), f'{source} {file}') for file in files], source, gametype)
    check_name(source, gametype)
    folder, version = split_source(resolve_source(source))
    if version is not None:
        folder = find_checkpoints(folder)
        if os.path.isfile(f'{folder}/net_{version}.pth'):
            return load_new_nets(f'{folder}/net_{version}.pth', gametype)
        files = [f'{folder}/{position}_{version}.pth' for position in range(3)]
        complete, _ = get_versions(folder)
        hint = f'. Complete versions in this folder: {complete[0]} to {complete[-1]}' if complete else ''
    else:
        files = [f'{folder}/{gametype}_{position}.pth' for position in range(3)]
        onnx_files = [f'{folder}/{gametype}_{position}.onnx' for position in range(3)]
        if not any(os.path.isfile(file) for file in files) and any(os.path.isfile(file) for file in onnx_files):
            files = onnx_files
        hint = f'. Checkpoints need a version: {source}:17200 or {source}:last'
    for file in files:
        if not os.path.isfile(file):
            raise FileNotFoundError(f'{file} not found{hint}')
    return check_nets([load_net(file) if file.endswith('.pth') else load_onnx(file) for file in files], source, gametype)

def load_new_nets(file, gametype):
    file_gametype, (solo, opponents) = network.load_nets(file)
    if file_gametype != gametype:
        raise ValueError(f'{file} belongs to the game type {file_gametype}, not to {gametype}')
    return [solo, opponents, opponents]

def check_nets(nets, source, gametype):
    """ The networks of Null have other inputs """
    features = [net.fc_layers[0].in_features - 160 if isinstance(net, torch.nn.Module) else net.get_inputs()[0].shape[1] for net in nets]
    if features != ([314, 364, 364] if gametype == 'N' else [555, 573, 573]):
        raise ValueError(f'{source} contains no networks for the game type {gametype} (numbers of inputs: {features})')
    return nets

def load_net(file, name=None):
    """ Network of a .pth file, which contains the complete agent """
    try:
        net = torch.load(file, map_location='cpu', weights_only=False).net.eval()
    except Exception as error: # E.g. a training is saving the file at the moment
        raise ValueError(f'{name or file} can not be loaded: {error}') from error
    if not all(np.isfinite(weight.detach().numpy()).all() for weight in net.parameters()): # Would play the first legal card without any error
        raise ValueError(f'{name or file} is broken: Some weights are not finite numbers')
    layer = net.fc_layers[0]
    if layer.in_features == 551 + 160: # Soloplayer before 22 September 2024: 4 inputs are missing, with the weight 0 the values stay the same
        weight = layer.weight.detach()
        # Since 19 September the 4 discard features existed, but they replaced 117-120 points of the opponents (inputs 526-529). 119 points are impossible:
        # In older networks this input was never used and still has a random start value of at most 1 / sqrt(inputs).
        has_discard = weight[:, 128+528].abs().max() > layer.in_features ** -0.5
        new = 128 + (526 if has_discard else 530)
        layer.weight = torch.nn.Parameter(torch.cat((weight[:, :new], torch.zeros(len(weight), 4), weight[:, new:]), 1))
        layer.in_features += 4
    return net

def load_onnx(file):
    import onnxruntime # Only needed for .onnx files

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    net = onnxruntime.InferenceSession(file, options, providers=['CPUExecutionProvider'])
    if net.get_inputs()[0].shape[1] == 551:
        raise ValueError(f'{file} is too old, please use the .pth file of this version')
    return net

def read_from_git(commit, file):
    try:
        result = subprocess.run(['git', 'show', f'{commit}:{file}'], capture_output=True, check=False)
    except FileNotFoundError:
        raise FileNotFoundError(f'git:{commit} needs the program git') from None
    if result.returncode != 0:
        raise FileNotFoundError(f'{file} of commit {commit} not found, maybe "git fetch --unshallow origin" helps: {result.stderr.decode().strip()}')
    return result.stdout

def knows_discard(net):
    """ The features of the discard are new since September 19, 2024, older networks never learned to discard """
    return not hasattr(net, 'fc_layers') or bool(net.fc_layers[0].weight[:, 128+530:128+534].any())

def get_values(net, obs, history, rows, cards, batch_size=1024):
    """
    Values of many actions. rows: index of the state (obs, history) for every action, ascending.
    cards: positions of the played card (actions, 1) or of the two discarded cards (actions, 2)
    """
    if not isinstance(net, torch.nn.Module):
        actions = np.zeros((len(rows), 32), bool)
        np.put_along_axis(actions, cards, True, 1)
        return run_net(net, obs[rows], history[rows], actions, batch_size)
    values = []
    with torch.no_grad():
        for i in range(0, len(rows), batch_size):
            batch = rows[i:i+batch_size]
            first, last = batch[0], batch[-1] + 1
            values.append(net.action_values(torch.from_numpy(obs[first:last]).float(), torch.from_numpy(history[first:last]).float(),
                                            torch.from_numpy(batch - first), *torch.from_numpy(cards[i:i+batch_size]).unbind(1)).numpy())
    return np.concatenate(values)

def run_net(net, obs, history, actions, batch_size=1024):
    """ Values of an ONNX network, every action needs its own copy of the state """
    values = [net.run(None, {name: x[i:i+batch_size].astype(np.float32) for name, x in (('obs', obs), ('history', history), ('actions', actions))})[0]
              for i in range(0, len(obs), batch_size)]
    return np.concatenate(values)

def choose_action(net, state):
    """ Index of the best action for a state of SkatEnv """
    actions = np.array(list(state['legal_actions'].values()))
    n = len(actions)
    if n == 1:
        return 0
    cards = np.nonzero(actions)[1].reshape(n, -1)
    return int(np.argmax(get_values(net, state['obs'][None], state['history'][None], np.zeros(n, int), cards)))

def convert_deal(players, game_round):
    """ Deal of the existing game classes in the format of VecGames """
    dealer = game_round.dealer
    return {'hands': [to_mask(player.current_hand) for player in players], 'skat': to_mask(dealer.skat),
            'start': game_round.current_player, 'blind_hand': bool(game_round.blind_hand),
            'bids': [[bid[suit] == 1 for suit in 'DHSCN'] for bid in dealer.bids], 'bid_jacks': dealer.bid_jacks, 'level': dealer.get_level()}

def stack_deals(deals):
    return {key: np.array([deal[key] for deal in deals]) for key in deals[0]}

def deal_cards(gametype, seeds):
    """ Deals from the training dealer before the discard. Every deal has its own seed, so it doesn't depend on the other deals. """
    env = SkatEnv(gametype=gametype)
    deals = []
    for seed in seeds:
        env.seed(seed)
        env.game.init_game()
        deals.append(convert_deal(env.game.players, env.game.round))
    return stack_deals(deals)

def is_new(net):
    """ The new networks have more inputs and need the engine of the fast training, which has the same rules """
    return isinstance(net, (network.SkatNet, network.OldNet))

def play_games(gametype, deals, nets):
    """ Results of the soloplayer if the three networks play these deals """
    if any(is_new(net) for net in nets):
        return play.play(gametype, {key: torch.from_numpy(value) for key, value in deals.items()}, nets).numpy()
    return VecGames(gametype, deals).play(nets)

def choose_discards(gametype, deals, net):
    """ The same deals after the best discards according to the network of the soloplayer """
    if is_new(net):
        games = Games(gametype, {key: torch.from_numpy(value) for key, value in deals.items()})
        play.discard_best(games, net)
        return {**deals, 'hands': games.hands.numpy(), 'skat': games.skat.numpy()}
    games = VecGames(gametype, deals)
    games.discard_best(net)
    return {**deals, 'hands': games.hands, 'skat': games.skat}

def generate_deals(gametype, n, seed, choose_discard, play=None):
    """ Same deals as deal_cards(gametype, range(seed + 1, ...)), but after discarding with SkatEnv. play(env, state, player) can play the game, its results are returned too. """
    env = SkatEnv(seed=seed, gametype=gametype)
    deals, results = [], []
    for _ in range(n):
        state, player = env.reset()
        game = env.game
        if not game.round.blind_hand:
            game.state = game.get_state(0)
            discard_state = env.extract_state(game.state)
            state = env.extract_state(game.druecken(discard_state['raw_legal_actions'][choose_discard(discard_state)]))
        deals.append(convert_deal(game.players, game.round))
        if play is not None:
            results.append(play(env, state, player))
    return stack_deals(deals), results


def get_actions(state):
    """ Legal actions in SkatEnv: {cards: their positions in the encoded action} """
    actions = [[action] if isinstance(action, str) else action for action in state['raw_legal_actions']] # Discards are lists of two cards
    return {tuple(sorted(CARD_ID[card] for card in action)): tuple(np.nonzero(encoded)[0]) for action, encoded in zip(actions, state['legal_actions'].values())}

def check(gametype, n, seed):
    """ Random games: compares the deals, every state with its legal actions (also for the discard) and the results with SkatEnv """
    rng = np.random.default_rng(seed)
    discards = []

    def choose_discard(state):
        discards.append((state, rng.integers(len(state['legal_actions']))))
        return discards[-1][1]

    def play(env, state, player):
        steps = []
        while not env.is_over():
            choice = rng.integers(len(state['legal_actions']))
            steps.append((player, state, choice))
            state, player = env.step(list(state['legal_actions'])[choice])
        return steps, env.get_rewards(False)[0]

    expected, results = generate_deals(gametype, n, seed, choose_discard, play)
    games = VecGames(gametype, deal_cards(gametype, range(seed + 1, seed + n + 1)))
    errors = {'deals': 0, 'player': 0, 'legal actions': 0, 'features': 0, 'history': 0, 'result': 0}

    def compare(idx, player, actions, states):
        obs, history, encoding = games.features(idx, player)
        for i, state in enumerate(states):
            errors['features'] += int((obs[i] != state['obs']).any())
            errors['history'] += int((history[i] != state['history']).any())
            positions = encode_cards(i, actions[i], encoding)
            errors['legal actions'] += int(get_actions(state) != {tuple(cards): tuple(sorted(p)) for cards, p in zip(actions[i].tolist(), positions.tolist())})

    def get_cards(state, choice):
        return [CARD_ID[card] for card in np.atleast_1d(state['raw_legal_actions'][choice])]

    idx = games.before_discard()
    compare(idx, 0, games.legal_discards(idx), [state for state, _ in discards])
    games.discard(idx, np.array([get_cards(state, choice) for state, choice in discards]))
    errors['deals'] = int(((games.hands != expected['hands']).any((1, 2)) | (games.skat != expected['skat']).any(1)).sum())
    for step_nr in range(30):
        steps = [steps[step_nr] for steps, _ in results]
        players = np.array([player for player, _, _ in steps])
        errors['player'] += int((players != games.player).sum())
        legal = games.legal_cards()
        for player in range(3):
            idx = np.nonzero(players == player)[0]
            if len(idx):
                compare(idx, player, [np.nonzero(legal[i])[0][:, None] for i in idx], [steps[i][1] for i in idx])
        games.step(np.array([get_cards(state, choice)[0] for _, state, choice in steps]))
    errors['result'] = int((games.rewards() != np.array([reward for _, reward in results])).sum())
    print(f'{gametype}: {n} games, {n * 30 + len(discards)} states, differences to SkatEnv: {errors}')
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
        deals = choose_discards(gametype, deal_cards(gametype, range(seed + start + 1, seed + min(start + 50, n) + 1)), nets[0])
        rewards = VecGames(gametype, {key: np.repeat(value, playouts, 0) for key, value in deals.items()}).play(nets, choose)
        win_rates.append((rewards > 0).reshape(-1, playouts).mean(1))
    p = np.concatenate(win_rates)
    print(f'{gametype}: {len(p)} deals, {playouts} playouts each, soloplayer wins {p.mean():.2f} | decided (<=5% or >=95%): '
          f'{((p <= 0.05) | (p >= 0.95)).mean():.2f} | between 10% and 90%: {((p >= 0.1) & (p <= 0.9)).mean():.2f} | between 30% and 70%: {((p >= 0.3) & (p <= 0.7)).mean():.2f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Vectorized engine for suit games and Grand')
    parser.add_argument('mode', choices=['check', 'speed', 'coach'])
    parser.add_argument('gametype', choices=['D', 'G'])
    parser.add_argument('--deals', type=int, default=200)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.mode == 'check':
        raise SystemExit(0 if check(args.gametype, args.deals, args.seed) else 1)
    elif args.mode == 'speed':
        speed(args.gametype, args.seed)
    else:
        coach(args.gametype, args.deals, args.seed)
