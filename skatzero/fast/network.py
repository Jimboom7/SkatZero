"""
New networks for suit games (D) and Grand (G): one for the soloplayer and one for both opponents. They rate all cards in one pass.

The name describes the network, e.g. v2-1024x6+winner+level:
    v0          Old network (LSTM, the card is an input, one value) with separate networks for both opponents. Only for comparisons
    v1          LSTM for the history, then residual blocks
    v2          History for every card: trick, position in the trick and player, then residual blocks
    v3          Like v2, the opponents also have convolutions with attention (CBAM) on the grid of suits and ranks
    v4          History for every trick: the same layer for all tricks, then residual blocks
    -512x4      Width and number of the residual blocks (default)
    -value      One value for every card. Default: probabilities of the 6 possible results and the points of the soloplayer
    -steps      Discards one card after the other. Default: rates all 66 pairs
    -shared     The same small network rates every card. Default: only one layer after the blocks
    +winner     Additional inputs: winner, points, level, highest, see inputs.py
    +sums       Points of both sides as 120 inputs "at least n points", so similar numbers of points are similar for the network
    +suits      Unique order of the suits, see Games.sort_suits
"""
import re

import torch
from torch import nn
from torch.nn import functional as F

from skatzero.dmc.neural_net import DMCNet, ResidualBlock
from skatzero.dmc.utils import save_checkpoint
from skatzero.fast.inputs import EXTRA_SIZES, get_extra_columns

RESULTS = 6 # Soloplayer: no trick, up to 30, 60, 89 points, from 90 points on, all tricks
POINTS = 50 # The networks calculate with small numbers, one unit are 50 points
HISTORY = {'v0': 'lstm', 'v1': 'lstm', 'v2': 'cards', 'v3': 'cards', 'v4': 'tricks'}


class Options:
    """ Meaning of the name of a network """
    def __init__(self, name):
        self.name = name
        self.version, *changes = re.split(r'(?=[-+])', name)
        if self.version not in HISTORY:
            raise ValueError(f'{name}: A network starts with {", ".join(HISTORY)}')
        self.width, self.blocks, self.has_classes, self.has_pairs, self.is_shared, self.unique_suits = 512, 4, self.version != 'v0', True, False, False
        self.extras, self.has_sums = ['second'], False
        for change in changes:
            size = re.fullmatch(r'-(\d+)x(\d+)', change)
            if size:
                self.width, self.blocks = int(size[1]), int(size[2])
            elif change == '-value':
                self.has_classes = False
            elif change == '-steps':
                self.has_pairs = False
            elif change == '-shared':
                self.is_shared = True
            elif change == '+suits':
                self.unique_suits = True
            elif change == '+sums':
                self.has_sums = True
            elif change[0] == '+' and change[1:] in EXTRA_SIZES:
                self.extras.append(change[1:])
            else:
                raise ValueError(f'{name}: Unknown part {change}')
        if self.version == 'v0' and [change for change in changes if change not in ('-steps', '+suits')]:
            raise ValueError(f'{name}: v0 can only be changed with -steps and +suits')


class AttentionBlock(nn.Module):
    """ Residual convolutions, the result is weighted for every channel and every position (CBAM, https://arxiv.org/abs/1807.06521) """
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.GroupNorm(1, channels)
        self.first, self.second = nn.Conv2d(channels, channels, 3, padding=1), nn.Conv2d(channels, channels, 3, padding=1)
        self.channel_weights = nn.Sequential(nn.Linear(channels, channels // 8), nn.ReLU(), nn.Linear(channels // 8, channels))
        self.position_weights = nn.Conv2d(2, 1, 3, padding=1)

    def forward(self, x):
        y = self.second(F.relu(self.first(F.relu(self.norm(x)))))
        y = y * torch.sigmoid(self.channel_weights(y.mean((2, 3))) + self.channel_weights(y.amax((2, 3))))[:, :, None, None]
        return x + y * torch.sigmoid(self.position_weights(torch.stack((y.mean(1), y.amax(1)), 1)))


class SkatNet(nn.Module):
    """ options: see Options. The points are from the view of the player, but always as high as for the soloplayer (old networks: / 4 for opponents). """
    CHANNELS, PAIR_SIZE = 64, 64

    def __init__(self, gametype, is_solo, options):
        super().__init__()
        self.is_solo, self.options, self.unique_suits = is_solo, options, options.unique_suits
        columns = get_extra_columns(options.extras, is_solo)
        size = (555 if is_solo else 573) + len(columns) + 240 * options.has_sums
        self.history = HISTORY[options.version]
        if self.history == 'lstm':
            self.lstm = nn.LSTM(105, 128, batch_first=True)
            size += 128
        elif self.history == 'cards':
            size += 16 * 32
        else:
            self.tricks = nn.Linear(105, 64)
            size += 10 * 64
        self.has_grid = options.version == 'v3' and not is_solo
        if self.has_grid:
            self.grid = nn.Sequential(nn.Conv2d(10 + 16, self.CHANNELS, 3, padding=1), AttentionBlock(self.CHANNELS), AttentionBlock(self.CHANNELS),
                                      nn.GroupNorm(1, self.CHANNELS), nn.ReLU(), nn.Flatten())
            size += self.CHANNELS * 32

        outputs = self.outputs = RESULTS + 1 if options.has_classes else 1
        self.start = nn.Linear(size, options.width)
        self.blocks = nn.Sequential(*[ResidualBlock(options.width) for _ in range(options.blocks)], nn.LayerNorm(options.width), nn.ReLU())
        def small_network():
            return nn.Sequential(nn.ReLU(), nn.Linear(self.PAIR_SIZE, self.PAIR_SIZE), nn.ReLU(), nn.Linear(self.PAIR_SIZE, outputs))
        self.cards = nn.Linear(options.width, 32 * (self.PAIR_SIZE if options.is_shared else outputs))
        self.shared = small_network() if options.is_shared else nn.Identity()
        if is_solo and options.has_pairs:
            self.pair_cards, self.pairs = nn.Linear(options.width, 32 * self.PAIR_SIZE), small_network()
        self.places = nn.Linear(options.width, 32 * 3) # Only for learning: Who has the hidden cards?
        self.sides = nn.Linear(options.width, 32) # Only for learning: Does the soloplayer get this card?

        scale = [0.1 if name == 'points' else 1 for name, length in EXTRA_SIZES.items() for _ in range(length)]
        self.register_buffer('extra_columns', torch.tensor(columns, dtype=torch.int64), persistent=False)
        self.register_buffer('extra_scale', torch.tensor(scale)[columns], persistent=False)
        self.register_buffer('rewards', torch.tensor([get_result_rewards(gametype, is_hand) for is_hand in (0, 1)]), persistent=False)

    def encode(self, inputs):
        """ inputs: see get_inputs """
        obs, history, extra = inputs
        obs, history = obs.float(), history.float()
        if not self.is_solo: # The players of the history: soloplayer, this player, partner
            second = extra[:, 0].bool()
            history = history.view(-1, 30, 35)
            players = torch.where(second[:, None, None], history[:, :, [0, 2, 1]], history[:, :, :3])
            history = torch.cat((players, history[:, :, 3:]), 2).view(-1, 10, 105)
        parts = [obs, extra[:, self.extra_columns] * self.extra_scale]
        if self.options.has_sums:
            start = 288 if self.is_solo else 320 # Points of both sides, 121 inputs each
            parts.append(obs[:, start:start+242].view(-1, 2, 121).flip(2).cumsum(2)[:, :, :-1].flatten(1))
        if self.history == 'lstm':
            with torch.autocast(obs.device.type, enabled=False): # Not every version of PyTorch has a LSTM for bfloat16
                parts.append(self.lstm(history)[0][:, -1])
        elif self.history == 'cards':
            planes = self.get_card_history(history)
            parts.append(planes.flatten(1))
        else:
            parts.append(F.relu(self.tricks(history)).flatten(1))
        if self.has_grid:
            parts.append(self.grid(torch.cat((obs[:, :320].view(-1, 10, 32), planes), 1).view(-1, 26, 4, 8)))
        return self.blocks(self.start(torch.cat(parts, 1)))

    @staticmethod
    def get_card_history(history):
        """ (n, 16, 32): For every played card the trick (10), the position in the trick (3) and the player (3) """
        history = history.view(-1, 10, 3, 35)
        cards = history[..., 3:]
        return torch.cat((cards.sum(2), cards.sum(1), torch.einsum('ntpi,ntpc->nic', history[..., :3], cards)), 1)

    def rate_cards(self, state, _):
        """ Outputs (n, 32, outputs) for all cards. state: result of encode """
        return self.shared(self.cards(state).view(len(state), 32, self.PAIR_SIZE if self.options.is_shared else self.outputs))

    def rate_pairs(self, state, pairs):
        """ Outputs (n, number, outputs) for pairs (n, number, 2) of positions, the order of the two cards does not matter """
        cards = self.pair_cards(state).view(len(state), 32, self.PAIR_SIZE)
        rows = torch.arange(len(state), device=state.device)[:, None]
        return self.pairs(cards[rows, pairs[..., 0]] + cards[rows, pairs[..., 1]])

    def get_points(self, outputs, blind_hand):
        """ Expected reward. outputs: (n, number, outputs), blind_hand: (n) """
        if not self.options.has_classes:
            return outputs[..., 0] * POINTS
        rewards = self.rewards[blind_hand.long()][:, None] # (n, 1, results)
        points = (outputs[..., :RESULTS].softmax(-1) * rewards).sum(-1) + outputs[..., RESULTS] * 2 # 60 eyes are 2 points of reward
        return points if self.is_solo else -points


class OldNet(nn.Module):
    """ The old networks with the same functions as SkatNet """
    def __init__(self, _, is_solo, options):
        super().__init__()
        self.is_solo, self.options, self.unique_suits = is_solo, options, options.unique_suits
        self.nets = nn.ModuleList([DMCNet(555, 32)] if is_solo else [DMCNet(573, 32), DMCNet(573, 32)])
        self.factor, self.outputs = POINTS, 1

    def encode(self, inputs):
        return inputs

    def rate(self, inputs, legal, options):
        """ legal: (n, number), options: (n, number, 1 or 2 positions) """
        obs, history, extra = inputs
        result = torch.zeros(legal.shape, device=obs.device)
        for i, net in enumerate(self.nets):
            rows, columns = (legal & (self.is_solo | (extra[:, :1] == i))).nonzero(as_tuple=True)
            with torch.autocast(obs.device.type, enabled=False):
                values = net.action_values(obs.float(), history.float(), rows, *options[rows, columns].unbind(1))
            result = result.index_put((rows, columns), values * self.factor)
        return result[..., None]

    def rate_cards(self, inputs, legal):
        return self.rate(inputs, legal, torch.arange(32, device=legal.device).expand(len(legal), 32)[..., None])

    def rate_pairs(self, inputs, pairs):
        return self.rate(inputs, torch.ones(pairs.shape[:2], dtype=torch.bool, device=pairs.device), pairs)

    def get_points(self, outputs, _):
        return outputs[..., 0]


def get_result_rewards(gametype, is_hand):
    """ Rewards of the soloplayer for the 6 results as in Game.compute_rewards, without the points """
    base = 24 if gametype == 'G' else 10
    return [-2 * base * (level + is_hand) - 90. for level in (4, 3, 2)] + [base * (level + is_hand) + 50. for level in (2, 3, 4)]

def get_results(points, solo_has_trick, opponent_has_trick):
    """ Number of the result (n), see RESULTS. The same rules as in Games.rewards """
    results = 1 + (points > 30).long() + (points > 60) + (points >= 90)
    return torch.where(opponent_has_trick, torch.where(solo_has_trick, results, 0), RESULTS - 1)

def create_nets(gametype, name):
    """ Networks of the soloplayer and of the opponents with random weights """
    options = Options(name)
    return [(OldNet if options.version == 'v0' else SkatNet)(gametype, is_solo, options) for is_solo in (True, False)]

def save_nets(path, gametype, name, nets):
    save_checkpoint({'gametype': gametype, 'name': name, 'nets': [net.state_dict() for net in nets]}, path)

def load_nets(path):
    """ Returns the game type and the networks of save_nets on the CPU """
    state = torch.load(path, map_location='cpu', weights_only=True)
    nets = create_nets(state['gametype'], state['name'])
    for net, weights in zip(nets, state['nets']):
        net.load_state_dict(weights)
        net.eval()
    return state['gametype'], nets
