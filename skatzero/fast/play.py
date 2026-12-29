"""
Decisions in many games at once, for the old networks (one for every position, dmc/neural_net.py) and the new ones (network.py).
"""
import math

import torch

from skatzero.dmc.neural_net import DMCNet
from skatzero.fast.engine import Games
from skatzero.fast.inputs import get_inputs


class Decisions:
    """
    Decisions of a player in the games idx, the inputs are calculated only once for all networks. The games must not change in the meantime.
    options: (n, number, 1 or 2 cards), legal: (n, number)
    """
    def __init__(self, games, idx, player, options, legal, discard=False):
        self.games, self.idx, self.player, self.options, self.legal, self.discard = games, idx, player, options, legal, discard
        self.inputs = {}

    def get_inputs(self, unique_suits):
        """ Inputs of the networks, positions (n, 32) of all cards and positions (n, number, 1 or 2) of the options """
        if unique_suits not in self.inputs:
            inputs, positions = get_inputs(self.games, self.idx, self.player, self.discard, unique_suits)
            self.inputs[unique_suits] = inputs, positions, positions.gather(1, self.options.flatten(1)).view(self.options.shape)
        return self.inputs[unique_suits]

    def rate(self, net, amp=False):
        """ Values (n, number) in the scale of the old networks (rewards of the opponents / 4), -inf if the option is not legal """
        values = torch.full(self.legal.shape, -math.inf, device=self.legal.device)
        if isinstance(net, DMCNet):
            (obs, history, _), _, options = self.get_inputs(False)
            rows, columns = self.legal.nonzero(as_tuple=True)
            values[rows, columns] = net.action_values(obs.float(), history.float(), rows, *options[rows, columns].unbind(1), amp=amp)
            return values
        inputs, _, options = self.get_inputs(net.unique_suits)
        with torch.autocast(values.device.type, torch.bfloat16, enabled=amp):
            state = net.encode(inputs)
            if options.shape[2] == 2:
                outputs = net.rate_pairs(state, options)
            else:
                legal = torch.zeros((len(options), 32), dtype=torch.bool, device=values.device).scatter_(1, options[..., 0], self.legal)
                outputs = net.rate_cards(state, legal).gather(1, options.expand(-1, -1, net.outputs))
        points = net.get_points(outputs.float(), self.games.blind_hand[self.idx])
        return torch.where(self.legal, points if self.player == 0 else points / 4, values)


    def select(self, rows):
        """ Only these decisions """
        part = Decisions(self.games, self.idx[rows], self.player, self.options[rows], self.legal[rows], self.discard)
        part.inputs = {key: (tuple(x[rows] for x in inputs), positions[rows], options[rows]) for key, (inputs, positions, options) in self.inputs.items()}
        return part


def get_card_decisions(games, idx, player, legal, discard=False):
    """ Decisions between single cards, legal: (n, 32) """
    cards = torch.arange(32, device=games.device).expand(len(idx), 32)[..., None]
    return Decisions(games, idx, player, cards, legal, discard)

def get_pair_decisions(games, idx):
    """ Decisions between all 66 discards """
    pairs = torch.triu_indices(12, 12, 1, device=games.device).t()
    options = games.hands[idx, 0].nonzero()[:, 1].reshape(-1, 12)[:, pairs]
    return Decisions(games, idx, 0, options, torch.ones(options.shape[:2], dtype=torch.bool, device=games.device), discard=True)

def choose_discard(games, idx, net, amp=False):
    """ Best discard (n, 2) of the games idx """
    rows = torch.arange(len(idx), device=games.device)
    if isinstance(net, DMCNet) or net.options.has_pairs:
        decisions = get_pair_decisions(games, idx)
        return decisions.options[rows, decisions.rate(net, amp).argmax(1)]
    hands, skat = games.hands[idx, 0], games.skat[idx]
    first = get_card_decisions(games, idx, 0, hands, discard=True).rate(net, amp).argmax(1, keepdim=True)
    games.discard(idx, first) # The second decision knows the first card
    second = get_card_decisions(games, idx, 0, games.hands[idx, 0], discard=True).rate(net, amp).argmax(1, keepdim=True)
    games.hands[idx, 0], games.skat[idx] = hands, skat
    return torch.cat((first, second), 1)

@torch.no_grad()
def discard_best(games, net, batch_size=512):
    """ Best discards in all games in which they are missing """
    for idx in (games.hands[:, 0].sum(1) == 12).nonzero()[:, 0].split(batch_size):
        games.discard(idx, choose_discard(games, idx, net))

@torch.no_grad()
def play(gametype, deals, nets):
    """ The three networks play all games to the end. Returns the rewards of the soloplayer, see VecGames.play """
    games = Games(gametype, deals)
    discard_best(games, nets[0])
    for _ in range(30):
        legal = games.legal_cards()
        cards = legal.int().argmax(1)
        for player in range(3):
            idx = ((games.player == player) & (legal.sum(1) > 1)).nonzero()[:, 0] # Forced cards need no network
            if len(idx) > 0:
                cards[idx] = get_card_decisions(games, idx, player, legal[idx]).rate(nets[player]).argmax(1)
        games.step(cards)
    return games.rewards(is_training=False)
