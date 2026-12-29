"""
Inputs of the new networks (network.py): the features of the old ones and additional information, which every network can use or not.

    second   Opponents: 1 for the player before the soloplayer (one network plays both positions)
    winner   Who gets the current trick at the moment: soloplayer: the player after or before him, opponents: the soloplayer or the partner
    points   Points in the current trick
    level    Opponents: Multiple of the base value the game needs because of their own bids (up to 2, 3, 4, 5, more)
    highest  The highest card of every suit and of the trumps that is not played yet
"""
import torch

from skatzero.fast.engine import encode_cards, one_hot

EXTRA_SIZES = {'second': 1, 'winner': 2, 'points': 1, 'level': 5, 'highest': 32}
ONLY_OPPONENTS = ('second', 'level')


def get_extra_columns(names, is_solo):
    """ Columns of these inputs in the tensor extra """
    columns, start = [], 0
    for name, size in EXTRA_SIZES.items():
        if name in names and not (is_solo and name in ONLY_OPPONENTS):
            columns += range(start, start + size)
        start += size
    return columns

def get_highest_cards(games, idx, player):
    """ (n, 32), the soloplayer also knows the skat """
    remaining = ~games.played[idx].any(1)
    if player == 0:
        remaining &= ~games.skat[idx] | games.blind_hand[idx, None]
    of_suit = games.suit == torch.arange(5, device=games.device)[:, None]
    strength = (games.strength + 1) * (of_suit & remaining[:, None]) # (n, 5, 32)
    return ((strength > 0) & (strength == strength.amax(2, keepdim=True))).any(1)

def get_inputs(games, idx, player, discard=False, unique_suits=False):
    """
    Everything a network needs for the games idx, in all of them it is the turn of player (see Games.features).
    Returns (obs, history, extra) and the positions (n, 32) of all cards for the network. extra is uint8, see EXTRA_SIZES.
    """
    obs, history, encoding = games.features(idx, player, discard, unique_suits)
    n = len(idx)
    positions = encode_cards(encoding, torch.arange(n, device=games.device)[:, None], torch.arange(32, device=games.device)[None])
    second = torch.full((n, 1), player == 2, device=games.device)
    winner, points = torch.zeros((n, 2), dtype=torch.bool, device=games.device), torch.zeros((n, 1), dtype=torch.int64, device=games.device)
    if games.step_nr % 3 > 0:
        others = (1, 2) if player == 0 else (0, 3 - player)
        winner, points = torch.stack([games.winner[idx] == p for p in others], 1), games.trick_points[idx, None]
    level = one_hot(games.level[idx].clamp(2, 6) - 2, 5)
    highest = get_highest_cards(games, idx, player)
    highest = torch.zeros_like(highest).scatter_(1, positions, highest)
    return (obs, history, torch.cat((second, winner, points, level, highest), 1).to(torch.uint8)), positions
