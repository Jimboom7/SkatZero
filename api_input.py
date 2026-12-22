""" Checks the arguments of api.py, so wrong input leads to a clear message instead of a wrong recommendation. """
from bidding.bidder_simulated_data import SimulatedDataBidder
from skatzero.evaluation.utils import get_trick_result
from skatzero.game.utils import init_32_deck

ARGUMENTS = {
    'BID': ['hand', 'pos'],
    'SKAT_OR_HAND_DECL': ['hand', 'pos', 'bid1', 'bid2', 'bid_that_won'],
    'DISCARD_AND_DECL': ['hand', 'pos', 'bid1', 'bid2', 'bid_that_won'],
    'CARDPLAY': ['gametype', 'hand', 'pos', 'points_soloplayer', 'points_opponents', 'bid1', 'bid2', 'skat1', 'skat2', 'is_hand', 'self',
                 'soloplayer_open_cards', 'played_cards']
}
HAND_SIZE = {'BID': 10, 'SKAT_OR_HAND_DECL': 10, 'DISCARD_AND_DECL': 12}


class InputError(ValueError):
    pass


def check(condition, message):
    if not condition:
        raise InputError(message)

def parse_number(name, value, allowed=None, maximum=None):
    check(value.isdecimal(), f'{name} has to be a number, got "{value}".')
    number = int(value)
    check(allowed is None or number in allowed, f'{name} has to be one of {allowed}, got {number}.')
    check(maximum is None or number <= maximum, f'{name} can be at most {maximum}, got {number}.')
    return number

def parse_cards(name, value):
    cards = value.split(',') if value else []
    for card in cards:
        check(card in init_32_deck(), f'{name}: "{card}" is not a card (expected for example CJ, DA, ST or H7).')
    return cards

def check_no_duplicates(cards):
    duplicates = sorted({card for card in cards if cards.count(card) > 1})
    check(not duplicates, f'These cards appear more than once in hand, skat and played cards: {", ".join(duplicates)}.')

def check_history(trace, trump, player):
    """ Correct order of the players, and it has to be our turn. """
    next_player = trace[0][0] if trace else None
    for i, (played_by, card) in enumerate(trace):
        check(played_by == next_player, f'played_cards: Card {i + 1} ({card}) has to be played by player {next_player}, not {played_by}.')
        next_player = (played_by + 1) % 3
        if i % 3 == 2:
            trick = trace[i-2:i+1]
            next_player = trick[get_trick_result(trick, trump)[0]][0]
    check(next_player in (None, player), f'It is the turn of player {next_player}, but self is {player}.')

def check_cardplay(args):
    gametype, hand, pos, points_solo, points_opponents, bid1, bid2, skat1, skat2, is_hand, player, open_cards = args[:12]
    history = args[12] if len(args) > 12 and args[12] is not None else ''

    check(gametype in ['D', 'H', 'S', 'C', 'G', 'N'], f'gametype has to be D, H, S, C, G or N, got "{gametype}". '
          'Hand games are set with is_hand, ouvert games with soloplayer_open_cards.')
    parse_number('pos', pos, allowed=[0, 1, 2])
    parse_number('bid1', bid1)
    parse_number('bid2', bid2)
    is_hand = parse_number('is_hand', is_hand, allowed=[0, 1])
    player = parse_number('self', player, allowed=[0, 1, 2])
    points = parse_number('points_soloplayer', points_solo, maximum=120) + parse_number('points_opponents', points_opponents, maximum=120)
    check(points <= 120, f'There are only 120 points, got {points}.')

    trace = []
    for entry in history.split(',') if history else []:
        check(len(entry) == 3 and entry[0] in '012', f'played_cards: "{entry}" has to be a player (0-2) and a card, for example 1HT.')
        trace.append((int(entry[0]), parse_cards('played_cards', entry[1:])[0]))

    check((skat1 == '??') == (skat2 == '??'), 'skat1 and skat2 have to be both known or both "??".')
    skat = [] if skat1 == '??' else parse_cards('skat', skat1 + ',' + skat2)
    if player == 0:
        check(is_hand == (not skat), 'The soloplayer knows the skat, except in hand games ("??").')

    hand = parse_cards('hand', hand)
    played = sum(played_by == player for played_by, _ in trace)
    check(hand and len(hand) + played == 10, f'hand: Expected {10 - played} cards after {played} own played cards, got {len(hand)}.')
    check_no_duplicates(hand + skat + [card for _, card in trace])
    check_history(trace, None if gametype == 'N' else 'J' if gametype == 'G' else gametype, player)

    if open_cards != '??':
        open_cards = parse_cards('soloplayer_open_cards', open_cards)
        played = sum(played_by == 0 for played_by, _ in trace)
        check(len(open_cards) == 10 - played, f'soloplayer_open_cards: Expected {10 - played} cards, got {len(open_cards)}. Use "??" if they are not open.')
        if player != 0:
            check_no_duplicates(open_cards + hand + skat + [card for _, card in trace])

def check_arguments(args):
    """ Raises an InputError if the arguments don't describe a valid situation. """
    check(args and args[0] in ARGUMENTS, f'The first argument has to be one of {", ".join(ARGUMENTS)}.')
    names = ARGUMENTS[args[0]]
    optional = 1 if args[0] == 'CARDPLAY' else 0 # played_cards
    check(len(names) - optional <= len(args) - 1 <= len(names), f'{args[0]} needs {len(names)} arguments ({", ".join(names)}), got {len(args) - 1}.')

    if args[0] == 'CARDPLAY':
        check_cardplay(args[1:])
        return

    hand = parse_cards('hand', args[1])
    check(len(hand) == HAND_SIZE[args[0]], f'hand: {args[0]} needs {HAND_SIZE[args[0]]} cards, got {len(hand)}.')
    check_no_duplicates(hand)
    parse_number('pos', args[2], allowed=[0, 1, 2])
    if args[0] != 'BID':
        parse_number('bid1', args[3])
        parse_number('bid2', args[4])
        bid = parse_number('bid_that_won', args[5])
        check(bid in SimulatedDataBidder.get_bid_list(), f'bid_that_won: {bid} is not a possible bid.')
