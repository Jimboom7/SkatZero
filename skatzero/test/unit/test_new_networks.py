import math
import os
import tempfile
import unittest
from unittest.mock import patch

import torch

from skatzero.evaluation import duel
from skatzero.evaluation.endgame import get_trick_winner
from skatzero.evaluation.vec_engine import CARDS, load_nets, resolve_source
from skatzero.fast import network
from skatzero.fast.deals import DealGenerator
from skatzero.fast.engine import Games
from skatzero.fast.inputs import EXTRA_SIZES, get_extra_columns, get_inputs
from skatzero.fast.network import RESULTS, Options, create_nets, save_nets
from skatzero.fast.play import choose_discard, get_card_decisions, get_pair_decisions, play
from skatzero.game.utils import get_points

NAMES = ('v0', 'v1', 'v2', 'v3', 'v4', 'v2-64x2-value+winner+points+level+highest', 'v4-96x1-steps+suits+sums')

def random_card(legal):
    return (torch.rand(legal.shape) + legal).argmax(1)

def play_random_games(gametype, deals, choose=random_card, step=None):
    """ Calls step(games, idx, player, legal, discard) before every decision, the deal must not have hand games only """
    games = Games(gametype, deals)
    idx = (~games.blind_hand).nonzero()[:, 0]
    if step:
        step(games, idx, 0, games.hands[idx, 0], True)
    games.discard(idx, (torch.rand(len(idx), 32) + games.hands[idx, 0]).topk(2)[1])
    for _ in range(30):
        legal = games.legal_cards()
        for player in range(3):
            idx = (games.player == player).nonzero()[:, 0]
            if step and len(idx) > 0:
                step(games, idx, player, legal[idx], False)
        games.step(choose(legal))
    return games

def swap_suits(deals, suits):
    """ The same deals with other suits, the jacks stay: suits[i] is the new suit of the cards of suit i """
    cards = torch.tensor([card if card % 8 == 7 else suits[card // 8] * 8 + card % 8 for card in range(32)])
    swapped = {**deals, 'bids': deals['bids'].clone()}
    for key in ('hands', 'skat'):
        swapped[key] = torch.zeros_like(deals[key])
        swapped[key][..., cards] = deals[key]
    swapped['bids'][..., suits] = deals['bids'][..., :4]
    return swapped, cards


class TestInputs(unittest.TestCase):
    def test_extra_inputs(self):
        torch.manual_seed(1)
        for gametype, trump in (('D', 'D'), ('G', 'J')):
            deals = DealGenerator(gametype, seed=1, shuffles=512).deal(60)
            deals['level'][:7] = torch.arange(1, 8)
            count = 0

            def compare(games, idx, player, _, discard):
                nonlocal count
                (obs, history, extra), positions = get_inputs(games, idx, player, discard)
                expected_obs, expected_history, _ = games.features(idx, player, discard)
                self.assertTrue(torch.equal(obs, expected_obs) and torch.equal(history, expected_history))
                values = {name: extra[:, get_extra_columns([name], is_solo=False)].tolist() for name in EXTRA_SIZES}
                for row, game in enumerate(idx.tolist()):
                    trace = [(int(p), CARDS[card]) for p, card in zip(games.trace_players[game, :games.step_nr], games.trace_cards[game, :games.step_nr])]
                    trick = trace[len(trace) // 3 * 3:]
                    others = (1, 2) if player == 0 else (0, 3 - player)
                    self.assertEqual(values['second'][row], [int(player == 2)])
                    self.assertEqual(values['winner'][row], [int(bool(trick) and get_trick_winner(trick, trump) == p) for p in others])
                    self.assertEqual(values['points'][row], [sum(get_points(card) for _, card in trick)])
                    self.assertEqual(values['level'][row], [int(max(deals['level'][game], 2) == level) for level in range(2, 6)] + [int(deals['level'][game] >= 6)])
                    known = {card for _, card in trace} | ({CARDS[card] for card in games.skat[game].nonzero()[:, 0]} if player == 0 and not games.blind_hand[game] else set())
                    highest = set()
                    for suit in 'DHSC' if gametype == 'G' else 'HSC':
                        highest.update([suit + rank for rank in 'ATKQ987' if suit + rank not in known][:1])
                    trumps = ['CJ', 'SJ', 'HJ', 'DJ'] + (['D' + rank for rank in 'ATKQ987'] if gametype == 'D' else [])
                    highest.update([card for card in trumps if card not in known][:1])
                    self.assertEqual({int(position) for position in torch.tensor(values['highest'][row]).nonzero()[:, 0]},
                                     {int(positions[row, CARDS.index(card)]) for card in highest})
                    count += len(trick) > 0
            play_random_games(gametype, deals, step=compare)
            self.assertGreater(count, 60 * 19)
        self.assertEqual(get_extra_columns(['second', 'level', 'winner'], is_solo=True), [1, 2]) # The others are only for the opponents

    def test_unique_suits(self):
        # Other names of the suits change nothing, except if the player knows the same about two suits
        torch.manual_seed(1)
        for gametype, suits in (('D', [0, 3, 1, 2]), ('G', [2, 0, 3, 1])):
            deals = DealGenerator(gametype, seed=2, shuffles=2048).deal(1000)
            swapped_deals, new_cards = swap_suits(deals, suits)
            inputs, choices = [], []

            def remember(games, idx, player, legal, discard):
                result = [get_inputs(games, idx, player, discard, unique_suits) for unique_suits in (False, True)]
                inputs.append([(torch.cat([x.flatten(1).long() for x in x], 1), positions, legal) for x, positions in result])

            def choose(legal):
                choices.append(random_card(legal))
                return choices[-1]
            torch.manual_seed(2)
            first = play_random_games(gametype, deals, choose, remember)
            games = Games(gametype, swapped_deals)
            idx, number, same, other = (~games.blind_hand).nonzero()[:, 0], 0, [0, 0], 0

            def compare(player, discard):
                nonlocal number, other
                for i, unique_suits in enumerate((False, True)):
                    x, positions = get_inputs(games, idx, player, discard, unique_suits)
                    x = torch.cat([part.flatten(1).long() for part in x], 1)
                    expected, expected_positions, _ = inputs[number][i]
                    is_same = (x == expected).all(1) & (positions[:, new_cards] == expected_positions).all(1)
                    same[i] += int(is_same.sum())
                    if unique_suits: # Without the history only suits without any difference are left, then the inputs are the same
                        size = 555 if player == 0 else 573
                        self.assertTrue(torch.equal(torch.cat((x[:, :size], x[:, size+1050:]), 1), torch.cat((expected[:, :size], expected[:, size+1050:]), 1)))
                other += len(idx)
                number += 1
            compare(0, True)
            skat = first.skat[idx].nonzero()[:, 1].view(-1, 2)
            games.discard(idx, new_cards[skat])
            for cards in choices:
                for player in range(3):
                    idx = (games.player == player).nonzero()[:, 0]
                    compare(player, False)
                games.step(new_cards[cards])
            self.assertGreater(same[1], 0.985 * other)
            self.assertLess(same[0], 0.93 * other)


class TestNetworks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)

    def test_names(self):
        options = Options('v3-1024x6-value-steps+winner+suits+sums')
        self.assertEqual((options.version, options.width, options.blocks, options.has_classes, options.has_pairs, options.unique_suits, options.has_sums, options.extras),
                         ('v3', 1024, 6, False, False, True, True, ['second', 'winner']))
        options = Options('v1')
        self.assertEqual((options.width, options.blocks, options.has_classes, options.has_pairs, options.unique_suits, options.has_sums, options.extras),
                         (512, 4, True, True, False, False, ['second']))
        for name in ('v5', 'v2-winner', 'v2+value', 'v2-512', 'v2-', 'v0-value', 'v0+winner', ''):
            with self.assertRaises(ValueError):
                Options(name)

    def test_ratings(self):
        # Every decision has its own values, no matter which other ones are rated at the same time
        deals = DealGenerator('G', seed=1, shuffles=512).deal(40)
        for name in NAMES:
            nets = create_nets('G', name)
            count = 0

            def compare(games, idx, player, legal, discard):
                nonlocal count
                if games.step_nr % 7 or len(idx) < 3:
                    return
                net = nets[int(player > 0)]
                decisions = get_card_decisions(games, idx, player, legal, discard)
                if discard and net.options.has_pairs:
                    decisions = get_pair_decisions(games, idx)
                with torch.no_grad():
                    values = decisions.rate(net)
                    self.assertTrue(torch.equal(values > -math.inf, decisions.legal))
                    self.assertGreater(values[decisions.legal].std(), 0)
                    rows = torch.tensor([2, 0])
                    self.assertTrue(torch.allclose(decisions.select(rows).rate(net), values[rows], atol=1e-3))
                    single = type(decisions)(games, idx[1:2], player, decisions.options[1:2].flip(2), decisions.legal[1:2], discard) # The order of the discards does not matter
                    self.assertTrue(torch.allclose(single.rate(net), values[1:2], atol=1e-3))
                count += 1
            play_random_games('G', deals, step=compare)
            self.assertGreater(count, 9)

    def test_partners(self):
        # The opponents see the cards from their own position: Only the input "second" shows which one it is
        deals = DealGenerator('D', seed=1, shuffles=512).deal(30)
        games = Games('D', deals)
        idx = torch.arange(30)
        (obs, history, extra), _ = get_inputs(games, idx, 1)
        history = torch.rand(30, 10, 105) < 0.2
        players = history.view(30, 30, 35).clone()
        players[:, :, [1, 2]] = players[:, :, [2, 1]]
        extra_second = extra.clone()
        extra_second[:, 0] = 1
        for name in ('v1', 'v2', 'v3', 'v4'):
            net = create_nets('D', name)[1]
            with torch.no_grad():
                net.start.weight[:, 573] = 0
                self.assertEqual(net.extra_columns.tolist(), [0])
                self.assertTrue(torch.allclose(net.encode((obs, history, extra)), net.encode((obs, players.view(30, 10, 105), extra_second)), atol=1e-5))
                self.assertFalse(torch.allclose(net.encode((obs, history, extra)), net.encode((obs, history, extra_second)), atol=1e-5))

    def test_card_history(self):
        def compare(games, idx, player, _, discard):
            if games.step_nr % 4 != 3:
                return
            (_, history, _), positions = get_inputs(games, idx, player, discard)
            planes = network.SkatNet.get_card_history(history.float())
            expected = torch.zeros(len(idx), 16, 32)
            first = 10 - (games.step_nr + 2) // 3 # Tricks are aligned to the end
            for row, game in enumerate(idx.tolist()):
                for step_nr in range(games.step_nr):
                    position = positions[row, games.trace_cards[game, step_nr]]
                    for plane in (first + step_nr // 3, 10 + step_nr % 3, 13 + games.trace_players[game, step_nr]):
                        expected[row, plane, position] = 1
            self.assertTrue(torch.equal(planes, expected))
        play_random_games('D', DealGenerator('D', seed=1, shuffles=512).deal(20), step=compare)

    def test_sums(self):
        nets, calls = create_nets('D', 'v2-32x1+sums'), []
        for net in nets:
            net.start.register_forward_pre_hook(lambda _, inputs: calls.append(inputs[0]))
        def compare(games, idx, player, legal, discard):
            get_card_decisions(games, idx, player, legal, discard).rate(nets[int(player > 0)])
            sums = calls.pop()[:, 555:795] if player == 0 else calls.pop()[:, 574:814]
            solo = games.solo_points[idx] + ((games.skat[idx] & ~games.blind_hand[idx, None]) * games.points).sum(1) * (player == 0)
            expected = (solo, games.opponent_points[idx]) if player == 0 else (games.opponent_points[idx], solo)
            for i, points in enumerate(expected): # 120 inputs: at least 120, at least 119, ..., at least 1 point
                self.assertTrue(torch.equal(sums[:, 120*i:120*i+120], (points[:, None] >= torch.arange(120, 0, -1)).float()))
        with torch.no_grad():
            play_random_games('D', DealGenerator('D', seed=1, shuffles=512).deal(20), step=compare)

    def test_points(self):
        # Certain results give exactly the reward of the game
        for gametype in ('D', 'G'):
            nets = create_nets(gametype, 'v2-32x1')
            points = torch.arange(121).repeat_interleave(8)
            solo, opponents, blind_hand = (torch.arange(len(points)) // i % 2 == 0 for i in (1, 2, 4))
            zeros = {key: torch.zeros((len(points), *shape), dtype=torch.bool) for key, shape in (('hands', (3, 32)), ('skat', (32,)), ('bids', (3, 5)))}
            games = Games(gametype, {**zeros, 'start': points, 'bid_jacks': torch.zeros((len(points), 3), dtype=torch.int64), 'blind_hand': blind_hand})
            games.solo_points, games.solo_has_trick, games.opponent_has_trick = points, solo | (points > 60), opponents
            results = network.get_results(points, games.solo_has_trick, opponents)
            self.assertEqual(results.unique().tolist(), list(range(RESULTS)))
            outputs = torch.zeros(len(points), 5, RESULTS + 1)
            outputs[torch.arange(len(points)), 3, results] = 100
            outputs[:, 3, RESULTS] = (points - 60) / 60
            for net, sign in zip(nets, (1, -1)):
                self.assertTrue(torch.allclose(sign * net.get_points(outputs, blind_hand)[:, 3].double(), games.rewards(is_training=True), atol=1e-4))

    def test_old_networks(self):
        # v0 with the weights of the old networks
        deals = DealGenerator('D', seed=3, shuffles=512).deal(30)
        old = load_nets('models/latest', 'D')
        solo, opponents = create_nets('D', 'v0')
        solo.nets[0].load_state_dict(old[0].state_dict())
        for net, old_net in zip(opponents.nets, old[1:]):
            net.load_state_dict(old_net.state_dict())
        solo.factor, opponents.factor = 1, 4
        def compare(games, idx, player, legal, discard):
            decisions = get_pair_decisions(games, idx) if discard else get_card_decisions(games, idx, player, legal)
            with torch.no_grad():
                self.assertTrue(torch.allclose(decisions.rate(opponents if player else solo), decisions.rate(old[player]), atol=1e-3))
        play_random_games('D', deals, step=compare)
        self.assertTrue(torch.equal(play('D', deals, [solo, opponents, opponents]), play('D', deals, old)))

    def test_discard(self):
        for name in ('v4-64x1', 'v4-64x1-steps'):
            net = create_nets('D', name)[0]
            games = Games('D', DealGenerator('D', seed=1, shuffles=512).deal(50))
            idx = (~games.blind_hand).nonzero()[:, 0]
            hands, skat = games.hands.clone(), games.skat.clone()
            with torch.no_grad():
                cards = choose_discard(games, idx, net)
                self.assertTrue(torch.equal(games.hands, hands) and torch.equal(games.skat, skat))
                self.assertTrue(hands[idx, 0].gather(1, cards).all() and (cards[:, 0] != cards[:, 1]).all())
                if net.options.has_pairs:
                    continue
                first = get_card_decisions(games, idx, 0, hands[idx, 0], discard=True).rate(net).argmax(1)
                self.assertTrue(torch.equal(cards[:, 0], first))
                games.discard(idx, first[:, None])
                inputs, positions = get_inputs(games, idx, 0, discard=True)
                rows = torch.arange(len(idx))
                self.assertTrue(inputs[0][rows, 128 + positions[rows, first]].all()) # The second decision sees the first card in the skat
                self.assertTrue(torch.equal(get_card_decisions(games, idx, 0, games.hands[idx, 0], discard=True).rate(net).argmax(1), cards[:, 1]))

    def test_files_and_duel(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(duel, 'RESULT_FILE', f'{folder}/duels.csv'):
            nets = create_nets('D', 'v2-64x2+winner-steps')
            os.mkdir(f'{folder}/run')
            for version in (5, 10):
                save_nets(f'{folder}/run/net_{version}.pth', 'D', 'v2-64x2+winner-steps', nets)
            self.assertEqual(resolve_source(f'{folder}/run:last'), f'{folder}/run:10')
            loaded = load_nets(f'{folder}/run:first', 'D')
            self.assertIs(loaded[1], loaded[2])
            for net, other in zip(nets, loaded):
                self.assertEqual(net.state_dict().keys(), other.state_dict().keys())
                self.assertTrue(all(torch.equal(a, b) for a, b in zip(net.parameters(), other.parameters())))
                self.assertFalse(other.training)
            with self.assertRaisesRegex(ValueError, 'game type D'):
                load_nets(f'{folder}/run:10', 'G')
            chunks = [range(100, 110), range(110, 115)]
            rewards = duel.duel('D', f'{folder}/run:10', 'models/latest', chunks)
            self.assertEqual(rewards.shape, (15, 3))
            self.assertEqual(rewards[:, 2].tolist(), duel.duel('D', 'models/latest', 'models/latest', chunks)[:, 0].tolist())
            self.assertGreater((rewards[:, 1] - rewards[:, 0]).mean(), 20) # Random weights lose
            swapped = duel.duel('D', 'models/latest', f'{folder}/run:10', chunks)
            self.assertEqual(swapped[:, :2].tolist(), rewards[:, [1, 0]].tolist())
            with_discards = duel.duel('D', 'models/latest', 'models/latest', chunks, discards=f'{folder}/run:10')
            self.assertLess(with_discards[:, 0].mean(), rewards[:, 2].mean())

if __name__ == '__main__':
    unittest.main()
