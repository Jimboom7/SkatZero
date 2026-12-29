import contextlib
import csv
import io
import math
import os
import shutil
import tempfile
import unittest
from unittest.mock import patch

import torch

import compare_nets
from skatzero.dmc.neural_net import DMCNetGrown
from skatzero.evaluation import duel
from skatzero.evaluation.vec_engine import load_nets
from skatzero.fast import distill, trainer
from skatzero.fast.deals import DealGenerator
from skatzero.fast.distill import Distiller
from skatzero.fast.engine import Games

LATEST = os.path.abspath('models/latest')

def use_teacher(student, gametype):
    """ v0 with the weights of models/latest """
    old = load_nets(LATEST, gametype)
    for solo, opponents in (student.nets, student.averages):
        solo.nets[0].load_state_dict(old[0].state_dict())
        opponents.nets[0].load_state_dict(old[1].state_dict())
        opponents.nets[1].load_state_dict(old[2].state_dict())
        solo.factor, opponents.factor = 1, 4


class TestDistiller(unittest.TestCase):
    def setUp(self): # It writes into models/checkpoints of the current folder
        self.folder = tempfile.TemporaryDirectory()
        self.old_folder = os.getcwd()
        os.chdir(self.folder.name)
        output = contextlib.redirect_stdout(io.StringIO())
        self.output = output.__enter__()
        self.addCleanup(output.__exit__, None, None, None)

    def tearDown(self):
        os.chdir(self.old_folder)
        self.folder.cleanup()

    @staticmethod
    def get_distiller(nets=('v2-32x1',), gametype='D', name='test', **options):
        return Distiller(gametype, name, list(nets), [LATEST], **{'num_games': 32, 'test_games': 16, 'batch_size': 64, 'amp': False, 'device': 'cpu', 'seed': 0, **options})

    def test_teacher_makes_no_errors(self):
        # Everything has to fit together: order of the cards, inputs, values, losses and evaluation
        for gametype in ('D', 'G'):
            fast = self.get_distiller(('v0', 'v2-32x1-steps+suits'), gametype, gametype, num_games=60, test_games=60)
            student = fast.students[0]
            before = fast.evaluate(student)
            self.assertGreater(min(before[key] for key in ('lost_solo', 'lost_opponents', 'lost_discard')), 3)
            use_teacher(student, gametype)
            values = fast.evaluate(student)
            for key in ('lost_solo', 'lost_opponents', 'lost_discard', 'error_solo', 'error_opponents'):
                self.assertLess(values[key], 0.01)
            self.assertLess(values['result_solo'], before['result_solo'])
            samples = fast.play(fast.deals.deal(60))
            with torch.no_grad():
                for net, kind in ((0, 'solo'), (0, 'pairs'), (1, 'opponents')):
                    losses = fast.get_losses(student, student.nets[net], samples[False, kind])
                    self.assertLess(max(losses['values'].max(), losses['choice'].abs().max(), losses['auxiliary'].max()), 1e-3) # Without auxiliary outputs
                    self.assertGreater(losses['results'].mean(), 0.1)

    def test_samples(self):
        for gametype in ('D', 'G'):
            fast = self.get_distiller(('v2-32x1', 'v2-32x1-steps', 'v2-32x1+suits'), gametype, gametype)
            n, deals = 80, fast.deals.deal(80)
            with patch.object(distill, 'Games') as games_class:
                games_class.side_effect = lambda *args: games_class.games.append(Games(*args)) or games_class.games[-1]
                games_class.games = []
                samples = fast.play(deals, noisy_games=0)
            games = games_class.games[0] # At the end
            self.assertEqual(set(samples), {(order, kind) for order in (False, True) for kind in ('solo', 'opponents', 'pairs', 'steps')})
            hand_games = int(deals['blind_hand'].sum())
            self.assertGreater(hand_games, 0)
            for order in (False, True):
                self.assertEqual([len(samples[order, kind]['choice']) for kind in ('pairs', 'steps')], [n - hand_games, 2 * (n - hand_games)])

            # The same decisions as in the training
            count = 0
            check = Games(gametype, deals)
            idx = (~games.blind_hand).nonzero()[:, 0]
            check.discard(idx, games.skat[idx].nonzero()[:, 1].view(-1, 2))
            for step_nr in range(30):
                decisions = (check.legal_cards().sum(1) > 1) | ((step_nr < 3) & check.blind_hand & (check.player == 0)) | (step_nr == 27)
                count += int(decisions.sum())
                check.step(games.trace_cards[:, step_nr])
            self.assertEqual(sum(len(samples[False, kind]['choice']) for kind in ('solo', 'opponents')), count)

            rewards = games.rewards(is_training=True)
            points = games.solo_points + (games.skat * games.points).sum(1)
            for (order, kind), sample in samples.items():
                legal = sample['values'] > -math.inf
                rows = torch.arange(len(legal))
                own = sample['obs'][:, :32]
                self.assertTrue(sample['is_valid'].all()) # No random cards
                self.assertLessEqual(set(zip(sample['points'].tolist(), sample['blind_hand'].tolist())), set(zip(points.tolist(), games.blind_hand.tolist())))
                self.assertLessEqual({round(value, 3) for value in fast.get_rewards(sample).tolist()}, {round(value, 3) for value in rewards.tolist()})
                self.assertTrue(legal[rows, sample['choice']].all())
                if kind == 'pairs':
                    self.assertTrue(own.gather(1, sample['options'].flatten(1)).all())
                    self.assertTrue((sample['values'].argmax(1) == sample['choice']).all())
                else:
                    self.assertFalse((legal & ~own).any())
                    self.assertTrue((sample['values'][rows, sample['choice']] == sample['values'].amax(1)).all())

                # Hidden cards: Together they are the "others" of the features
                others = sample['obs'][:, 32:64]
                self.assertTrue(torch.equal(sample['places'] < 3, others))
                counts = torch.stack([(sample['places'] == place).sum(1) for place in range(3)], 1)
                hand = own.sum(1)
                if kind == 'opponents':
                    self.assertTrue((counts[:, 2] == 2).all() and ((hand[:, None] - counts[:, :2]).abs() <= 1).all())
                else:
                    self.assertTrue(torch.equal(counts[:, 2], 2 * sample['blind_hand']))
                    self.assertTrue(((hand.clamp(max=10)[:, None] - counts[:, :2]).abs() <= 1).all())
                card_points = torch.tensor([0, 0, 0, 3, 4, 10, 11, 2]).repeat(4)
                self.assertTrue(torch.equal((sample['gets_card'] * card_points).sum(1), sample['points']))
                self.assertTrue(sample['is_open'][own | others].all()) # Also the cards of the current trick
                self.assertTrue(torch.equal(sample['is_open'].sum(1) - (own | others).sum(1), sample['obs'][:, 64:128 if kind == 'opponents' else 160].sum(1))) # Known skat

            # Discards one after the other have the values of the pairs
            pairs, steps = samples[False, 'pairs'], samples[False, 'steps']
            values = {(tuple(hand), *sorted(option)): value for hand, options, row in zip(pairs['obs'][:, :32].tolist(), pairs['options'].tolist(), pairs['values'].tolist())
                      for option, value in zip(options, row)}
            is_first = steps['obs'][:, :32].sum(1) == 12
            self.assertEqual(int(is_first.sum()), n - hand_games)
            for row in is_first.nonzero()[:, 0].tolist():
                hand = tuple(steps['obs'][row, :32].tolist())
                for card in range(32):
                    expected = max((value for (other_hand, *option), value in values.items() if other_hand == hand and card in option), default=-math.inf)
                    self.assertEqual(steps['values'][row, card], expected)
            second = steps['obs'][~is_first]
            self.assertTrue((second[:, 128:160].sum(1) == 1).all() and second[:, 530].all()) # One card in the skat, still discarding
            best = steps['values'][~is_first].amax(1).sort()[0]
            self.assertTrue(torch.equal(best, pairs['values'].amax(1).sort()[0]))

    def test_random_cards(self):
        fast = self.get_distiller()
        deals = fast.deals.deal(300)
        with patch.object(distill, 'NOISE', 0.3):
            samples = fast.play(deals, noisy_games=1)
        solo, pairs = samples[False, 'solo'], samples[False, 'pairs']
        is_best = solo['values'][torch.arange(len(solo['choice'])), solo['choice']] == solo['values'].amax(1)
        self.assertTrue(0.7 < is_best.float().mean() < 0.95) # Some random cards are the best one
        cards = solo['obs'][:, :32].sum(1)
        self.assertLess(solo['is_valid'][cards == 10].float().mean(), 0.1)
        self.assertGreater(solo['is_valid'][cards == 2].float().mean(), 0.35)
        self.assertLess(pairs['is_valid'].float().mean(), 0.05)
        forced = (solo['values'] > -math.inf).sum(1) == 1 # No random cards, even with 100 %
        self.assertGreater(forced.sum(), 0)
        with patch.object(distill, 'NOISE', 1):
            samples = fast.play(deals, noisy_games=1)
        for sample in (samples[False, 'solo'], samples[False, 'opponents']):
            forced = (sample['values'] > -math.inf).sum(1) == 1
            last = sample['obs'][:, :32].sum(1) == 2
            self.assertTrue(sample['is_valid'][~forced & last & (sample['obs'][:, 64:128].sum(1) == 2)].all()) # Nothing random after it, the last trick has only forced cards
        wrong = pairs['values'][torch.arange(len(pairs['choice'])), pairs['choice']] < pairs['values'].amax(1)
        self.assertAlmostEqual(wrong.float().mean().item(), 0.3, delta=0.09)
        with patch.object(distill, 'NOISE', 0.3):
            share = fast.play(deals, noisy_games=0.5)[False, 'pairs']['is_valid'].float().mean()
        self.assertAlmostEqual(share.item(), 0.5, delta=0.1)

    def test_random_discards(self):
        # The result of a game says nothing about the first card if the second one was random
        fast = self.get_distiller(('v2-32x1-steps',))
        with patch.object(distill, 'NOISE', 0.05):
            samples = fast.play(fast.deals.deal(700), noisy_games=1)
        pairs, steps = samples[False, 'pairs'], samples[False, 'steps']
        n, parts = len(pairs['choice']), []
        for size in (len(part) for part in torch.arange(n).split(fast.discard_batch)): # In every batch all first cards, then all second ones
            parts.append(torch.arange(2 * size).view(2, size) + sum(2 * part.shape[1] for part in parts))
        first, second = (steps['is_valid'][rows] for rows in torch.cat(parts, 1))
        self.assertTrue(torch.equal(second, pairs['is_valid']))
        self.assertFalse((first & ~second).any())
        lost = pairs['values'].amax(1) - pairs['values'][torch.arange(n), pairs['choice']]
        self.assertGreater((second & ~first).sum(), 2) # Random discard without random cards later
        self.assertGreater((lost[second & ~first] > 0).float().mean(), 0.7)
        self.assertEqual(lost[first].max(), 0)

    def test_student_games(self):
        # The student is the opposite of the teacher, so its games are easy to recognize
        for net in ('v0', 'v0-steps'):
            fast = self.get_distiller((net,), name=net, student_games=0.5)
            student, rows = fast.students[0], lambda sample: torch.arange(len(sample['choice']))
            use_teacher(student, 'D')
            for nets in student.averages:
                nets.factor *= -1
            samples = fast.play(fast.deals.deal(400), noisy_games=0, student=student)
            for kind in ('solo', 'opponents') + (('pairs',) if net == 'v0' else ()):
                sample = samples[False, kind]
                legal = sample['values'] > -math.inf
                values = sample['values'][rows(sample), sample['choice']]
                is_best, is_worst = values == sample['values'].amax(1), values == sample['values'].masked_fill(~legal, math.inf).amin(1)
                self.assertTrue((is_best | is_worst).all())
                self.assertAlmostEqual((is_worst & ~is_best).float().mean().item(), 0.5, delta=0.13)

    def test_learning(self):
        # Networks with all options learn the values of a few games
        torch.manual_seed(0)
        fast = self.get_distiller(('v2-128x2', 'v4-128x2-value-steps+suits+winner+points'), num_games=40, test_games=40, learning_rate=0.002)
        samples = fast.test_samples
        for student in fast.students:
            before = fast.evaluate(student)
            losses = [fast.learn(student, samples) for _ in range(40)]
            after = fast.evaluate(student)
            for key, share in (('lost_solo', 0.35), ('lost_opponents', 0.35), ('lost_discard', 0.35), ('error_solo', 0.8), ('error_opponents', 0.8)): # The choice comes first
                self.assertLess(after[key], share * before[key], (student.name, key))
            for key in ('values_loss', 'choice_loss', 'results_loss', 'auxiliary_loss'):
                self.assertLess(losses[-1][key], 0.8 * losses[0][key], (student.name, key))
            self.assertEqual(student.updates[0], 40 * (len(samples[student.nets[0].unique_suits, 'solo']['choice']) // 64))

    def test_learning_rate(self):
        fast = self.get_distiller(frames=100)
        rates = []
        for million in (0, 1, 2, 50, 100):
            fast.frames = million * trainer.MILLION
            rates.append(fast.set_learning_rate())
            self.assertEqual({group['lr'] for optimizer in fast.students[0].optimizers for group in optimizer.param_groups}, {rates[-1]})
        self.assertAlmostEqual(rates[0], 0.00005, 8)
        self.assertAlmostEqual(rates[1], 0.00055, 6)
        self.assertAlmostEqual(rates[2], 0.001, 5)
        self.assertAlmostEqual(rates[3], 0.000505, 6)
        self.assertAlmostEqual(rates[4], 0.00001, 8)

    def test_run_and_continue(self):
        nets = ('v0', 'v2-32x1', 'v4-32x1-steps')
        with patch.object(trainer, 'MILLION', 1000): # Whole run in seconds
            fast = self.get_distiller(nets, frames=2, save_interval=1)
            fast.start()
            self.assertGreaterEqual(fast.frames, 2000)
            for net in nets:
                self.assertEqual(sorted(os.listdir(f'models/checkpoints/test/{net}')), ['net_1.pth', 'net_2.pth'])
                loaded = load_nets(f'test/{net}:last', 'D')
                self.assertTrue(all(torch.equal(a, b) for a, b in zip(loaded[0].parameters(), fast.students[nets.index(net)].averages[0].parameters())))
            with open('models/checkpoints/test/log.csv', encoding='utf-8') as file:
                rows = list(csv.DictReader(file))
            self.assertEqual([row['net'] for row in rows], list(nets) * (len(rows) // 3))
            self.assertLess(float(rows[-1]['learning_rate']), float(rows[0]['learning_rate']))

            again = self.get_distiller(nets, frames=3)
            self.assertEqual((again.frames, again.seconds), (fast.frames, fast.seconds))
            for student, other in zip(fast.students, again.students):
                self.assertEqual((student.updates, student.seconds), (other.updates, other.seconds))
                for part, other_part in zip(student.get_parts(), other.get_parts()):
                    a, b = part.state_dict(), other_part.state_dict()
                    if 'state' in a: # Optimizer
                        a, b = ({(i, key): value for i, values in state['state'].items() for key, value in values.items()} for state in (a, b))
                        self.assertGreater(len(a), 0)
                    self.assertEqual(a.keys(), b.keys())
                    self.assertTrue(all(torch.equal(a[key], b[key]) for key in a))
            again.start()
            self.assertGreaterEqual(again.frames, 3000)
            for change in ({'nets': ('v2-32x1',)}, {'student_games': 0.5}, {'learning_rate': 0.01}, {'batch_size': 32}):
                with self.assertRaisesRegex(ValueError, 'Please use the same options'):
                    self.get_distiller(**{'nets': nets, **change})
            with patch.dict(distill.WEIGHTS, choice=2), self.assertRaisesRegex(ValueError, 'choice 2'): # Other version of the program
                self.get_distiller(nets)
            os.remove(f'models/checkpoints/test/{nets[1]}/net_3.pth') # Stopped after saving state.tar
            self.get_distiller(nets)
            loaded = load_nets(f'test/{nets[1]}:3', 'D')
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(loaded[2].parameters(), again.students[1].averages[1].parameters())))
            with self.assertRaisesRegex(ValueError, 'only be used once'):
                self.get_distiller(('v2', 'v2'), name='twice')
            with self.assertRaisesRegex(ValueError, 'game type D'):
                self.get_distiller(nets, 'G')

        # Only one network: without a subfolder
        with patch.object(trainer, 'MILLION', 1000):
            self.get_distiller(name='single_D', frames=1).start()
        self.assertEqual(sorted(os.listdir('models/checkpoints/single_D')), ['log.csv', 'net_1.pth', 'state.tar'])
        with self.assertRaisesRegex(ValueError, 'game type'):
            self.get_distiller(name='single_D', gametype='G')
        os.makedirs('models/checkpoints/other')
        with open('models/checkpoints/other/model.tar', 'w', encoding='utf-8'):
            pass
        with self.assertRaisesRegex(ValueError, 'another name'):
            self.get_distiller(name='other')
        os.rename('models/checkpoints/other/model.tar', 'models/checkpoints/other/log.csv') # A run that stopped before the first checkpoint can start again
        self.get_distiller(name='other')

    def test_compare_nets(self):
        with patch.object(trainer, 'MILLION', 1000):
            for nets, name in ((('v2-32x1', 'v4-32x1'), 'several_D'), (('v2-32x1',), 'one_D')):
                fast = self.get_distiller(nets, name=name, frames=1)
                fast.start()
        def results(gametype, source_a, *_, **__): # The second network is better
            score = 10 if 'v4' in source_a else -5
            return torch.tensor([[70., 70 - score, 70]] * 9 + [[-130, -130, -130]]).numpy()
        with patch.object(duel, 'duel', results), patch('sys.argv', ['compare_nets.py', 'D', 'several_D', '--deals', '10']):
            compare_nets.main()
        with open('testresults/several_D.csv', encoding='utf-8') as file:
            rows = list(csv.DictReader(file))
        self.assertEqual([(row['net'], float(row['score']), float(row['compared to v4-32x1'])) for row in rows], [('v4-32x1', 9, 0), ('v2-32x1', -4.5, -13.5)])
        self.assertAlmostEqual(float(rows[1]['compared to v4-32x1 error']), 15 * 0.09 ** 0.5 / 10 ** 0.5, 3)
        self.assertGreater(float(rows[0]['lost_opponents']), 0)
        with open('testresults/duels.csv', encoding='utf-8') as file:
            self.assertEqual([(row['A'], row['B']) for row in csv.DictReader(file)], [(f'several_D/{net}:1', LATEST) for net in ('v2-32x1', 'v4-32x1')])
        with patch.object(duel, 'duel', results), patch('sys.argv', ['compare_nets.py', 'D', 'several_D', '--deals', '10', '--base', 'v2-32x1']):
            compare_nets.main()
        self.assertRegex(self.output.getvalue().splitlines()[-4], r'v4-32x1 .* \+13.50 \+- 1.42 ')
        with patch('sys.argv', ['compare_nets.py', 'D', 'one_D', '--deals', '3', '--processes', '1']): # A real duel
            compare_nets.main()
        self.assertIn('v2-32x1', self.output.getvalue().splitlines()[-3])
        for arguments, message in (['no_run_D'], 'not found'), (['one_D', '--version', '7'], 'net_7|7.pth'), (['one_D', '--base', 'v1'], 'v1 is not one of'), ([os.path.dirname(LATEST)], 'no distillation'):
            with patch('sys.argv', ['compare_nets.py', 'D', *arguments]), self.assertRaisesRegex(SystemExit, message):
                compare_nets.main()

    def test_unstable_network_is_left_out(self):
        nets = ('v2-32x1', 'v4-32x1', 'v1-32x1')
        with patch.object(trainer, 'MILLION', 1000):
            fast = self.get_distiller(nets, frames=2, save_interval=1)
            fast.train_step()
            fast.save()
            with torch.no_grad():
                fast.students[1].nets[1].places.bias[0] = math.inf
            fast.save()
            self.assertEqual([student.is_stable for student in fast.students], [True, False, True])
            with torch.no_grad():
                fast.students[0].averages[0].start.bias[0] = math.nan # Found by the evaluation
            fast.start()
            self.assertEqual([student.is_stable for student in fast.students], [False, False, True])
            self.assertEqual([len(os.listdir(f'models/checkpoints/test/{net}')) for net in nets], [1, 1, len(os.listdir(f'models/checkpoints/test/{nets[2]}'))])
            self.assertTrue(os.path.isfile(f'models/checkpoints/test/{nets[2]}/net_2.pth'))
            again = self.get_distiller(nets, frames=3)
            self.assertEqual([student.is_stable for student in again.students], [False, False, True])
            again.start()
        with open('models/checkpoints/test/log.csv', encoding='utf-8') as file:
            self.assertEqual({row['net'] for row in csv.DictReader(file)}, {nets[2]})
        # Networks without files can not be compared
        shutil.rmtree(f'models/checkpoints/test/{nets[0]}')
        with patch('sys.argv', ['compare_nets.py', 'D', 'test', '--version', '3', '--deals', '2', '--processes', '1', '--base', nets[0]]):
            compare_nets.main()
        self.assertIn('compared to v1-32x1', self.output.getvalue()) # Instead of the missing one
        self.assertIn('v2-32x1 is left out', self.output.getvalue())
        self.assertIn('v4-32x1 is left out', self.output.getvalue())

    def test_unstable_training_is_not_saved(self):
        fast = self.get_distiller()
        with torch.no_grad():
            fast.students[0].averages[1].start.bias[0] = math.nan
        fast.end_frames = 1
        with self.assertRaises(FloatingPointError):
            fast.start()
        with self.assertRaises(FloatingPointError):
            fast.save()
        self.assertEqual(os.listdir('models/checkpoints/test'), [])

    def test_several_teachers(self):
        fast = self.get_distiller()
        fast.teacher = [load_nets(LATEST, 'D'), load_nets(LATEST, 'D')]
        with torch.no_grad():
            for net in fast.teacher[1]:
                net.fc_layers[-1].bias += 3
        deals = DealGenerator('D', seed=5, shuffles=512).deal(20)
        mean = fast.play(deals, noisy_games=0)
        fast.teacher = fast.teacher[:1]
        single = fast.play(deals, noisy_games=0)
        for kind, difference in (('solo', 1.5), ('opponents', 6), ('pairs', 1.5)): # Opponents: 4 times the value of the old network
            legal = single[False, kind]['values'] > -math.inf
            self.assertTrue(torch.allclose(mean[False, kind]['values'][legal], single[False, kind]['values'][legal] + difference, atol=1e-3))

    def test_grown_teacher(self):
        # Directly after adding blocks (train_fast.py --grow) the values are the same
        trainer.FastTrainer('D', 'grown_D', init=LATEST, grow=(32, 1), ema=0.999, num_games=8, device='cpu')
        old = self.get_distiller()
        grown = Distiller('D', 'other', ['v2-32x1'], ['grown_D:last_ema'], num_games=32, test_games=16, batch_size=64, amp=False, device='cpu')
        self.assertIsInstance(grown.teacher[0][0], DMCNetGrown)
        self.assertEqual(grown.options['--teacher'], ['grown_D:0_ema'])
        for kind in ('solo', 'opponents', 'pairs'):
            self.assertTrue(torch.allclose(old.test_samples[False, kind]['values'], grown.test_samples[False, kind]['values'], atol=1e-3))
        grown.train_step()

if __name__ == '__main__':
    unittest.main()
