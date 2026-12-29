import contextlib
import csv
import io
import math
import os
import shutil
import signal
import tempfile
import threading
import unittest
from collections import deque
from unittest.mock import patch

import numpy as np
import torch

from skatzero.dmc.neural_net import DMCNetGrown
from skatzero.dmc.trainer import learn
from skatzero.env.feature_transformations import convert_card_to_action_id, get_card_encoding
from skatzero.env.skat import SkatEnv
from skatzero.evaluation.duel import duel
from skatzero.evaluation.simulation import load_model
from skatzero.evaluation.vec_engine import CARDS, deal_cards
from skatzero.fast import trainer
from skatzero.fast.coach import Coach
from skatzero.fast.trainer import MILLION, RAMP, WARMUP, FastTrainer

LATEST = os.path.abspath('models/latest')

def same_weights(net, other):
    return all(torch.equal(a, b) for a, b in zip(net.parameters(), other.parameters()))

def spy(target, name, calls):
    """ Records arguments and result of every call of target.name """
    original = getattr(target, name)
    def function(*args, **kwargs):
        result = original(*args, **kwargs)
        calls.append((args, kwargs, result))
        return result
    setattr(target, name, function)


class TrainerTest(unittest.TestCase):
    def setUp(self): # The trainer writes into models/checkpoints of the current folder
        self.folder = tempfile.TemporaryDirectory()
        self.old_folder = os.getcwd()
        os.chdir(self.folder.name)
        torch.manual_seed(0)
        output = contextlib.redirect_stdout(io.StringIO())
        output.__enter__()
        self.addCleanup(output.__exit__, None, None, None)

    def tearDown(self):
        os.chdir(self.old_folder)
        self.folder.cleanup()

    @staticmethod
    def get_trainer(gametype='D', name='test', **options):
        return FastTrainer(gametype, name, **{'num_games': 32, 'device': 'cpu', 'seed': 0, **options})


class TestSelfPlay(TrainerTest):
    def test_same_data_as_old_trainer(self):
        n = 25
        for gametype in ('D', 'G'):
            fast = self.get_trainer(gametype, f'data_{gametype}', init=LATEST, exp_epsilon=0)
            deals = {key: torch.from_numpy(value) for key, value in deal_cards(gametype, range(8, 8 + n)).items()}
            data, games = fast.play(deals)

            # The same games again with the old environment, collected like in act() of the old trainer
            env = SkatEnv(seed=7, gametype=gametype)
            old_agents = [load_model(f'{LATEST}/{gametype}_{p}.pth') for p in range(3)]
            expected = [[], [], []]
            for i in range(n):
                state, player = env.reset()
                cards = [CARDS[card] for card in games.trace_cards[i]]
                samples = []
                if not games.blind_hand[i]:
                    env.game.state = env.game.get_state(0)
                    discards = [CARDS[card] for card in games.skat[i].nonzero()[:, 0]]
                    pair = next(pair for pair in env.game.state['actions'] if set(pair) == set(discards))
                    samples.append((0, env.extract_state(env.game.state), convert_card_to_action_id(pair, get_card_encoding(env.game.state)), False))
                    state = env.extract_state(env.game.druecken(pair))
                for step, card in enumerate(cards):
                    action = convert_card_to_action_id(card, get_card_encoding(env.game.state))
                    is_used = (step < 3 and player == 0 and env.game.round.blind_hand) or step == 27 # Values which are used by the bidding and the api
                    samples.append((player, state, action, is_used))
                    state, player = env.step(action)
                payoffs = env.get_rewards(True)
                for p, state, action, is_used in samples:
                    if len(state['legal_actions']) > 1 or is_used: # Only difference to the old trainer: without the other forced cards
                        expected[p].append((state['obs'], state['history'].flatten(), state['legal_actions'][action], np.float32(payoffs[p])))
                        keys, values = old_agents[p].predict(state)
                        self.assertGreater(values[list(keys).index(action)], values.max() - 0.01) # Best card for the old agent

            for p in range(3):
                obs, history, action, target = data[p]
                rows = sorted(np.concatenate((o, h, a)).tobytes() + t.tobytes() for o, h, a, t in expected[p])
                fast_rows = torch.cat((obs, history.flatten(1), action), 1).numpy().astype(np.int8)
                self.assertEqual(sorted(row.tobytes() + t.tobytes() for row, t in zip(fast_rows, target.numpy())), rows)

    def test_exploration(self):
        # The best card of this network is always the last one in the order of the features
        fast = self.get_trainer(exp_epsilon=0.5, amp=True)
        used_amp = set()
        for net in fast.nets:
            net.action_values = lambda obs, history, rows, *cards, amp: used_amp.add(amp) or cards[0].float()
        data, _ = fast.play(fast.deals.deal(600))
        self.assertEqual(used_amp, {True})
        ranks = []
        for obs, history, action, _ in data:
            own = obs[:, :32]
            self.assertFalse((action & ~own).any())
            first = (history.flatten(1).sum(1) == 0) & (own.sum(1) == 10) # First card of the game: All 10 cards are legal
            ranks += (own[first] & (torch.arange(32) > action[first].int().argmax(1, keepdim=True))).sum(1).tolist() # Number of better cards
        counts = np.bincount(ranks, minlength=10)
        self.assertEqual(counts.sum(), 600)
        self.assertAlmostEqual(counts[0] / 600, 0.55, delta=0.07) # Half of the cards is random, the best one is chosen by chance too
        self.assertGreater(counts[1:].min(), 12) # Expected: 30


class TestLearning(TrainerTest):
    def test_same_update_as_old_trainer(self):
        fast = self.get_trainer(init=LATEST, num_games=64, batch_size=300)
        fast.warmup = 0
        old = self.get_trainer(name='old', init=LATEST)
        data, _ = fast.play(fast.deals.deal(64))
        for position in range(3):
            samples = [x[:300] for x in data[position]]
            obs, history, action, target = (x.reshape(20, 15, *x.shape[1:]) for x in samples)
            batch = {'state': obs, 'history': history, 'action': action, 'target': target, 'episode_return': target, 'done': torch.ones(20, 15, dtype=torch.bool)}
            for _ in range(2):
                loss, updates = fast.learn(position, *samples)
                stats = learn(position, {}, old.model.get_agent(position), batch, old.optimizers[position], 'cpu', 40, [deque(maxlen=100) for _ in range(3)], threading.Lock())
                self.assertEqual(updates, 1)
                self.assertAlmostEqual(loss.item(), stats[f'loss_{position}'], delta=0.01 * loss.item())
            start = load_model(f'{LATEST}/D_{position}.pth').net
            for before, a, b in zip(start.parameters(), fast.nets[position].parameters(), old.nets[position].parameters()):
                self.assertGreater((a - before).abs().max(), 1e-4)
                self.assertTrue(torch.allclose(a, b, rtol=0, atol=2e-5))

    def test_batches(self):
        fast = self.get_trainer(batch_size=100)
        def get_batches(n): # The first features are the number of the sample
            obs = torch.zeros((n, 555), dtype=torch.bool)
            obs[:, :8] = torch.arange(n)[:, None] >> torch.arange(8) & 1 == 1
            calls = []
            fast.forward[0] = lambda *args: calls.append((args[0][:, :8].int() << torch.arange(8)).sum(1).tolist()) or fast.nets[0](*args)
            _, updates = fast.learn(0, obs, torch.zeros((n, 10, 105)), torch.zeros((n, 32)), torch.zeros(n))
            self.assertEqual(updates, len(calls))
            return calls
        batches = get_batches(250)
        self.assertEqual([len(batch) for batch in batches], [100, 100]) # Only complete ones
        self.assertEqual(len(set(batches[0] + batches[1])), 200)
        self.assertGreater(max(batches[0]), 200) # Random order
        self.assertEqual([sorted(batch) for batch in get_batches(60)], [list(range(60))])

    def test_averaged_weights(self):
        fast = self.get_trainer(ema=0.75, batch_size=50)
        before = [weights.clone() for weights in fast.nets[2].parameters()]
        data, _ = fast.play(fast.deals.deal(16))
        fast.learn(2, *(x[:50] for x in data[2]))
        for old, new, average in zip(before, fast.nets[2].parameters(), fast.ema_nets[2].parameters()):
            self.assertGreater((new - old).abs().max(), 0)
            self.assertTrue(torch.allclose(average, 0.75 * old + 0.25 * new, atol=1e-7))

    def test_learning_rate(self):
        fast = self.get_trainer(frames=100, decay_frames=20)
        for fast.frames, expected in ((0, 1e-4), (80 * MILLION, 1e-4), (85 * MILLION, 1e-5 + 9e-5 * (2 + 2 ** 0.5) / 4), (90 * MILLION, 5.5e-5), (100 * MILLION, 1e-5)):
            self.assertAlmostEqual(fast.set_learning_rate(), expected, 9)
            self.assertEqual({optimizer.param_groups[0]['lr'] for optimizer in fast.optimizers}, {fast.set_learning_rate()})

    def test_train_step(self):
        # The parts get the right data from each other
        fast = self.get_trainer(init=LATEST, num_games=48, coach=True, beta_frames=0, batch_size=100)
        fast.warmup = 1
        before, deals_calls, play_calls, learn_calls = [w.clone() for w in fast.nets[0].parameters()], [], [], []
        spy(fast.coach, 'choose_deals', deals_calls)
        spy(fast, 'play', play_calls)
        spy(fast.coach, 'learn', learn_calls)
        stats = fast.train_step()
        (_, n, beta), _, (deals, unfiltered) = deals_calls[0]
        self.assertEqual((n, beta), (48, 0.1))
        self.assertIs(play_calls[0][0][0], deals)
        self.assertIs(play_calls[0][0][1], unfiltered)
        won = play_calls[0][2][1].rewards(True) > 0
        self.assertTrue(0 < won.sum() < 48)
        self.assertIs(learn_calls[0][0][0], deals)
        self.assertTrue(torch.equal(learn_calls[0][0][1], won))
        self.assertAlmostEqual(stats['won'].item(), won[unfiltered].float().mean().item(), 5)
        self.assertNotAlmostEqual(stats['won'].item(), won.float().mean().item(), 5)
        self.assertEqual(fast.frames, 48 * 30 + int((~deals['blind_hand']).sum()))

        # Warm-up: At first only the optimizer collects statistics
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(before, fast.nets[0].parameters())))
        self.assertGreater(fast.optimizers[0].state_dict()['state'][0]['square_avg'].sum(), 0)
        self.assertEqual(fast.warmup, 0)
        fast.train_step()
        self.assertFalse(torch.equal(before[0], fast.nets[0].fc_layers[0].weight))


class TestRuns(TrainerTest):
    def test_run(self):
        with patch.object(trainer, 'MILLION', 1000): # Whole run in seconds
            fast = self.get_trainer(frames=4, save_interval=2, decay_frames=2)
            fast.start()
        self.assertGreaterEqual(fast.frames, 4000)
        self.assertEqual(sorted(os.listdir('models/checkpoints/test')),
                         sorted(['log.csv', 'model.tar'] + [f'{p}_{version}.pth' for p in range(3) for version in (0, 2, 4)]))
        with open('models/checkpoints/test/log.csv', encoding='utf-8') as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 2)
        self.assertLess(float(rows[1]['learning_rate']), float(rows[0]['learning_rate']))

    def test_continue(self):
        options = {'coach': True, 'ema': 0.9, 'beta_frames': 1, 'num_games': 16}
        fast = self.get_trainer(init=LATEST, **options)
        self.assertEqual(fast.warmup, WARMUP)
        fast.train_step()
        fast.warmup = 0
        fast.train_step()
        fast.warmup, fast.seconds = 7, 5
        fast.save()
        again = self.get_trainer(**options)
        self.assertEqual((fast.frames, 0, 5, 7), (again.frames, again.start_frames, again.seconds, again.warmup))
        self.assertGreater(fast.frames, 0)
        for a, b in zip(fast.nets + fast.ema_nets + [fast.coach.net], again.nets + again.ema_nets + [again.coach.net]):
            self.assertTrue(same_weights(a, b))
        self.assertFalse(same_weights(fast.nets[0], fast.ema_nets[0]))
        for a, b in zip(fast.optimizers + [fast.coach.optimizer], again.optimizers + [again.coach.optimizer]):
            a, b = a.state_dict()['state'], b.state_dict()['state']
            self.assertGreater(len(a), 0)
            self.assertEqual(a.keys(), b.keys())
            self.assertTrue(all(torch.equal(torch.as_tensor(value), torch.as_tensor(b[i][key])) for i in a for key, value in a[i].items()))
        # Changed or forgotten options would spoil a comparison
        for change in ({'coach': False}, {'ema': 0}, {'beta': 0.2}, {'decay_frames': 5}, {'init': 'models/other'}):
            with self.assertRaisesRegex(ValueError, 'Please use the same options'):
                self.get_trainer(**{**options, **change})
        again.save() # Without init, but it still belongs to the run
        self.get_trainer(init=LATEST, **options)
        with self.assertRaises(ValueError):
            self.get_trainer(**{**options, 'init': 'models/other'})

        # A new run from the folder of this one
        other = self.get_trainer(name='other', init='test', ema=0.9)
        self.assertEqual((other.frames, other.start_frames, other.seconds, other.warmup), (fast.frames, fast.frames, 0, 7))
        for p in range(3):
            self.assertTrue(same_weights(load_model(f'models/checkpoints/other/{p}_0.pth').net, fast.nets[p]))
            self.assertTrue(same_weights(load_model(f'models/checkpoints/other/{p}_0_ema.pth').net, fast.ema_nets[p]))

    def test_growing(self):
        # Start from a run with optimizer and averaged weights, and from other models
        options = {'num_games': 16, 'batch_size': 100}
        fast = self.get_trainer(init=LATEST, ema=0.9, **options)
        fast.warmup = 0
        fast.train_step()
        fast.save()
        for init, ema in (('test', 0.9), (LATEST, 0)):
            grown = self.get_trainer(name=f'grown_{ema}', init=init, ema=ema, grow=(32, 2), **options)
            old_nets = fast.nets if init == 'test' else [load_model(f'{LATEST}/D_{p}.pth').net for p in range(3)]
            self.assertEqual((grown.warmup, grown.frames), (WARMUP, fast.frames if init == 'test' else 0))
            for position, (net, old) in enumerate(zip(grown.nets, old_nets)):
                obs, history, rows, cards = torch.rand(4, old.fc_layers[0].in_features - 160), torch.rand(4, 10, 105), torch.arange(4), torch.arange(4)
                with torch.no_grad():
                    self.assertTrue(torch.equal(net.action_values(obs, history, rows, cards), old.action_values(obs, history, rows, cards)))
                    if ema:
                        self.assertTrue(torch.equal(grown.ema_nets[position].action_values(obs, history, rows, cards), fast.ema_nets[position].action_values(obs, history, rows, cards)))
            if init == 'test':
                before, after = fast.optimizers[1].state_dict()['state'], grown.optimizers[1].state_dict()['state']
                self.assertEqual(before.keys(), after.keys())
                self.assertTrue(all(torch.equal(before[i]['square_avg'], after[i]['square_avg']) for i in before))
            start = [weights.clone() for weights in grown.nets[0].parameters()]
            grown.warmup = 1
            grown.train_step()
            self.assertGreater(len(grown.optimizers[0].state_dict()['state']), 14) # Also for the new blocks
            self.assertEqual((grown.warmup, grown.ramp, grown.set_learning_rate()), (0, RAMP, 0)) # The learning rate rises slowly
            grown.ramp = RAMP // 4
            self.assertAlmostEqual(grown.set_learning_rate(), 0.75e-4)
            grown.train_step()
            self.assertEqual(grown.ramp, RAMP // 4 - 1)
            self.assertTrue(all(not torch.equal(a, b) for a, b in zip(start[-2:], list(grown.nets[0].parameters())[-2:])))
            grown.save()
            again = self.get_trainer(name=f'grown_{ema}', ema=ema, grow=(32, 2), **options)
            self.assertTrue(all(same_weights(a, b) for a, b in zip(grown.nets, again.nets)))
            self.assertEqual((again.warmup, again.ramp), (0, RAMP // 4 - 1))
            with self.assertRaisesRegex(ValueError, 'Please use the same options'):
                self.get_trainer(name=f'grown_{ema}', ema=ema, **options)
            # Other runs take over the blocks, they work in the duel like all other networks
            other = self.get_trainer(name=f'other_{ema}', init=f'grown_{ema}', **options)
            self.assertTrue(same_weights(other.nets[2], grown.nets[2]))
            with self.assertRaisesRegex(ValueError, 'already have additional blocks: 32x2'):
                self.get_trainer(name=f'wrong_{ema}', init=f'grown_{ema}', grow=(64, 2), **options)
            # Grown soloplayer, old opponents
            os.makedirs(f'models/checkpoints/mixed_{ema}')
            for p in range(3):
                shutil.copy(f'models/checkpoints/grown_{ema}/0_0.pth' if p == 0 else f'{LATEST}/D_{p}.pth', f'models/checkpoints/mixed_{ema}/{p}_5.pth')
            mixed = self.get_trainer(name=f'from_mixed_{ema}', init=f'mixed_{ema}:5', **options)
            self.assertEqual([DMCNetGrown.get_size(net.state_dict()) for net in mixed.nets], [(32, 2), None, None])
            with self.assertRaisesRegex(ValueError, 'blocks: 32x2, none, none'):
                self.get_trainer(name=f'wrong_{ema}', init=f'mixed_{ema}:5', grow=(32, 2), **options)
            rewards = duel('D', f'grown_{ema}:first', f'grown_{ema}:last', [range(100, 103)])
            self.assertEqual(rewards.shape, (3, 3))
        fast.options.pop('--grow') # Run of an older version of the trainer
        fast.save()
        self.get_trainer(ema=0.9, **options)
        with self.assertRaisesRegex(ValueError, 'Please use the same options'):
            self.get_trainer(ema=0.9, grow=(32, 2), **options)

    def test_learning_rate_for_old_trainer(self):
        # The old trainer takes the learning rate from the file
        fast = self.get_trainer(init=LATEST, decay_frames=100, frames=100)
        for fast.warmup, fast.frames in ((5, 0), (0, 99 * MILLION)):
            self.assertLess(fast.set_learning_rate(), 2e-5)
            fast.save()
            state = torch.load('models/checkpoints/test/model.tar', weights_only=False)
            self.assertEqual({optimizer['param_groups'][0]['lr'] for optimizer in state['optimizer_state_dict']}, {1e-4})

    def test_protected_files(self):
        fast = self.get_trainer(init=LATEST, num_games=16)
        fast.warmup = 0
        fast.train_step()
        fast.save() # Still version 0
        start = load_model('models/checkpoints/test/0_0.pth').net
        self.assertTrue(same_weights(start, load_model(f'{LATEST}/D_0.pth').net))
        self.assertFalse(same_weights(start, fast.nets[0]))
        for fast.frames in (3 * MILLION, 3 * MILLION + 1): # Later ones are replaced
            fast.train_step()
            fast.save()
            self.assertTrue(same_weights(load_model('models/checkpoints/test/0_3.pth').net, fast.nets[0]))

        os.remove('models/checkpoints/test/1_3.pth') # Stopped between model.tar and the other files
        self.assertTrue(same_weights(load_model('models/checkpoints/test/1_3.pth').net if self.get_trainer() else None, fast.nets[1]))

        path = 'models/checkpoints/test/model.tar'
        state = torch.load(path, weights_only=False)
        for key in ('gametype', 'options', 'start_frames', 'seconds', 'warmup', 'coach', 'ema_state_dict'): # File of the old trainer
            del state[key]
        torch.save(state, path)
        with self.assertRaisesRegex(ValueError, 'belongs to the old trainer'):
            self.get_trainer()
        self.assertEqual(self.get_trainer(name='new', init='test').frames, fast.frames)
        os.remove(path)
        with self.assertRaisesRegex(ValueError, 'contains checkpoints, but no model.tar'):
            self.get_trainer()

    def test_wrong_options(self):
        self.get_trainer(name='run')
        self.get_trainer(name='run_G_avg20', gametype='G')
        for init in ('run', 'run_G_avg20', 'models/checkpoints/run_G_avg20'): # From the file or the name of the folder
            with self.assertRaisesRegex(ValueError, 'game type'):
                self.get_trainer('G' if init == 'run' else 'D', name='wrong', init=init)
        with self.assertRaisesRegex(ValueError, 'beta'):
            self.get_trainer(name='wrong', coach=True, beta=0.5)
        self.assertFalse(os.path.exists('models/checkpoints/wrong'))

    def test_errors_while_saving(self):
        fast = self.get_trainer()
        fast.end_frames, fast.save_interval, save, calls = 3500, 1000, fast.save, []
        def failing_save():
            calls.append(fast.frames)
            if len(calls) == 1:
                raise OSError('No space left on device')
            save()
        fast.save = failing_save
        os.mkdir('models/checkpoints/test/log.csv') # Can't be opened, e.g. used by another program
        fast.start()
        self.assertGreater(len(calls), 1)
        self.assertEqual(torch.load('models/checkpoints/test/model.tar', weights_only=False)['frames'], fast.frames)

        # The last checkpoint is tried until it works
        fast.end_frames, calls[:] = fast.frames + 1, []
        with patch('skatzero.fast.run.time.sleep') as sleep:
            fast.start()
        self.assertEqual((len(calls), sleep.call_count), (2, 1))
        self.assertEqual(torch.load('models/checkpoints/test/model.tar', weights_only=False)['frames'], fast.frames)

    def test_unstable_training_is_not_saved(self):
        fast = self.get_trainer()
        with torch.no_grad():
            fast.nets[1].fc_layers[0].bias[0] = math.nan
        fast.end_frames = 1 # One step, then log and save
        with self.assertRaises(FloatingPointError):
            fast.start()
        with self.assertRaises(FloatingPointError):
            fast.save()
        state = torch.load('models/checkpoints/test/model.tar', weights_only=False)
        self.assertTrue(all(weights.isfinite().all() for weights in state['model_state_dict'][1].values()))

    def test_ctrl_c(self):
        fast = self.get_trainer(num_games=8)
        play, handler, count = fast.play, signal.getsignal(signal.SIGINT), 1
        def interrupted_play(*args):
            for _ in range(count):
                signal.raise_signal(signal.SIGINT)
            return play(*args)
        fast.play = interrupted_play
        fast.start() # Finishes the step and saves
        self.assertGreater(fast.frames, 0)
        self.assertEqual(self.get_trainer().frames, fast.frames)
        fast.stop, count = False, 2
        with self.assertRaises(KeyboardInterrupt): # The second one stops immediately
            fast.start()
        self.assertEqual(signal.getsignal(signal.SIGINT), handler)

    def test_ctrl_c_while_logging(self):
        fast = self.get_trainer(num_games=8)
        fast.log = lambda *_: fast.stop or signal.raise_signal(signal.SIGINT) # After the decision that this is not the last step
        fast.log_interval = 0
        fast.start()
        self.assertEqual(self.get_trainer().frames, fast.frames)

    def test_strength_of_coach(self):
        fast = self.get_trainer(coach=True, beta=0.1, beta_frames=100)
        self.assertEqual(fast.get_beta(), 0)
        for fast.frames, beta in ((50 * MILLION, 0.05), (100 * MILLION, 0.1), (900 * MILLION, 0.1)):
            self.assertAlmostEqual(fast.get_beta(), beta)
        fast.save()
        options = {'coach': True, 'beta_frames': 100}
        self.assertAlmostEqual(self.get_trainer(name='from_coach', init='test', **options).get_beta(), 0.1) # Takes over the coach
        plain = self.get_trainer(name='plain')
        plain.frames = 900 * MILLION
        plain.save()
        self.assertEqual(self.get_trainer(name='from_plain', init='plain', **options).get_beta(), 0) # New coach
        with self.assertRaises(ValueError): # Not for a run without a coach
            self.get_trainer(name='plain', **options)


class TestCoach(TrainerTest):
    class Generator: # Hands and winning probability are independent of the hand game
        def deal(self, n):
            hands, kind = torch.zeros((n, 3, 32), dtype=torch.bool), torch.rand(n)
            hands[:, 0, 0], hands[:, 0, 1] = kind < 0.3, kind > 0.8 # Certainly won or lost
            return {'hands': hands, 'skat': torch.zeros((n, 32), dtype=torch.bool), 'start': torch.zeros(n, dtype=torch.int64), 'blind_hand': torch.rand(n) < 0.2}

    def test_filter(self):
        coach = Coach('cpu')
        coach.predict = lambda deals: torch.where(deals['hands'][:, 0, 0], 0.95, torch.where(deals['hands'][:, 0, 1], 0.05, 0.5))
        for beta in (0, 0.1):
            deals, unfiltered = coach.choose_deals(self.Generator(), 4000, beta)
            won, lost, blind_hand = deals['hands'][:, 0, 0].float(), deals['hands'][:, 0, 1].float(), deals['blind_hand']
            self.assertEqual((len(won), int(unfiltered.sum())), (4000, 1000))
            self.assertAlmostEqual(blind_hand.float().mean(), 0.2, delta=0.03) # Same share of hand games
            for part in (unfiltered, blind_hand): # Hand games are not filtered by the coach
                self.assertAlmostEqual(won[part].mean(), 0.3, delta=0.06)
                self.assertAlmostEqual(lost[part].mean(), 0.2, delta=0.06)
            filtered = ~unfiltered & ~blind_hand
            self.assertAlmostEqual(won[filtered].mean(), 0 if beta else 0.3, delta=0 if beta else 0.06)
            self.assertAlmostEqual(lost[filtered].mean(), 0 if beta else 0.2, delta=0 if beta else 0.06)

    def test_features(self):
        deals = {key: torch.from_numpy(value) for key, value in deal_cards('D', range(60)).items()}
        features = Coach.get_features(deals)
        self.assertEqual(features.shape, (60, 132))
        self.assertTrue(torch.equal(features[:, :96], deals['hands'].reshape(60, 96).float()))
        self.assertTrue(torch.equal(features[:, 96:128], deals['skat'].float()))
        self.assertGreater(features[:, 96:128].sum(), 0) # Hand games
        self.assertTrue(torch.equal(features[:, 128:131].argmax(1), deals['start']))
        self.assertTrue(torch.equal(features[:, 131], deals['blind_hand'].float()))

    def test_learn(self):
        coach = Coach('cpu', learning_rate=0.001, batch_size=100)
        deals = self.Generator().deal(2000)
        losses = [coach.learn(deals, deals['hands'][:, 0, 0]).mean() for _ in range(10)]
        self.assertGreater(losses[0], 0.4)
        self.assertLess(losses[-1], 0.05)
        self.assertGreater(coach.predict(deals)[deals['hands'][:, 0, 0]].min(), 0.9)

    def test_discards_only_from_unfiltered_deals(self):
        fast = self.get_trainer(num_games=64, coach=True)
        deals, unfiltered = fast.coach.choose_deals(fast.deals, 64, 0)
        data, games = fast.play(deals, unfiltered)
        discards = data[0][0][:, 530] # Feature: discarding
        self.assertEqual(int(discards.sum()), int((unfiltered & ~games.blind_hand).sum()))
        self.assertLess(int(discards.sum()), int((~games.blind_hand).sum()))

if __name__ == '__main__':
    unittest.main()
