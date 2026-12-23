import csv
import os
import tempfile
import threading
import unittest
from collections import deque

import numpy as np
import torch

from skatzero.dmc.trainer import learn
from skatzero.env.feature_transformations import convert_card_to_action_id, get_card_encoding
from skatzero.env.skat import SkatEnv
from skatzero.evaluation.simulation import load_model
from skatzero.evaluation.vec_engine import CARDS, to_mask
from skatzero.fast import trainer
from skatzero.fast.coach import Coach
from skatzero.fast.trainer import MILLION, FastTrainer

LATEST = os.path.abspath('models/latest')


def get_deals(env, n):
    """ Deals of SkatEnv before discarding """
    deals = {key: [] for key in ('hands', 'skat', 'start', 'blind_hand', 'bids', 'bid_jacks')}
    for _ in range(n):
        _, player = env.reset()
        dealer = env.game.round.dealer
        deals['hands'].append([to_mask(p.current_hand) for p in env.game.players])
        deals['skat'].append(to_mask(dealer.skat))
        deals['start'].append(player)
        deals['blind_hand'].append(bool(env.game.round.blind_hand))
        deals['bids'].append([[bid[suit] == 1 for suit in 'DHSCN'] for bid in dealer.bids])
        deals['bid_jacks'].append(dealer.bid_jacks)
    return {key: torch.from_numpy(np.array(value)) for key, value in deals.items()}


class TestFastTrainer(unittest.TestCase):
    def setUp(self): # The trainer writes into models/checkpoints of the current folder
        self.folder = tempfile.TemporaryDirectory()
        self.old_folder = os.getcwd()
        os.chdir(self.folder.name)
        torch.manual_seed(0)

    def tearDown(self):
        os.chdir(self.old_folder)
        self.folder.cleanup()

    def get_trainer(self, gametype='D', name='test', **options):
        return FastTrainer(gametype, name, **{'num_games': 32, 'device': 'cpu', 'seed': 0, **options})

    def test_same_data_as_old_trainer(self):
        n = 25
        for gametype in ('D', 'G'):
            fast = self.get_trainer(gametype, f'data_{gametype}', init=LATEST, exp_epsilon=0)
            data, games = fast.play(get_deals(SkatEnv(seed=7, gametype=gametype), n))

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
                    samples.append((0, env.extract_state(env.game.state), convert_card_to_action_id(pair, get_card_encoding(env.game.state))))
                    state = env.extract_state(env.game.druecken(pair))
                for card in cards:
                    action = convert_card_to_action_id(card, get_card_encoding(env.game.state))
                    samples.append((player, state, action))
                    state, player = env.step(action)
                payoffs = env.get_rewards(True)
                for p, state, action in samples:
                    if len(state['legal_actions']) > 1: # Only difference to the old trainer: no forced cards
                        expected[p].append((state['obs'], state['history'].flatten(), state['legal_actions'][action], np.float32(payoffs[p])))
                        keys, values = old_agents[p].predict(state)
                        self.assertGreater(values[list(keys).index(action)], values.max() - 0.01) # Best card for the old agent

            for p in range(3):
                obs, history, action, target = data[p]
                rows = sorted(np.concatenate((o, h, a)).tobytes() + t.tobytes() for o, h, a, t in expected[p])
                fast_rows = torch.cat((obs, history.flatten(1), action), 1).numpy().astype(np.int8)
                self.assertEqual(sorted(row.tobytes() + t.tobytes() for row, t in zip(fast_rows, target.numpy())), rows)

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

    def test_continue(self):
        options = {'coach': True, 'ema': 0.9, 'beta_frames': 1, 'num_games': 16}
        fast = self.get_trainer(init=LATEST, **options)
        fast.train_step()
        fast.save()
        again = self.get_trainer(**options)
        self.assertEqual((fast.frames, fast.warmup), (again.frames, again.warmup))
        self.assertGreater(fast.frames, 0)
        for a, b in zip(fast.nets + fast.ema_nets + [fast.coach.net], again.nets + again.ema_nets + [again.coach.net]):
            self.assertTrue(all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters())))
        for a, b in zip(fast.optimizers + [fast.coach.optimizer], again.optimizers + [again.coach.optimizer]):
            self.assertTrue(all(torch.equal(x['square_avg' if 'square_avg' in x else 'exp_avg_sq'], y['square_avg' if 'square_avg' in y else 'exp_avg_sq'])
                                for x, y in zip(a.state.values(), b.state.values())))
        with self.assertRaises(ValueError): # The filter must not be forgotten
            self.get_trainer()
        # A new run from the folder of this one
        other = self.get_trainer(name='other', init='test')
        self.assertEqual((other.frames, other.start_frames, other.seconds), (fast.frames, fast.frames, 0))
        for p in range(3):
            agent = load_model(f'models/checkpoints/other/{p}_0.pth')
            self.assertTrue(all(torch.equal(x, y) for x, y in zip(agent.net.parameters(), fast.nets[p].parameters())))

    def test_run(self):
        trainer.MILLION, old = 1000, trainer.MILLION # Whole run in seconds
        try:
            fast = self.get_trainer(frames=4, save_interval=2, decay_frames=2, num_games=32)
            fast.start()
            self.assertGreaterEqual(fast.frames, 4000)
            self.assertEqual(sorted(os.listdir('models/checkpoints/test')),
                             sorted(['log.csv', 'model.tar'] + [f'{p}_{version}.pth' for p in range(3) for version in (0, 2, 4)]))
            with open('models/checkpoints/test/log.csv', encoding='utf-8') as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 2)
            self.assertLess(float(rows[1]['learning_rate']), float(rows[0]['learning_rate']))
        finally:
            trainer.MILLION = old

    def test_protected_files(self):
        fast = self.get_trainer(init=LATEST, num_games=16)
        fast.warmup = 0
        fast.train_step()
        fast.save() # Still version 0
        start = load_model('models/checkpoints/test/0_0.pth').net.fc_layers[0].weight
        self.assertTrue(torch.equal(start, load_model(f'{LATEST}/D_0.pth').net.fc_layers[0].weight))
        self.assertFalse(torch.equal(start, fast.nets[0].fc_layers[0].weight))
        with self.assertRaises(ValueError): # Other game type
            self.get_trainer('G', name='grand', init='test')
        path = 'models/checkpoints/test/model.tar'
        state = torch.load(path, weights_only=False)
        for key in ('gametype', 'start_frames', 'seconds', 'warmup', 'coach', 'ema_state_dict'): # File of the old trainer
            del state[key]
        torch.save(state, path)
        with self.assertRaises(ValueError):
            self.get_trainer()
        self.assertEqual(self.get_trainer(name='new', init='test').frames, fast.frames)

    def test_unstable_training_is_not_saved(self):
        fast = self.get_trainer()
        with torch.no_grad():
            fast.nets[1].fc_layers[0].bias[0] = float('nan')
        fast.end_frames = 1 # One step, then log and save
        with self.assertRaises(RuntimeError):
            fast.start()
        state = torch.load('models/checkpoints/test/model.tar', weights_only=False)
        self.assertTrue(all(weights.isfinite().all() for weights in state['model_state_dict'][1].values()))

    def test_strength_of_coach(self):
        fast = self.get_trainer(coach=True, beta=0.1, beta_frames=100)
        self.assertEqual(fast.get_beta(), 0)
        for fast.frames, beta in ((50 * MILLION, 0.05), (100 * MILLION, 0.1), (900 * MILLION, 0.1)):
            self.assertAlmostEqual(fast.get_beta(), beta)
        fast.save()
        self.assertAlmostEqual(self.get_trainer(coach=True, name='from_coach', init='test').get_beta(), 0.1) # Takes over the coach
        plain = self.get_trainer(name='plain')
        plain.frames = 900 * MILLION
        plain.save()
        self.assertEqual(self.get_trainer(coach=True, name='from_plain', init='plain').get_beta(), 0) # New coach
        self.assertEqual(self.get_trainer(coach=True, name='plain').get_beta(), 0)

    def test_learning_rate(self):
        fast = self.get_trainer(frames=100, decay_frames=20)
        rates = []
        for fast.frames in (0, 80 * MILLION, 90 * MILLION, 100 * MILLION):
            rates.append(fast.set_learning_rate())
            self.assertEqual(fast.optimizers[2].param_groups[0]['lr'], rates[-1])
        for rate, expected in zip(rates, (1e-4, 1e-4, 5.5e-5, 1e-5)):
            self.assertAlmostEqual(rate, expected)


class TestCoach(unittest.TestCase):
    class Generator: # Hands and winning probability are independent of the hand game
        def deal(self, n):
            hands = torch.zeros((n, 3, 32), dtype=torch.bool)
            hands[:, 0, 0] = torch.rand(n) < 0.5 # Decided
            return {'hands': hands, 'skat': torch.zeros((n, 32), dtype=torch.bool), 'start': torch.zeros(n, dtype=torch.int64), 'blind_hand': torch.rand(n) < 0.2}

    def test_filter(self):
        torch.manual_seed(0)
        coach = Coach('cpu')
        coach.predict = lambda deals: torch.where(deals['hands'][:, 0, 0], 0.95, 0.5)
        for beta in (0, 0.1):
            deals, unfiltered = coach.choose_deals(self.Generator(), 4000, beta)
            decided, blind_hand = deals['hands'][:, 0, 0], deals['blind_hand']
            self.assertEqual((len(decided), int(unfiltered.sum())), (4000, 1000))
            self.assertAlmostEqual(decided[unfiltered].float().mean(), 0.5, delta=0.06)
            self.assertAlmostEqual(blind_hand.float().mean(), 0.2, delta=0.03) # Same share of hand games
            self.assertAlmostEqual(decided[blind_hand].float().mean(), 0.5, delta=0.06) # Hand games are not filtered by the coach
            filtered = decided[~unfiltered & ~blind_hand].float().mean()
            self.assertAlmostEqual(filtered, 0.5 if beta == 0 else 0, delta=0.06 if beta == 0 else 0)

    def test_learn(self):
        torch.manual_seed(0)
        coach = Coach('cpu', learning_rate=0.001, batch_size=100)
        deals = self.Generator().deal(2000)
        losses = [coach.learn(deals, deals['hands'][:, 0, 0]).mean() for _ in range(10)]
        self.assertGreater(losses[0], 0.5)
        self.assertLess(losses[-1], 0.05)
        self.assertGreater(coach.predict(deals)[deals['hands'][:, 0, 0]].min(), 0.9)

    def test_discards_only_from_unfiltered_deals(self):
        with tempfile.TemporaryDirectory() as folder:
            old_folder = os.getcwd()
            os.chdir(folder)
            try:
                fast = FastTrainer('D', 'test', num_games=64, coach=True, device='cpu', seed=0)
                deals, unfiltered = fast.coach.choose_deals(fast.deals, 64, 0)
                data, games = fast.play(deals, unfiltered)
                discards = data[0][0][:, 530] # Feature: discarding
                self.assertEqual(int(discards.sum()), int((unfiltered & ~games.blind_hand).sum()))
                self.assertLess(int(discards.sum()), int((~games.blind_hand).sum()))
            finally:
                os.chdir(old_folder)

if __name__ == '__main__':
    unittest.main()
