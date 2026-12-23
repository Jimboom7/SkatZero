import csv
import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from skatzero.dmc.neural_net import DMCNet
from skatzero.env.skat import SkatEnv
from skatzero.evaluation import duel, vec_engine
from skatzero.evaluation.duel import load_nets
from skatzero.evaluation.eval_env import EvalEnv
from skatzero.evaluation.simulation import load_model, read_dealers_from_log
from skatzero.evaluation.vec_engine import CARDS, load_net, resolve_source, split_source

def load_agent(position, gametype='D'):
    return torch.load(f'models/latest/{gametype}_{position}.pth', map_location='cpu', weights_only=False)

def save_checkpoint(folder, version, positions=(0, 1, 2), noise=0.0, seed=0, gametype='D'):
    """ models/latest with random noise as a checkpoint """
    torch.manual_seed(seed)
    for position in positions:
        agent = load_agent(position, gametype)
        agent.load_state_dict({name: value + noise * torch.randn_like(value) for name, value in agent.state_dict().items()})
        torch.save(agent, f'{folder}/{position}_{version}.pth')

def get_old_soloplayer(first_missing):
    """
    Soloplayer of models/latest with 551 inputs like before 22 September 2024.
    first_missing: 530 (no discard features, until 19 September) or 526 (117-120 points of the opponents are missing)
    """
    agent = load_agent(0)
    layer = agent.net.fc_layers[0]
    weight = layer.weight.detach()
    layer.weight, layer.in_features = torch.nn.Parameter(torch.cat((weight[:, :128+first_missing], weight[:, 128+first_missing+4:]), 1)), 711
    return agent

def iss_line(rng, soloplayer, game, hand_game=False, elo=1000):
    """ Random game in the format of the ISS log, as SkatMatch expects it. The bidding belongs to the soloplayer (0 is the starting player) """
    cards = rng.permutation(CARDS).tolist()
    hands, skat = [cards[:10], cards[10:20], cards[20:30]], cards[30:]
    text = 'w ' + '|'.join('.'.join(cards) for cards in hands + [skat])
    text += [' 1 18 0 y 1 20 0 y 1 p 2 22 0 y 2 p', ' 1 18 0 p 2 20 1 y 2 p', ' 1 18 0 y 1 p 2 20 0 p'][soloplayer]
    if hand_game:
        text += f' {soloplayer} {game}H'
    else:
        solo_cards = rng.permutation(hands[soloplayer] + skat).tolist()
        hands[soloplayer] = solo_cards[:10]
        text += f' {soloplayer} s w {".".join(skat)} {soloplayer} {game}.{".".join(solo_cards[10:])}'
    text += ''.join(f' {player} {hands[player][trick]}' for trick in range(10) for player in range(3))
    return (f'(;GM[Skat]PC[Internet Skat Server]CO[]SE[1]ID[2]DT[2024-07-01]P0[anna]P1[ben]P2[cem]R0[{elo}]R1[{elo}]R2[{elo}]'
            f'MV[{text}]R[d:{soloplayer} win v:44 m:1 bidok p:68 t:7 s:0 z:0 p0:0 p1:0 p2:0 l:-1 to:-1 r:0] ;)\n')

class TestSources(unittest.TestCase):
    def test_split_source(self):
        for source, expected in [('models/latest', ('models/latest', None)), ('skat_lstm_D:17200', ('skat_lstm_D', '17200')), ('control_D:17200_ema', ('control_D', '17200_ema')),
                                 ('C:\\models\\latest', ('C:\\models\\latest', None)), ('C:/models/latest', ('C:/models/latest', None)),
                                 ('C:\\checkpoints\\skat_lstm_D:17200', ('C:\\checkpoints\\skat_lstm_D', '17200')), ('D:/a b/c:last', ('D:/a b/c', 'last'))]:
            self.assertEqual(split_source(source), expected)

    def test_versions(self):
        with tempfile.TemporaryDirectory() as folder:
            files = [f'{position}_{version}.pth' for position in range(3) for version in ['90', '100', '1000', '80_ema', '1000_ema', '900_ema', 'best']]
            files += ['0_70.pth', '1_70.pth', '0_2000.pth', '2_2000.pth', '0_3000_ema.pth', 'model.tar', 'logs.csv'] # Incomplete versions and other files
            for file in files:
                open(f'{folder}/{file}', 'w', encoding='utf-8').close()
            for version, expected in [('last', '1000'), ('first', '90'), ('last_ema', '1000_ema'), ('first_ema', '80_ema'), ('100', '100'), ('best', 'best')]:
                self.assertEqual(resolve_source(f'{folder}:{version}'), f'{folder}:{expected}')
            self.assertEqual(vec_engine.get_versions(folder), (['90', '100', '1000'], ['70', '2000']))
            with self.assertRaisesRegex(FileNotFoundError, '_abc'):
                resolve_source(f'{folder}:last_abc')
            with patch.object(vec_engine, 'CHECKPOINT_FOLDER', os.path.dirname(folder)): # Name below models/checkpoints
                self.assertEqual(resolve_source(f'{os.path.basename(folder)}:last'), f'{os.path.basename(folder)}:1000')

    def test_missing_files(self):
        with tempfile.TemporaryDirectory() as folder:
            save_checkpoint(folder, '100', positions=(0, 2))
            for source, message in [(f'{folder}:100', '1_100.pth not found'), (f'{folder}:200', '0_200.pth not found'), (folder, 'D_0.pth not found'),
                                    ('no_folder:last', 'no_folder'), ('git:0123456789', 'D_0.pth of commit 0123456789|needs the program git')]:
                with self.assertRaisesRegex(FileNotFoundError, message):
                    load_nets(source, 'D')

    def test_onnx_only_without_pth(self):
        def load_onnx(file):
            return SimpleNamespace(file=file, get_inputs=lambda: [SimpleNamespace(shape=[None, 555 if file.endswith('_0.onnx') else 573])])

        with tempfile.TemporaryDirectory() as folder, patch.object(vec_engine, 'load_onnx', load_onnx):
            for position in range(3):
                open(f'{folder}/D_{position}.onnx', 'w', encoding='utf-8').close()
            self.assertEqual([net.file for net in load_nets(folder, 'D')], [f'{folder}/D_{position}.onnx' for position in range(3)])
            for position in range(3):
                torch.save(load_agent(position), f'{folder}/D_{position}.pth')
            nets = load_nets(folder, 'D')
            self.assertEqual([net.fc_layers[0].in_features for net in nets], [555 + 160, 573 + 160, 573 + 160])
            for net in nets:
                self.assertTrue(isinstance(net, DMCNet) and not net.training and all(weight.device.type == 'cpu' for weight in net.parameters()))

    def test_wrong_game_type(self):
        with tempfile.TemporaryDirectory() as folder:
            save_checkpoint(folder, '10', gametype='N')
            with self.assertRaisesRegex(ValueError, 'no networks for the game type D'):
                load_nets(f'{folder}:10', 'D')
        for source in ('skat_lstm_G:17200', 'models/checkpoints/plain_G_avg20:last'): # Same architecture, only the name shows the mistake
            with self.assertRaisesRegex(ValueError, 'belongs to the game type G'):
                load_nets(source, 'D')

    def test_old_and_broken_networks(self):
        obs, history, action = torch.rand(3, 555), torch.rand(3, 10, 105), torch.eye(32)[:3]
        with tempfile.TemporaryDirectory() as folder, torch.no_grad():
            for missing in (526, 530):
                old = get_old_soloplayer(missing)
                torch.save(old, f'{folder}/old.pth')
                net = load_net(f'{folder}/old.pth')
                expected = old.net(torch.cat((obs[:, :missing], obs[:, missing+4:]), 1), history, action)
                np.testing.assert_allclose(net(obs, history, action), expected, rtol=1e-5)
                self.assertEqual(vec_engine.knows_discard(net), missing == 526)
            self.assertTrue(vec_engine.knows_discard(load_agent(0).net))
            old.net.fc_layers[2].bias[7] = float('nan')
            torch.save(old, f'{folder}/broken.pth')
            with self.assertRaisesRegex(ValueError, 'broken.pth'):
                load_net(f'{folder}/broken.pth')

class TestDuel(unittest.TestCase):
    def test_deals(self):
        def get_seeds(n, deal_set):
            return [seed for chunk in duel.get_chunks('D', n, deal_set) for seed in chunk]
        for deal_set in ['development', 'test']:
            self.assertEqual(len(set(get_seeds(50000, deal_set))), 50000)
            self.assertEqual(get_seeds(50000, deal_set)[:1234], get_seeds(1234, deal_set))
        self.assertFalse(set(get_seeds(50000, 'development')) & set(get_seeds(50000, 'test')))

    def test_same_model(self):
        for gametype in ['D', 'G']:
            rewards = duel.duel(gametype, 'models/latest', 'models/latest', duel.get_chunks(gametype, 10))
            self.assertEqual(rewards.shape, (10, 3))
            self.assertEqual([duel.summarize(rewards)[name] for name in ('score', 'as soloplayer', 'as opponents')], [(0, 0)] * 3)
            self.assertGreater(rewards[:, 0].std(), 0)

    def test_discards(self):
        nets_a, nets_b, nets_discard = [load_nets('models/latest', 'D') for _ in range(3)]
        used = []

        def choose_discards(gametype, deals, net):
            used.append(net)
            return vec_engine.choose_discards(gametype, deals, net)

        with patch.object(duel, 'choose_discards', choose_discards):
            for nets, expected in [(None, [nets_a[0], nets_b[0]]), (nets_discard, [nets_discard[0]])]:
                used.clear()
                duel.play_chunk('D', range(3), nets_a, nets_b, nets)
                self.assertEqual([id(net) for net in used], [id(net) for net in expected])

    def test_same_results_as_normal_environment(self):
        # Two models with their own discards in all roles. No decision in these games is so close that rounding matters.
        with tempfile.TemporaryDirectory() as folder:
            for gametype in ['D', 'G']:
                os.makedirs(f'{folder}/{gametype}')
                save_checkpoint(f'{folder}/{gametype}', '10', noise=0.05, gametype=gametype)
                files = [f'models/latest/{gametype}_{{}}.pth', f'{folder}/{gametype}/{{}}_10.pth']
                agents_a, agents_b = [[load_model(file.format(position)) for position in range(3)] for file in files]
                expected = []
                for solo, opponents in [(agents_a, agents_b), (agents_b, agents_a), (agents_b, agents_b)]:
                    env = SkatEnv(seed=99, gametype=gametype)
                    env.set_agents([solo[0], opponents[1], opponents[2]])
                    expected.append([env.run()[1][0] for _ in range(12)])
                self.assertEqual(len(set(map(tuple, expected))), 3)
                rewards = duel.duel(gametype, 'models/latest', f'{folder}/{gametype}:10', [range(100, 106), range(106, 112)])
                self.assertEqual(rewards.T.tolist(), expected)

    def test_failed_process(self):
        with patch.object(duel, 'work', Mock): # Ends immediately without a result
            with self.assertRaisesRegex(RuntimeError, 'process of the duel has failed'):
                duel.play_with_processes('D', ['models/latest'] * 2 + [None], [range(5)], 1, None)

    def test_processes_and_result(self):
        # The same result with every number of processes, and the complete output with the csv file
        with tempfile.TemporaryDirectory() as folder, patch.object(duel, 'RESULT_FILE', f'{folder}/results/duels.csv'), patch.object(duel, 'CHUNK_SIZE', 10):
            save_checkpoint(folder, '10', noise=0.02, seed=4)
            results, run_duel = [], duel.run_duel
            for processes in [1, 2]:
                output = io.StringIO()
                with redirect_stdout(output):
                    with patch('sys.argv', ['duel.py', 'D', f'{folder}:last', 'models/latest', '--deals', '25', '--test', '--processes', str(processes)]), \
                         patch.object(duel, 'run_duel', lambda *args: results.append(run_duel(*args))):
                        duel.main()
                self.assertIn(f'{folder}:10', output.getvalue()) # Resolved version
            np.testing.assert_array_equal(*results)
            self.assertGreater(abs(results[0][:, 0] - results[0][:, 1]).sum(), 0)
            with open(duel.RESULT_FILE, encoding='utf-8') as file:
                header, *rows = csv.reader(file)
            self.assertEqual(len(rows), 2)
            row = dict(zip(header, rows[0]))
            self.assertEqual([row[name] for name in ('gametype', 'A', 'B', 'deal set', 'deals', 'discards')], ['D', f'{folder}:10', 'models/latest', 'test', '25', 'own'])
            self.assertAlmostEqual(float(row['score']), (results[0][:, 0] - results[0][:, 1]).mean(), 3)

            # A file with other columns gets a new header
            with open(duel.RESULT_FILE, 'w', encoding='utf-8') as file:
                file.write('date,score\n2026-01-01,1\n')
            duel.save_result(duel.summarize(results[0]), 'D', 'a', 'b', 'test', 25, 'own')
            with open(duel.RESULT_FILE, encoding='utf-8') as file:
                self.assertEqual([len(line.split(',')) for line in file], [2, 2, len(header), len(header)])
            with open(duel.RESULT_FILE, 'w', encoding='utf-8-sig') as file: # Saved by another program
                file.write(','.join(header) + '\n')
            duel.save_result(duel.summarize(results[0]), 'D', 'a', 'b', 'test', 25, 'own')
            with open(duel.RESULT_FILE, encoding='utf-8') as file:
                self.assertEqual(len(list(file)), 2)

    def test_summary(self):
        rewards = np.array([[70, -130, 70], [-130, -130, 70], [70, 70, 70], [70, -130, -130]])
        values = duel.summarize(rewards)
        self.assertEqual([values[name][0] for name in ('score', 'as soloplayer', 'as opponents')], [100, 0, 100])
        self.assertAlmostEqual(values['score'][1], 50) # Standard deviation 100, 4 deals
        self.assertAlmostEqual(values['points per game'][0], 100 / 6)
        self.assertEqual([values[name][0] for name in ('wins A', 'wins B')], [0.75, 0.25])
        values = duel.summarize(np.array([[70, -130, -130], [70, 70, 70]])) # Only the soloplayer is better
        self.assertEqual([values[name][0] for name in ('score', 'as soloplayer', 'as opponents')], [100, 100, 0])
        self.assertAlmostEqual(values['points per game'][0], 100 / 3)
        self.assertIn('B is stronger (4.2', duel.get_verdict((-4.2, 1), 'A', 'B'))
        self.assertIn('A is stronger (2.0', duel.get_verdict((2, 1), 'A', 'B'))
        for value, text in [((1.99, 1), ' (1.9 standard errors)'), ((-1.5, 1), ' (1.5 standard errors)'), ((0, 0), ''), ((50, 0), '')]:
            self.assertEqual(duel.get_verdict(value, 'A', 'B'), 'no clear difference' + text)

    def test_iss_log(self):
        # Real games: the same deals and results as in evaluate.py, two different models in all roles
        rng = np.random.default_rng(1)
        hand_games = [2, 4, 7] # HH is a special case in the log
        lines = {'D': [iss_line(rng, i % 3, game, i in hand_games) for i, game in enumerate('CSHDCSHD')], 'G': [iss_line(rng, i % 3, 'G', i in hand_games) for i in range(6)]}
        ignored = [iss_line(rng, 0, 'D', elo=700), iss_line(rng, 1, 'G', elo='?'), iss_line(rng, 1, 'N'), 'no game\n']
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, SKAT_PATH=folder):
            os.makedirs(f'{folder}/skatgame-games-07-2024')
            for gametype in ['D', 'G']:
                with open(f'{folder}/skatgame-games-07-2024/high_elo_{gametype}.txt', 'w', encoding='utf-8') as file:
                    file.writelines(lines[gametype] + ignored)
                count = len(lines[gametype])
                os.makedirs(f'{folder}/{gametype}')
                save_checkpoint(f'{folder}/{gametype}', '10', noise=0.05, gametype=gametype)
                agents_a, agents_b = [[torch.load(file.format(position), map_location='cpu', weights_only=False) for position in range(3)]
                                      for file in (f'models/latest/{gametype}_{{}}.pth', f'{folder}/{gametype}/{{}}_10.pth')]
                expected = []
                for solo, opponents in [(agents_a, agents_b), (agents_b, agents_a), (agents_b, agents_b)]:
                    env = EvalEnv(seed=42, gametype=gametype, dealers=read_dealers_from_log(gametype))
                    self.assertEqual(len(env.dealers), count)
                    env.set_agents([solo[0], opponents[1], opponents[2]])
                    for agent in env.agents:
                        agent.set_device('cpu')
                    expected.append([env.run()[1][0] for _ in range(count)])
                self.assertEqual(len(set(map(tuple, expected))), 3)
                chunks = duel.get_chunks(gametype, 50000, 'iss')
                self.assertEqual(chunks[0]['blind_hand'].tolist(), [i in hand_games for i in range(count)])
                self.assertEqual(duel.duel(gametype, 'models/latest', f'{folder}/{gametype}:10', chunks).T.tolist(), expected)
                self.assertEqual(duel.count_deals(duel.get_chunks(gametype, 5, 'iss')), 5)
            del os.environ['SKAT_PATH']
            with self.assertRaisesRegex(FileNotFoundError, 'SKAT_PATH'):
                duel.get_chunks('D', 5, 'iss')

if __name__ == '__main__':
    unittest.main()
