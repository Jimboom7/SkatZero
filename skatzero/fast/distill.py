"""
Distillation (phase 2 of docs/VERBESSERUNGSPLAN.md): The teacher plays thousands of games at once and rates all legal cards. The new networks
(network.py) learn these values and the results of the games. Several networks can learn from the same games, so they can be compared.
"""
import copy
import math
import os
import time

import torch
from torch import nn
from torch.nn import functional as F
from torch.optim.swa_utils import get_ema_multi_avg_fn

from skatzero.dmc.utils import save_checkpoint
from skatzero.evaluation.vec_engine import check_name, load_nets, resolve_source
from skatzero.fast import trainer
from skatzero.fast.deals import DealGenerator
from skatzero.fast.engine import Games
from skatzero.fast.network import POINTS, RESULTS, create_nets, get_result_rewards, get_results, save_nets
from skatzero.fast.play import choose_discard, get_card_decisions, get_pair_decisions
from skatzero.fast.run import Run

NOISY_GAMES, NOISE = 0.5, 0.1 # In half of the games 10 % of the cards are random, so the networks also learn unusual situations
TEMPERATURE = 2 # Points: The values become probabilities of the cards, cards with this distance to the best one still have a good chance
ERROR = 5 # Points: Larger errors of the values only count linearly
WEIGHTS = {'values': 1, 'choice': 10, 'lost': 10, 'results': 1, 'auxiliary': 0.1} # Losses, see Distiller.get_losses
AVERAGE = 0.999 # Decay of the averaged weights per update


class Student:
    """ Networks of the soloplayer and the opponents with everything that is needed for learning """
    def __init__(self, gametype, name, device, learning_rate):
        self.name, self.weights = name, dict(WEIGHTS)
        self.nets = [net.to(device) for net in create_nets(gametype, name)]
        self.averages = copy.deepcopy(self.nets) # Averaged weights: Used for playing and saved as the result
        self.optimizers = [torch.optim.AdamW(net.parameters(), lr=learning_rate, fused=device.type == 'cuda') for net in self.nets]
        self.updates = [0, 0]
        self.seconds = 0 # Only learning
        self.is_stable = True

    def get_parts(self):
        return [*self.nets, *self.averages, *self.optimizers]

    def state_dict(self):
        return {'parts': [part.state_dict() for part in self.get_parts()], 'updates': self.updates, 'seconds': self.seconds, 'is_stable': self.is_stable}

    def load_state_dict(self, state):
        for part, part_state in zip(self.get_parts(), state['parts']):
            part.load_state_dict(part_state)
        self.updates, self.seconds, self.is_stable = state['updates'], state['seconds'], state['is_stable']


class Distiller(Run):
    """
    Args:
        gametype (string): D or G
        name (string): Folder below models/checkpoints. An existing run is continued.
        nets (list): Names of the networks, see network.py. Several ones get a subfolder each
        teacher (list): Models with the same scale (see load_nets in evaluation/vec_engine.py), the mean of their values is learned
        frames (int): Number of decisions to learn in millions
        student_games (float): In the second half of the run the networks play this share of the positions themselves, the teacher still rates all cards
        num_games (int): Games played at once
        test_games (int): Games for the values in the log, they are never learned
        amp (boolean): Half precision
        save_interval (int): Million decisions between two checkpoints
    """
    log_interval = 60
    length_option = '--decisions'

    def __init__(
        self,
        gametype,
        name,
        nets,
        teacher,
        frames=200,
        student_games=0,
        num_games=8192,
        test_games=4096,
        batch_size=2048,
        learning_rate=0.001,
        amp=True,
        save_interval=50,
        device='cuda',
        seed=None
    ):
        check_name(name, gametype)
        if len(set(nets)) < len(nets):
            raise ValueError('Every network can only be used once')
        self.gametype = gametype
        self.folder = os.path.join(trainer.CHECKPOINTS, name)
        self.student_games = student_games
        self.num_games = num_games
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.amp = amp
        self.save_interval = save_interval * trainer.MILLION
        self.device = torch.device(device)
        self.discard_batch = 1024 if self.device.type == 'cuda' else 128 # Games, every one has 66 possible discards
        if seed is not None:
            torch.manual_seed(seed)

        teacher = [resolve_source(source) for source in teacher]
        self.teacher = [[net.to(self.device).requires_grad_(False) for net in load_nets(source, gametype)] for source in teacher]
        self.students = [Student(gametype, net, self.device, learning_rate) for net in nets]
        self.orders = sorted({student.nets[0].unique_suits for student in self.students}) # Of the suits
        self.has_steps = any(not student.nets[0].options.has_pairs for student in self.students)
        self.options = {'--teacher': teacher, '--nets': list(nets), '--student-games': [student_games], '--learning-rate': [learning_rate], '--batch-size': [batch_size],
                        'losses': [f'{key} {value}' for key, value in WEIGHTS.items()]} # Must not change when continuing
        self.rewards = torch.tensor([get_result_rewards(gametype, is_hand) for is_hand in (0, 1)], device=self.device)
        self.frames = self.seconds = 0
        self.end_frames = frames * trainer.MILLION
        self.load()

        self.deals = DealGenerator(gametype, self.device, seed, shuffles=16384 if self.device.type == 'cuda' else 4096)
        deals = DealGenerator(gametype, self.device, 10**6, shuffles=4096).deal(test_games) # Always the same ones on this computer
        self.test_samples = self.play(deals, noisy_games=0)
        self.test_games = Games(gametype, deals) # Before the discard
        self.test_discards = [(decisions, self.rate(decisions)) for decisions in
                              (get_pair_decisions(self.test_games, idx) for idx in (~deals['blind_hand']).nonzero()[:, 0].split(self.discard_batch))]

    # Files

    def get_folder(self, student):
        return self.folder if len(self.students) == 1 else os.path.join(self.folder, student.name)

    def load(self):
        path = os.path.join(self.folder, 'state.tar')
        if not os.path.isfile(path):
            if os.path.isdir(self.folder) and set(os.listdir(self.folder)) - {'log.csv', 'state.tar.tmp'}: # These are left if a run stops before the first checkpoint
                raise ValueError(f'{self.folder} already exists, but does not belong to a distillation. Please use another name')
            print(f'New run in {self.folder}')
            os.makedirs(self.folder, exist_ok=True)
            return
        state = torch.load(path, map_location='cpu', weights_only=True)
        if state['gametype'] != self.gametype:
            raise ValueError(f'{path} contains networks for the game type {state["gametype"]}')
        for option, value in state['options'].items():
            if self.options[option] != value:
                raise ValueError(f'The run in {self.folder} was started with {option} {" ".join(map(str, value))}, not {" ".join(map(str, self.options[option]))}. '
                                 'Please use the same options to continue it, or another name for a new run')
        self.frames, self.seconds = state['frames'], state['seconds']
        for student, student_state in zip(self.students, state['students']):
            student.load_state_dict(student_state)
        self.save_networks(is_overwriting=False) # Missing if the program was stopped after saving state.tar
        print(f'Continuing the run in {self.folder} at {self.frames / trainer.MILLION:.1f} million decisions')

    @torch.no_grad()
    def save(self):
        for student in self.get_stable_students():
            if not all(weights.isfinite().all() for net in student.nets + student.averages for weights in net.parameters()):
                self.leave_out(student)
        save_checkpoint({'gametype': self.gametype, 'options': self.options, 'frames': self.frames, 'seconds': self.seconds,
                         'students': [student.state_dict() for student in self.students]}, os.path.join(self.folder, 'state.tar'))
        self.save_networks(is_overwriting=True)

    def save_networks(self, is_overwriting):
        for student in self.get_stable_students():
            path = os.path.join(self.get_folder(student), f'net_{self.frames // trainer.MILLION}.pth')
            if is_overwriting or not os.path.isfile(path):
                os.makedirs(self.get_folder(student), exist_ok=True)
                save_nets(path, self.gametype, student.name, student.averages)

    def get_stable_students(self):
        return [student for student in self.students if student.is_stable]

    def leave_out(self, student):
        """ The training of this network is not stable anymore, the other ones go on """
        if len(self.get_stable_students()) == 1:
            raise FloatingPointError(f'The training of {student.name} is not stable anymore, the last checkpoint was not changed')
        student.is_stable = False
        print(f'{student.name} is not stable anymore and is left out', flush=True)

    # Games of the teacher

    def rate(self, decisions):
        """ Values of the teacher (n, number) from the view of the player, as high as for the soloplayer """
        values = sum(decisions.rate(nets[decisions.player], self.amp) for nets in self.teacher) / len(self.teacher)
        return values if decisions.player == 0 else values * 4

    @torch.no_grad()
    def play(self, deals, noisy_games=NOISY_GAMES, student=None):
        """
        Plays all deals, the teacher rates every decision. It also chooses the cards, except random ones and the ones of a student.
        Returns the samples for learning: {(order of the suits, kind): tensors}, kind: solo, opponents, pairs (discards) or steps (one card after the other)
        """
        games = Games(self.gametype, deals)
        n, rows = games.n, games.rows
        noise = (torch.rand(n, device=self.device) < noisy_games) * NOISE
        last_random = torch.full((n,), -2, device=self.device) # Number of the last random card, -1: discard
        by_student = torch.rand((n, 2), device=self.device) < (0 if student is None else self.student_games) # Soloplayer, opponents
        gets_card = torch.zeros((n, 32), dtype=torch.bool, device=self.device) # Soloplayer
        samples = {(order, kind): [] for order in self.orders for kind in ('solo', 'opponents', 'pairs', 'steps')}

        def add(kind, decisions, values, choice, step_nr):
            """ values and choice belong to the options """
            idx, order_rows = decisions.idx, torch.arange(len(decisions.idx), device=self.device)
            is_open = ~games.played[idx].any(1)
            if games.step_nr % 3 > 0:
                is_open.scatter_(1, games.trace_cards[idx, games.step_nr // 3 * 3:games.step_nr], True)
            places = get_places(games, idx, decisions.player)
            for order in self.orders:
                (obs, history, extra), positions, options = decisions.get_inputs(order)
                sample = {'obs': obs, 'history': history, 'extra': extra, 'idx': idx, 'step': torch.full_like(idx, step_nr), 'positions': positions,
                          'places': torch.zeros_like(places).scatter_(1, positions, places), 'is_open': torch.zeros_like(is_open).scatter_(1, positions, is_open)}
                if kind == 'pairs':
                    sample.update(options=options, values=values, choice=choice)
                else: # Sorted by the positions of the cards
                    sample.update(values=torch.zeros_like(values).scatter_(1, options[..., 0], values), choice=options[order_rows, choice, 0])
                samples[order, kind].append(sample)

        for idx in (~games.blind_hand).nonzero()[:, 0].split(self.discard_batch):
            decisions, batch_rows = get_pair_decisions(games, idx), torch.arange(len(idx), device=self.device)
            values = self.rate(decisions)
            cards = decisions.options[batch_rows, values.argmax(1)]
            chosen = by_student[idx, 0]
            if chosen.any():
                cards[chosen] = choose_discard(games, idx[chosen], student.averages[0], self.amp)
            is_random = torch.rand(len(idx), device=self.device) < noise[idx]
            last_random[idx[is_random]] = -1
            cards = torch.where(is_random[:, None], decisions.options[batch_rows, torch.randint(66, (len(idx),), device=self.device)], cards)
            add('pairs', decisions, values, (decisions.options == cards.sort(1)[0][:, None]).all(2).int().argmax(1), -1)
            if self.has_steps:
                table = torch.full((len(idx), 32, 32), -math.inf, device=self.device) # Values of all pairs in both orders
                first, second = decisions.options.unbind(2)
                table[batch_rows[:, None], first, second] = table[batch_rows[:, None], second, first] = values
                cards = torch.where(torch.rand((len(idx), 1), device=self.device) < 0.5, cards, cards.flip(1))
                add('steps', get_card_decisions(games, idx, 0, games.hands[idx, 0], discard=True), table.amax(2), cards[:, 0], -2) # With the best second card
                games.discard(idx, cards[:, :1])
                add('steps', get_card_decisions(games, idx, 0, games.hands[idx, 0], discard=True), table[batch_rows, cards[:, 0]], cards[:, 1], -1)
                games.discard(idx, cards[:, 1:])
            else:
                games.discard(idx, cards)

        for step_nr in range(30):
            legal = games.legal_cards()
            cards = legal.int().argmax(1)
            is_decision = legal.sum(1) > 1
            if step_nr < 3: # The same forced cards as in the trainer, their values are used by the bidding and the api
                is_decision |= games.blind_hand & (games.player == 0)
            elif step_nr == 27:
                is_decision |= True
            for player in range(3):
                idx = (is_decision & (games.player == player)).nonzero()[:, 0]
                if len(idx) == 0:
                    continue
                decisions = get_card_decisions(games, idx, player, legal[idx])
                values = self.rate(decisions)
                choice = values.argmax(1)
                chosen = by_student[idx, int(player > 0)]
                if chosen.any():
                    choice[chosen] = decisions.select(chosen).rate(student.averages[int(player > 0)], self.amp).argmax(1)
                is_random = (torch.rand(len(idx), device=self.device) < noise[idx]) & (legal[idx].sum(1) > 1)
                choice = torch.where(is_random, (torch.rand(legal[idx].shape, device=self.device) + legal[idx]).argmax(1), choice)
                last_random[idx[is_random]] = step_nr
                add('opponents' if player else 'solo', decisions, values, choice, step_nr)
                cards[idx] = choice
            games.step(cards)
            if games.step_nr % 3 == 0:
                gets_card[rows[:, None], games.trace_cards[:, step_nr-2:step_nr+1]] = (games.winner == 0)[:, None]

        gets_card |= games.skat
        points = games.solo_points + (games.skat * games.points).sum(1)
        results = get_results(points, games.solo_has_trick, games.opponent_has_trick)
        return {key: self.finish(parts, results, points, games.blind_hand, gets_card, last_random) for key, parts in samples.items() if parts}

    @staticmethod
    def finish(parts, results, points, blind_hand, gets_card, last_random):
        """ One batch of all samples with the results of their games """
        sample = {key: torch.cat([part[key] for part in parts]) for key in parts[0]}
        idx, positions = sample.pop('idx'), sample.pop('positions')
        sample.update(results=results[idx], points=points[idx], blind_hand=blind_hand[idx],
                      is_valid=last_random[idx] <= sample.pop('step'), # The result says nothing about this choice if there was a random card later
                      gets_card=torch.zeros_like(positions, dtype=torch.bool).scatter_(1, positions, gets_card[idx]))
        return sample

    # Learning

    def get_rewards(self, sample):
        """ Reward of the soloplayer with the points as in the training """
        return self.rewards[sample['blind_hand'].long(), sample['results']] + (sample['points'] - 60) / 30

    def get_losses(self, student, net, sample):
        """
        Losses of every decision:
            values: difference to the values of the teacher for all legal cards
            choice: difference to the probabilities of the cards for the teacher (Kullback-Leibler divergence)
            lost: expected points lost with the own probabilities (tens), so decisions that change the result of the game count most
            results: result of the game after the played card
            auxiliary: who has the hidden cards and which side gets every card
        """
        with torch.autocast(self.device.type, torch.bfloat16, enabled=self.amp):
            state = net.encode((sample['obs'], sample['history'], sample['extra']))
        legal = sample['values'] > -math.inf
        outputs = net.rate_pairs(state, sample['options']) if 'options' in sample else net.rate_cards(state, legal)
        points = net.get_points(outputs, sample['blind_hand'])
        target = sample['values'].masked_fill(~legal, 0)
        losses = {'values': (F.smooth_l1_loss(points / ERROR, target / ERROR, reduction='none') * legal).sum(1) / legal.sum(1)}

        log_choice = (points / TEMPERATURE).masked_fill(~legal, -1e9).log_softmax(1)
        best = (target / TEMPERATURE).masked_fill(~legal, -1e9).log_softmax(1)
        losses['choice'] = (best.exp() * (best - log_choice) * legal).sum(1)
        losses['lost'] = (log_choice.exp() * (sample['values'].amax(1, keepdim=True) - target) * legal).sum(1) / 10

        rows = torch.arange(len(points), device=self.device)
        if net.options.has_classes:
            own = outputs[rows, sample['choice']]
            loss = F.cross_entropy(own[:, :RESULTS], sample['results'], reduction='none') + (own[:, RESULTS] - (sample['points'] - 60) / 60) ** 2
        else:
            reward = self.get_rewards(sample) * (1 if net.is_solo else -1)
            loss = ((points[rows, sample['choice']] - reward) / POINTS) ** 2
        losses['results'] = loss * sample['is_valid']

        losses['auxiliary'] = torch.zeros_like(loss)
        if hasattr(net, 'places'): # Not in the old networks
            places, sides = net.places(state).view(-1, 3, 32), net.sides(state)
            is_hidden = sample['places'] < 3
            loss = F.cross_entropy(places, sample['places'].clamp(max=2).long(), reduction='none') * is_hidden
            losses['auxiliary'] = loss.sum(1) / is_hidden.sum(1).clamp(min=1)
            loss = F.binary_cross_entropy_with_logits(sides, sample['gets_card'].float(), reduction='none') * sample['is_open']
            losses['auxiliary'] = losses['auxiliary'] + loss.sum(1) / sample['is_open'].sum(1)
        return losses

    def learn(self, student, samples):
        """ Learns every decision once in random batches. Returns the mean losses. """
        totals = []
        for position, (net, average, optimizer) in enumerate(zip(student.nets, student.averages, student.optimizers)):
            parts = [samples[net.unique_suits, 'opponents' if position else 'solo']]
            if position == 0:
                parts.append(samples[net.unique_suits, 'pairs' if net.options.has_pairs else 'steps'])
            updates = max(len(parts[0]['choice']) // self.batch_size, 1)
            batches = [torch.randperm(len(part['choice']), device=self.device).tensor_split(updates) for part in parts]
            for rows in zip(*batches):
                losses = [self.get_losses(student, net, {key: value[part_rows] for key, value in part.items()}) for part, part_rows in zip(parts, rows)]
                losses = {key: torch.cat([part[key] for part in losses]).mean() for key in losses[0]}
                optimizer.zero_grad()
                sum(student.weights[key] * loss for key, loss in losses.items()).backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1)
                optimizer.step()
                student.updates[position] += 1
                decay = min(AVERAGE, student.updates[position] / (student.updates[position] + 10)) # The first ones are not worth much
                get_ema_multi_avg_fn(decay)(list(average.parameters()), list(net.parameters()), None)
                totals.append({key: loss.detach() for key, loss in losses.items()})
        return {f'{key}_loss': torch.stack([losses[key] for losses in totals]).mean() for key in totals[0]}

    def set_learning_rate(self):
        """ Rises quickly at the beginning, then falls in the form of a cosine until the end of the run """
        progress = min(self.frames / self.end_frames, 1)
        learning_rate = self.learning_rate * min(progress * 50 + 0.05, 1) * (0.01 + 0.99 * (1 + math.cos(math.pi * progress)) / 2)
        for student in self.students:
            for optimizer in student.optimizers:
                for group in optimizer.param_groups:
                    group['lr'] = learning_rate
        return learning_rate

    def train_step(self):
        """ The teacher plays a batch of games, all networks learn from it """
        learning_rate, student = self.set_learning_rate(), None
        if self.student_games and self.frames >= self.end_frames / 2:
            students = self.get_stable_students()
            student = students[int(torch.rand(1) * len(students))]
        samples = self.play(self.deals.deal(self.num_games), student=student)
        stats = {}
        for student in self.get_stable_students():
            start = time.perf_counter()
            stats[student.name] = {'learning_rate': learning_rate, **self.learn(student, samples)}
            if self.device.type == 'cuda':
                torch.cuda.synchronize()
            student.seconds += time.perf_counter() - start
        order = self.orders[0]
        self.frames += sum(len(samples[order, kind]['choice']) for kind in ('solo', 'opponents', 'pairs'))
        return stats

    # Evaluation

    @torch.no_grad()
    def evaluate(self, student):
        """
        Averaged weights in games they have never seen. lost: points per decision compared to the best card for the teacher (opponents: points of the soloplayer),
        error: mean distance (square) to the values of the teacher, result: to the results of the games
        """
        values = {}
        for net, kind in zip(student.averages, ('solo', 'opponents')):
            sample, parts = self.test_samples[net.unique_suits, kind], []
            for start in range(0, len(sample['choice']), 8192):
                part = {key: value[start:start+8192] for key, value in sample.items()}
                rows, target = torch.arange(len(part['choice']), device=self.device), part['values']
                legal = target > -math.inf
                with torch.autocast(self.device.type, torch.bfloat16, enabled=self.amp):
                    state = net.encode((part['obs'], part['history'], part['extra']))
                points = net.get_points(net.rate_cards(state, legal), part['blind_hand']).masked_fill(~legal, -math.inf)
                reward = self.get_rewards(part) * (1 if net.is_solo else -1)
                parts.append(torch.stack((target.amax(1) - target[rows, points.argmax(1)], (points - target).nan_to_num(0).square().sum(1) / legal.sum(1),
                                          (points[rows, part['choice']] - reward) ** 2)))
            lost, error, result = torch.cat(parts, 1).mean(1).tolist()
            values.update({f'lost_{kind}': lost, f'error_{kind}': error ** 0.5, f'result_{kind}': result ** 0.5})
        lost = []
        for decisions, target in self.test_discards:
            cards = choose_discard(self.test_games, decisions.idx, student.averages[0], self.amp).sort(1)[0]
            lost.append(target.amax(1) - target[(decisions.options == cards[:, None]).all(2)])
        return {**values, 'lost_discard': torch.cat(lost).mean().item()}

    def log(self, history, speed):
        """ Values of all networks on the screen and in log.csv """
        left = (self.end_frames - self.frames) / speed
        print(f'{self.frames / trainer.MILLION:.1f} of {self.end_frames // trainer.MILLION} million decisions, {speed:,.0f} per second, '
              f'{max(left, 0) / 3600:.1f} hours left', flush=True)
        rows = []
        for student in self.get_stable_students():
            row = {'million_decisions': round(self.frames / trainer.MILLION, 2), 'seconds': round(self.seconds), 'net': student.name}
            for key in history[0][student.name]:
                row[key] = float(sum(float(stats[student.name][key]) for stats in history) / len(history))
            row.update(self.evaluate(student), learning_seconds=student.seconds / self.frames * trainer.MILLION)
            if not all(math.isfinite(value) for key, value in row.items() if key != 'net'):
                self.leave_out(student)
                continue
            rows.append(row)
            print(f'   {student.name:20} lost points: soloplayer {row["lost_solo"]:.2f}, opponents {row["lost_opponents"]:.2f}, discard {row["lost_discard"]:.2f} | '
                  f'error {row["error_solo"]:.1f}, {row["error_opponents"]:.1f} | result {row["result_solo"]:.2f}, {row["result_opponents"]:.2f} | '
                  f'{row["learning_seconds"]:.1f} s per million', flush=True)
        self.write_rows(rows)
        if self.seconds > 600: # The first minutes show if everything works, then less often
            self.log_interval = max(self.log_interval, 300)


def get_places(games, idx, player):
    """ Who has the hidden cards (n, 32), 0 and 1: the other players (opponents: soloplayer, partner), 2: skat, 3: not hidden """
    first, second = (1, 2) if player == 0 else (0, 3 - player)
    skat = games.skat[idx] & (games.blind_hand[idx, None] | (player > 0))
    places = torch.full((len(idx), 32), 3, dtype=torch.uint8, device=games.device)
    for place, cards in enumerate((games.hands[idx, first], games.hands[idx, second], skat)):
        places[cards] = place
    return places
