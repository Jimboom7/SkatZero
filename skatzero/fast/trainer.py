"""
Fast training for suit games (D) and Grand (G): Thousands of games are played at once on the GPU, then the networks learn from them.

The learning is the same as in skatzero/dmc/trainer.py (Deep Monte Carlo with the same networks, features, rewards and optimizer),
only forced cards are not learned anymore. The files have the same format, so both trainers can continue the checkpoints of the other one.
"""
import copy
import csv
import math
import os
import signal
import time

import torch
from torch import nn
from torch.optim.swa_utils import get_ema_multi_avg_fn

from skatzero.dmc.model import DMCModel
from skatzero.dmc.utils import create_optimizers, save_checkpoint
from skatzero.env.skat import SkatEnv
from skatzero.evaluation.vec_engine import check_name, load_nets
from skatzero.fast.coach import Coach
from skatzero.fast.deals import DealGenerator
from skatzero.fast.engine import Games, encode_cards

CHECKPOINTS = 'models/checkpoints'
MILLION = 1000000
LOG_INTERVAL = 30 # Seconds
WARMUP = 500 # Updates without learning if the optimizer state is unknown, otherwise the first steps would be much too large


class FastTrainer:
    """
    Args:
        gametype (string): D or G
        name (string): Folder below models/checkpoints. An existing run is continued.
        init (string): Start of a new run: folder with a model.tar or other models (see load_nets in evaluation/duel.py), None: random weights
        frames (int): Number of moves to train in millions
        num_games (int): Games played at once
        coach (boolean): Coach-guided learning, plays mainly open deals
        beta (float): Highest strength of the filter: Deals with a probability to win between beta and 1 - beta are played
        beta_frames (int): Million moves until the filter reaches this strength
        decay_frames (int): Million moves at the end of the run in which the learning rate falls to learning_rate_end
        ema (float): Also saves averaged weights with this decay per update, e.g. 0.999 (0: off)
        amp (boolean): Half precision for the choice of the cards (not for learning)
        compile (boolean): torch.compile for learning
        save_interval (int): Million moves between two checkpoints
    The other values are the ones of the old trainer.
    """
    def __init__(
        self,
        gametype,
        name,
        init=None,
        frames=500,
        num_games=8192,
        coach=False,
        beta=0.1,
        beta_frames=100,
        decay_frames=0,
        ema=0,
        amp=False,
        compile=False,
        save_interval=50,
        device='cuda',
        seed=None,
        exp_epsilon=0.01,
        batch_size=3200,
        max_grad_norm=40,
        learning_rate=0.0001,
        learning_rate_end=0.00001,
        alpha=0.99,
        momentum=0,
        epsilon=0.00001
    ):
        if not 0 <= beta < 0.5:
            raise ValueError('beta has to be between 0 and 0.5')
        self.gametype = gametype
        self.folder = os.path.join(CHECKPOINTS, name)
        self.num_games = num_games
        self.beta = beta
        self.beta_frames = beta_frames * MILLION
        self.decay_frames = decay_frames * MILLION
        self.ema = ema
        self.amp = amp
        self.save_interval = save_interval * MILLION
        self.exp_epsilon = exp_epsilon
        self.batch_size = batch_size
        self.max_grad_norm = max_grad_norm
        self.learning_rate = learning_rate
        self.learning_rate_end = learning_rate_end

        self.device = torch.device(device)
        if self.device.type == 'cuda':
            torch.set_float32_matmul_precision('high') # Faster, the difference is far below the noise of the training
        if seed is not None:
            torch.manual_seed(seed)
        self.discard_batch = 1024 if self.device.type == 'cuda' else 64 # Games, every one has 66 possible discards
        self.pairs = torch.triu_indices(12, 12, 1, device=self.device).t()
        self.all_cards = torch.arange(32, device=self.device).reshape(1, 32, 1)

        self.deals = DealGenerator(gametype, self.device, seed, shuffles=16384 if self.device.type == 'cuda' else 4096)
        self.coach = Coach(self.device) if coach else None
        env = SkatEnv(gametype=gametype)
        self.model = DMCModel(env.state_shape, env.action_shape, device='cpu')
        self.optimizers = None
        self.frames = self.start_frames = 0
        self.seconds = 0 # Training time
        self.warmup = 0
        self.stats = {f'{key}_{p}': 0 for key in ('mean_episode_return', 'loss') for p in range(3)} # Same keys as the old trainer
        self.ema_nets = None
        self.stop = False # Ctrl+C
        self.options = {'--init': init, '--coach': coach, '--beta': beta, '--ema': ema, '--lr-decay': decay_frames} # Must not change when continuing
        self.load(init, alpha, momentum, epsilon)
        self.end_frames = self.start_frames + frames * MILLION
        self.forward = [torch.compile(net) if compile else net for net in self.nets]

    @property
    def nets(self):
        return [agent.net for agent in self.model.get_agents()]

    # Files

    def load(self, init, alpha, momentum, epsilon):
        """ Continues the run if it exists, otherwise starts a new one from init """
        path = os.path.join(self.folder, 'model.tar')
        is_new = not os.path.isfile(path)
        if is_new:
            self.check_new_run(init)
            path = next((p for p in (os.path.join(CHECKPOINTS, init or '', 'model.tar'), os.path.join(init or '', 'model.tar')) if init and os.path.isfile(p)), None)
        state = torch.load(path, map_location='cpu', weights_only=False) if path is not None else {}
        if not is_new:
            self.check_continued_run(state)
        if state.get('gametype', self.gametype) != self.gametype:
            raise ValueError(f'{path} contains models for the game type {state["gametype"]}')

        if state:
            weights = state['model_state_dict']
        elif init:
            weights = [net.state_dict() for net in load_nets(init, self.gametype)]
        else:
            weights = [net.state_dict() for net in self.nets] # Random
        for agent, agent_weights in zip(self.model.get_agents(), weights):
            agent.load_state_dict(agent_weights)
            agent.net.to(self.device)
        self.optimizers = create_optimizers(3, self.learning_rate, momentum, epsilon, alpha, self.model)
        for optimizer, optimizer_state in zip(self.optimizers, state.get('optimizer_state_dict', [])):
            optimizer.load_state_dict(optimizer_state)
        self.warmup = state.get('warmup', 0 if state or not init else WARMUP)
        self.frames = state.get('frames', 0)
        self.stats.update(state.get('stats', {}))
        if self.coach is not None:
            self.coach.start_frames = self.frames # New coach: The filter has to start slowly
            if state.get('coach') is not None:
                self.coach.load_state_dict(state['coach'])
        if self.ema:
            self.ema_nets = copy.deepcopy(self.nets)
            for net, net_weights in zip(self.ema_nets, state.get('ema_state_dict') or []):
                net.load_state_dict(net_weights)

        if is_new:
            self.start_frames = self.frames
            print(f'New run in {self.folder}, start: {path or init or "random weights"}')
            os.makedirs(self.folder, exist_ok=True)
            self.save()
        else:
            self.options, self.start_frames, self.seconds = state['options'], state['start_frames'], state['seconds']
            self.save_agents(is_overwriting=False) # Missing if the program was stopped after saving model.tar
            print(f'Continuing the run in {self.folder} at {self.frames / MILLION:.1f} million moves')

    def check_new_run(self, init):
        if os.path.isdir(self.folder) and any(name.endswith('.pth') for name in os.listdir(self.folder)): # They would be mixed up with the new ones
            raise ValueError(f'{self.folder} contains checkpoints, but no model.tar. Please use another name or delete the folder')
        if init:
            check_name(init, self.gametype)

    def check_continued_run(self, state):
        if 'options' not in state:
            raise ValueError(f'{self.folder} belongs to the old trainer and is not changed. Use another name and --init {os.path.basename(self.folder)}')
        for option, value in state['options'].items():
            if self.options[option] != value and not (option == '--init' and self.options[option] is None):
                raise ValueError(f'The run in {self.folder} was started with {option} {value}, not {self.options[option]}. '
                                 'Please use the same options to continue it, or another name for a new run')

    @torch.no_grad()
    def save(self):
        if not all(weights.isfinite().all() for net in self.nets for weights in net.parameters()):
            raise FloatingPointError('The networks contain numbers that are not finite, so they are not saved')
        optimizer_states = [optimizer.state_dict() for optimizer in self.optimizers]
        for state in optimizer_states:
            state['param_groups'][0]['lr'] = self.learning_rate # The old trainer uses the value of the file, so it must not be the one of the warm-up or the end
        save_checkpoint({
            'gametype': self.gametype,
            'options': self.options,
            'model_state_dict': [net.state_dict() for net in self.nets],
            'optimizer_state_dict': optimizer_states,
            'stats': self.stats,
            'frames': self.frames,
            'start_frames': self.start_frames,
            'seconds': self.seconds,
            'warmup': self.warmup,
            'coach': self.coach.state_dict() if self.coach is not None else None,
            'ema_state_dict': [net.state_dict() for net in self.ema_nets] if self.ema else None,
        }, os.path.join(self.folder, 'model.tar'))
        self.save_agents(is_overwriting=self.frames // MILLION > self.start_frames // MILLION) # The start is needed for comparisons, even if the run is stopped immediately

    def save_agents(self, is_overwriting):
        """ Complete agents for evaluation, api and export """
        version = self.frames // MILLION
        for suffix, nets in (('', self.nets), ('_ema', self.ema_nets or [])):
            for p, net in enumerate(nets):
                path = os.path.join(self.folder, f'{p}_{version}{suffix}.pth')
                if is_overwriting or not os.path.isfile(path):
                    agent = copy.copy(self.model.get_agent(p))
                    agent.net = copy.deepcopy(net).cpu()
                    save_checkpoint(agent, path)

    # Self-play

    @torch.no_grad()
    def choose(self, position, games, idx, options, legal, discard=False):
        """
        Chooses one of the options (n, number, 1 or 2 cards) with the network for the games idx, sometimes a random one.
        Returns the cards (n, 1 or 2) and the data for learning.
        """
        obs, history, encoding = games.features(idx, position, discard)
        rows, columns = legal.nonzero(as_tuple=True)
        cards = encode_cards(encoding, rows[:, None], options[rows, columns])
        values = torch.full(legal.shape, -math.inf, device=self.device)
        values[rows, columns] = self.nets[position].action_values(obs.float(), history.float(), rows, *cards.unbind(1), amp=self.amp)

        is_random = torch.rand(len(idx), device=self.device) < self.exp_epsilon
        random_choice = (torch.rand(legal.shape, device=self.device) + legal).argmax(1) # Legal ones are always higher
        rows = torch.arange(len(idx), device=self.device)
        cards = options[rows, torch.where(is_random, random_choice, values.argmax(1))]
        action = torch.zeros((len(idx), 32), dtype=torch.bool, device=self.device).scatter_(1, encode_cards(encoding, rows[:, None], cards), True)
        return cards, (idx, obs, history, action)

    @torch.no_grad()
    def play(self, deals, learn_discard=None):
        """
        Plays all deals. Returns the data for learning of every position (obs, history, action, target) and the final games.
        learn_discard: Only the discards of these games are learned (default: all)
        """
        games = Games(self.gametype, deals)
        data = [[], [], []]
        for idx in (~games.blind_hand).nonzero()[:, 0].split(self.discard_batch):
            options = games.hands[idx, 0].nonzero()[:, 1].reshape(-1, 12)[:, self.pairs] # All 66 pairs of the 12 cards
            cards, samples = self.choose(0, games, idx, options, torch.ones(options.shape[:2], dtype=torch.bool, device=self.device), discard=True)
            games.discard(idx, cards)
            if learn_discard is not None:
                learned = learn_discard[idx]
                samples = [x[learned] for x in samples]
            data[0].append(samples)
        for _ in range(30):
            legal = games.legal_cards()
            cards = legal.int().argmax(1) # Correct for forced cards, most of them are not learned
            is_decision = legal.sum(1) > 1
            # The values of a few forced cards are used outside of the training, so they are learned too: in the first trick of hand games
            # by the bidding (Bidder.simulate_player_discards) and before the last trick by the api (value of the next state)
            if games.step_nr < 3:
                is_decision |= games.blind_hand & (games.player == 0)
            elif games.step_nr == 27:
                is_decision |= True
            for position in range(3):
                idx = (is_decision & (games.player == position)).nonzero()[:, 0]
                if len(idx) > 0:
                    chosen, samples = self.choose(position, games, idx, self.all_cards.expand(len(idx), -1, -1), legal[idx])
                    cards[idx] = chosen[:, 0]
                    data[position].append(samples)
            games.step(cards)

        rewards = games.rewards(is_training=True)
        for position in range(3):
            idx, obs, history, action = (torch.cat(x) for x in zip(*data[position]))
            target = rewards[idx] if position == 0 else -rewards[idx] / 4
            data[position] = (obs, history, action, target.float())
        return data, games

    # Learning

    def learn(self, position, obs, history, action, target):
        """ Learns every decision once in random batches. Returns the mean loss. """
        net, optimizer = self.nets[position], self.optimizers[position]
        average = get_ema_multi_avg_fn(self.ema)
        losses = []
        for rows in torch.randperm(len(target), device=self.device).split(self.batch_size):
            if len(rows) < self.batch_size and losses: # Only complete batches
                break
            values = self.forward[position](obs[rows].float(), history[rows].float(), action[rows].float())
            loss = ((values - target[rows])**2).mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), self.max_grad_norm)
            optimizer.step()
            losses.append(loss.detach())
            if self.ema:
                average(list(self.ema_nets[position].parameters()), list(net.parameters()), None)
        return torch.stack(losses).mean(), len(losses)

    def set_learning_rate(self):
        """ Constant, falls at the end of the run in the form of a cosine """
        rest = min((self.end_frames - self.frames) / self.decay_frames, 1) if self.decay_frames else 1
        learning_rate = self.learning_rate_end + (self.learning_rate - self.learning_rate_end) * (1 - math.cos(math.pi * rest)) / 2
        if self.warmup > 0:
            learning_rate = 0
        for optimizer in self.optimizers:
            for group in optimizer.param_groups:
                group['lr'] = learning_rate
        return learning_rate

    def get_beta(self):
        """ Strength of the coach, rises slowly at the beginning """
        return self.beta * min((self.frames - self.coach.start_frames) / self.beta_frames, 1) if self.beta_frames else self.beta

    def train_step(self):
        """ Plays a batch of games and learns from it. Returns statistics as tensors, so the GPU does not have to wait. """
        learning_rate = self.set_learning_rate()
        unfiltered = None
        if self.coach is not None:
            deals, unfiltered = self.coach.choose_deals(self.deals, self.num_games, self.get_beta())
        else:
            deals = self.deals.deal(self.num_games)
        data, games = self.play(deals, unfiltered)

        stats = {'learning_rate': learning_rate, 'beta': 0, 'kept': 1, 'coach_loss': 0}
        for position in range(3):
            stats[f'loss_{position}'], updates = self.learn(position, *data[position])
        self.warmup = max(self.warmup - updates, 0)
        rewards = games.rewards(is_training=True)
        won = rewards > 0
        everything = torch.ones_like(won) if unfiltered is None else unfiltered
        stats['won'] = won[everything].float().mean() # Unfiltered deals, comparable with and without a coach
        stats['mean_episode_return_0'] = rewards[everything].mean()
        if self.coach is not None:
            stats['beta'], stats['kept'] = self.get_beta(), self.coach.kept
            stats['coach_loss'] = self.coach.learn(deals, won)[everything].mean()
        self.frames += self.num_games * 30 + int((~games.blind_hand).sum())
        return stats

    def log(self, history, speed):
        """ Mean values since the last call: one line on the screen and in log.csv """
        row = {'million_moves': round(self.frames / MILLION, 2), 'seconds': round(self.seconds), 'moves_per_second': round(speed)}
        for key in history[0]:
            row[key] = float(sum(float(stats[key]) for stats in history) / len(history))
        if not all(math.isfinite(value) for value in row.values()):
            raise FloatingPointError(f'The training is not stable anymore, the last checkpoint was not changed: {row}')
        for key in self.stats:
            if key in row:
                self.stats[key] = row[key]
        for p in (1, 2):
            self.stats[f'mean_episode_return_{p}'] = -row['mean_episode_return_0'] / 4
        print(', '.join(f'{key} {value:.4g}' if isinstance(value, float) and key != 'million_moves' else f'{key} {value}' for key, value in row.items()), flush=True)
        try:
            with open(os.path.join(self.folder, 'log.csv'), 'a', encoding='utf-8', newline='') as file:
                writer = csv.DictWriter(file, fieldnames=list(row))
                if file.tell() == 0:
                    writer.writeheader()
                writer.writerow(row)
        except OSError as error: # E.g. opened in Excel
            print(f'log.csv could not be written: {error}')

    def request_stop(self, *_):
        """ Ctrl+C: The current step is finished first, so everything fits together """
        self.stop = True
        signal.signal(signal.SIGINT, signal.default_int_handler)
        print('Stopping after this step ... (Ctrl+C again stops immediately without saving)', flush=True)

    def save_safely(self, is_last):
        """ An error while saving must not destroy the progress """
        while True:
            try:
                self.save()
                return
            except (OSError, RuntimeError) as error: # E.g. the disk is full
                if not is_last:
                    print(f'The checkpoint could not be saved, the training goes on: {error}', flush=True)
                    return
                print(f'The last checkpoint could not be saved, trying again every minute (Ctrl+C gives up): {error}', flush=True)
                signal.signal(signal.SIGINT, signal.default_int_handler)
                time.sleep(60)

    def start(self):
        if self.frames >= self.end_frames:
            print('This run is already finished. Use more frames to continue it.')
            return
        old_handler = signal.signal(signal.SIGINT, self.request_stop)
        history, last_log, last_frames, is_last = [], time.perf_counter(), self.frames, False
        try:
            while not is_last:
                before = self.frames
                history.append(self.train_step())
                is_last = self.frames >= self.end_frames or self.stop
                is_checkpoint = self.frames // self.save_interval > before // self.save_interval or is_last
                seconds = time.perf_counter() - last_log
                if is_checkpoint or seconds > LOG_INTERVAL:
                    self.seconds += seconds
                    self.log(history, (self.frames - last_frames) / seconds)
                    if is_checkpoint:
                        self.save_safely(is_last)
                    history, last_log, last_frames = [], time.perf_counter(), self.frames
        finally:
            signal.signal(signal.SIGINT, old_handler)
        print('Stopped and saved. The same command continues the run.' if self.frames < self.end_frames else f'Finished. Checkpoints: {self.folder}')
