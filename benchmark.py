"""
Checks the fast training on this computer and measures its speed, takes a few minutes. Nothing is saved except testresults/benchmark.txt.

    python benchmark.py D
"""
import argparse
import contextlib
import io
import itertools
import os
import platform
import tempfile
import time

import torch

from skatzero.fast import trainer
from skatzero.fast.deals import DealGenerator
from skatzero.fast.engine import Games

MINIMUM = 50000 # Moves per second for the planned training times
run_number = itertools.count()

def report(text):
    print(text, flush=True)
    with open('testresults/benchmark.txt', 'a', encoding='utf-8') as file:
        file.write(text + '\n')

def random_choice(legal, count=1):
    return (torch.rand(legal.shape, device=legal.device) + legal).topk(count)[1] # Legal cards are always higher

def check_engine(gametype, device, n=500):
    """ The same random games on the CPU (compared with the normal environment in the unit tests) and on the device """
    deals = DealGenerator(gametype, 'cpu', 1).deal(n)
    pair = [Games(gametype, deals), Games(gametype, {key: value.to(device) for key, value in deals.items()})]

    def compare(function):
        cpu, other = (function(games) for games in pair)
        for a, b in zip(cpu, other):
            if a.dtype != b.dtype or not torch.equal(a, b.cpu()):
                raise SystemExit(f'Error: The engine calculates different results on {device}. Please report this and do not start a training.')
        return cpu

    idx = (~deals['blind_hand']).nonzero()[:, 0]
    compare(lambda games: games.features(idx.to(games.device), 0, discard=True))
    cards = random_choice(pair[0].hands[idx, 0], 2)
    for games in pair:
        games.discard(idx.to(games.device), cards.to(games.device))
    for _ in range(30):
        legal, players = compare(lambda games: (games.legal_cards(), games.player))
        for player in range(3):
            idx = (players == player).nonzero()[:, 0]
            compare(lambda games: games.features(idx.to(games.device), player))
        cards = random_choice(legal)[:, 0]
        for games in pair:
            games.step(cards.to(games.device))
    compare(lambda games: (games.rewards(True), games.rewards(False)))
    report(f'Engine on {device}: identical to the CPU in {n} random games')

def measure(function, device, seconds):
    """ Results per second. function returns the number of its results. """
    def synchronize():
        if device.type == 'cuda':
            torch.cuda.synchronize()
    function() # Warm up
    synchronize()
    start, count = time.perf_counter(), 0
    while time.perf_counter() - start < seconds:
        count += function()
        synchronize()
    return count / (time.perf_counter() - start)

def play_random(gametype, deals, with_features):
    games = Games(gametype, deals)
    idx = (~games.blind_hand).nonzero()[:, 0]
    games.discard(idx, random_choice(games.hands[idx, 0], 2))
    for _ in range(30):
        if with_features:
            for player in range(3):
                games.features((games.player == player).nonzero()[:, 0], player)
        games.step(random_choice(games.legal_cards())[:, 0])
    return games.n * 30

def get_trainer(gametype, device, num_games, **options):
    with contextlib.redirect_stdout(io.StringIO()):
        return trainer.FastTrainer(gametype, str(next(run_number)), init='models/latest', num_games=num_games, device=device, **options)

def get_arguments(num_games, options):
    return f'--games {num_games}' + ''.join(f' --{option}' for option in options)

def measure_parts(gametype, device, n, seconds):
    fast = get_trainer(gametype, device, n)
    deals = fast.deals.deal(n)
    data, _ = fast.play(deals)

    def play(amp=False):
        fast.amp = amp
        fast.play(deals)
        return n * 31

    def learn():
        return sum(fast.learn(position, *data[position])[1] for position in range(3)) * fast.batch_size

    report(f'Parts with {n} games at once, {sum(len(samples[0]) for samples in data) / n / 31:.0%} of the moves are learned:')
    parts = [('deals', lambda: len(fast.deals.deal(n)['start'])),
             ('moves, only rules', lambda: play_random(gametype, deals, False)),
             ('moves, rules and features', lambda: play_random(gametype, deals, True)),
             ('moves, with networks', play),
             ('decisions learned', learn)]
    if device.type == 'cuda': # On the CPU it is not faster and needs PyTorch 2.2
        parts.append(('moves, with networks (--amp)', lambda: play(True)))
    for name, function in parts:
        report(f'  {measure(function, device, seconds):>12,.0f} {name} per second')

def measure_training(gametype, device, num_games, seconds, **options):
    """ Moves per second of the complete training, 0 if it does not work """
    def train():
        before = model.frames
        model.train_step()
        return model.frames - before
    try:
        model = get_trainer(gametype, device, num_games, **options, beta=0.28, beta_frames=0)
        if model.coach is not None: # A trained coach keeps about 45 % of the deals, so more of them are needed. This one is not trained: random decisions
            predict = model.coach.predict
            model.coach.predict = lambda deals: torch.rand_like(predict(deals))
        speed = measure(train, device, seconds)
    except Exception as error: # pylint: disable=broad-except
        report(f'  Not possible: {get_arguments(num_games, options)} ({type(error).__name__}: {str(error).splitlines()[0][:150] if str(error) else ""})')
        return 0
    memory = ''
    if device.type == 'cuda':
        memory = f', {torch.cuda.max_memory_allocated() / 2**30:.1f} GB'
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    report(f'  {speed:>12,.0f} moves per second with {get_arguments(num_games, options)}{memory}')
    return speed

def run(gametype, device, games, seconds):
    report(f'\n{time.strftime("%Y-%m-%d %H:%M")} {gametype}, {platform.system()} {platform.release()}, {os.cpu_count()} threads, Python {platform.python_version()}, '
           f'PyTorch {torch.__version__}, {torch.cuda.get_device_name() if device.type == "cuda" else "CPU"}')
    check_engine(gametype, device)
    measure_parts(gametype, device, games[len(games) // 2], seconds)

    report('Complete training:')
    speeds = {(n, amp): measure_training(gametype, device, n, seconds, **({'amp': True} if amp else {}))
              for amp in ((False, True) if device.type == 'cuda' else (False,)) for n in games}
    n, amp = max(speeds, key=speeds.get)
    speed, options = speeds[n, amp], {'amp': True} if amp else {}
    compiled = measure_training(gametype, device, n, seconds, **options, compile=True)
    if compiled > 1.03 * speed:
        speed, options['compile'] = compiled, True
    measure_training(gametype, device, n, seconds, **options, coach=True)

    if speed == 0:
        raise SystemExit('The training does not work on this computer. Please report testresults/benchmark.txt.')
    report(f'Fastest: {get_arguments(n, options)}\n500 million moves take {500e6 / speed / 3600:.1f} hours, 2 billion {2e9 / speed / 3600:.1f}, 6 billion {6e9 / speed / 3600:.1f}')
    if speed < MINIMUM:
        report(f'This is below {MINIMUM:,} moves per second. Please report testresults/benchmark.txt before starting long trainings.')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Checks the fast training on this computer and measures its speed')
    parser.add_argument('gametype', choices=['D', 'G'])
    parser.add_argument('--games', type=int, nargs='+', default=[4096, 8192, 16384], help='numbers of games at once to try')
    parser.add_argument('--seconds', type=float, default=5, help='duration of every measurement')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    os.makedirs('testresults', exist_ok=True)
    with tempfile.TemporaryDirectory() as temporary_folder:
        trainer.CHECKPOINTS = temporary_folder
        run(args.gametype, torch.device(args.device), args.games, args.seconds)
