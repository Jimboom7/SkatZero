"""
Compares two models of the suit games (D) or Grand (G), only on the CPU. Null is only possible with evaluate.py.

    python duel.py D skat_lstm_D:17200 models/latest --deals 50000
    python duel.py D control_D:last control_D:first
    python duel.py G models/latest git:64dd1e3 --discards models/latest

The score is the result of A as soloplayer against B minus the result of B as soloplayer against A on the same deals (like evaluate.py).
Its two parts come from a third game, B against B: what does A gain in this role instead of B? So B should be the reference, e.g. models/latest.
All values are points per game, +- is one standard error. A difference counts from 2 standard errors on (50000 deals: about +-0.3 in D, +-0.4 in G).

Models:
    models/latest        folder with <gametype>_<position>.pth or .onnx
    git:<commit>         models/latest of an older commit
    <folder>:<version>   checkpoints <position>_<version>.pth, folder is a path or a name below models/checkpoints
                         version: 17200 or 17200_ema, also last, first (highest and lowest number), last_ema, first_ema
"""
import argparse
import csv
import multiprocessing as mp
import os
import queue
import signal
import time

import numpy as np
import torch

from skatzero.evaluation.simulation import read_dealers_from_log
from skatzero.evaluation.vec_engine import choose_discards, convert_deal, deal_cards, is_new, knows_discard, load_nets, play_games, resolve_source, stack_deals
from skatzero.game.player import Player
from skatzero.game.round import Round
from skatzero.game.utils import init_32_deck

FIRST_SEED = {'development': 10**12, 'test': 2 * 10**12} # So far apart that the two sets never overlap
CHUNK_SIZE = 500 # Deals played at the same time
MAX_ISS_DEALS = 10000
RESULT_FILE = 'testresults/duels.csv'
OUTPUT_INTERVAL = 20 # Seconds


def get_chunks(gametype, n, deal_set='development'):
    """ Parts of the deals for the processes: seeds of the training dealer (every deal has its own one) or finished deals of the ISS log """
    if deal_set == 'iss':
        deals = read_iss_deals(gametype, min(n, MAX_ISS_DEALS))
        return [{key: value[i:i+CHUNK_SIZE] for key, value in deals.items()} for i in range(0, len(deals['start']), CHUNK_SIZE)]
    first = FIRST_SEED[deal_set]
    return [range(first + i, first + min(i + CHUNK_SIZE, n)) for i in range(0, n, CHUNK_SIZE)]

def count_deals(chunks):
    return sum(len(chunk) if isinstance(chunk, range) else len(chunk['start']) for chunk in chunks)

def read_iss_deals(gametype, n):
    if not os.getenv('SKAT_PATH'):
        raise FileNotFoundError('The ISS log needs the environment variable SKAT_PATH, the folder which contains skatgame-games-07-2024')
    dealers = [dealer for dealer in read_dealers_from_log(gametype) if sorted(dealer.deck) == sorted(init_32_deck())] # Without damaged ones
    if not dealers:
        raise ValueError('No games found in the ISS log')
    deals = []
    for dealer in dealers[:n]:
        players, game_round = [Player(i) for i in range(3)], Round(None, gametype)
        game_round.initiate(players, dealer)
        deals.append(convert_deal(players, game_round))
    return stack_deals(deals)

def check_sources(gametype, *sources):
    """ Final names of the models (last -> 17200). Raises an error if a file is missing or broken """
    sources = [resolve_source(source) if source else None for source in sources]
    nets = [net for model in load_models(gametype, sources) if model for net in model]
    if any(is_new(net) for net in nets) and not all(isinstance(net, torch.nn.Module) for net in nets):
        raise ValueError('The new networks can not play against .onnx files')
    return sources

def load_models(gametype, sources):
    return [load_nets(source, gametype) if source else None for source in sources]

def play_chunk(gametype, deals, nets_a, nets_b, nets_discard):
    """ Results of the soloplayer (deals, 3): A against B, B against A, B against B. Without nets_discard every soloplayer discards with the own network """
    if isinstance(deals, range):
        deals = deal_cards(gametype, deals)
    deals_a = choose_discards(gametype, deals, (nets_discard or nets_a)[0])
    deals_b = deals_a if nets_discard else choose_discards(gametype, deals, nets_b[0])
    games = [(deals_a, nets_a, nets_b), (deals_b, nets_b, nets_a), (deals_b, nets_b, nets_b)]
    return np.stack([play_games(gametype, deals, [solo[0], opponents[1], opponents[2]]) for deals, solo, opponents in games], 1)

def work(tasks, results, gametype, sources):
    """ Process which plays chunks until it is stopped """
    signal.signal(signal.SIGINT, signal.SIG_IGN) # Ctrl+C is handled by the main process
    results.cancel_join_thread()
    torch.set_num_threads(1)
    models = load_models(gametype, sources)
    while mp.parent_process().is_alive(): # Otherwise the main process was killed
        try:
            number, deals = tasks.get(timeout=5)
        except queue.Empty:
            continue
        results.put((number, play_chunk(gametype, deals, *models)))

def play_with_processes(gametype, sources, chunks, processes, finished):
    """ Plays all chunks in several processes, calls finished(number, results) after each of them """
    context = mp.get_context('spawn')
    tasks, results = context.Queue(), context.Queue()
    for task in enumerate(chunks):
        tasks.put(task)
    workers = [context.Process(target=work, args=(tasks, results, gametype, sources), daemon=True) for _ in range(min(processes, len(chunks)))]
    try:
        for worker in workers:
            worker.start()
        missing = len(chunks)
        while missing:
            try:
                finished(*results.get(timeout=1)) # Without a timeout Ctrl+C doesn't work on Windows
                missing -= 1
            except queue.Empty:
                if any(worker.exitcode is not None for worker in workers):
                    raise RuntimeError('A process of the duel has failed, the reason is above') from None
    finally:
        tasks.cancel_join_thread() # Don't wait for chunks nobody needs anymore
        for worker in workers:
            if worker.pid is not None: # Already started
                worker.terminate()
                worker.join()

def duel(gametype, source_a, source_b, chunks, discards=None, processes=1):
    """ Plays the deals of get_chunks. Results of the soloplayer (deals, 3): A against B, B against A, B against B """
    sources = [resolve_source(source) if source else None for source in (source_a, source_b, discards)] # Not in the processes: A training could save a new version
    models = load_models(gametype, sources)
    if not discards and isinstance(chunks[0], range):
        for source, nets in zip(sources[:2], models):
            if not knows_discard(nets[0]):
                print(f'   Note: {source} is from before September 19, 2024, these networks never learned to discard and lose a lot with their own discards. '
                      'To compare only the card play: --discards models/latest')
    rewards = [None] * len(chunks)
    start = last_output = time.time()

    def finished(number, result):
        nonlocal last_output
        rewards[number] = result
        done = [result for result in rewards if result is not None]
        if time.time() - last_output > OUTPUT_INTERVAL and len(done) < len(chunks):
            last_output = time.time()
            done = np.concatenate(done)
            print(f'   {len(done)} of {count_deals(chunks)} deals, {last_output - start:.0f} s: score {format_value(summarize(done)["score"])}', flush=True)

    if processes > 1 and len(chunks) > 1:
        play_with_processes(gametype, sources, chunks, processes, finished)
    else:
        threads = torch.get_num_threads()
        torch.set_num_threads(1) # Exactly the same calculation as in the processes
        try:
            for number, deals in enumerate(chunks):
                finished(number, play_chunk(gametype, deals, *models))
        finally:
            torch.set_num_threads(threads)
    return np.concatenate(rewards)

def summarize(rewards):
    """ Mean and standard error of the score, its parts and the win rates of the soloplayer. rewards: see duel """
    a_against_b, b_against_a, b_against_b = rewards.T
    solo, opponents = a_against_b - b_against_b, b_against_b - b_against_a
    values = {'score': a_against_b - b_against_a, 'as soloplayer': solo, 'as opponents': opponents,
              'points per game': solo / 3 + opponents / 6, # Seeger-Fabian: soloplayer in one of three games
              'wins A': a_against_b > 0, 'wins B': b_against_a > 0}
    return {name: (float(value.mean()), float(value.std() / len(value) ** 0.5)) for name, value in values.items()}

def get_verdict(value, name_a, name_b):
    """ value: mean and standard error of the score """
    mean, error = value
    text = f' ({int(abs(mean) / error * 10) / 10} standard errors)' if error else '' # Rounded down: 2.0 is really reached
    if error == 0 or abs(mean) < 2 * error:
        return 'no clear difference' + text
    return f'{name_a if mean > 0 else name_b} is stronger' + text

def format_value(value):
    return f'{value[0]:+.2f} +- {value[1]:.2f}'

def print_result(values, source_a, source_b):
    """ values: see summarize """
    print(f'   Score:            {format_value(values["score"])}')
    print(f'   as soloplayer:    {format_value(values["as soloplayer"])}')
    print(f'   as opponents:     {format_value(values["as opponents"])}')
    print(f'   Points per game:  {format_value(values["points per game"])} (Seeger-Fabian: soloplayer/3 + opponents/6)')
    for name, text in (('wins A', 'A against B'), ('wins B', 'B against A')):
        print(f'   Soloplayer wins:  {values[name][0] * 100:.1f}% +- {values[name][1] * 100:.1f} ({text})')
    print(f'   Result:           {get_verdict(values["score"], source_a, source_b)}')

def save_result(values, gametype, source_a, source_b, deal_set, deals, discards):
    """ Appends the result to testresults/duels.csv. Returns a message for the output """
    row = {'date': time.strftime('%Y-%m-%d %H:%M'), 'gametype': gametype, 'A': source_a, 'B': source_b, 'deal set': deal_set, 'deals': deals, 'discards': discards}
    for name, (mean, error) in values.items():
        row[name], row[f'{name} error'] = f'{mean:.4f}', f'{error:.4f}'
    try:
        os.makedirs(os.path.dirname(RESULT_FILE), exist_ok=True)
        with open(RESULT_FILE, 'a+', encoding='utf-8', newline='') as file:
            file.seek(0)
            has_header = file.readline().strip().lstrip('\ufeff') == ','.join(row) # Otherwise the file is new or has other columns
            writer = csv.DictWriter(file, row, lineterminator='\n')
            file.seek(0, os.SEEK_END)
            if not has_header:
                writer.writeheader()
            writer.writerow(row)
        return f'saved in {RESULT_FILE}'
    except OSError as error: # E.g. opened in Excel
        return f'NOT saved: {error}'

def run_duel(gametype, source_a, source_b, chunks, deal_set='development', discards=None, processes=1):
    """ Duel with output, the result is also saved in testresults/duels.csv. Returns the results of all deals, see duel """
    n, discard_text = count_deals(chunks), 'log' if deal_set == 'iss' else discards or 'own'
    print(f'{gametype}: A = {source_a} against B = {source_b}, {n} {deal_set} deals, discards: {discard_text}, processes: {min(processes, len(chunks))}', flush=True)
    start = time.time()
    rewards = duel(gametype, source_a, source_b, chunks, discards, processes)
    seconds = time.time() - start
    values = summarize(rewards)
    print_result(values, source_a, source_b)
    message = save_result(values, gametype, source_a, source_b, deal_set, n, discard_text)
    print(f'   {seconds:.0f} seconds, {3 * n / seconds:.0f} games/s, {message}', flush=True)
    return rewards

def add_arguments(parser):
    """ Common arguments of duel.py and average_checkpoints.py """
    parser.add_argument('--deals', type=int, default=50000, help='default: %(default)s')
    parser.add_argument('--processes', type=int, default=torch.get_num_interop_threads(), help='default: number of physical cores (%(default)s), less if a training needs them')

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('gametype', choices=['D', 'G'])
    parser.add_argument('a', metavar='A', help='first model')
    parser.add_argument('b', metavar='B', help='second model')
    parser.add_argument('--discards', metavar='MODEL', help='both soloplayers use the discards of this model, default: every soloplayer the own ones')
    parser.add_argument('--test', action='store_true', help='test deals: only for the final measurement, the normal deals are for choosing between versions')
    parser.add_argument('--iss', action='store_true', help=f'at most {MAX_ISS_DEALS} real deals with their discards from the ISS log (environment variable SKAT_PATH)')
    add_arguments(parser)
    args = parser.parse_args()
    if args.iss and (args.test or args.discards):
        parser.error('--iss has its own deals and discards')
    if args.deals < 1 or args.processes < 1:
        parser.error('--deals and --processes have to be positive')
    deal_set = 'iss' if args.iss else 'test' if args.test else 'development'
    torch.set_num_threads(1) # The work is done by processes, threads would only disturb them
    try:
        try:
            source_a, source_b, discards = check_sources(args.gametype, args.a, args.b, args.discards)
            chunks = get_chunks(args.gametype, args.deals, deal_set)
        except (OSError, ValueError) as error:
            raise SystemExit(f'Error: {error}') from None
        run_duel(args.gametype, source_a, source_b, chunks, deal_set, discards, args.processes)
    except KeyboardInterrupt:
        raise SystemExit('Stopped, nothing was saved') from None
