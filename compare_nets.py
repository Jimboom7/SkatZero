"""
Plays duels between all networks of a distillation (distill.py) and the teacher, only on the CPU.

    python compare_nets.py D selection_D --deals 50000

Every duel is also saved in testresults/duels.csv, the table at the end in testresults/<run>.csv.
"""
import signal

if __name__ == '__mp_main__': # Process started by the duel: Ctrl+C is handled by the main process, also during the slow imports
    signal.signal(signal.SIGINT, signal.SIG_IGN)

import argparse
import csv
import os

import torch

from skatzero.evaluation.duel import add_arguments, check_sources, format_value, get_chunks, run_duel, summarize
from skatzero.evaluation.vec_engine import find_checkpoints

LOG_VALUES = {'lost_solo': 'lost solo', 'lost_opponents': 'lost opp.', 'lost_discard': 'lost disc.', 'learning_seconds': 's/million'} # See distill.py


def read_run(name):
    """ Networks, teachers and the last values of all networks in the log """
    folder = find_checkpoints(name)
    if not os.path.isfile(f'{folder}/state.tar'):
        raise FileNotFoundError(f'{folder} contains no distillation')
    options = torch.load(f'{folder}/state.tar', map_location='cpu', weights_only=True)['options']
    values = {}
    if os.path.isfile(f'{folder}/log.csv'):
        with open(f'{folder}/log.csv', encoding='utf-8') as file:
            values = {row['net']: row for row in csv.DictReader(file)}
    return options['--nets'], options['--teacher'], values

def check_nets(gametype, sources):
    """ sources: {net: source}. Returns the final names (last -> 200), a network without files is left out: Its training was not stable """
    result, message = {}, ''
    for net, source in sources.items():
        try:
            result[net] = check_sources(gametype, source)[0]
        except FileNotFoundError as error:
            message = str(error)
            print(f'{net} is left out: {message}')
    if not result:
        raise FileNotFoundError(message)
    return result

def get_table(results, base=None):
    """
    results: {net: results of all deals, see duel}. Returns {net: mean and standard error of the values}, the best one first.
    base: network for the differences, default: the best one. They are more exact than the scores, because all networks played the same deals.
    """
    scores = {net: rewards[:, 0] - rewards[:, 1] for net, rewards in results.items()}
    order = sorted(scores, key=lambda net: -scores[net].mean())
    base = base or order[0]
    table = {}
    for net in order:
        values, difference = summarize(results[net]), scores[net] - scores[base]
        table[net] = {name: values[name] for name in ('score', 'as soloplayer', 'as opponents')}
        table[net]['compared to ' + base] = difference.mean(), difference.std() / len(difference) ** 0.5
    return table

def print_table(table, log, against, deals):
    print(f'\nNetworks against {against}, {deals} deals:')
    width, names = max(len(net) for net in table), list(list(table.values())[0])
    print(f'{"":{width}}' + ''.join(f'{name:>{max(len(name) + 3, 18)}}' for name in names) + ''.join(f'{name:>12}' for name in LOG_VALUES.values()))
    for net, values in table.items():
        print(f'{net:{width}}' + ''.join(f'{format_value(values[name]):>{max(len(name) + 3, 18)}}' for name in names)
              + ''.join(f'{float(log.get(net, {}).get(key, "nan")):12.2f}' for key in LOG_VALUES))
    print(f'A difference {names[-1]} counts from 2 standard errors on')

def save_table(table, log, file):
    os.makedirs(os.path.dirname(file), exist_ok=True)
    with open(file, 'w', encoding='utf-8', newline='') as csv_file:
        writer = csv.writer(csv_file, lineterminator='\n')
        writer.writerow(['net', *(column for name in list(table.values())[0] for column in (name, f'{name} error')), *LOG_VALUES])
        for net, values in table.items():
            writer.writerow([net, *(f'{number:.4f}' for value in values.values() for number in value), *(log.get(net, {}).get(key, '') for key in LOG_VALUES)])

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('gametype', choices=['D', 'G'])
    parser.add_argument('name', help='run of distill.py')
    parser.add_argument('--version', default='last', help='million decisions of the networks, default: last')
    parser.add_argument('--against', metavar='MODEL', help='opponent, default: the (last) teacher')
    parser.add_argument('--base', metavar='NET', help='the table shows the differences to this network, default: the best one')
    add_arguments(parser)
    args = parser.parse_args()
    if min(args.deals, args.processes) < 1:
        parser.error('--deals and --processes have to be positive')
    torch.set_num_threads(1) # The work is done by processes, threads would only disturb them
    try:
        try:
            nets, teacher, log = read_run(args.name)
            if args.base and args.base not in nets:
                raise ValueError(f'{args.base} is not one of the networks {" ".join(nets)}')
            sources = {net: f'{args.name}{f"/{net}" if len(nets) > 1 else ""}:{args.version}' for net in nets}
            against = check_sources(args.gametype, args.against or teacher[-1])[0]
            sources = check_nets(args.gametype, sources)
        except (OSError, ValueError) as error:
            raise SystemExit(f'Error: {error}') from None
        chunks = get_chunks(args.gametype, args.deals)
        results = {net: run_duel(args.gametype, source, against, chunks, processes=args.processes) for net, source in sources.items()}
    except KeyboardInterrupt:
        raise SystemExit('Stopped') from None
    table = get_table(results, args.base if args.base in sources else None)
    print_table(table, log, against, args.deals)
    file = f'testresults/{os.path.basename(os.path.normpath(args.name))}.csv'
    try:
        save_table(table, log, file)
        print(f'Saved in {file}')
    except OSError as error: # E.g. opened in Excel
        print(f'{file} NOT saved: {error}')

if __name__ == '__main__':
    main()
