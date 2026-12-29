"""
Plays duels between all networks of a distillation (distill.py) and the teacher, only on the CPU.

    python compare_nets.py D auswahl_D --deals 50000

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
    """ Folder, options and the last values of all networks in the log """
    folder = find_checkpoints(name)
    if not os.path.isfile(f'{folder}/state.tar'):
        raise FileNotFoundError(f'{folder} contains no distillation')
    options = torch.load(f'{folder}/state.tar', map_location='cpu', weights_only=True)['options']
    values = {}
    if os.path.isfile(f'{folder}/log.csv'):
        with open(f'{folder}/log.csv', encoding='utf-8') as file:
            values = {row['net']: row for row in csv.DictReader(file)}
    return options['--nets'], options['--teacher'], values

def print_table(rows, against, deals):
    """ rows: (net, values of the duel, values of the log), the best one first """
    print(f'\nNetworks against {against}, {deals} deals:')
    names = ('score', 'as soloplayer', 'as opponents')
    width = max(len(net) for net, _, _ in rows)
    print(f'{"":{width}}' + ''.join(f'{name:>18}' for name in names) + ''.join(f'{name:>12}' for name in LOG_VALUES.values()))
    for net, values, log in rows:
        print(f'{net:{width}}' + ''.join(f'{format_value(values[name]):>18}' for name in names) + ''.join(f'{float(log.get(key, "nan")):12.2f}' for key in LOG_VALUES))

def save_table(rows, file):
    os.makedirs(os.path.dirname(file), exist_ok=True)
    with open(file, 'w', encoding='utf-8', newline='') as csv_file:
        writer = csv.writer(csv_file, lineterminator='\n')
        writer.writerow(['net', 'score', 'score error', 'as soloplayer', 'as opponents', *LOG_VALUES])
        for net, values, log in rows:
            writer.writerow([net, *(f'{value:.4f}' for value in (*values['score'], values['as soloplayer'][0], values['as opponents'][0])), *(log.get(key, '') for key in LOG_VALUES)])

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('gametype', choices=['D', 'G'])
    parser.add_argument('name', help='run of distill.py')
    parser.add_argument('--version', default='last', help='million decisions of the networks, default: last')
    parser.add_argument('--against', metavar='MODEL', help='opponent, default: the (last) teacher')
    add_arguments(parser)
    args = parser.parse_args()
    if min(args.deals, args.processes) < 1:
        parser.error('--deals and --processes have to be positive')
    torch.set_num_threads(1) # The work is done by processes, threads would only disturb them
    try:
        try:
            nets, teacher, log = read_run(args.name)
            against = args.against or teacher[-1]
            sources = [f'{args.name}{f"/{net}" if len(nets) > 1 else ""}:{args.version}' for net in nets]
            sources = [check_sources(args.gametype, source, against, None)[0] for source in sources]
        except (OSError, ValueError) as error:
            raise SystemExit(f'Error: {error}') from None
        chunks = get_chunks(args.gametype, args.deals)
        rows = [(net, summarize(run_duel(args.gametype, source, against, chunks, processes=args.processes)), log.get(net, {})) for net, source in zip(nets, sources)]
    except KeyboardInterrupt:
        raise SystemExit('Stopped') from None
    rows.sort(key=lambda row: -row[1]['score'][0])
    print_table(rows, against, args.deals)
    file = f'testresults/{os.path.basename(os.path.normpath(args.name))}.csv'
    save_table(rows, file)
    print(f'Saved in {file}. A difference between two networks counts from about 3 standard errors on, because each of them has its own error')

if __name__ == '__main__':
    main()
