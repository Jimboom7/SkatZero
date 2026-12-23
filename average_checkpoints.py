"""
Averages the weights of the last checkpoints, which can remove the noise of the training, and compares the averages with the best version.

    python average_checkpoints.py D skat_lstm_D:17200 --last 10 20 50 --deals 50000

Every average is saved like a normal checkpoint in models/checkpoints/<folder>_avg<N>, the original folder is never changed.
With model.tar (averaged weights, optimizer and frames of the original), so the training can be continued with this folder.
"""
import signal

if __name__ == '__mp_main__': # Process started by the duel: Ctrl+C is handled by the main process, also during the slow imports
    signal.signal(signal.SIGINT, signal.SIG_IGN)

import argparse
import os
import re

import torch

from skatzero.evaluation.duel import add_arguments, check_sources, format_value, get_chunks, get_verdict, run_duel, summarize
from skatzero.evaluation.vec_engine import CHECKPOINT_FOLDER, find_checkpoints, get_versions, load_net, split_source


def split_version(version):
    """ 17200_ema -> (17200, '_ema') """
    number = re.match(r'\d+', version)[0]
    return int(number), version[len(number):]

def select_versions(folder, version, count):
    """ The last complete checkpoints up to this version, None if there are not enough """
    number, suffix = split_version(version)
    complete, incomplete = [[v for v in versions if split_version(v)[0] <= number] for versions in get_versions(folder, suffix)]
    if len(complete) < count:
        print(f'No average of {count} checkpoints: There are only {len(complete)} complete ones up to {version} in {folder}')
        return None
    selected = complete[-count:]
    for v in incomplete:
        if split_version(v)[0] > split_version(selected[0])[0]:
            print(f'{v} is skipped, it does not have all three positions')
    return selected

def get_shapes(weights):
    return {name: tuple(value.shape) for name, value in weights.items()}

def average_networks(files):
    """ Network of the last file with the mean of the weights of all files """
    total = None
    for file in files:
        net = load_net(file)
        weights = {name: value.double() for name, value in net.state_dict().items()}
        if total is not None and get_shapes(weights) != get_shapes(total):
            raise ValueError(f'{file} has a different architecture than {files[0]}')
        total = weights if total is None else {name: total[name] + value for name, value in weights.items()}
    net.load_state_dict({name: value / len(files) for name, value in total.items()})
    return net

def average_model_tar(file, nets, target):
    """ Copy of model.tar with other weights """
    checkpoint = torch.load(file, map_location='cpu', weights_only=False)
    weights = [net.state_dict() for net in nets]
    if [get_shapes(w) for w in weights] != [get_shapes(w) for w in checkpoint['model_state_dict']]:
        print(f'   {file} belongs to a different architecture: The average has no model.tar and can not be trained')
        return
    checkpoint['model_state_dict'] = weights
    if checkpoint.get('ema_state_dict') is not None: # Averaged weights of train_fast.py start again
        checkpoint['ema_state_dict'] = None
    torch.save(checkpoint, target)
    print(f'   model.tar with optimizer and frames of the original ({checkpoint["frames"] / 1e6:.0f} million frames)')

def read_text(path):
    with open(path, encoding='utf-8') as file:
        return file.read()

def save_average(source, count):
    """ Averages the last checkpoints up to source. Returns the new source, None if there are not enough checkpoints """
    name, version = split_source(source)
    folder, suffix = find_checkpoints(name), split_version(version)[1]
    versions = select_versions(folder, version, count)
    if versions is None:
        return None
    target = f'{CHECKPOINT_FOLDER}/{os.path.basename(os.path.abspath(folder))}{suffix}_avg{count}'
    description = f'{os.path.abspath(folder)}\n{" ".join(versions)}\n'
    if os.path.isdir(target): # Never overwrite anything, maybe a training was already continued there
        if not os.path.isfile(f'{target}/average.txt') or read_text(f'{target}/average.txt') != description:
            raise ValueError(f'{target} already exists, but is incomplete or contains other checkpoints (see average.txt). Please rename or delete it')
        print(f'{target} already exists and is used without a new calculation')
        return f'{target}:{version}'
    print(f'{target}: average of {count} checkpoints from {versions[0]} to {versions[-1]}', flush=True)
    files = [[f'{folder}/{position}_{v}.pth' for v in versions] for position in range(3)]
    nets = [average_networks(files[position]) for position in range(3)]
    os.makedirs(target)
    if os.path.isfile(f'{folder}/model.tar'):
        average_model_tar(f'{folder}/model.tar', nets, f'{target}/model.tar')
    for position in range(3):
        agent = torch.load(files[position][-1], map_location='cpu', weights_only=False)
        agent.net = nets[position].train(agent.net.training)
        torch.save(agent, f'{target}/{position}_{version}.pth')
    with open(f'{target}/average.txt', 'w', encoding='utf-8') as file: # Last file: the folder is complete
        file.write(description)
    return f'{target}:{version}'

def print_table(results, gametype, averages, against, deals):
    """ results: results of all deals for every number of checkpoints """
    values = {count: summarize(rewards) for count, rewards in results.items()}
    names = ('score', 'as soloplayer', 'as opponents')
    print(f'\nAverages against {against}, {deals} deals:')
    print(f'{"N":>5}' + ''.join(f'{name:>18}' for name in names))
    for count, value in values.items():
        print(f'{count:5d}' + ''.join(f'{format_value(value[name]):>18}' for name in names))

    best, best_solo, best_opponents = [max(values, key=lambda count: values[count][name][0]) for name in names]
    mean, error = values[best]['score']
    if mean > 0 and mean >= 2 * error:
        print(f'Best average: N = {best}, {get_verdict((mean, error), averages[best], against)}')
    else:
        print(f'No average is clearly better than {against}. The highest score has N = {best}')
    for count in results:
        if count != best: # Both played the same deals against the same model
            difference = (results[best][:, 0] - results[best][:, 1]) - (results[count][:, 0] - results[count][:, 1])
            print(f'   N = {best} compared to N = {count}: {format_value((difference.mean(), difference.std() / len(difference) ** 0.5))}')

    print('The soloplayer (position 0) and the opponents (positions 1 and 2) are independent networks and can be chosen separately:')
    print(f'   Best soloplayer: N = {best_solo} ({format_value(values[best_solo]["as soloplayer"])})')
    print(f'   Best opponents:  N = {best_opponents} ({format_value(values[best_opponents]["as opponents"])})')
    if best_solo != best_opponents:
        print(f'   To combine them, copy 0_*.pth of N = {best_solo} and 1_*.pth, 2_*.pth of N = {best_opponents} into a new folder')
    print('The best of several values is usually too high. Measure it again with other deals:')
    print(f'   python duel.py {gametype} {averages[best]} {against} --test')

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('gametype', choices=['D', 'G'])
    parser.add_argument('source', help='<folder>:<version>, the last checkpoint of the averages. Also <folder>:last or <folder>:last_ema')
    parser.add_argument('--last', type=int, nargs='+', default=[10, 20, 50], metavar='N', help='numbers of checkpoints, default: 10 20 50')
    parser.add_argument('--against', default='models/latest', metavar='MODEL', help='best version, default: models/latest. Sources like in duel.py')
    add_arguments(parser)
    args = parser.parse_args()
    if min(args.last + [args.deals, args.processes]) < 1:
        parser.error('--last, --deals and --processes have to be positive')
    if not re.match(r'\d|last|first', split_source(args.source)[1] or ''):
        parser.error('The source needs a version: <folder>:17200 or <folder>:last')
    torch.set_num_threads(1) # The work is done by processes, threads would only disturb them
    try:
        try:
            source, against = check_sources(args.gametype, args.source, args.against)
            averages = {count: save_average(source, count) for count in sorted(set(args.last))}
        except (OSError, ValueError) as error:
            raise SystemExit(f'Error: {error}') from None
        averages = {count: average for count, average in averages.items() if average}
        chunks = get_chunks(args.gametype, args.deals)
        results = {count: run_duel(args.gametype, average, against, chunks, processes=args.processes) for count, average in averages.items()}
    except KeyboardInterrupt:
        raise SystemExit('Stopped') from None
    if not results:
        raise SystemExit('No average was possible')
    print_table(results, args.gametype, averages, against, args.deals)

if __name__ == '__main__':
    main()
