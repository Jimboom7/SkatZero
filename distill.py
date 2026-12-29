"""
New networks for suit games (D) and Grand (G) learn from an existing model on the GPU (phase 2 of docs/VERBESSERUNGSPLAN.md).

    python distill.py D selection_D --teacher main_D:last_ema --nets v1 v2 v4 v4-1024x6 --decisions 200
    python compare_nets.py D selection_D

All networks learn from the same games. Their names are explained in skatzero/fast/network.py, e.g. v4-1024x6+winner.
The same command continues an interrupted run, more decisions make it longer. Ctrl+C saves and stops.
"""
import argparse

import torch

from skatzero.fast.distill import Distiller
from skatzero.fast.run import disable_power_throttling

MEMORY = 0.6 # Highest share of the memory of the GPU. Without a limit PyTorch keeps more and more, and Windows gets slow when it is full

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='New networks for suit games (D) and Grand (G) learn from an existing model')
    parser.add_argument('gametype', choices=['D', 'G'])
    parser.add_argument('name', help='folder of the run below models/checkpoints, several networks get subfolders')
    parser.add_argument('--teacher', nargs='+', required=True, metavar='MODEL', help='models like in duel.py, the networks learn the mean of their values')
    parser.add_argument('--nets', nargs='+', required=True, metavar='NET', help='names of the networks, e.g. v1 v2-1024x6+winner (see skatzero/fast/network.py)')
    parser.add_argument('--decisions', type=int, default=200, help='length of the run in million decisions (default: %(default)s)')
    parser.add_argument('--student-games', type=float, default=0, help='share of the positions the networks play themselves in the second half of the run (default: %(default)s)')
    parser.add_argument('--games', type=int, default=8192, help='games played at once (default: %(default)s)')
    parser.add_argument('--batch-size', type=int, default=2048, help='decisions per update (default: %(default)s)')
    parser.add_argument('--learning-rate', type=float, default=0.001, help='highest learning rate (default: %(default)s)')
    parser.add_argument('--save-interval', type=int, default=50, help='million decisions between two checkpoints (default: %(default)s)')
    parser.add_argument('--full-precision', action='store_true', help='slower, only if there are problems with half precision')
    parser.add_argument('--device', default='cuda', help='cuda or cpu (default: %(default)s)')
    args = parser.parse_args()

    disable_power_throttling()
    if args.device.startswith('cuda'):
        torch.cuda.set_per_process_memory_fraction(MEMORY)
    try:
        distiller = Distiller(
            args.gametype,
            args.name,
            args.nets,
            args.teacher,
            frames=args.decisions,
            student_games=args.student_games,
            num_games=args.games,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            amp=not args.full_precision,
            save_interval=args.save_interval,
            device=args.device
        )
    except (OSError, ValueError) as error: # Wrong names or options
        raise SystemExit(f'Error: {error}') from None
    distiller.start()
