"""
Fast training for suit games (D) and Grand (G) on the GPU. Null still needs train.py.

    python train_fast.py D my_run --init skat_lstm_D --frames 500

The same command continues an interrupted run, a higher number of frames makes it longer. Ctrl+C saves and stops.
"""
import argparse
import ctypes
import sys

from skatzero.fast.trainer import FastTrainer

def disable_power_throttling():
    """ Windows 11 slows down programs without a visible window, e.g. when the PC is locked (about 175,000 instead of 265,000 moves per second) """
    if sys.platform != 'win32':
        return
    kernel32 = ctypes.WinDLL('kernel32')
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.SetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
    # PROCESS_POWER_THROTTLING_STATE: version 1, control execution speed (1) and timer resolution (4), both off
    state = (ctypes.c_uint32 * 3)(1, 1 | 4, 0)
    if not kernel32.SetProcessInformation(kernel32.GetCurrentProcess(), 4, state, ctypes.sizeof(state)): # 4: ProcessPowerThrottling
        print('Power throttling could not be disabled, the training may be slower when the PC is locked')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Fast training for suit games (D) and Grand (G)')
    parser.add_argument('gametype', choices=['D', 'G'])
    parser.add_argument('name', help='folder of the run below models/checkpoints')
    parser.add_argument('--init', help='start of a new run: folder with a model.tar (below models/checkpoints) or other models like models/latest. Default: random weights')
    parser.add_argument('--frames', type=int, default=500, help='length of the run in million moves (default: %(default)s)')
    parser.add_argument('--games', type=int, default=8192, help='games played at once, see benchmark.py (default: %(default)s)')
    parser.add_argument('--coach', action='store_true', help='coach-guided learning: plays mainly deals that are still open')
    parser.add_argument('--beta', type=float, default=0.1, help='strength of the coach: the probability to win has to be between beta and 1 - beta (default: %(default)s)')
    parser.add_argument('--lr-decay', type=int, default=0, help='million moves at the end of the run with a falling learning rate (default: %(default)s)')
    parser.add_argument('--ema', type=float, default=0, help='also save averaged weights (<position>_<version>_ema.pth), e.g. 0.999')
    parser.add_argument('--save-interval', type=int, default=50, help='million moves between two checkpoints (default: %(default)s)')
    parser.add_argument('--amp', action='store_true', help='half precision for choosing the cards')
    parser.add_argument('--compile', action='store_true', help='torch.compile for learning, does not work everywhere')
    parser.add_argument('--device', default='cuda', help='cuda or cpu (default: %(default)s)')
    args = parser.parse_args()

    disable_power_throttling()
    trainer = FastTrainer(
        args.gametype,
        args.name,
        init=args.init,
        frames=args.frames,
        num_games=args.games,
        coach=args.coach,
        beta=args.beta,
        decay_frames=args.lr_decay,
        ema=args.ema,
        amp=args.amp,
        compile=args.compile,
        save_interval=args.save_interval,
        device=args.device
    )
    trainer.start()
