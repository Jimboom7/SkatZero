import signal

if __name__ == '__mp_main__': # Process started by the duel: Ctrl+C is handled by the main process, also during the slow imports
    signal.signal(signal.SIGINT, signal.SIG_IGN)

from skatzero.evaluation.duel import main

if __name__ == '__main__':
    main()
