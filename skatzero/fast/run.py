import csv
import ctypes
import os
import signal
import sys
import time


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


class Run:
    """
    Loop of a training with log and checkpoints, Ctrl+C saves and stops. A training needs train_step() (returns statistics), log(history, speed) and save(),
    also folder, frames, end_frames, save_interval and seconds (training time).
    """
    stop = False # Ctrl+C
    log_interval = 30 # Seconds
    length_option = '--frames'

    def write_rows(self, rows):
        """ Appends the rows (dicts) to log.csv """
        try:
            with open(os.path.join(self.folder, 'log.csv'), 'a', encoding='utf-8', newline='') as file:
                writer = csv.DictWriter(file, fieldnames=list(rows[0]))
                if file.tell() == 0:
                    writer.writeheader()
                writer.writerows(rows)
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
            print(f'This run is already finished. A higher number of {self.length_option} continues it.')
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
                if is_checkpoint or seconds > self.log_interval:
                    self.seconds += seconds
                    self.log(history, (self.frames - last_frames) / seconds)
                    if is_checkpoint:
                        self.save_safely(is_last)
                    history, last_log, last_frames = [], time.perf_counter(), self.frames
        finally:
            signal.signal(signal.SIGINT, old_handler)
        print('Stopped and saved. The same command continues the run.' if self.frames < self.end_frames else f'Finished. Checkpoints: {self.folder}')
