import argparse
from datetime import datetime
from pathlib import Path
import sys
import time
import serial

MODEL_SHA = 'f23455312babc6bc0ba64472305ba46059e8db3c4979b6d482e27bf36e8bf5e8'


def main():
    parser = argparse.ArgumentParser(description='Save a short balanced160 live signal check')
    parser.add_argument('--port', default='COM4')
    parser.add_argument('--seconds', type=int, default=35)
    args = parser.parse_args()
    if not 10 <= args.seconds <= 120:
        parser.error('--seconds must be between 10 and 120')
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    path = Path(__file__).resolve().parent / ('live_signal_' + stamp + '.log')
    print('Keep Board A powered. Keep the sensing area empty for this check.', flush=True)
    print('This command stops automatically. Wait for CAPTURE_COMPLETE.', flush=True)
    print('Saving: ' + str(path), flush=True)
    port = serial.Serial(port=None, baudrate=115200, timeout=0.25)
    port.port = args.port
    port.dtr = False
    port.rts = False
    try:
        port.open()
    except serial.SerialException as error:
        print('Cannot open port: ' + str(error), flush=True)
        print('Close ESP-IDF monitor and any other recorder, then try again.', flush=True)
        return 2
    started = None
    deadline = time.monotonic() + 15
    predictions = 0
    health = 0
    failures = 0
    wrong_model = False
    pending = b''
    try:
        with port, path.open('x', encoding='utf-8') as log:
            log.write('HOST_CAPTURE kind=empty_area_signal_check port=' + args.port +
                      ' host_local_start=' + datetime.now().isoformat() +
                      ' requested_seconds=' + str(args.seconds) + '\n')
            while True:
                now = time.monotonic()
                if started is not None and now - started >= args.seconds:
                    break
                if started is None and now >= deadline:
                    print('No matching firmware health message within 15 seconds. Send the saved log.', flush=True)
                    log.write('HOST_CAPTURE_END status=NO_MATCHING_FIRMWARE\n')
                    return 3
                pending += port.read(4096)
                while b'\n' in pending:
                    line, pending = pending.split(b'\n', 1)
                    text = line.decode('utf-8', errors='replace').rstrip('\r')
                    log.write(text + '\n')
                    log.flush()
                    print(text, flush=True)
                    if text.startswith('HAR_LIVE_HEALTH '):
                        health += 1
                        if ('model_sha256=' + MODEL_SHA) in text:
                            if started is None:
                                started = time.monotonic()
                                print('Matching model detected. Collecting for ' + str(args.seconds) + ' seconds.', flush=True)
                        else:
                            wrong_model = True
                    if text.startswith('HAR_LIVE_PRED '):
                        predictions += 1
                    if 'HAR_LIVE_FAIL' in text or 'Guru Meditation' in text or 'abort()' in text:
                        failures += 1
            end = ('HOST_CAPTURE_END status=CAPTURE_COMPLETE predictions=' + str(predictions) +
                   ' health_messages=' + str(health) + ' failure_messages=' + str(failures) +
                   ' wrong_model_message=' + str(wrong_model).lower() +
                   ' scope=signal_check_not_accuracy_validation')
            log.write(end + '\n')
            print(end, flush=True)
            print('CAPTURE_COMPLETE - You can return to the sensing area now.', flush=True)
            print('Log: ' + str(path), flush=True)
            return 0 if predictions and not failures and not wrong_model else 4
    except KeyboardInterrupt:
        print('Capture stopped early. Keep the partial log for review.', flush=True)
        return 130
    except (OSError, serial.SerialException) as error:
        print('Capture error: ' + str(error), flush=True)
        return 2


if __name__ == '__main__':
    sys.exit(main())
