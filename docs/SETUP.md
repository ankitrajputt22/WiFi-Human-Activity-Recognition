# Setup

## Receiver and sender

Install ESP-IDF 5.5.6 using Espressif's official instructions and activate its shell environment. Connect both ESP32-S3 boards with data-capable cables. Keep them fixed during a test

From the repository root, build each application in its own directory

```sh
cd firmware/sender
idf.py set-target esp32s3
idf.py build
idf.py -p SENDER_PORT flash
```

Return to the repository root, then build the receiver

```sh
cd firmware/balanced_live_v1
idf.py build
idf.py -p RECEIVER_PORT flash monitor
```

Replace the port placeholders with actual ports. Windows commonly uses COM names. macOS uses device paths such as `/dev/cu.usbmodem...`. Use `python -m serial.tools.list_ports` to list ports after installing pyserial

Exit ESP-IDF monitor with Ctrl + ]. Do not run two serial readers on the same receiver port

The archived sender uses channel 11, HT40 and a nominal 100 packets per second. This source has not been rebuilt or flashed from this portfolio copy. The original saved results apply to the original tested setup

## Timed empty-area check

Install pyserial in a Python virtual environment. Keep the sender powered and the sensing area empty. Close other serial readers, then run from the repository root

```sh
python firmware/balanced_live_v1/live_check.py --port RECEIVER_PORT --seconds 35
```

The capture ends with `CAPTURE_COMPLETE`. It checks model identity and firmware failure messages. It does not validate activity accuracy. The helper defaults to COM4 if `--port` is omitted

## Prepared-window replay

Build `firmware/balanced_replay_v1` as a separate application. Flash it only when you want replay instead of the live receiver application. The replay inputs are prepared saved windows embedded in the source

## Recording and retraining

The host scripts in `tools` and `training/har_ml` are retained development sources. They depend on the original recording folders, split files and experiment plans. Raw recordings are intentionally omitted. Any `<original-data-root>` or `<original-project>` placeholders must be configured before using these historical scripts. Do not treat them as turnkey commands

`training/requirements_original_environment.txt` is the original saved environment snapshot, not a newly tested installation prescription. Root `requirements.txt` is an unpinned starting list. A new training environment has not been validated in this copy
