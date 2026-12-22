# WiFi Human Activity Recognition

A portfolio copy of a two-board Wi-Fi CSI activity recognition prototype

This repository keeps project code, the selected model, technical diagrams and saved experimental results together. It is maintained separately from the original coursework workspace. This is a curated copy of collaborative work, not a claim of sole authorship. See [Credits](CREDITS.md)

## What it does

- Sender ESP32-S3 sends Wi-Fi packets
- Receiver ESP32-S3 collects channel state information (CSI)
- Receiver prepares two-second windows with a half-second step
- A compact statistics network predicts standing, walking in place, arm raises, torso bends or empty-area background
- A laptop displays and saves serial output

The computer trains the model. The receiver runs the exported model

![System flow](docs/images/System_Flow_drawio_preview.png)

## Hardware and software

- Two ESP32-S3-DevKitC-1-N8R8 boards with 8 MB flash and 8 MB PSRAM
- Fixed tripod placement and a marked activity position
- ESP-IDF 5.5.6
- Espressif TensorFlow Lite Micro 1.3.5 and ESP-NN 1.1.1
- Python tools for recording and model development

## Saved results

| Check | Recorded result |
|---|---:|
| Original statistics model mean development accuracy | 70.31% |
| Balanced160 mean development accuracy | 76.23% |
| Inspected S02 window accuracy | 83.36% |
| Walking recall on inspected S02 | 40.54% |
| Prepared-window board calculation checks | 15 of 15 passed |
| Mean replay feature and inference time | 195.56 ms |
| Mean live window processing time | 209.22 ms |
| Maximum live window processing time | 211.07 ms |
| Selected FP32 model | 25,300 bytes |

Development means use three fixed seeds and the same 540 windows. S02 contains 535 inspected windows. Board replay checks calculation agreement, not recognition accuracy. The saved 35-second empty-area live check produced 70 background predictions. Processing times exclude collecting the two-second input window. Read [Results and limitations](docs/RESULTS.md)

## Run the embedded model

Follow [Setup](docs/SETUP.md). The receiver build includes the selected model and its processing constants, so a retraining step is not required for that build. Building needs ESP-IDF and network access to download the pinned components

## Repository layout

- `firmware/sender` — archived sender source matching channel 11 and 100 packets/s
- `firmware/balanced_live_v1` — selected receiver model with live capture
- `firmware/balanced_replay_v1` — prepared-window board verification
- `firmware/raw_capture` — labelled recording firmware
- `tools` — host recording tools
- `training/har_ml` — historical model-development scripts
- `models` — selected model and normalization arrays
- `results` — saved model and device summaries
- `docs` — setup notes, results, original diagrams and charts

## Current limits

The recorded setup uses one active person in a controlled room. Walking remains difficult. Full fresh live accuracy across all five labels and the reserved final evaluation are pending. Raw recordings and split arrays are not included. Historical training scripts require the original data and experiment plans and are not a one-command retraining package. Raspberry Pi deployment and power measurements remain future work

## Credits and license information

See [CREDITS.md](CREDITS.md) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Reused firmware retains its source licenses. No new blanket license is applied to the collaborative project
