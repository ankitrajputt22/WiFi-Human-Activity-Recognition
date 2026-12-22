"""Record CSI_RAW_V1 trials and preserve raw bytes, metadata, and quality results."""

import argparse
import collections
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time
import uuid

VERSION = "1.0.0"
SOURCE_SHA256 = "4cb0376afcfa4dd867b673e638f5f93ad047e85ee7c102aeb2bbeffbf026232a"
LABELS = {
    "standing": "Stand still at the marked position, arms relaxed.",
    "walking_in_place": "Walk in place at a comfortable steady pace.",
    "arm_raises": "Repeatedly raise both arms overhead and lower them comfortably.",
    "torso_bends": "Repeatedly bend forward comfortably and return upright.",
    "background": "Keep the sensing area empty; occupancy must be zero.",
}
GEOMETRY = (
    "room_id", "layout_id", "sender_board_id", "receiver_board_id",
    "sender_position", "receiver_position", "participant_position",
    "antenna_orientation", "cable_routing", "setup_photo_reference",
)
LIMITS = {"minimum_rate_hz": 50, "maximum_gap_s": 0.5,
          "minimum_parse_fraction": 0.99, "minimum_duration_fraction": 0.95}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, data):
    # Exclusive creation keeps previous trial evidence intact.
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def analyze(path, duration=None):
    path = Path(path)
    counts = collections.Counter()
    distributions = {name: collections.Counter() for name in
                     ("array_length", "channel", "first_word", "agc_gain", "fft_gain")}
    examples = []
    first_id = last_id = first_ts = last_ts = None
    missing = max_gap = 0
    raw_min = raw_max = gain_min = gain_max = None
    previous_terminated = True
    with path.open("rb") as stream:
        for line_number, raw in enumerate(stream, 1):
            counts["total_lines"] += 1
            previous_terminated = raw.endswith(b"\n")
            # Only the first/last incomplete fragments are boundary exclusions.
            if not previous_terminated:
                counts["ending_boundary_fragments"] += 1
                if raw.startswith(b"CSI_RAW_V1,"):
                    counts["measurement_ending_fragments"] += 1
                continue
            if not raw.startswith(b"CSI_RAW_V1,"):
                if line_number == 1 and not raw.startswith(b"CSI_"):
                    counts["beginning_boundary_fragments"] += 1
                else:
                    counts["unexpected_lines"] += 1
                continue
            counts["complete_measurement_rows"] += 1
            try:
                text = raw.decode("utf-8").rstrip("\r\n")
                row = next(csv.reader([text], strict=True))
                if len(row) != 28:
                    raise ValueError("expected 28 CSV fields")
                integer_fields = {k: int(row[k]) for k in [1, *range(3, 24), 25, 26]}
                packet_id, timestamp = integer_fields[1], integer_fields[18]
                if not (0 <= packet_id < 2**32 and 0 <= timestamp < 2**32):
                    raise ValueError("counter or timestamp outside uint32")
                gain = float(row[27])
                if not math.isfinite(gain) or gain <= 0:
                    raise ValueError("gain factor must be finite and positive")
                values = json.loads(row[24])
                if (not isinstance(values, list) or len(values) == 0 or
                        len(values) != integer_fields[22] or len(values) % 2):
                    raise ValueError("CSI array length mismatch or invalid complex pairs")
                if not all(type(v) is int and -128 <= v <= 127 for v in values):
                    raise ValueError("raw CSI values must be signed int8 integers")
                if row[2].lower() != "1a:00:00:00:00:00":
                    raise ValueError("unexpected sender MAC")
                if integer_fields[16] != 11 or integer_fields[17] != 2:
                    raise ValueError("unexpected channel configuration")
                if integer_fields[23] not in (0, 1):
                    raise ValueError("invalid first-word flag")
            except (ValueError, TypeError, csv.Error, UnicodeError) as error:
                counts["malformed_complete_rows"] += 1
                if len(examples) < 10:
                    examples.append({"line": line_number, "reason": str(error)})
                continue
            counts["valid_records"] += 1
            if last_id is not None:
                delta_id, delta_ts = packet_id - last_id, timestamp - last_ts
                counts["duplicate_ids"] += delta_id == 0
                counts["backward_ids_or_wraps"] += delta_id < 0
                counts["duplicate_timestamps"] += delta_ts == 0
                counts["backward_timestamps_or_wraps"] += delta_ts < 0
                missing += max(delta_id - 1, 0)
                max_gap = max(max_gap, delta_ts / 1e6)
            else:
                first_id, first_ts = packet_id, timestamp
            last_id, last_ts = packet_id, timestamp
            raw_min = min(values) if raw_min is None else min(raw_min, min(values))
            raw_max = max(values) if raw_max is None else max(raw_max, max(values))
            gain_min = gain if gain_min is None else min(gain_min, gain)
            gain_max = gain if gain_max is None else max(gain_max, gain)
            for name, index in [("array_length", 22), ("channel", 16),
                                ("first_word", 23), ("agc_gain", 25), ("fft_gain", 26)]:
                distributions[name][row[index]] += 1
    valid = counts["valid_records"]
    complete = counts["complete_measurement_rows"]
    prefixed = complete + counts["measurement_ending_fragments"]
    continuous = valid >= 2 and not any(counts[k] for k in (
        "duplicate_ids", "backward_ids_or_wraps", "duplicate_timestamps",
        "backward_timestamps_or_wraps"))
    span = (last_ts - first_ts) / 1e6 if continuous else None
    rate = (valid - 1) / span if span and span > 0 else None
    result = {
        "raw_file_path": str(path.resolve()), "bytes": path.stat().st_size,
        "sha256": digest(path), "counts": dict(counts),
        "complete_record_count": valid,
        "complete_row_parse_fraction": valid / complete if complete else 0,
        "all_prefixed_parse_fraction": valid / prefixed if prefixed else 0,
        "record_span_s": span, "record_rate_hz": rate,
        "maximum_gap_s": max_gap if continuous else None,
        "missing_sender_ids": missing if continuous else None,
        "missing_sequence_fraction": missing / (last_id - first_id + 1) if continuous else None,
        "scalar_range": [raw_min, raw_max], "gain_factor_range": [gain_min, gain_max],
        "distributions": {k: dict(v) for k, v in distributions.items()},
        "malformed_row_examples": examples, "criteria": LIMITS.copy(),
        "boundary_policy": "Exclude first nonmeasurement fragment and unterminated final line; preserve all bytes.",
        "counter_policy": "Reject duplicates, backward progression, resets, or wraps; do not bridge them for rates.",
    }
    failures = []
    if not continuous:
        failures.append("Insufficient continuous data or counter/timestamp discontinuity")
    if rate is None or rate < LIMITS["minimum_rate_hz"]:
        failures.append("Valid-record rate below 50/s")
    if not continuous or max_gap > LIMITS["maximum_gap_s"]:
        failures.append("Maximum gap exceeds 0.5 s or cannot be established")
    if result["complete_row_parse_fraction"] < LIMITS["minimum_parse_fraction"]:
        failures.append("Complete-row parsing below 99%")
    if counts["unexpected_lines"]:
        failures.append("Unexpected interior logs or nonmeasurement lines require review")
    if len(distributions["array_length"]) != 1:
        failures.append("CSI array length changes within recording")
    if duration is not None and (span is None or span < duration * LIMITS["minimum_duration_fraction"]):
        failures.append("Record span below 95% of requested duration")
    result["accepted"] = not failures
    result["exclusion_reasons"] = failures
    return result


def configure(args):
    path = args.root / "pilot_setup.json"
    if path.exists():
        raise ValueError("pilot_setup.json already exists; review it before creating a different setup")
    print("Describe actual positions in metres with a common reference point. Do not guess.")
    setup = {"schema_version": 1, "protocol_id": "pilot_v1", "labels": LABELS,
             "transition_rule": "Begin activity before capture; transitions are not empty background.",
             "requested_duration_s": 20, "window_duration_s": 2, "window_step_s": 0.5,
             "split_rule": "Assign whole trials by date before windowing; hold second date out for testing.",
             "port": "COM4", "receiver_uart_baud": 2000000,
             "wifi_channel": 11, "configured_sender_packet_rate": 100,
             "esp_idf_version": "5.5.6", "esp_csi_commit": "8633d67152db2808f141cc1595970aa9cf406045",
             "firmware_source_sha256": SOURCE_SHA256, "data_representation": "CSI_RAW_V1",
             "version_provenance": "Inherited handoff; source and UART configuration checked at recording.",
             "created_at": datetime.now().astimezone().isoformat()}
    for field in GEOMETRY:
        value = input(field.replace("_", " ") + ": ").strip()
        if not value:
            raise ValueError("Setup not saved: every geometry field needs an actual value")
        setup[field] = value
    print("\nProposed pilot instructions:")
    for label, instruction in LABELS.items():
        print(f"  {label}: {instruction}")
    answer = input("Use these instructions for 20-second trials, three repetitions per label, two people and two dates? Type YES: ")
    if answer.strip() != "YES":
        raise ValueError("Setup not saved. Resolve activity instructions first")
    setup["instructions_confirmed"] = True
    write_json(path, setup)
    print("Saved:", path)


def record(args):
    if not re.fullmatch(r"P[0-9]{2}", args.participant):
        raise ValueError("Participant must be an anonymous code such as P01")
    if args.repetition not in (1, 2, 3):
        raise ValueError("Repetition must be 1, 2, or 3")
    config_path = args.root / "pilot_setup.json"
    setup = json.loads(config_path.read_text(encoding="utf-8"))
    if (not setup.get("instructions_confirmed") or setup.get("labels") != LABELS or
            any(not isinstance(setup.get(k), str) or not setup[k].strip() for k in GEOMETRY)):
        raise ValueError("Complete the setup command before recording")
    if setup.get("requested_duration_s") != 20 or setup.get("receiver_uart_baud") != 2000000:
        raise ValueError("Unexpected protocol settings; review the protocol before collecting")
    receiver = args.root / "esp-csi/examples/get-started/csi_recv"
    source = receiver / "main/app_main.c"
    if digest(source) != SOURCE_SHA256 or setup.get("firmware_source_sha256") != SOURCE_SHA256:
        raise ValueError("Receiver source differs from the checked raw V1 firmware")
    config = (receiver / "sdkconfig").read_text(encoding="utf-8")
    if not re.search(r"^CONFIG_ESP_CONSOLE_UART_BAUDRATE=2000000$", config, re.M):
        raise ValueError("Receiver sdkconfig does not specify 2 Mbaud")
    try:
        import serial
    except ImportError:
        raise ValueError("pySerial is unavailable. Use the established ESP-IDF terminal") from None
    print("Check receiver B is COM4, sender A is powered, and the serial monitor is closed.")
    print(LABELS[args.activity])
    print("Keep board positions fixed. Begin the activity before confirming; empty the area for background.")
    if input("Ready to record? Type YES: ").strip() != "YES":
        raise ValueError("Recording cancelled")
    output = args.root / "recordings/pilot"
    output.mkdir(parents=True, exist_ok=True)
    lock = output / ".recording.lock"
    try:
        lock_stream = lock.open("x")
    except FileExistsError:
        raise ValueError("A recording lock exists. Confirm no recorder is running before removing it") from None
    raw_path = None
    try:
        lock_stream.write(str(datetime.now().astimezone())); lock_stream.close()
        started = datetime.now().astimezone()
        trial_id = f"{started:%Y%m%d_%H%M%S}_{args.participant}_{args.activity}_R{args.repetition:02d}_{uuid.uuid4().hex[:8]}"
        raw_path = output / (trial_id + ".txt")
        meta_path = output / (trial_id + ".json")
        meta = {"trial_id": trial_id, "recorder_version": VERSION,
                "recorder_sha256": digest(__file__), "setup_sha256": digest(config_path),
                "setup": setup, "participant_code": args.participant,
                "participant_role": "recording_block_only" if args.activity == "background" else "active_participant",
                "occupancy_count": 0 if args.activity == "background" else 1,
                "activity_label": args.activity, "repetition": args.repetition,
                "recording_date": started.date().isoformat(), "started_at": started.isoformat(),
                "requested_duration_s": 20, "raw_file_path": str(raw_path.resolve()),
                "firmware_source_sha256": digest(source),
                "sdkconfig_sha256": digest(receiver / "sdkconfig"),
                "firmware_runtime_verification": "Operator uses previously flashed firmware; local source hash does not verify running binary.",
                "status": "started", "notes": args.notes}
        # The start record survives interruption, including power loss.
        write_json(output / (trial_id + ".started.json"), meta)
        error = None
        elapsed = None
        try:
            with serial.Serial(setup["port"], setup["receiver_uart_baud"], timeout=0.2) as port:
                time.sleep(2)
                port.reset_input_buffer()
                with raw_path.open("xb") as stream:
                    print("Recording started. Continue for 20 seconds.", flush=True)
                    begin = time.monotonic()
                    while time.monotonic() - begin < 20:
                        stream.write(port.read(min(port.in_waiting or 1, 65536)))
                    elapsed = time.monotonic() - begin
        except (Exception, KeyboardInterrupt) as exc:
            error = f"{type(exc).__name__}: {exc}"
        meta["capture_elapsed_s"] = elapsed
        meta["finished_at"] = datetime.now().astimezone().isoformat()
        meta["capture_error"] = error
        meta["quality"] = analyze(raw_path, 20) if raw_path.exists() else None
        meta["accepted"] = error is None and bool(meta["quality"] and meta["quality"]["accepted"])
        meta["status"] = "accepted" if meta["accepted"] else "rejected"
        write_json(meta_path, meta)
        with (output / "manifest.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(meta, allow_nan=False) + "\n")
        print("Saved:", raw_path)
        print("Result:", meta["status"].upper())
        if meta["quality"]:
            print(json.dumps(meta["quality"], indent=2))
        if error:
            print("Capture error:", error)
        return 0 if meta["accepted"] else 2
    finally:
        lock_stream.close()
        lock.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1],
                        help="WifiHAR root (defaults to parent of tools folder)")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("setup", help="Document actual geometry and confirm pilot instructions")
    capture = sub.add_parser("record", help="Record one 20-second pilot trial")
    capture.add_argument("--participant", required=True)
    capture.add_argument("--activity", choices=LABELS, required=True)
    capture.add_argument("--repetition", required=True, type=int)
    capture.add_argument("--notes", default="")
    check = sub.add_parser("analyze", help="Read-only quality check; supports raw V1 only")
    check.add_argument("file", type=Path)
    check.add_argument("--duration", type=float)
    args = parser.parse_args(argv)
    if args.command == "analyze":
        result = analyze(args.file, args.duration)
        print(json.dumps(result, indent=2))
        return 0 if result["accepted"] else 2
    if args.command == "setup":
        configure(args)
        return 0
    return record(args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, KeyError) as error:
        print("Stopped:", error, file=sys.stderr)
        sys.exit(2)
