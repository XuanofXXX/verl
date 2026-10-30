"""Per-test wall-clock limits; prepared records always use seconds."""

import math


def raw_time_limit_seconds(value):
    """Decode the original CodeContests protobuf Duration (seconds + nanos)."""
    if value is None:
        return None
    seconds = float(value["seconds"]) + float(value["nanos"]) / 1_000_000_000
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError(f"Invalid CodeContests time limit: {value!r}")
    return seconds or None


def test_timeout(cases, default):
    value = cases.get("time_limit_seconds")
    if value is None:
        return default
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"Invalid time_limit_seconds: {value!r}")
    return seconds


def attach_time_limit(record, seconds):
    """Attach only timing metadata, preserving filtered tests and checker source."""
    import json

    truth = json.loads(record["reward_model"]["ground_truth"])
    truth["time_limit_seconds"] = seconds
    record["reward_model"]["ground_truth"] = json.dumps(truth, ensure_ascii=False)
    arguments = record["extra_info"].get("tools_kwargs", {}).get("run_codecontests_tests", {}).get("create_kwargs")
    if arguments is not None:
        public = json.loads(arguments["public_tests"])
        public["time_limit_seconds"] = seconds
        arguments["public_tests"] = json.dumps(public, ensure_ascii=False)
    return record
