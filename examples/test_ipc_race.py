"""Decisive race test: output-thread encodes a view into a reused buffer
while a main-thread overwrites it (mimicking model_runner next step).

If the inline `tobytes()` copy of a SMALL logprobs array (view into a reused
buffer) runs concurrently with an in-place overwrite, the main buffer's msgpack
gets corrupted -> msgspec.ValidationError on decode. This would explain the
intermittent, data-dependent errors in verl's R3 training.

    .venv/bin/python examples/test_ipc_race.py
"""

import sys
import threading
import time
import traceback

import numpy as np
from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs
from vllm.v1.outputs import LogprobsLists
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

# A reusable "model_runner CPU buffer" for logprobs, overwritten each step.
# Shape mimics a real per-step logprobs buffer: (num_tokens, num_logprobs+1).
# Small enough to go INLINE (<256B) when sliced per-request.
LP_BUF = np.zeros((64, 2), dtype=np.float32)  # 512B total; per-token slice = 8B (inline)
LP_IDS = np.zeros((64, 2), dtype=np.int32)
LP_RANKS = np.zeros((64,), dtype=np.int32)

stop = False
n_err = 0
n_ok = 0
err_sample = None


def output_thread():
    """Mimic the engine-core output thread: build EngineCoreOutput with a VIEW
    into the reused logprobs buffer, encode, decode, check."""
    global n_err, n_ok, err_sample
    dec = MsgpackDecoder(EngineCoreOutputs)
    idx = 0
    while not stop:
        # slice_request() returns a VIEW (1 token) into the reused buffer
        i = idx % 64
        lp = LogprobsLists(LP_IDS[i : i + 1], LP_BUF[i : i + 1], LP_RANKS[i : i + 1])
        out = EngineCoreOutput(request_id=f"r{idx}", new_token_ids=[idx], new_logprobs=lp)
        obj = EngineCoreOutputs(outputs=[out])
        try:
            frames = MsgpackEncoder().encode(obj)
            back = dec.decode(frames)
            # verify logprobs values are self-consistent (not mid-overwrite garbage)
            v = back.outputs[0].new_logprobs.logprobs
            if v.shape != (1, 2):
                raise ValueError(f"bad shape {v.shape}")
            n_ok += 1
        except Exception as e:
            n_err += 1
            if err_sample is None:
                err_sample = e
        idx += 1


def main_thread():
    """Mimic model_runner next step: overwrite the reused logprobs buffer."""
    global stop
    while not stop:
        # in-place overwrite (like self.routed_experts_cpu[:total].copy_(...))
        LP_BUF[:] = np.random.rand(*LP_BUF.shape).astype(np.float32)
        LP_IDS[:] = np.random.randint(0, 32000, size=LP_IDS.shape, dtype=np.int32)
        LP_RANKS[:] = np.random.randint(0, 1000, size=LP_RANKS.shape, dtype=np.int32)


def main():
    global stop
    print("=== race: output-thread encodes view, main-thread overwrites buffer ===")
    t_out = threading.Thread(target=output_thread)
    t_main = threading.Thread(target=main_thread)
    t_out.start()
    t_main.start()
    time.sleep(20.0)
    stop = True
    t_out.join(timeout=5)
    t_main.join(timeout=5)
    print(f"ok={n_ok}  err={n_err}")
    if err_sample is not None:
        print(f"first error: {type(err_sample).__name__}: {err_sample}")
        traceback.print_exception(type(err_sample), err_sample, err_sample.__traceback__)
        print("REPRODUCED: concurrent buffer overwrite corrupts the IPC main buffer.")
        sys.exit(1)
    print("no ValidationError from this race (window may be too small, or wrong mechanism)")
    sys.exit(0)


if __name__ == "__main__":
    main()
