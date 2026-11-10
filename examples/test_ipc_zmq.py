"""Definitive transport repro: real zmq PUSH/PULL + encode_into + reused main
buffer + copy=False/track=True — the EXACT path EngineCoreProc.process_output_sockets
uses (core.py:1637). Static in-process round-trip passes; this tests whether
the real zero-copy zmq transport with buffer reuse corrupts frames.

    .venv/bin/python examples/test_ipc_zmq.py
    # force all-ndarray inline (disable aux zero-copy path):
    VLLM_MSGPACK_ZERO_COPY_THRESHOLD=999999999 .venv/bin/python examples/test_ipc_zmq.py
"""

import os
import sys
import threading
import time

import numpy as np
import zmq
from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs, FinishReason
from vllm.v1.outputs import LogprobsLists
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

THRESH = os.environ.get("VLLM_MSGPACK_ZERO_COPY_THRESHOLD", "256")
N_MSG = int(os.environ.get("N_MSG", "3000"))
ROUNDS = int(os.environ.get("ROUNDS", "8"))  # outputs per message

URL = "inproc://r3-repro"  # use ipc:// if you want a real socket; inproc is fine


def build_msg(seed):
    outs = []
    for i in range(ROUNDS):
        kw = dict(request_id=f"r{seed}-{i}", new_token_ids=[seed, i])
        # small logprobs (inline) + large routed_experts (aux) — both paths
        kw["new_logprobs"] = LogprobsLists(
            np.array([seed, i], dtype=np.int32),
            np.array([seed * 0.5, i * 0.25], dtype=np.float32),
            np.array([seed % 100], dtype=np.int32),
        )
        if i % 2 == 0:
            # large uint8 3D -> aux_buffers zero-copy path
            kw["routed_experts"] = np.full((256, 48, 8), (seed + i) % 200, dtype=np.uint8)
            kw["finish_reason"] = FinishReason.STOP
        outs.append(EngineCoreOutput(**kw))
    return EngineCoreOutputs(outputs=outs)


def sender(ctx, stop_evt, n_sent):
    sock = ctx.socket(zmq.PUSH)
    sock.bind(URL)
    encoder = MsgpackEncoder()
    reuse_buffers = []
    pending = deque = []
    from collections import deque as _d

    pending = _d()
    s = 0
    while not stop_evt.is_set():
        msg = build_msg(s)
        # reclaim done
        while pending and pending[-1][0].done:
            reuse_buffers.append(pending.pop()[2])
        buffer = reuse_buffers.pop() if reuse_buffers else bytearray()
        buffers = encoder.encode_into(msg, buffer)
        tracker = sock.send_multipart(buffers, copy=False, track=True)
        if not tracker.done:
            ref = msg if len(buffers) > 1 else None
            pending.appendleft((tracker, ref, buffer))
        elif len(reuse_buffers) < 4:
            reuse_buffers.append(buffer)
        s += 1
        n_sent[0] = s
    sock.close()


def receiver(ctx, stop_evt, n_recv, errs):
    sock = ctx.socket(zmq.PULL)
    sock.connect(URL)
    decoder = MsgpackDecoder(EngineCoreOutputs)
    while not stop_evt.is_set():
        try:
            frames = sock.recv_multipart(copy=False)
            out = decoder.decode(frames)
            # spot-check integrity
            o0 = out.outputs[0]
            if o0.new_logprobs is None:
                errs.append(("missing-logprobs", None))
            n_recv[0] += 1
        except Exception as e:
            errs.append((type(e).__name__, str(e)))
            if len(errs) > 8:
                break
    sock.close()


def main():
    import vllm

    print(f"vllm={vllm.__version__}  threshold={THRESH}  N_MSG~  ROUNDS={ROUNDS}")
    ctx = zmq.Context()
    stop = threading.Event()
    n_sent = [0]
    n_recv = [0]
    errs = []
    # give receiver time to connect
    rt = threading.Thread(target=receiver, args=(ctx, stop, n_recv, errs))
    rt.start()
    time.sleep(0.3)
    st = threading.Thread(target=sender, args=(ctx, stop, n_sent))
    st.start()
    time.sleep(8.0)
    stop.set()
    st.join(timeout=5)
    rt.join(timeout=5)
    print(f"sent={n_sent[0]}  recv={n_recv[0]}  errs={len(errs)}")
    for t, m in errs[:8]:
        print(f"  {t}: {m}")
    if errs:
        print("REPRODUCED on real zmq + encode_into + copy=False path.")
        sys.exit(1)
    print("no failure on this path")
    sys.exit(0)


if __name__ == "__main__":
    main()
