# """R3 decode debugger — import in the vLLMHttpServer ACTOR process to see what
# EngineCore sends. Must run inside the actor that owns AsyncMPClient (the decode
# happens there), NOT in the driver.

# Reliable placement: inside vLLMHttpServer.__init__ in
# verl/workers/rollout/vllm_rollout/vllm_async_server.py, add as the FIRST line:
#     import verl_debug_r3  # noqa: F401
# And restart Ray (workers cache imported modules).

# Look for "[R3-DBG] installed" in the actor worker's stderr; if absent, the probe
# is not loaded in that process.
# """
# import re
# import sys
# import logging

# import msgspec
# import vllm.v1.serial_utils as su

# # Print to stderr directly so output does not depend on root logging config.
# def _emit(msg):
#     print(f"[R3-DBG] {msg}", file=sys.stderr, flush=True)

# logger = logging.getLogger("verl_debug_r3")
# logger.setLevel(logging.WARNING)
# if not logger.handlers:
#     _h = logging.StreamHandler(sys.stderr)
#     _h.setFormatter(logging.Formatter("[R3-DBG] %(message)s"))
#     logger.addHandler(_h)
# logger.propagate = False

# _orig_decode = su.MsgpackDecoder.decode
# _orig_ndarray = su.MsgpackDecoder._decode_ndarray
# _orig_tensor = su.MsgpackDecoder._decode_tensor
# _PATH_IDX = re.compile(r"\[(\d+)\]")


# def _walk_path(obj, path):
#     cur = obj
#     for idx in path:
#         try:
#             cur = cur[idx]
#         except Exception as e:  # noqa: BLE001
#             return f"<cannot walk [{idx}]: {e}; cur_type={type(cur).__name__}>"
#     return cur


# def _describe(v):
#     if v is None:
#         return "None"
#     if isinstance(v, (list, tuple)) and len(v) == 3:
#         d0 = v[0]
#         if isinstance(d0, str):
#             return f"ndarray(dtype={d0!r}, shape={v[1]}, data=<{type(v[2]).__name__}>)"
#         return (f"MALFORMED-ndarray(dtype={d0!r}({type(d0).__name__}), "
#                 f"shape={v[1]!r}, data={v[2]!r:.80})")
#     return f"<{type(v).__name__}> {v!r:.120}"


# def _summarize(raw):
#     try:
#         outs = raw[1]
#     except Exception:  # noqa: BLE001
#         return "  (could not read outputs list)"
#     lines = [f"  n_outputs={len(outs)}"]
#     for i, eco in enumerate(outs):
#         try:
#             new_lp = eco[2]
#         except Exception:  # noqa: BLE001
#             lines.append(f"  [{i}] <short len={len(eco)}>")
#             continue
#         if isinstance(new_lp, (list, tuple)) and new_lp:
#             lp = "{" + ",".join(f"[{j}]={_describe(f)}" for j, f in enumerate(new_lp)) + "}"
#         else:
#             lp = repr(new_lp)
#         re_desc = _describe(eco[11]) if len(eco) > 11 else "n/a"
#         lines.append(f"  [{i}] req={eco[0]!r} new_logprobs={lp} routed_experts[11]={re_desc}")
#     return "\n".join(lines)


# def decode(self, bufs):
#     try:
#         return _orig_decode(self, bufs)
#     except msgspec.ValidationError as e:
#         msg = str(e)
#         idxs = [int(i) for i in _PATH_IDX.findall(msg.split(" at ")[-1])]
#         try:
#             raw = msgspec.msgpack.decode(bufs[0]) if isinstance(bufs, (list, tuple)) \
#                 else msgspec.msgpack.decode(bufs)
#         except Exception as ee:  # noqa: BLE001
#             raw = f"<raw decode failed: {ee}>"
#         val = _walk_path(raw, idxs) if isinstance(raw, list) else raw
#         _emit(f"decode failed: {msg}")
#         _emit(f"  path={idxs}")
#         _emit(f"  value_at_path={val!r:.300}")
#         _emit(f"  value_type={type(val).__name__}")
#         _emit(f"  n_bufs={len(bufs) if isinstance(bufs,(list,tuple)) else 1}")
#         _emit(f"  raw_summary:\n{_summarize(raw) if isinstance(raw,list) else raw}")
#         raise
#     except Exception as e:  # noqa: BLE001
#         _emit(f"decode non-validation error: {type(e).__name__}: {e}")
#         raise


# # Belt-and-suspenders: also log at the numpy/torch call site inside dec_hook.
# def _decode_ndarray(self, arr):
#     try:
#         dtype, shape, data = arr
#     except Exception:  # noqa: BLE001
#         _emit(f"_decode_ndarray: cannot unpack arr={arr!r:.120}")
#         raise
#     if not isinstance(dtype, str):
#         _emit(f"_decode_ndarray MALFORMED dtype={dtype!r}({type(dtype).__name__}) "
#               f"shape={shape!r} data={data!r:.80}")
#     return _orig_ndarray(self, arr)


# def _decode_tensor(self, arr):
#     try:
#         dtype, shape, data = arr
#     except Exception:  # noqa: BLE001
#         _emit(f"_decode_tensor: cannot unpack arr={arr!r:.120}")
#         raise
#     if not isinstance(dtype, str):
#         _emit(f"_decode_tensor MALFORMED dtype={dtype!r}({type(dtype).__name__}) "
#               f"shape={shape!r} data={data!r:.80}")
#     return _orig_tensor(self, arr)


# su.MsgpackDecoder.decode = decode
# su.MsgpackDecoder._decode_ndarray = _decode_ndarray
# su.MsgpackDecoder._decode_tensor = _decode_tensor
# _emit(f"installed MsgpackDecoder probes pid={__import__('os').getpid()}")
