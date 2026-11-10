# vLLM 0.24.0 R3 (enable_return_routed_experts) EngineCoreOutputs 解码失败 — 调试记录

> 调试日期:2026-07-14
> 环境:`verl` 自定义分支 `my-changes-backup`,R3 routed-experts replay + MoE GSPO
> 状态:**根因未最终定位**,已排除多条假设,在 EngineCore 编码侧加了自检探针,待实跑结果分叉

---

## 1. 现象

verl rollout(vLLMHttpServer Ray actor)跑 R3(`enable_return_routed_experts=True`)+ logprobs 时,`AsyncLLM` 从 EngineCore 子进程收 `EngineCoreOutputs` 跨进程 ZMQ IPC 解码失败,报错**非确定、每次不同**:

1. `msgspec.ValidationError: Cannot interpret '105' as a data type - at $[1][219][2][0]`
2. `msgspec.DecodeError: MessagePack data is malformed: trailing characters (byte 118507)`
3. `msgspec.ValidationError: cannot unpack non-iterable int object - at $[1][251][11]`

## 2. 环境

| 组件 | 版本 |
|---|---|
| vllm | 0.24.0(`.venv`,唯一安装,`include-system-site-packages=false`) |
| numpy | 2.3.5 |
| msgspec | 0.21.1 |
| executor | `distributed_executor_backend="mp"` → `AsyncMPClient`(ZMQ IPC) |

只有**一个** vllm,排除多版本/encoder-decoder 布局不一致。

## 3. 关键结构(已确认)

`EngineCoreOutputs` / `EngineCoreOutput` 都是 `msgspec.Struct(array_like=True, omit_defaults=True, gc=False)`。实测 `omit_defaults` 对 array_like **不省略字段**——13 个字段全部按位置编码。字段顺序:

```
EngineCoreOutputs: [0]engine_index [1]outputs [2]scheduler_stats [3]timestamp
                   [4]utility_output [5]finished_requests [6]wave_complete [7]start_wave
EngineCoreOutput:   [0]request_id [1]new_token_ids [2]new_logprobs [3]new_prompt_logprobs_tensors
                   [4]pooling_output [5]finish_reason [6]stop_reason [7]events
                   [8]kv_transfer_params [9]trace_headers [10]prefill_stats
                   [11]routed_experts(np.ndarray|None) [12]num_nans_in_logits
```

- 路径 `$[1][N][2][0]` = `outputs[N].new_logprobs[0]` = `LogprobsLists.logprob_token_ids`
- 路径 `$[1][N][11]` = `outputs[N].routed_experts`

## 4. 机制(decode 侧,已验证)

- `MsgpackDecoder(EngineCoreOutputs)` 的 `dec_hook` 对 `np.ndarray` 字段调 `_decode_ndarray`:`dtype, shape, data = arr; np.frombuffer(buffer, dtype=dtype)`。
- **numpy 2.x** 对 int 型 dtype 抛 `TypeError: Cannot interpret '105' as a data type`(实测:`np.frombuffer(b'\x00'*4, dtype=105)` 精确复现)。msgspec 把 dec_hook 里抛的异常包成 `ValidationError` 并带路径。
- 正常编码下 `_encode_ndarray` 返回 `(obj.dtype.str, obj.shape, data)`,dtype 一定是字符串(`'<u1'`/`'<i8'`),round-trip 完全正常(本地多组复现均通过)。
- 所以 int 105 / int 0 出现在 dtype 槽位 = **编码侧产出的字节流本身畸形**,不是解码器对任意 ndarray 出错。

`n_bufs=1025`(1 主 + 1024 aux)、`outputs` 1024 元素、主缓冲 119453 字节但对象实际在 118507 结束(**多 946 字节 trailing**)——这是 EngineCore 编码侧在大批量、非确定地产生畸形 `EngineCoreOutputs`。

## 5. 探针

### 5.1 decode 侧:`verl_debug_r3.py`(repo 根目录)
monkeypatch `MsgpackDecoder.decode` + `_decode_ndarray` + `_decode_tensor`,解码失败时打印路径上的 `value_at_path` 和每个 output 的 `new_logprobs`/`routed_experts` 结构。

**放置**:必须在 `vLLMHttpServer` 这个 **Ray actor worker 进程**里 import(解码在此发生)。推荐放 `vLLMHttpServer.__init__` 第一行(每次 actor 创建都执行,不受 Ray 模块缓存影响),并**重启 Ray**。模块顶部 import 会被 Ray worker 缓存,改完不重启则不生效。

验证已加载:grep actor 日志 `[R3-DBG] installed`。

### 5.2 encode 侧:已改 `.venv/.../vllm/v1/serial_utils.py` 的 `MsgpackEncoder.encode_into`
EngineCore 子进程一定 import serial_utils,所以改这里能进到 `output_thread`。编码后自检:
- 扫每个 output 的 `routed_experts`,非 None 且无 `dtype` 属性 → 打 `[R3-ENC] outputs[i].routed_experts NOT ndarray ...`
- raw 解码主缓冲,失败 → 打 `[R3-ENC] MAIN BUF MALFORMED after encode_into: ...`(查 trailing)

已测:正常 ndarray 不打印、能解码;`routed_experts=0` 时打印 `NOT ndarray type=int val=0`。

## 6. 已排除的假设

| 假设 | 验证 | 结论 |
|---|---|---|
| 多个 vllm / encoder-decoder 布局不一致 | `pip show` + sys.path,仅一个 0.24.0 | 排除 |
| `logprobs=0` 占位分支产出畸形 `logprob_token_ids` | 本地手搓 ndarray round-trip 均通过;且第3次报错在 `routed_experts`([11])不是 `new_logprobs`([2]) | 不是稳定的数据 bug |
| `msgspec.encode_into` 复用 buffer 不截断(残留 trailing) | 实测原生与 vllm wrapper 都会截断(233→101) | 排除 |
| `MsgpackEncoder` 多线程并发竞争 `aux_buffers` | `process_output_sockets` 是单 `output_thread`,encoder 为线程局部变量 | 排除 |
| 降级 `numpy<2` 能修 | `dtype=105` 在 numpy 1.x 同样失败(仅措辞不同) | 无效,别试 |
| 单进程 `LLM.generate()` 测试脚本能复现 | 解码只在 `AsyncMPClient`(mp+AsyncLLM)IPC 路径发生,`InprocClient` 无 encoder/decoder | 无法复现(见 §7) |

## 7. 为什么测试脚本复现不了

两个叠加原因:

1. **编解码 round-trip 只在多进程 IPC 路径**:`make_client` 逻辑——`multiprocess_mode=True` → `AsyncMPClient`/`SyncMPClient`(才有 `encoder`/`decoder`);`multiprocess_mode=False` → `InprocClient`(**无**编解码,EngineCoreOutputs 当活对象返回,ndarray 永不过 msgpack)。单进程 `LLM(...).generate()` 走 InprocClient,永远复现不了。
2. **畸形值是 sampler/scheduler 实跑产出的特定数据**,手搓的 ndarray 的 `dtype.str` 一定是字符串,编码永远正常。复现的必要条件 = AsyncLLM + mp executor + R3 + logprobs + 那批特定数据,基本就是 verl rollout server 路径本身。

## 8. 编码侧关键代码位置

- `vllm/v1/engine/core.py:1589` `process_output_sockets`(output_thread 主体)
  - `:1595` `encoder = MsgpackEncoder()`(无 OOB consumer,所有 tensor/ndarray 走 aux_buffers)
  - `:1644-1648` 复用 `reuse_buffers` 里的 bytearray,`encode_into(outputs, buffer)` + `send_multipart(buffers, copy=False, track=True)`
- `vllm/v1/core/sched/scheduler.py`
  - `:1506-1520` 从 `model_runner_output.routed_experts` 取 `routing_data` / `routing_offsets`
  - `:1616-1654` 每请求算 `routed_experts`:prefill 走 `routed_experts_mgr.get(block_ids, ...)`,decode 走 `routing_data[切片]`;**代码里只产生 None 或 ndarray,没有 int 0**
  - `:1703` `routed_experts=routed_experts` 塞进 `EngineCoreOutput`
- `vllm/v1/serial_utils.py` `MsgpackEncoder._encode_ndarray` / `_encode_tensor`(enc_hook)

## 9. 当前结论

- **表层**:EngineCore 编码侧在 R3+logprobs+大批量下,非确定地产出畸形 `EngineCoreOutputs`(主缓冲 trailing + 某字段 int 化),跨 IPC 解码失败,表现随数据变化。
- **里层归属**:既是 vLLM 的 bug(IPC 编码在特定配置/规模下坏掉),也由 verl 触发(R3+logprobs=0 的配置)。
- **未定**:int 0 / trailing 究竟来自 scheduler 把 routed_experts 设成 0,还是 encode/buffer 层写坏,还是 zmq 发送/aux memoryview 生命周期——待 §5.2 encode 侧自检实跑结果分叉。

## 10. 下一步

重跑,看 `[R3-ENC]` 输出,三种情况:

1. 打 `outputs[N].routed_experts NOT ndarray ... int ...` → scheduler 编码前就把 routed_experts 设成 0,source 在 `scheduler.py:1616-1654`,问题在 vLLM scheduler。
2. 打 `MAIN BUF MALFORMED ... trailing` 但无 NOT-ndarray → 活对象干净,encode/buffer 层写坏(大批量下 aux_buffers 交互 bug),问题在 vLLM serial_utils。
3. 两条都不打但 decode 仍报错 → 畸形在 encode 之后(zmq 发送/aux memoryview 生命周期),问题在 vLLM zero-copy 发送路径。

把出现的 `[R3-ENC]` 行(含输出索引/行号)贴回,据此定位具体分支并给对应修法。

## 11. 回滚

- decode 探针 `verl_debug_r3.py`:从 `vLLMHttpServer.__init__` 删掉 `import verl_debug_r3` 即可(文件本身可留可删)。
- encode 自检:删 `.venv/.../vllm/v1/serial_utils.py` 里 `MsgpackEncoder.encode_into` 中 `--- R3-ENC self-check ---` 到 `--- end self-check ---` 之间的块。
