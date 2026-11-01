# ByteDance CodeContests default 自检记录（2026-10-13）

## 结论与数据范围

检查本地 `examples/bytedance_codecontests/raw_codecontestsplus/part-*.parquet` 的全部 10 个顶层分片，共 **11,690 道题**。
本次完全使用 default 自带题目、generator、generator_cmd、validator、checker 和 correct_submissions，没有混入原版 CodeContests 测试。

**需要纠正前面的描述：default 不包含现成的测试输入／参考输出对。** 它提供的是生成器和配套组件，需要执行生成命令、运行参考程序才能得到测试对。1x–5x 子目录未参与本次审计。

| 结果 | 题数 |
| --- | ---: |
| 全部生成命令通过本次自检 | 7,274 |
| 检查过程中发现失败 | 3,606 |
| 因工具／参考程序支持范围而未完成验证 | 810 |
| 合计 | 11,690 |

共完成 **256,540 个命令对应输入的端到端自检**。此数包含失败题目在首个失败前通过的输入，不代表最终可直接训练的数据量。
全量运行耗时 49.1 分钟，96 个线程。

## 自检方法

1. 读取全部顶层分片，保存源文件和审计代码 SHA-256。
2. 用 `shlex` 解析逐行 `./gen`／`./generator` 命令和注释；直接传 argv，不执行 shell。
   shell 循环、变量／算术展开、重定向等不支持的形式归为“未验证”，不是判定数据有错。
3. 编译 checker、validator、generator。使用现有固定 testlib 和 `readLong` 重载兼容补丁，C++17／O2；不修改原始源码。
4. 在每题 correct_submissions 中选取前 3 个 C++ 候选，取第一个成功编译的作为参考。
   无候选或三者均不能编译归为“未验证”。本轮没有执行 Python／Java 参考提交，也没有测 incorrect_submissions。
5. 逐条运行原始生成命令，交给同题 validator；通过后运行所选参考程序得到答案。
6. 用同一答案同时作为 checker 的提交输出与标准答案，检查退出码。
7. 每题遇到首个失败就记录阶段、命令行、返回码、错误信息、输入哈希等，并继续下一题。
   **失败题的后续命令没有执行**；只有通过题才覆盖全部已解析命令。

生成器：5 秒／256 MiB／64 MiB 输出；validator 和 checker：5 秒／256 MiB／1 MiB 日志输出；
参考程序：题目声明时限的 2 倍（最低 5 秒、最高 30 秒），内存取声明值与 256 MiB 的较大值，输出上限 64 MiB。
执行超时会清理进程组。编译沿用已有 60 秒／2 GiB 限制。
这些是本地兼容性条件；达到资源限制不等于逻辑错误。报告中的 failed 表示未通过此次执行，不是统一认定为“坏题”。

初始试跑错误地给生成器套用了 checker 的 1 MiB 输出上限，导致正常大输入被截断，因此已停止。
本报告仅统计修正为 64 MiB 后重新运行的 `default_selfcheck_20261013_v2`；旧目录不是最终结果。

## 未通过／未验证的阶段

| 阶段 | 题数 | 含义 |
| --- | ---: | --- |
| `validator` | 2,668 | 生成的输入被同题 validator 拒绝／validator 执行失败 |
| `reference_compile` | 719 | 未验证：没有可编译的候选 C++ 参考程序 |
| `reference_execution` | 438 | 所选参考程序执行失败（不能直接认定测试错误） |
| `checker_selfcheck` | 191 | 参考输出未通过 checker 自检／checker 执行失败 |
| `generator` | 187 | 生成器执行失败（包括超时、资源限制） |
| `generator_compile` | 112 | 生成器在当前 C++17/testlib 环境编译失败 |
| `structure` | 87 | 未验证：当前命令解析器不支持／必要字段不满足要求 |
| `checker_compile` | 7 | checker 在当前环境编译失败 |
| `command_expansion` | 4 | 未验证：命令含不支持的 shell 变量／算术展开 |
| `validator_compile` | 3 | validator 在当前环境编译失败 |

这些是每题的首个阻断阶段，互斥但不穷尽该题可能存在的全部问题。

运行后另行核对了命令中的 shell 表达式，将被按字面 argv 执行的这类命令归为未验证；原始报告保留为 `audit.raw.jsonl`，原始计数及调整名单记录在 manifest。实际执行版本保存在 `audit_default.executed.py`，其哈希与 manifest 的 audit_sha256 一致。当前工具已补充 shell 表达式检查，复跑会直接标为未验证。

## 已核实的例子

- **AIZU p00308 / Unknown Germ**：default 第一条命令 `./gen -n 1 -min_len 1 -max_len 1 -type all_o` 生成 `1\no\n`，validator 通过，但 checker 以 `o` 不符合 `^[ox]+$` 拒绝，退出码 3。原先问题在 default 原生链路仍可复现。
- **Codeforces 820_D**：在已修复 readLong 重载兼容性的环境下，default 的全部 32 条生成命令通过自检。

- **Codeforces 270_A**：`./gen -t 5 -type edge` 在首行写 5，却输出 10 个角度；validator 报 `Expected EOF`。
  原因是 edge 分支无条件压入 10 个值，输出时仍使用参数 t。
- **Codeforces 8_C**：`./gen -n 22 -type line` 生成重复的 `(100,100)`，被同题 validator 拒绝。
- **Codeforces 1333_E**：`./gen -n 2` 下正确提交输出 `-1`，checker 却以“可能有解”为由拒绝。
  独立枚举 2×2 棋盘的全部 24 种排列，均无法满足 rook teleports < queen teleports；因此 `-1` 正确，这是 checker 的逻辑错误。
  [穷举脚本](../../output/default_selfcheck_20261013_v2/evidence/prove_1333_E_n2.py) 与
  [全部枚举结果](../../output/default_selfcheck_20261013_v2/evidence/prove_1333_E_n2.json) 已保存。

- **Codeforces 1364_D**：第一份可编译的“正确提交”实际输出 `1 / 2 3 4`，其中 2、3 有边，checker 拒绝合理。
  同一输入下另两份正确提交输出 `1 / 1 3`，均通过 checker。这说明 correct_submissions 标签也不能完全信任，
  本题失败不能归因于 checker；详见 [参考程序交叉检查](../../output/default_selfcheck_20261013_v2/evidence/1364_D.reference_crosscheck.json)。

原始相关题面、生成器、validator 和 checker 快照保存在 evidence 目录，可对照核查。

## 报告与复现

- [全量清单](../../output/default_selfcheck_20261013_v2/audit.jsonl)：每道题一条记录。
- [通过清单](../../output/default_selfcheck_20261013_v2/passed.jsonl)、[失败清单](../../output/default_selfcheck_20261013_v2/failed.jsonl)、[未验证清单](../../output/default_selfcheck_20261013_v2/unverified.jsonl)。
- [运行配置、哈希与统计](../../output/default_selfcheck_20261013_v2/manifest.json)。
- [审计工具](audit_default.py)、[工具测试](../../tests/utils/reward_score/test_codecontests_default_audit_on_cpu.py)。

```bash
.venv/bin/python -u -m examples.bytedance_codecontests.audit_default \
  --output-dir output/default_selfcheck_recheck --workers 96

.venv/bin/python -m pytest -q \
  tests/utils/reward_score/test_codecontests_default_audit_on_cpu.py
```

输出目录必须不存在。工具测试 11 项通过，覆盖命令解析、拒绝 shell 操作、遇到 validator 失败不运行后续阶段、执行器输出上限；Ruff 检查通过。

## 结论的边界

本次没有删除原始数据，没有生成新的训练集，也没有修改或重新提交训练任务。
通过仅意味着本轮生成命令、所选参考程序和 checker 的自洽性；不是 checker 逻辑完备证明，不是 TPR／TNR 测量。
单个参考程序可能有缺陷，生成命令可能漏掉边界，checker 可能错误接受错误答案；这些不由参考答案自检排除。
因此 default 不能因为组件配套就直接视为可靠，失败项需要按阶段处理，未验证项不能当作已通过或自动归为错误数据。
本次“通过题目”要求全部生成命令通过；之前混合数据清洗只要求筛选后还有剩余用例。因此两次保留／通过题数不能直接比较，且 default 的题目集合不等同于旧训练 split。
