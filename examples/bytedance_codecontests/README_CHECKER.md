# 本地 C++ checker 支持

`checker.py` 编译 testlib 风格的 C++ checker，并比较程序输出与参考答案。
它不连接远程 sandbox 服务；子进程的资源限制不提供文件系统或网络隔离。
本文只覆盖独立 checker 支持，数据准备见 [README_DATA.md](README_DATA.md)。

## 安装依赖与下载 testlib

需要 Linux、已有 `.venv` 以及支持 C++17 的 `g++`。在仓库根目录执行：

```bash
.venv/bin/python -m examples.bytedance_codecontests.setup_testlib
```

安装器从 [官方 testlib 仓库](https://github.com/MikeMirzayanov/testlib)下载固定版本
`1e4e8a24c79c6bad3becbdb5a332ffc352b7d5dd` 的 `testlib.h` 和 `LICENSE`，默认保存到：

- `data/codecontestsplus_runtime/testlib.h`
- `data/codecontestsplus_runtime/testlib.LICENSE`

原始依赖位于已被 Git 忽略的 `data/`。该命令会替换目标位置的同名文件；训练或
判题过程不会自动下载。自定义共享头文件位置时，在安装和判题进程中使用相同配置：

```bash
export CODECONTESTS_TESTLIB=/absolute/shared/path/testlib.h
.venv/bin/python -m examples.bytedance_codecontests.setup_testlib
```

下载使用当前代理配置。已有固定版本头文件时无需再次运行安装器。
`CXX` 可指定编译器；`CODECONTESTS_CHECKER_CACHE` 可指定可写缓存目录，默认是
`/tmp/verl-ccplus-checkers-<uid>/`。编译器需要与运行节点的 C++ 运行库兼容。

运行已编译的 checker 时无需设置新开关。启动器沿用选手程序的精简子进程环境，只传入系统
`PATH`、`LANG=C.UTF-8`、`OMP_NUM_THREADS=1` 和 `VERL_SKIP_RUNTIME_CACHE_ISOLATION=1`。
父进程仍按 `CODECONTESTS_PYTHON` 选择解释器。子进程不继承训练的 `LD_LIBRARY_PATH`
和 `LD_PRELOAD`，因而无需在训练脚本中清空这两个变量。编译仍沿用原有环境；找到编译器
对应的 `libstdc++.so.6` 时，会把它的目录写入 checker 的 RPATH。

## 调用接口

以下示例读取已有 checker 源码，并检查已经生成的输出；它不会执行模型程序：

```python
from pathlib import Path

from examples.bytedance_codecontests.checker import compile_checker, judge_output

binary = compile_checker(Path("/absolute/path/checker.cpp").read_text())
passed, status, message = judge_output(binary, Path("/absolute/path/case"))
print(passed, status, message)
```

`case` 目录须含三个 UTF-8/二进制原始文件：

- `stdin`：题目输入。
- `stdout`：待评测程序的输出。
- `answer`：参考输出。

checker 以 `checker stdin stdout answer` 形式运行。接口用退出码区分通过、WA/PE
和执行故障；编译、动态库加载、checker 异常等错误会抛出异常，不伪装成模型答错。
可通过 `deadline` 和 `cancel_event` 传递剩余总预算及取消信号。

## 缓存与资源限制

编译结果按源码、头文件、编译器及编译选项指纹缓存，并用文件锁避免重复编译。
编译最多 60 秒、2 GiB 地址空间，编译锁等待最多 120 秒。
单次判题最多 5 秒、256 MiB 地址空间、1 MiB 文件输出；总预算更小时遵守剩余预算。
超时和取消会清理子进程组。

编译使用头文件副本，为混合 `int` / `long long` 边界的 `readLong` 调用添加兼容重载，
不会改写下载的原始头文件或 checker 源码。
