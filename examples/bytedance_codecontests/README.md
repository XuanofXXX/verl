# CodeContests checker 数据与本地判题

本目录为原始 CodeContests 数据补充同题 ByteDance C++ checker，并提供独立本地判题支持。
题面、测试和 train/valid/test 划分仍来自原始 CodeContests；不把 ByteDance 的其他测试版本
混入原测试集，不调用模型，也不依赖远程 sandbox 服务。

## 使用顺序

1. 按 [README_DATA.md](README_DATA.md) 下载原版 CodeContests 和 ByteDance 顶层数据分片。
2. 用 `prepare_data.py` 按平台/题号匹配 checker，生成单轮或多轮 verl Parquet。
3. 实际运行 checker 前，按 [README_CHECKER.md](README_CHECKER.md) 下载固定版本 testlib，
   并准备支持 C++17 的编译器。数据转换本身不需要编译器或 testlib。
4. 将生成的数据用于 [CodeContests 本地奖励](../codecontests/README_LOCAL_REWARD.md)
   或[工具多轮示例](../codecontests/README_MULTITURN.md)。

数据 README 包含精确的下载模式和输出路径：只下载 ByteDance 数据根目录
`part-*-of-*.parquet`，不下载其他测试版本子目录。数据文件、运行依赖和输出都放在已被
Git 忽略的 `data/`，不纳入代码提交。

## 匹配与评分

使用来源平台和题号匹配，不混用不同平台的同名 ID。找不到 checker 的题目会排除，
不会退回普通 token 比较。保留记录的 `extra_info.requires_checker=true`，并把同题
checker 源码写入 ground truth；多轮工具也带相同 checker，但只获得 public tests。

本地 checker 可以处理符合其逻辑的多解、浮点容差等题目。编译、加载和执行故障会抛出
异常，不能当成模型错误答案。身份匹配只说明来源对应，不证明 checker 与原始测试兼容，
也不证明 checker 判题逻辑正确；实际实验需使用经过确认的数据版本。

## 数据兼容性检查

按 [README_AUDIT.md](README_AUDIT.md) 检查 checker 与参考答案的兼容性、过滤不兼容
用例，或对 ByteDance default 的生成器、validator 和参考程序做自检。
历史运行记录见 [清洗记录](CLEANING_20261013.md) 和
[default 自检记录](DEFAULT_SELFCHECK_20261013.md)；其中结果对应记录中的数据版本和运行条件。

## 入口

| 文件 | 功能 |
| --- | --- |
| `prepare_data.py` | 数据分片检查、题号匹配、checker 元数据补充及 manifest |
| `setup_testlib.py` | 单独下载固定版本头文件和许可证，训练时不自动下载 |
| `audit_checkers.py` | checker 编译及参考答案自检 |
| `filter_tests.py` | validator/checker 兼容性过滤、新数据集及 manifest |
| `audit_default.py` | 原生 default 生成器、参考程序及 checker 自检 |
| `checker.py` | 本地编译缓存、资源限制、通过/WA/PE 判定及故障处理 |

具体参数、安装命令、API 示例和输出文件见上面的专题 README。
