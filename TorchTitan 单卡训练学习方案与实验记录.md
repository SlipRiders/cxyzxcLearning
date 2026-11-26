# TorchTitan 单卡训练学习方案与实验记录

建立日期 2026-11-26 · 当前进度 E00 环境盘点已完成 · E01 单卡训练待执行

在一张昇腾 950PR 上，用 TorchTitan 从随机权重训练一个小型英文故事续写模型。建议用两周安排六次实践，合计约 **8 至 10 小时动手时间**，实际占卡时间另外记录。每次实验解决一个问题，把实际命令、结果、源码位置和学习结论写在本文。训练日志和权重存放在团队可访问的位置，本文收录关键片段和产物路径。

## 起点与范围

| 项目 | 当前情况 | 证据 |
| --- | --- | --- |
| 计算资源 | 容器显示 1 张 Ascend950PR，NPU ID 0，状态 `OK` | 用户提供的 `npu-smi info` 回显 |
| 显存 | `5246 / 131072 MB`，按 1024 换算，总量约 128 GiB，查询时空闲约 122.9 GiB | 设备快照，训练峰值待实测 |
| 软件环境 | `npu-smi 25.7.rc1.10`。TorchTitan commit、Python、PyTorch、`torch_npu`、CANN 和镜像标签待采集 | E01 采集 |

先用 **Qwen3 debug** 排除单卡入口和设备算子的问题，再从跑通的 dense 配方派生小模型，接入 **TinyStories** 训练和验证数据。配方的实际参数量以构建结果为准。这个阶段以可复现的训练和恢复证据为验收目标，多卡 FSDP、TP 和大模型性能调优留到后续有资源时再做。[昇腾单卡示例][ascend] · [TinyStories 数据说明][stories]

## 六次实践与验收

| 实验 | 建议用时 | 做什么，带着什么问题读代码 | 留下什么证据 |
| --- | --- | --- | --- |
| **E01 环境与短跑** | 1 小时 | 采集版本，用内置数据跑约 10 步。追一条路径 `run_train.sh` → 配方函数 → `Trainer`，搞清设备和训练组件在哪初始化。 | 实际版本、完整命令、NPU 设备与步数日志、有限的 `loss` 和 `grad_norm`、退出状态。 |
| **E02 小样本过拟合** | 1.5 小时 | 固定一小批文本或 token 窗口，反复训练约 100–300 步。看 tokenizer、输入与标签移位、loss 和 `optimizer.step()`。用 `tokens[:-1]`、`tokens[1:]` 对照检查等价的输入和目标关系。 | 一组实际解码的输入与目标，首末区间平均训练 loss，至少一条训练文本的续写。记录 loss 是否持续下降。 |
| **E03 正式小规模预训练** | 2 小时 | 从随机权重重新开始，扩大训练集，固定独立验证子集。看 packing、有效 token 计数、学习率和验证调用。 | 训练与验证 loss 走势，实际训练 token 数、耗时、显存和吞吐，3 条固定提示词的训练前后续写。 |
| **E04 断点恢复** | 1.5 小时 | 在单独的小跑里保存完整训练状态，中途停止后用同一配方和目录重启。检查模型、优化器、调度器和数据加载器状态。 | checkpoint 路径、保存和加载日志、恢复前后 step 与学习率。记录优化器和数据进度的核实方法及结果。 |
| **E05 显存与吞吐对照** | 1.5 小时 | 在配方支持的情况下比较开启和关闭 activation checkpointing。其他变量固定，读激活重计算配置和统计口径。 | 两组同口径的峰值显存与稳态 tokens/s，原始日志，以及在这套配置下是否值得开启的结论。 |
| **E06 复现与汇报** | 1 小时 | 复核训练命令与产物，梳理数据到 loss 的路径。用一个实际 batch 解释训练目标、梯度更新和验证 loss 的来源。 | 一份可复现的单卡配方与命令，一个实际续写结果，一次恢复实证，一个性能取舍结论。全都在本文索引。 |

每次记录一个能复述的发现。比如「某批 token 的目标序列向后取了一位」，就贴实际 input/label 和运行 commit 对应的源码链接。运行失败也可以留下有用证据，记录第一条异常、已排除条件和下一次只改哪一项。

## E01 启动方法

在 950PR 服务器上进入准备用于预训练的 TorchTitan 源码目录和 Python 环境，先记录以下输出。CANN 版本和镜像标签从当前镜像或工具链安装信息补记。

```bash
npu-smi info
uname -m
python --version
git rev-parse HEAD
git status --short
python -c 'import torch, torch_npu; print(torch.__version__, torch_npu.__version__)'
```

若现有训练环境和 TorchTitan-Ascend 文档基线相符，可以从 TorchTitan 源码目录运行其 Qwen3 单卡示例。该文档列出的基线包括 950PR/DT、Linux aarch64、Python 3.12、CANN 9.2.0 和 TorchTitan 0.4.0。当前容器的实际版本尚待核实。若不匹配，按当前镜像或适配仓版本确认对应入口，也可以使用团队已有的匹配环境。[安装基线与示例命令][ascend]

```bash
mkdir -p runs/e01
set -o pipefail
ASCEND_RT_VISIBLE_DEVICES=0 NGPU=1 ENTRYPOINT=torchtitan_ascend.train \
  MODULE=torchtitan_ascend_recipes.models.qwen3 CONFIG=qwen3_debugmodel_npu \
  ./run_train.sh 2>&1 | tee runs/e01/train.log
```

按实际分配确认 `ASCEND_RT_VISIBLE_DEVICES`，本次回显显示 ID 0。这个示例使用内置 tokenizer 和测试数据，预期约 10 步退出。完成后在本文追加 E01 的实际日志。若出现入口导入错误，先核对代码版本和适配包。若报算子或通信错误，保留第一条异常及完整调用栈，便于区分配方问题和 NPU 环境问题。[示例说明][ascend]

## 训练和评估约定

- **数据和配方。** E02 只用 `train` 中固定的少量样本。E03 另开输出目录，从随机权重训练，使用固定的 `validation` 子集。记录数据版本、样本范围、tokenizer、模型参数量和 seed。建议从序列长度 256–512、每次前后向 1 条序列或相当的 token 数起步，沿用配方支持的 eager 模式。先抽查几条样本拼接、边界标记和标签。[TinyStories 数据说明][stories] · [TorchTitan 数据组件][data]
- **预算和结果。** E03 的起始预算设为 50 万至 200 万有效训练 token，先用短跑稳态吞吐估算耗时，再根据占卡窗口调整。验证集至少记录初始、中段、末段三次 loss，固定样本、预处理和统计口径。续写用同样 3 条预选提示词，固定解码设置和最大生成长度，保存全部样例。用验证趋势与样例共同判断模型学到了什么。
- **恢复。** 启用完整训练状态 checkpoint，保持原定总步数和学习率计划。等中间 checkpoint 写完再停止，重启后核对加载的 step、下一步学习率、优化器及数据位置。必要时用连续短跑做参照。配置或日志看不出的状态标为待核实。[TorchTitan checkpoint 指南][checkpoint]
- **性能。** E05 固定模型、数据、seed、序列长度、有效 batch 和精度。跳过预热，在相同稳态区间记录 tokens/s 和显存峰值。注明显存统计来自训练器分配量、预留量还是设备监控。若版本不支持重计算开关，改测序列长度对峰值显存的影响，并记录本次对照改动。

## 阶段汇报

结项时用下面这一段回填，可直接放入周报。尚未取得的结果保留「待验证」。

> 已完成〈实验编号〉。在一张 950PR 上用〈配方与数据〉从随机权重训练了〈有效 token 数〉，验证 loss 从〈初始〉变化到〈最终〉，续写样例见〈位置〉。从〈checkpoint〉恢复，首个继续训练的 step 为〈步数〉。〈性能改动〉使峰值显存和吞吐分别变化〈实测值〉。复现入口见〈仓库 commit、配方与命令〉。

## 实验日志

### E00 环境盘点与已有实践

- **日期与状态**　2026-11-26 整理。设备和显存已从终端回显核对。
- **证据**　`Ascend950PR | Health OK | HBM-Usage(MB) 5246 / 131072`。进程表未列出运行进程。两项均为查询时点的回显。
- **已做与学到的内容**　使用 `npu-smi` 核对设备是否可见、显存总量与瞬时使用量。预训练的峰值显存将从实际作业的日志或设备统计获取。
- **待补**　实际软件版本、单卡预训练短跑结果。

### 后续实验记录模板

每跑一次，复制下方字段并追加在参考链接之前。

```text
实验编号与主题
日期、状态、动手用时、占卡用时
本次问题或假设
环境、commit、配方、完整命令
模型、数据版本与切分、seed、精度、batch、序列长度、步数和 token 数
观测结果与原始证据（关键日志行、曲线、续写、checkpoint 路径）
学到的内容（运行时观察、相关源码位置、能得出的结论）
限制、未核实项与下一步
```

[ascend]: https://gitcode.com/Ascend/torchtitan-ascend
[stories]: https://huggingface.co/datasets/roneneldan/TinyStories/blob/main/README.md
[data]: https://github.com/pytorch/torchtitan/blob/main/torchtitan/components/data/README.md
[checkpoint]: https://github.com/pytorch/torchtitan/blob/main/docs/checkpoint.md
