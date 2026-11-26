# 用 DAPO Math 学 TitanRL

**学习任务**　追踪同一道数学题的几条回答。看它们如何生成、如何被判分、如何变成梯度，以及新权重何时被下一批生成请求用到。先从可手算的例子读懂流程，再挑一组运行数据逐项核对。

```text
同一道题 → Generator 采样多条回答 → 评分器给每条回答一个 reward
         → 同题组内计算 advantage → 构造训练 batch → Trainer 更新参数
         → 发布模型权重 → Generator 拉取并加载 → 观察新版本产生的 rollout
```

本文的函数和字段按 TorchTitan 上游 `main` 核对。做实验时以实际运行的 commit 为准，特别是昇腾适配分支的设备布局、权重传输方式和日志字段。[TitanRL 架构][rl] · [DAPO Math 配方][recipe]

## DAPO 的背景与设计动机

**DAPO（Decoupled Clip and Dynamic sAmpling Policy Optimization）** 是 Yu 等人在 2025 年提出的语言模型强化学习方法，目标是让长推理链的后训练更稳定、更容易复现。作者用普通 GRPO 做基线时，观察到回答逐渐趋同、能提供有效梯度的题组减少，以及长回答被截断后产生评分噪声。论文使用 `verl` 在 Qwen2.5-32B Base 上训练，报告 AIME 2024 的 `avg@32` 准确率为 **50%**。这里的 `avg@32` 是对每题 32 次采样的正确性取平均。下文的 TitanRL 示例使用 Qwen3-4B-Base，验证集是 AIME 2025，两个实验的成绩要按各自评估设置解读。[DAPO 论文第 1、4 节][dapo-paper] · [TitanRL 示例配置与数据][dapo]

数学题适合做**基于可验证奖励的强化学习（RLVR）**。模型针对同一道题生成几种解法，程序将最终答案和标准答案比较，训练器用所得分数调整策略。一道题只需要可核对的标准答案，无需为每一步推理提供人工标注。也因此，**开头推理合理但答案被截断、答案正确但解析失败**，都可能在日志里表现成低 reward。下文会用评分函数和 rollout 记录区分这些情况。[DAPO 论文第 2.4 节][dapo-paper] · [TitanRL 判分实现][pool]

### 从 PPO 和 GRPO 到 DAPO

- **PPO** 的 clipped objective 比较动作在当前策略与采样时策略下的概率，用截断限制更新目标从大幅变化中获得的收益。常见 PPO 做法用价值模型（critic）估计 advantage。[PPO 论文][ppo-paper]
- **GRPO** 在 DeepSeekMath 中提出，同一道题采样多条回答，用组内奖励估计 advantage，从而省去单独的价值模型。原始做法通常先减组均值，再用组内标准差缩放。[DeepSeekMath 论文][grpo-paper] · [DAPO 论文第 2.2 节][dapo-paper]
- **DAPO** 沿用组内比较和截断式策略更新，集中改进四个会影响长推理训练的问题。[DAPO 论文第 3 节][dapo-paper]

| 原论文的改动 | 解决的问题 | 在这份 TitanRL 配方里看什么 |
| --- | --- | --- |
| **Clip-Higher** | 回答过早趋同会削弱探索。把概率比的上、下截断阈值分开设置，提高上界，给得到正向信号的低概率选择更多上调空间。 | 参考配方 `ε_low=0.20`、`ε_high=0.28`，对应 ratio 的截断区间 `[0.80, 1.28]`。在第 3 节核对 ratio 和 clip。[配方][recipe] · [DAPO loss][loss] |
| **Dynamic Sampling** | 同题回答全对或全错时，组内没有相对优势。论文过滤这类题组，继续采样以凑够有效题组。 | `TrainingSampleBuilder` 默认过滤零奖励方差组。先观察实际过滤了多少组，再从 Controller 和 batcher 核对当前版本如何组织后续样本。[样本构造][sample] · [Controller][controller] |
| **Token-level Policy Gradient Loss** | 如果先按回答内部平均，再对回答取平均，长回答里的单个 token 权重更小。DAPO 对有效回答 token 汇总后统一归一化。 | 在第 3 节观察 `loss_mask` 和有效 token 分母。例如同批回答分别有 20 和 80 个有效 token，每个 token 都按总数 100 归一化，两个回答各贡献 20 和 80 项。[DAPO loss][loss] |
| **Overlong Reward Shaping** | 截断会把「没有生成完」混入「答案错了」。论文研究了屏蔽截断样本的 loss，以及对接近长度上限的回答逐渐加大惩罚。 | 当前参考配方只配置了 `RewardMathVerify`，未配置论文的软长度惩罚。先对照生成长度或停止状态与 scorer 结果，确认低分来自哪一环。[配方][recipe] · [判分实现][pool] |

**读源码时对齐两层。** DAPO 描述如何采样、用奖励构造更新目标。TitanRL 把这些步骤接进 rollout、Trainer 和权重同步系统。两个值得当场核对的实现差异是，论文的基础正确性奖励是 `+1 / −1`，本示例的 Math-Verify 是 `1 / 0`；论文使用组内标准差归一化，本示例的 `should_std_normalize=False`，只做组内中心化。后面的小练习用的是这份 TitanRL 配方的口径。[DAPO 论文第 2.4、3、4.1 节][dapo-paper] · [配方][recipe] · [AdvantageEstimator][advantage]

## 1 从题目到 rollout

**Generator 回传的训练数据包含哪些东西？** 从 `rl_dapo_qwen3_4b_math_8k()` 读起。它把数学数据集、`DapoMathEnv`、rollout worker、评分器、Trainer 和 Generator 配在一起。`DapoMathEnv.init()` 送入一道题，`step()` 在第一条回答后结束交互。Worker 用同一个题目构造一组兄弟 rollout，经 `generate_fn` 请求生成。当前上游参考配方每题采样 16 条回答，每个训练 step 使用 8 个题组。学习时追踪一个 `group_id` 即可。[DAPO Math 配方][recipe] · [单轮环境][env] · [RolloutWorker][rollouter]

生成结果除了回答文本，还包括 **回答 token ID、采样时的逐 token logprob、策略版本范围**。文本给评分器用，token 和采样 logprob 给 Trainer 用，策略版本用于追踪回答是由哪一版模型生成的。`RolloutTurn` 中可以对照 `completion_message`、`completion_token_ids`、`completion_logprobs` 和 `min_policy_version` / `max_policy_version`。同题回答共享 `group_id`，各有自己的 `rollout_id`。[RolloutWorker][rollouter]

**动手核对**　选同一题的两条回答，圈出相同的 `group_id` 和不同的 `rollout_id`，顺着其中一条找到生成文本、对应 token 和版本字段。如果只看到部分回答，先查 recorder 的采样设置和 tensor 日志开关。

## 2 从回答到 reward 和 advantage

**回答由谁判对，错误和故障怎么区分？** 参考配方使用 `Rubric` 包装 `RewardMathVerify`。`DapoMathEnv` 负责交互何时结束，`RewardMathVerify` 从最后一轮回答取得文本，并把数据集的 `ground_truth` 传给 `MathVerifyPool`。真正的判分函数 `score_math_response()` 从最后一个 `\boxed{` 开始提取答案，再用 Math-Verify 比较数学含义，等价得 `1`，不等价或无法提取得 `0`。若输出截断在最后一个盒装答案中间，判分不会回退到前一个盒装答案。判分进程超时也会得 `0`，排查时应保留 `math_verify/timeouts` 等状态指标。生成基础设施失败则看 rollout 的 `status`，某些失败样本会在评分前被排除。[通用 Rubric][rubric] · [数学奖励实现][reward] · [判分进程与提取函数][pool] · [RolloutWorker][rollouter]

**reward 为什么还要变成 advantage？** reward 回答「答对了吗」，advantage 回答「这条比同一道题的其他回答好多少」。RolloutWorker 在打分后对同组有效回答计算 advantage。当前参考配方 `should_std_normalize=False`，因此 **`A = reward − 组内平均 reward`**。如果一组得分 `[1, 0, 1, 0]`，均值为 `0.5`，advantage 为 `[+0.5, −0.5, +0.5, −0.5]`。全对或全错时，均值中心化后的信号全部为零，`TrainingSampleBuilder` 的默认组过滤会跳过零方差组。这里即使 `reward` 很高，也可能没有能用于更新的相对信号。[AdvantageEstimator][advantage] · [配方配置][recipe] · [TrainingSampleBuilder][sample]

**动手核对**　先在已有可用的 TitanRL 环境调用真正的判分函数。以下是教学样本，预期 `1, 0, 0, 1`，无需占 NPU。旧分支找不到这个模块时，从该分支的 `RewardMathVerify` 跟到实际调用的评分函数。

```bash
python - <<'PY'
from torchtitan.rl.examples.dapo_math.math_verify_pool import score_math_response

answers = [r'Answer: \boxed{4}', r'Answer: \boxed{5}', 'Answer: 4',
           r'I first got \boxed{5}. Final answer: \boxed{4}']
for answer in answers:
    print(score_math_response(answer, '4'), answer)
PY
```

这里的组均值仍是 `0.5`，四条回答对应 `[+0.5, −0.5, −0.5, +0.5]`。换成四条都答对的样本，再看组过滤。这样可以区分**数学上答对、得到有效评分、进入训练**这三件事。

## 3 从 advantage 到 Trainer 参数变化

**一条回答的分数怎样作用到 token？** `TrainingSampleBuilder` 把 prompt 和回答拼成训练样本，并把回答级 advantage 放到对应的回答 token 上。输入仍包含 prompt，`loss_mask` 决定哪些 token 参与 RL loss。Trainer 用当前权重重新做前向，得到实际回答 token 在当前策略下的 logprob。DAPO loss 对比这份 logprob 和 Generator 采样时保存的 logprob；采样 logprob 缺失或非有限的 token 会被排除。[训练样本构造][sample] · [DAPO loss][loss]

```text
ratio = exp(Trainer 当前 logprob − Generator 采样时的 logprob)
截断后的 ratio = clip(ratio, 0.80, 1.28)    # 当前参考配方
单 token loss = −min(ratio × A, 截断后的 ratio × A)
```

实现还会限制极端 log ratio，并用有效回答 token 数归一化。这个式子说明，正 advantage 通常推动该 token 的相对概率往上，负 advantage 往下，截断限制较大变化继续从目标函数获益。**小算例**　若 `A=+0.5`，一个 token 的采样概率为 `0.4`，Trainer 重算后为 `0.48`，则 `ratio=1.2`，示意 token loss 为 `−0.6`，尚未触发上界截断。把当前概率换成 `0.56`，`ratio=1.4`，该正 advantage 项取截断后的 `1.28 × 0.5`，示意 loss 为 `−0.64`。这些是解释单项的构造值，不能由单个项推断整步训练 loss 或模型效果。[配方的 clip 参数][recipe] · [DAPO loss 实现][loss]

**动手核对**　选一条实际回答的首个有效 token，记下它的 `advantage`、旧 logprob、新 logprob 与 `loss_mask`，手算 ratio 并判断是否触发截断。源码沿 `TrainingSampleBuilder.build_from_group()` → `Trainer.forward_backward()` → `DAPOLoss` → `Trainer.optim_step()` 读。`optim_step()` 调用训练引擎完成优化器步骤，Trainer 的 `policy_version` 由已完成的优化器步数给出。要确认参数确实发生变化，可在受控短跑中比较更新前后的一个参数切片或其范数，配合 step、学习率及 `grad_norm`；仅有 `loss` 或版本递增不足以证明数值变化。[Trainer 实现][trainer]

## 4 从 Trainer 更新到 Generator 使用新权重

**优化器走完一步，Generator 什么时候才用到新权重？** 在当前上游实现中，可以在 `Controller._trainer_loop()` 看到这几个事件。[Controller 训练循环][controller]

| 事件 | 当时发生的事 | 可以核对什么 |
| --- | --- | --- |
| `optim_step()` 完成 | Trainer 完成一次参数更新，并返回该步的 `policy_version=N`。 | Trainer 的 step、`trainer/policy_version`、`grad_norm`。 |
| `push_model_state_dict()` | Trainer 发布这版模型状态。默认传输路径按 Generator 的分片布局暂存权重。 | `blocking_trainer_push_model_state_dict` 和计划使用的传输方式。 |
| `pull_model_state_dict` 与加载 | Generator 拉取该版本权重，EngineLoop 走实际加载路径，完成后更新其版本。训练端下一步前后向可与这一轮拉取并行。 | `generator_pull_model_state_dict`、`load_model_state_dict` 的完成事件及版本。 |
| 下一批请求生成 | 新发出的 rollout 记录它实际使用的策略版本范围。已在途或已排队的样本可能仍带旧版本。 | 同时核对 Generator 加载事件和 rollout 的 `min_policy_version` / `max_policy_version`。 |

当前上游默认 `ModelStateDictTransport` 走 NIXL 或 Mooncake 的 RDMA 读取，另有 TorchStore 路径。Trainer 和 Generator 分片布局可能不同，所以这里还要做按目标布局的权重准备。阅读时先跟同一个版本号的发布、拉取、加载三个事件，再深入具体传输后端。950PR 实验需要从实际分支确认采用了哪条路径。[权重传输设计][transport] · [Generator 加载入口][generator] · [EngineLoop 最终加载][engine]

**异步带来的问题**　即使 Generator 已经加载 `N`，Trainer 现在拿到的 batch 仍可能来自先前采样。`target_offpolicy_steps` 控制在途组的缓冲深度，也就影响样本被训练时的平均策略年龄，上游文档给出的 `0` 用于同步执行。读日志时同时记 **Trainer 正在使用的版本、Generator 最新加载版本、这条样本的采样版本**。这三个数可以解释「权重同步成功，但样本仍明显落后」的现象。[异步数据流说明][rl] · [Controller 训练循环][controller]

## 950PR 上怎么验证这些知识点

此前 DAPO Math 跑通的环境是 **910B4**。目前的 **950PR** 容器显示 1 张卡、约 128 GiB HBM，完整 DAPO 流程尚未实测。上游默认参考配方使用 8 张 GPU；950PR 是否能在单卡上共置 Trainer 和 Generator，需要结合实际适配分支确认。[上游参考配方][dapo]

1. **先确认评分与训练样本的关系。** 运行本页判分小例子，或从 910B4 的留存日志挑一题；核对 reward、组均值、advantage，再追一个有 loss 的 token。若没有历史样本，先记录教学数据，明确标注来源。
2. **单卡确认生成端。** 用实际可用的 NPU 生成入口跑一道题，保留两条以上回答，复用相同 scorer。如果生成入口只返回文本，就记录已验证生成与判分，并留出 logprob 和策略版本待补。适配允许独立训练时，再用固定样本核对一个 Trainer 更新。
3. **最后对齐一次权重更新。** 若适配支持单卡共置，就做 2–5 步小跑；若要求独占设备，等资源满足最小拓扑后补这一段。关联 `group_id` 和 `policy_version`，证明 Trainer 更新、Generator 加载，以及后续 rollout 确实使用了新版本。

`rollout_samples.jsonl` 可以作为取样入口。上游 recorder 默认只保留每组部分回答；查 `log_tensors` / `log_logprobs` 才能确定原始 token 或 logprob 是否落盘。做手算时只需记录一个小组，核对后把能解释现象的几行留在文档里。[Rollout recorder][recorder]

### 950PR 环境实测 2026-11-26

- **已通过**　容器可见 `npu:0`，设备状态 `OK`，HBM 回显 `5245 / 131072 MB`。`python first_rollout_950pr.py --check-only` 返回 `NPU backward OK: Ascend950PR_9579 grad=4.0`。
- **软件版本**　`torch 2.10.0+cpu`，`torch_npu 2.10.0.post7`，`npu-smi 25.7.rc1.10`。
- **这一步确认了什么**　此处 `+cpu` 是 PyTorch 核心包的版本标记。张量显式创建在 `npu:0` 上，观测到平方求和的梯度为预期的 `4.0`，因此可以继续验证模型生成。单卡采样与数学判分已在下面的首轮实测中验证。Trainer 更新和 Generator 权重加载待验证。

### 950PR 首轮 rollout 与判分实测 2026-11-26

在一张 950PR 上用 Transformers/TorchNPU 加载 Qwen3-0.6B-Base，对同一题 `17 × 19` 采样 4 条回答。命令为 `python first_rollout_950pr.py --output first_rollout_950pr.jsonl`，使用默认 seed `41`、temperature `0.8`、top-p `0.95`，最多 96 个新 token。输出文件包含同一组的 4 条记录，全部 `scorer_status=scored`。逐条核对后，163 个 token 和 163 个有限 logprob 一一对应。

| Rollout | 新 token 数 | 首个盒装答案 | 最后盒装答案 | Reward | Advantage |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 30 | 323 | 136 | 0 | −0.25 |
| 1 | 96 | 323 | 928 | 0 | −0.25 |
| 2 | 10 | 323 | 323 | 1 | +0.75 |
| 3 | 27 | 323 | 6 | 0 | −0.25 |

**看原始回答才能解释低分。** 四条都先输出了正确答案 323，其中三条又接着生成了新的题目和答案。评分器取整条回答里最后的盒装值，所以三条被判 0。Rollout 1 还触及 96 token 上限。这组 reward 的均值为 `0.25`，四条 advantage 正好是各自 reward 减去 `0.25`，合计为零。这个结果表明停止边界和评分器规则都会影响一道数学题最终提供的训练信号。[本次使用的固定版本评分器][first-run-scorer]

**真实 logprob 的读法。** Rollout 2 第 9 个生成 token 的 ID 是 `92`，logprob 约 `−1.6254`，换算后是约 `19.7%` 的采样概率。`119 / 163` 个 logprob 为 `0.0`。这里记录的是经过温度和 top-p 处理并重新归一化的采样分布；只剩一个候选时就会得到 `0.0`。是否确实只剩一个候选，需要进一步查看对应生成步的完整候选分布。

**下一个对照。** 用原始 JSONL 离线复评分，保持同一个评分器，只截去首次续写的新 `Question:` 及之后的文本，检查分数是否随答案边界而改变。该对照尚未执行。此轮已验证采样、判分和 advantage，Trainer 的反向传播、优化器更新和 Generator 的权重加载仍待验证。

## 学习结论回填

面向复盘，优先回答下面三个问题。没有取到证据的字段留为「待核对」。

| 要能解释的问题 | 用什么证明 | 本次结论 |
| --- | --- | --- |
| 同一道题的两条回答为什么得到不同评分？ | 原始回答、最后的盒装答案、ground truth、scorer 返回值或状态 | 四条都先答 323；三条续写了其他题，最后盒装答案改变，因而只剩一条得 1。 |
| 一条回答怎样在 Trainer 里产生梯度？ | 分组 reward、advantage、一个 token 的旧新 logprob、mask、ratio 和 step | 已核对 reward、advantage 和采样 logprob。Trainer 重算 logprob 与梯度待验证。 |
| 如何确定 Generator 已经用上新权重？ | Trainer step、发布/拉取/加载事件、后续 rollout 里的策略版本范围 | 待核对 |

[rl]: https://github.com/pytorch/torchtitan/blob/main/torchtitan/rl/README.md
[recipe]: https://github.com/pytorch/torchtitan/blob/main/torchtitan_recipes/rl/dapo_math.py
[dapo]: https://github.com/pytorch/torchtitan/blob/main/torchtitan/rl/examples/dapo_math/README.md
[env]: https://github.com/pytorch/torchtitan/blob/main/torchtitan/rl/examples/dapo_math/env.py
[rollouter]: https://github.com/pytorch/torchtitan/blob/main/torchtitan/rl/rollout/rollouter.py
[rubric]: https://github.com/pytorch/torchtitan/blob/main/torchtitan/rl/rollout/rubric.py
[reward]: https://github.com/pytorch/torchtitan/blob/main/torchtitan/rl/examples/dapo_math/rubric.py
[pool]: https://github.com/pytorch/torchtitan/blob/main/torchtitan/rl/examples/dapo_math/math_verify_pool.py
[advantage]: https://github.com/pytorch/torchtitan/blob/main/torchtitan/rl/rollout/advantage.py
[sample]: https://github.com/pytorch/torchtitan/blob/main/torchtitan/rl/trainer/training_sample_builder.py
[loss]: https://github.com/pytorch/torchtitan/blob/main/torchtitan/rl/trainer/losses/dapo.py
[trainer]: https://github.com/pytorch/torchtitan/blob/main/torchtitan/rl/trainer/trainer.py
[controller]: https://github.com/pytorch/torchtitan/blob/main/torchtitan/rl/controller/controller.py
[transport]: https://github.com/pytorch/torchtitan/blob/main/torchtitan/rl/MODEL_STATE_DICT_TRANSPORT.md
[generator]: https://github.com/pytorch/torchtitan/blob/main/torchtitan/rl/generator/generator.py
[engine]: https://github.com/pytorch/torchtitan/blob/main/torchtitan/rl/generator/engine_loop.py
[recorder]: https://github.com/pytorch/torchtitan/blob/main/torchtitan/rl/rollout/recorder.py
[first-run-scorer]: https://github.com/pytorch/torchtitan/blob/8ab41b41fc7ec6158881df16a317772122c53c2a/torchtitan/rl/examples/dapo_math/math_verify_pool.py
[dapo-paper]: https://arxiv.org/html/2503.14476v2
[ppo-paper]: https://arxiv.org/abs/1707.06347
[grpo-paper]: https://arxiv.org/abs/2402.03300
