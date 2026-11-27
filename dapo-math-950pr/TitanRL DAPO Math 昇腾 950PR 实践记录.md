# 用 DAPO Math 学 TitanRL

**学习任务**　追踪同一道数学题的几条回答。看它们如何生成、如何被判分、如何变成梯度，以及新权重何时被下一批生成请求用到。先从可手算的例子读懂流程，再挑一组运行数据逐项核对。

```text
同一道题 → Generator 采样多条回答 → 评分器给每条回答一个 reward
         → 同题组内计算 advantage → 构造训练 batch → Trainer 更新参数
         → 发布模型权重 → Generator 拉取并加载 → 观察新版本产生的 rollout
```

本文的函数和字段按 TorchTitan 上游 `main` 核对。做实验时以实际运行的 commit 为准，特别是昇腾适配分支的设备布局、权重传输方式和日志字段。[TitanRL 架构][rl] · [DAPO Math 配方][recipe]

## 同目录实验脚本

| 脚本 | 验证内容 |
| --- | --- |
| [first_rollout_950pr.py](first_rollout_950pr.py) | 检查 NPU，采样同题四条回答，写出 token、logprob、reward 和 advantage。 |
| [replay_answer_boundary.py](replay_answer_boundary.py) | 读取原始 JSONL，离线复算截取前后的 reward 和 advantage。 |
| [probe_dapo_token_950pr.py](probe_dapo_token_950pr.py) | 用同一前缀重算一个 token 的 logprob，比较三种概率口径。 |
| [check_clip_gradient.py](check_clip_gradient.py) | 在 CPU 上复现单标量梯度和 SGD。 |
| [dapo_one_row_step_950pr.py](dapo_one_row_step_950pr.py) | 更新输出头一行，发布带版本的权重，再由独立生成进程加载并续写。 |
| [replay_titanrl_samples.py](replay_titanrl_samples.py) | 在 CPU 上用上游 TitanRL 复跑 advantage、训练样本过滤和打包，再用受控 logits 检查整组 DAPO loss 的梯度。 |
| [qwen3_group_step.py](qwen3_group_step.py) | 在 950PR 上用真实 Qwen3 重新采样、评分、计算整组 DAPO loss，并执行一次优化器更新。 |
| [run_950pr_group_step.sh](run_950pr_group_step.sh) | 从 WebIDE 的离线实验包启动预检或整组更新，优先使用原实验虚拟环境。 |

首轮生成与离线复评分还需要[本次使用的固定版本评分器][first-run-scorer]（下载为 `math_verify_pool.py`，放在脚本旁边）。950PR 的运行环境沿用平台 PyTorch/TorchNPU 镜像，额外依赖为 `transformers==4.57.6` 和 `math-verify[antlr4-13-2]==0.9.0`。生成的原始 JSONL 已嵌在本文，运行和复评分时使用服务器上的 `first_rollout_950pr.jsonl`。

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

### 950PR 环境实测

- **已通过**　容器可见 `npu:0`，设备状态 `OK`，HBM 回显 `5245 / 131072 MB`。`python first_rollout_950pr.py --check-only` 返回 `NPU backward OK: Ascend950PR_9579 grad=4.0`。
- **软件版本**　`torch 2.10.0+cpu`，`torch_npu 2.10.0.post7`，`npu-smi 25.7.rc1.10`。
- **这一步确认了什么**　此处 `+cpu` 是 PyTorch 核心包的版本标记。张量显式创建在 `npu:0` 上，观测到平方求和的梯度为预期的 `4.0`，因此可以继续验证模型生成。单卡采样与数学判分已在下面的首轮实测中验证。Trainer 更新和 Generator 权重加载待验证。

### 950PR 首轮 rollout 与判分实测

在一张 950PR 上用 Transformers/TorchNPU 加载 Qwen3-0.6B-Base，对同一题 `17 × 19` 采样 4 条回答。命令为 `python first_rollout_950pr.py --output first_rollout_950pr.jsonl`，使用默认 seed `41`、temperature `0.8`、top-p `0.95`，最多 96 个新 token。输出文件包含同一组的 4 条记录，全部 `scorer_status=scored`。逐条核对后，163 个 token 和 163 个有限 logprob 一一对应。

| Rollout | 新 token 数 | 首个盒装答案 | 最后盒装答案 | Reward | Advantage |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 30 | 323 | 136 | 0 | −0.25 |
| 1 | 96 | 323 | 928 | 0 | −0.25 |
| 2 | 10 | 323 | 323 | 1 | +0.75 |
| 3 | 27 | 323 | 6 | 0 | −0.25 |

**看原始回答才能解释低分。** 四条都先输出了正确答案 323，其中三条又接着生成了新的题目和答案。评分器取整条回答里最后的盒装值，所以三条被判 0。Rollout 1 还触及 96 token 上限。这组 reward 的均值为 `0.25`，四条 advantage 正好是各自 reward 减去 `0.25`，合计为零。这个结果表明停止边界和评分器规则都会影响一道数学题最终提供的训练信号。[本次使用的固定版本评分器][first-run-scorer]

**真实 logprob 的读法。** Rollout 2 第 9 个生成 token 的 ID 是 `92`，logprob 约 `−1.6254`，换算后是约 `19.7%` 的采样概率。`119 / 163` 个 logprob 为 `0.0`。这里记录的是经过温度和 top-p 处理并重新归一化的采样分布；只剩一个候选时就会得到 `0.0`。是否确实只剩一个候选，需要进一步查看对应生成步的完整候选分布。

<details>
<summary>展开 first_rollout_950pr.jsonl 的 4 条原始记录</summary>

以下是本轮输出的完整 JSONL。每行对应一条 rollout，保留原始回答、采样配置、token ID、logprob、reward 和 advantage。

```jsonl
{"backend": "transformers_torch_npu", "model": "Qwen/Qwen3-0.6B-Base", "seed": 41, "temperature": 0.8, "top_p": 0.95, "max_new_tokens": 96, "group_id": 0, "rollout_id": 0, "question": "What is 17 times 19?", "prompt": "Solve the problem. Write your final answer on its own line as Answer: \\boxed{...}.\n\nQuestion: What is 8 times 7?\nAnswer: \\boxed{56}\n\nQuestion: What is 17 times 19?\n", "ground_truth": "323", "reward": 0.0, "scorer_status": "scored", "completion": "Answer: \\boxed{323}\n\nQuestion: What is 8 times 17?\nAnswer: \\boxed{136}", "completion_token_ids": [16141, 25, 1124, 79075, 90, 18, 17, 18, 630, 14582, 25, 3555, 374, 220, 23, 3039, 220, 16, 22, 5267, 16141, 25, 1124, 79075, 90, 16, 18, 21, 92, 151643], "completion_logprobs": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.21918417513370514, -0.046451907604932785, 0.0, -0.019916202872991562, 0.0, 0.0, -3.1751904487609863, -0.6867767572402954, 0.0, -0.8547437191009521, -1.324640154838562, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.3826498985290527, 0.0], "advantage_mean_centered": -0.25}
{"backend": "transformers_torch_npu", "model": "Qwen/Qwen3-0.6B-Base", "seed": 41, "temperature": 0.8, "top_p": 0.95, "max_new_tokens": 96, "group_id": 0, "rollout_id": 1, "question": "What is 17 times 19?", "prompt": "Solve the problem. Write your final answer on its own line as Answer: \\boxed{...}.\n\nQuestion: What is 8 times 7?\nAnswer: \\boxed{56}\n\nQuestion: What is 17 times 19?\n", "ground_truth": "323", "reward": 0.0, "scorer_status": "scored", "completion": "Answer: \\boxed{323}\n\nQuestion: What is 17 times 49?\nAnswer: \\boxed{833}\n\nQuestion: What is 8 times 57?\nAnswer: \\boxed{456}\n\nQuestion: What is 25 times 14?\nAnswer: \\boxed{350}\n\nQuestion: What is 32 times 28?\nAnswer: \\boxed{928}\n\nQuestion: What is", "completion_token_ids": [16141, 25, 1124, 79075, 90, 18, 17, 18, 630, 14582, 25, 3555, 374, 220, 16, 22, 3039, 220, 19, 24, 5267, 16141, 25, 1124, 79075, 90, 23, 18, 18, 630, 14582, 25, 3555, 374, 220, 23, 3039, 220, 20, 22, 5267, 16141, 25, 1124, 79075, 90, 19, 20, 21, 630, 14582, 25, 3555, 374, 220, 17, 20, 3039, 220, 16, 19, 5267, 16141, 25, 1124, 79075, 90, 18, 20, 15, 630, 14582, 25, 3555, 374, 220, 18, 17, 3039, 220, 17, 23, 5267, 16141, 25, 1124, 79075, 90, 24, 17, 23, 630, 14582, 25, 3555, 374], "completion_logprobs": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.21918417513370514, -0.046451907604932785, 0.0, -0.019916202872991562, 0.0, 0.0, -1.1439403295516968, -2.700295925140381, -0.10986638069152832, 0.0, -3.25363826751709, -2.414937973022461, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.1902991682291031, -0.004917432088404894, 0.0, 0.0, 0.0, 0.0, -3.113287925720215, -0.55003821849823, 0.0, -2.3827078342437744, -2.5494842529296875, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.25192904472351074, 0.0, 0.0, 0.0, 0.0, 0.0, -2.221541166305542, -2.2465829849243164, 0.0, 0.0, -1.217726230621338, -2.6561527252197266, -0.04580771550536156, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.1902991682291031, 0.0, 0.0, 0.0, 0.0, 0.0, -2.022061347961426, -2.0424892902374268, 0.0, 0.0, -1.2319741249084473, -2.176933765411377, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.158926323056221, 0.0, -0.164912611246109, 0.0, 0.0, 0.0, 0.0], "advantage_mean_centered": -0.25}
{"backend": "transformers_torch_npu", "model": "Qwen/Qwen3-0.6B-Base", "seed": 41, "temperature": 0.8, "top_p": 0.95, "max_new_tokens": 96, "group_id": 0, "rollout_id": 2, "question": "What is 17 times 19?", "prompt": "Solve the problem. Write your final answer on its own line as Answer: \\boxed{...}.\n\nQuestion: What is 8 times 7?\nAnswer: \\boxed{56}\n\nQuestion: What is 17 times 19?\n", "ground_truth": "323", "reward": 1.0, "scorer_status": "scored", "completion": "Answer: \\boxed{323}", "completion_token_ids": [16141, 25, 1124, 79075, 90, 18, 17, 18, 92, 151643], "completion_logprobs": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.625434160232544, 0.0], "advantage_mean_centered": 0.75}
{"backend": "transformers_torch_npu", "model": "Qwen/Qwen3-0.6B-Base", "seed": 41, "temperature": 0.8, "top_p": 0.95, "max_new_tokens": 96, "group_id": 0, "rollout_id": 3, "question": "What is 17 times 19?", "prompt": "Solve the problem. Write your final answer on its own line as Answer: \\boxed{...}.\n\nQuestion: What is 8 times 7?\nAnswer: \\boxed{56}\n\nQuestion: What is 17 times 19?\n", "ground_truth": "323", "reward": 0.0, "scorer_status": "scored", "completion": "Answer: \\boxed{323}\n\nQuestion: What is 2 times 3?\nAnswer: \\boxed{6}", "completion_token_ids": [16141, 25, 1124, 79075, 90, 18, 17, 18, 630, 14582, 25, 3555, 374, 220, 17, 3039, 220, 18, 5267, 16141, 25, 1124, 79075, 90, 21, 92, 151643], "completion_logprobs": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.21918417513370514, -0.046451907604932785, 0.0, -0.019916202872991562, 0.0, 0.0, -1.3001903295516968, -2.8359389305114746, 0.0, -1.6690694093704224, -1.0903581380844116, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.8836625814437866, 0.0], "advantage_mean_centered": -0.25}
```

</details>

### 离线复评分对照

在本机用与首轮相同的评分函数和 Math-Verify 0.9.0 做了两次评分。先原样复评分，得到和 950PR 首轮输出相同的四个分数。再对同一批回答只保留第一个续写题目之前的文本，切分标记用 `"\n\nQuestion:"`。标准答案和评分函数都相同，整个过程没有重新采样。

随后在 950PR 容器的 `.venv-dapo-smoke` 中用原始 JSONL 复跑，输出与本机逐项一致。这里直接调用 `score_math_response()`，日志中的 `Timeout is disabled` 提示解析与比较的内部计时器关闭。这个离线命令也没有启动完整 run 使用的外层判分进程池，四条回答仍正常返回分数。

| 回答文本 | Reward（rollout 0–3） | 组均值 | Advantage（rollout 0–3） |
| --- | --- | ---: | --- |
| 原始完整回答 | `[0, 0, 1, 0]` | 0.25 | `[−0.25, −0.25, +0.75, −0.25]` |
| 只保留当前题的回答 | `[1, 1, 1, 1]` | 1.00 | `[0, 0, 0, 0]` |

Rollout 0、1、3 截断后，最后一个盒装答案分别从 `136`、`928`、`6` 变回 `323`。Rollout 2 原本就停在 `323`，得分保持 1。这个对照把变化定位到**传给评分器的回答边界**。同组平均 reward 提高后，组内优势反而全为零。这说明通过率和有相对训练信号的题组数需要分别观察。[固定版本评分器][first-run-scorer]

可在已有首轮运行环境里复现。此命令只读取原始文件：

```bash
python - <<'PY'
import json
from math_verify_pool import score_math_response

with open("first_rollout_950pr.jsonl", encoding="utf-8") as stream:
    rows = [json.loads(line) for line in stream]
before, after = [], []
for row in rows:
    text = row["completion"]
    gold = row["ground_truth"]
    before.append(score_math_response(text, gold))
    after.append(score_math_response(text.partition("\n\nQuestion:")[0], gold))
for label, scores in [("原始", before), ("截取后", after)]:
    mean = sum(scores) / len(scores)
    print(label, "reward=", scores, "advantage=", [score - mean for score in scores])
PY
```

### 单 token logprob 与 clip 实测

**复现命令。** 首次运行在 tokenizer 初始化时收到镜像站 HTTP 429。Transformers 4.57.6 即使启用 `local_files_only=True`，用 Hub 模型 ID 加载 tokenizer 仍可能额外查询模型元数据。本次在已有缓存的 950PR 容器用 `HF_HUB_OFFLINE=1 python -u probe_dapo_token_950pr.py` 重试成功。[Transformers tokenizer 加载源码][tokenizer-loading] · [Hugging Face 离线模式][hf-offline]

**1. 重算的是哪个概率？** rollout 2 的回答是 `Answer: \boxed{323}`。选中其中第 9 个生成 token（下标 8，ID 92），它解码出来是右花括号 `}`。把原 prompt 和答案的前 8 个 token 喂给模型，让它计算第 9 个位置的候选分数。然后按原始记录里的 ID 92，取出 `}` 在这些候选里的概率。目标字符只用于查那个位置的分数，没有放进模型输入。日志里 `decoded='}'` 是把记录中的 ID 92 解码出来的文本，这次前向不抽样。

```text
输入：原 prompt + 回答前 8 个 token（形如 Answer: \boxed{323）
读取：在这个前缀下，第 9 个位置选中 “}” 的概率
对比：生成当时记下的概率 vs 用原权重、同一前缀重算的概率
```

**2. 为什么一个字符有三个概率？** 三行都来自**同一次前向**。第一行直接把模型分数换成概率。第二行先按采样温度 `0.8` 缩放分数，改变候选之间的概率分配。第三行再做 `top_p=0.95`，剔除一部分低概率候选，把剩下的概率重新分到总和为 1。原始生成日志记的是第三种分布，所以用第三行跟它比。

| 重算口径 | `}` 的概率 | logprob |
| --- | ---: | ---: |
| 原始模型分布 | 约 23.80% | −1.435614 |
| 加温度 | 约 19.48% | −1.635952 |
| 加温度和 top-p | 约 19.68% | −1.625434 |

**3. ratio 是什么？** 它就是「重算的概率 ÷ 生成时的概率」，用 logprob 表示是 `exp(重算 logprob − 采样 logprob)`。这次权重和采样条件都相同，`19.68% ÷ 19.68% = 1`，实测也是 `ratio=1.0`。这一步是为了确认往后能用同一口径比较旧权重和新权重。如果用第一行去除原始采样概率，就会得到约 `1.209`，看起来像概率涨了 21%，实际只是比较时用了两种分布。

**4. clip 是什么？** Clip 的字面意思是把一个数截在指定区间内。这里截的是概率比 `r` 的一份副本。本配方用 `[0.80, 1.28]`：比旧概率低到 80% 以下就取 `0.80`，高到 128% 以上就取 `1.28`，中间保持原值。

**为什么 loss 还要比较两个值？** DAPO 分别算 `r × A` 和 `clip(r) × A`。这两个数都表示这一项对训练目标的贡献，越大越好。DAPO 取其中较小的那个，再加负号变成要最小化的 loss。这样使用原始 ratio 和截断 ratio 一起判定：

- **`A > 0`** 时，训练目标鼓励提高该 token 的概率。`r` 超过 `1.28` 后，截断项更小，概率再涨也不增加这项的收益。若概率反而降得很低，原始项更小，loss 仍能给出纠正信号。
- **`A < 0`** 时，训练目标鼓励降低该 token 的概率。`r` 低于 `0.80` 后，截断项更小，概率再降也不增加这项的收益。若概率反而涨得很高，原始项更小，loss 仍能给出纠正信号。

回到这次实测，回答的组内 advantage 是 `+0.75`，这个 token 在分项 loss 中沿用 `A=0.75`。实测 `r=1.0`，所以该项是 `−1.0 × 0.75 = −0.75`。脚本里的 `illustrative_ratio` 是手工设的对照，用来观察概率提高后 loss 怎么算：

| ratio | DAPO 分项 loss 的计算 | 结果 |
| ---: | --- | ---: |
| 1.0（实测） | `−1.0 × 0.75` | −0.75 |
| 1.2（假设） | `−1.2 × 0.75`，还没到上界 | −0.90 |
| 1.4（假设） | 取 `1.4 × 0.75` 和 `1.28 × 0.75` 中较小的一项，再取负号 | −0.96 |

最后一行说明，当这个正 advantage 项的 ratio 超过 `1.28`，继续提高概率也无法让这项 loss 再下降。**被截断的是 loss 对更大 ratio 的收益，模型的真实概率仍按原样计算。** [DAPO loss 实现][loss]

### 单 token 梯度与 SGD 实测

用本机 CPU 上的 PyTorch 2.10 验证这一项 loss 的反传。固定首轮记录中的采样 logprob `−1.625434` 和 `A=0.75`，把当前 logprob 当成唯一可训练的标量。分别从 `ratio=1.0` 和 `ratio=1.4` 开始，执行一次 `loss.backward()` 和一步学习率为 `0.1` 的 SGD。

| 初始 ratio | 截断后的 ratio | 分项 loss | 对当前 logprob 的梯度 | 一步 SGD 前后的当前 logprob |
| ---: | ---: | ---: | ---: | --- |
| 1.0 | 1.0 | −0.75 | −0.75 | −1.625434 → −1.550434 |
| 1.4 | 1.28 | −0.96 | 0 | −1.288962 → −1.288962 |

ratio 为 1 只表示新旧概率此刻相等。第一行梯度为负，SGD 执行 `当前值 − 学习率 × 梯度`，所以当前 logprob 增大 `0.075`。第二行已经进入上界截断分支，分项 loss 对当前 logprob 的梯度为零，标量在这一步保持原值。这个实验更新的是一项独立的 logprob 标量，后续还要验证梯度通过实际模型前向传到模型参数，并检查 Trainer 和 Generator 的权重版本。

在任意已有 PyTorch 的环境可复现，默认在 CPU 上运行：

```bash
python - <<'PY'
import math
import torch

old = torch.tensor(-1.625434160232544, dtype=torch.float64)
advantage = 0.75
for initial_ratio in (1.0, 1.4):
    current = torch.nn.Parameter(old + math.log(initial_ratio))
    optimizer = torch.optim.SGD([current], lr=0.1)

    ratio = (current - old).exp()
    clipped_ratio = ratio.clamp(0.80, 1.28)
    loss = -torch.minimum(ratio * advantage, clipped_ratio * advantage)

    before = current.item()
    loss.backward()
    gradient = current.grad.item()
    optimizer.step()
    after = current.item()
    print(f"ratio={ratio.item():.4f} clip={clipped_ratio.item():.4f} "
          f"loss={loss.item():.6f} grad={gradient:+.6f} "
          f"logprob={before:.6f} → {after:.6f}")
PY
```

### 950PR 输出头单行更新实测

标量实验已验证 `loss → backward → step`。接下来用同一份 rollout 和原模型检验：梯度经过输出投影后，是否真的改变了参数和目标 token 的概率。仍取原始 rollout 2 的第 9 个生成 token `}`（ID 92，advantage `+0.75`）。用原 prompt 加回答前 8 个 token 得到真实 Qwen3 隐藏状态。

[单行更新脚本](dapo_one_row_step_950pr.py) 冻结 Qwen3 主干和原输出头，从输出头里复制 token 92 的真实权重行，作为内存中唯一可训练的输出行 `lm_head.row`。输入 embedding 保持原来的值。脚本用原采样的温度，固定更新前的 top-p 候选集合，以便对比 SGD 前后同一组候选下的 logprob。

把脚本放到原始 JSONL 所在的服务器目录，在原虚拟环境运行：

```bash
HF_HUB_OFFLINE=1 python -u dapo_one_row_step_950pr.py
```

| 指标 | 950PR 实测 |
| --- | ---: |
| 唯一可训练参数 | `lm_head.row` |
| SGD 学习率 | 0.0001 |
| 权重行梯度范数 | 59.976612 |
| 权重行变化的 L2 范数 | 0.00599766 |
| 目标 token 的 logit 变化 | +0.477730 |
| 目标 token 的 logprob | −1.625434 → −1.177380 |
| 固定候选集合下的概率 | 约 19.68% → 30.81% |
| ratio | 1.0 → 1.565264 |
| 其他 token 的原始 logits | 未变化 |

权重行变化约等于 `学习率 × 梯度范数`，与这一步 SGD 一致。目标 token 的原始分数提高，其他 raw logits 保持相同；重新归一化以后，其他候选的概率也可能变化。

**为什么更新后能超过 1.28？** 第一步是在更新前的 `ratio=1.0` 上算梯度，接着 SGD 沿着这个梯度走了整整一步。`1.565264` 是走完以后才测到的 ratio。Clip 限制的是下一次在当前位置计算 loss 时这一项还能获得多少收益，优化器执行的那一步没有把 ratio 投影回区间。

### 950PR 同一参考下的第二步 clip 实测

使用 `HF_HUB_OFFLINE=1 python -u dapo_one_row_step_950pr.py --steps 2` 在同一进程连续运行两步。第二步从第一步更新后的权重开始，先清空上一轮梯度，再用同一个采样 logprob `−1.625434`、同一个正 advantage `+0.75` 和同一组 top-p 候选计算 loss。

| 指标 | 第一步 | 第二步 |
| --- | ---: | ---: |
| 步前 ratio | 1.000000 | 1.565264 |
| 分项 loss | −0.750000 | 约 −0.960000 |
| 梯度范数 `grad_norm` | 59.976612 | 0 |
| 本步的权重变化 `step_weight_delta_l2` | 0.00599766 | 0 |
| 相对初始权重的累计变化 `weight_delta_l2` | 0.00599766 | 0.00599766 |
| 步前 → 步后 logprob | −1.625434 → −1.177380 | −1.177380 → −1.177380 |

第二步开始时 `ratio=1.565264`，已超过上界 `1.28`。对该正 advantage 项，loss 取 `−1.28 × 0.75 = −0.96`，所以当前权重行得到零梯度，SGD 没有再移动它。累计变化仍为 `0.00599766`，因为第一步更新已经发生。Clip 停止了这个样本在该方向上的进一步推动，第一步留下的权重不会被改回去。

这组实测覆盖了单条 rollout、一个 token、输出头一行在单卡上的前向和两次 SGD。接下来用独立的生成进程验证这一行的更新能否被加载。

### 发布一行权重并让 Generator 继续生成

上一节的 `optimizer.step()` 更新的是训练进程内存里的 `head.row`。这一节把这行权重交给独立启动的生成进程，观察它加载前后的预测。**版本 0** 是原始 Qwen3 checkpoint 的权重，**版本 1** 是同一份 checkpoint 加上这次 SGD 更新的输出头一行。

两个进程都读取 `first_rollout_950pr.jsonl`，取第 0 组的 rollout 2。输入是原 prompt 加原回答的前 8 个 token，末尾是 `Answer: \boxed{323`。接下来要预测的是第 9 个回答 token（下标 8），原 rollout 在这里采到了 `}`（ID 92）。**前缀里还没有这个 `}`**，所以可以先查模型给它的概率，再让模型从这里自由续写。

在已有 JSONL 的 950PR 目录里依次启动两个进程。

```bash
HF_HUB_OFFLINE=1 python -u dapo_one_row_step_950pr.py --publish policy_v1.json &&
HF_HUB_OFFLINE=1 python -u dapo_one_row_step_950pr.py --generate-from policy_v1.json
```

`&&` 让第二条命令在第一条成功退出后才启动。发布命令要求目标文件是新文件。已有 `policy_v1.json` 时，可以单独运行第二条命令复查生成，也可以给两条命令换用同一个新文件名。

#### 1. 训练进程发布什么

`--publish` 默认执行一次 `one_step()`，只更新 ID 92 在输出头里的那一行。随后 `publish_policy()` 把更新后的整行权重和复核信息写到 JSON。看到 `published_policy_version: 1`，说明训练进程已写出文件。

| 文件里的字段 | 生成端怎么用 |
| --- | --- |
| `policy_version`、`updated_row` | 标记发布版本，并提供要加载的实际权重向量。 |
| `model`、`group_id`、`rollout_id`、`token_id`、`token_index`、`prefix_ids` | 核对双方选中同一份 rollout、同一个预测位置和完全相同的输入 token。 |
| `original_row_sha256` | 校验生成端加载的原始输出头对应行与训练端一致。 |
| `temperature`、`top_p`、`fixed_support_ids` | 核对采样设置和原始权重下保留的候选 token，供两边按同样的口径重算 logprob。 |
| `trainer_logprob_before`、`trainer_logprob_after` | 提供两个版本各自的参考值，供生成端独立算完后核对。 |

#### 2. 生成进程怎么加载和复核

1. `--generate-from` 从本地缓存重新加载原始 Qwen3，用原 JSONL 重建前缀和候选集合，再由 `read_policy()` 读取文件，核对上述上下文和原行指纹，并检查新权重行的形状及数值。
2. `replay_generation()` 先把原始行装到 `head.row` 作为版本 0，完成一次概率复核和一批续写。接着用 `head.row.copy_(weights)` 装入文件里的更新行，按相同顺序跑版本 1。
3. 复核时，脚本对固定前缀使用当前 `OneRowHead` 计算 logits。新行和原行之差只作用到 ID 92 对应的 logit。接着用相同的 temperature，在固定的候选集合里重新归一化，取 ID 92 的 logprob。日志里 `checkpoint_logprob_fixed_top_p_support` 是文件里的参考值，`generator_logprob_fixed_top_p_support` 是生成端自己算出的值。两者超出容差时，程序会报错。

#### 3. 重新生成时看哪些字段

`sample_suffixes()` 通过装有当前权重行的模型调用 `model.generate()`。两个版本各自从同一前缀出发，重置到同一个 seed，各采样 4 条、每条最多新增 16 个 token。生成的每一步会根据当前 logits 重新做 top-p 筛选，`first_token_probability_dynamic_top_p_by_sample` 记录每条续写**首步**抽中 ID 92 的概率。实际抽到了谁，看 `samples[].first_token_id`。整条续写是否变化，看 `samples[].suffix_token_ids`。

| 生成端版本 | 固定候选下 ID 92 的 logprob | 实际采样时首步抽到 ID 92 的概率 | 四条续写实际抽到的首 token ID |
| --- | ---: | ---: | --- |
| 0（原始行） | −1.625434160232544 | 19.6826% | 630、630、630、630 |
| 1（更新行） | −1.177379846572876 | 30.8128% | 630、630、630、630 |

本次 950PR 日志中，版本 0 和版本 1 的固定候选 logprob 都与训练端记录完全一致。这组对照回答了**生成端是否用到了那一行更新**。实际生成日志则表明，ID 92 的采样概率提高了约 11.13 个百分点。抽样仍可能落到其他候选。这次两个版本都抽到了 ID 630，四条续写的完整 token 序列也逐对相同。

回看第 4 节时，可以把实验里的写文件、读文件、复制权重行和续写，对应到 TitanRL 的发布、拉取、加载和后续 rollout。单卡实测覆盖的是这条链路中的单行权重交接。完整 Trainer 的 batch 更新、checkpoint 和分布式权重传输仍待验证。

## CPU 实测同一组 rollout 怎样进入 TitanRL 的训练 batch

这一轮在 Mac 的独立 CPU 环境运行了上游的 `AdvantageEstimator`、`TrainingSampleBuilder`、`Batcher` 和 `DAPOLoss`。实测环境是 Python 3.14、PyTorch 2.15.0 和 TorchTitan 提交 `f432f8c575d40e7e90da2ff3fabb20dd8e58b5e9`。该提交的导入链依赖 `torch.distributed.config`，在 PyTorch 2.10 上导入失败。脚本从 JSONL 取回原始回答 token 和采样 logprob，用本地 Qwen3 `tokenizer.json` 重建 prompt，loss 的输入 logits 由脚本构造。[本次使用的 TorchTitan 提交][builder-replay-commit]

```bash
PYTHONPATH=/path/to/torchtitan python replay_titanrl_samples.py \
  --jsonl first_rollout_950pr.jsonl \
  --tokenizer /path/to/Qwen3-0.6B-Base/tokenizer.json
```

### 1. 评分怎样改变整组是否参与训练

三个对照复用同一份输入 token 和采样 logprob。全对组使用先前离线截取后的评分 `[1, 1, 1, 1]`，由上游 `AdvantageEstimator` 重新计算 advantage。这样可以单独观察奖励变化对样本过滤的影响。

| 输入评分 | 零方差过滤 | 组内 advantage | 实测训练样本数 | 样本内有效回答 token |
| --- | --- | --- | ---: | ---: |
| `[0, 0, 1, 0]` | 开启 | `[−0.25, −0.25, +0.75, −0.25]` | 4 | 163 |
| `[1, 1, 1, 1]` | 开启 | 全为 0 | 0 | 0 |
| `[1, 1, 1, 1]` | 关闭 | 全为 0 | 4 | 163 |

全对组默认输出 `groups_dropped_zero_std=1`。关闭该过滤能让这组进入 batch，后面的 loss 对照显示它贡献的梯度仍为 0。这解释了为什么只看平均 reward，无法判断一次采样能给 Trainer 提供多少更新信号。[AdvantageEstimator][advantage] · [TrainingSampleBuilder][sample]

### 2. 追踪 `}` 的 label、旧 logprob 和 advantage

四条回答的有效 token 数是 30、96、10、27。每条 prompt 都有 52 个 token。rollout 2 的 `}`（ID 92）位于回答下标 8，拼成完整序列后位于下标 `52 + 8 = 60`。语言模型在位置 59 看见 ID 18，用那个位置的 logits 预测下一个 token。Batcher 用 `token_ids[:-1]` 做输入，用 `token_ids[1:]` 做 label，并对旧 logprob、advantage 和 mask 取同样的 `[1:]` 切片。

| 字段 | 同一个预测位置的实际值 |
| --- | --- |
| 样本内的预测下标（从 0 开始） | 59 |
| 打包后的下标（本次顺序） | 365 |
| 输入 token / label token | ID 18 / ID 92 |
| 采样旧 logprob | `−1.625434160232544` |
| advantage / `loss_mask` | `+0.75` / `True` |

Batcher 实测有 **163 个有效 loss token**，其中 10 个带正 advantage、153 个带负 advantage。打包中另有 204 个 prompt 预测目标和 8 个 padding 位置，均被屏蔽。每条 prompt 的最后一个输入位置用于预测首个回答 token，因此每条样本只有 `52 − 1` 个 prompt 预测目标被屏蔽。[Batcher][batcher]

### 3. 用实际 `DAPOLoss` 检查整组梯度

脚本保留上一步的真实 advantage、mask 和 batch 形状。为控制 ratio，给每个位置造一份均匀分布的 logits，并设置对应的参考 logprob。这里测的是上游 `DAPOLoss` 对这些输入求出的 logits 梯度。设定裁剪区间 `[0.80, 1.28]`，分别观察一项正 advantage 的目标 token 和一项负 advantage 的目标 token。

| 对照 | 两个观察位置的 ratio | 正 advantage 位置的目标 logit 梯度 | 负 advantage 位置的目标 logit 梯度 | 整组 logits 梯度范数 |
| --- | --- | ---: | ---: | ---: |
| 同分布对照 | 1.0、1.0 | −0.005608 | +0.001869 | 0.029510 |
| 两个位置进入裁剪区 | 1.4、0.7 | 0 | 0 | 0.028896 |
| 全对组，关闭零方差过滤 | 全组均为 1.0 | — | — | 0 |

同分布对照下，如果把每个回答 token 的 loss 都写成 `−advantage`，手算整组均值就是 `−(10 × 0.75 − 153 × 0.25) / 163 ≈ 0.188650`，与实际 loss 一致。两条观察项被裁剪后，日志的裁剪比例是 `2 / 163 ≈ 1.23%`，其余 token 仍可贡献梯度。三组实验中被 mask 的 logits 梯度范数都是 0。[DAPOLoss][loss] · [compute_logprobs][compute-logprobs]

## 950PR 实测 Qwen3 整组 DAPO 更新

脚本使用 950PR 容器里已经缓存的 Qwen3-0.6B-Base，加载后用 `top_p=1.0`、temperature `0.8` 采样。同一题只有拿到一整组混合奖励的回答后才进入更新。原始 JSONL 的旧 logprob 来自 `top_p=0.95` 截断后的候选分布，这一轮重新采样，让 Generator 和 Trainer 都按全词表计算概率。[DAPO 配方][recipe] · [DAPOLoss][loss]

训练前向把原 prompt 和已经采到的回答作为输入，仅选取预测答案 token 的 logits。每条回答单独前向和反向，所有回答使用相同的整组有效 token 数作 loss 分母，累积完梯度后执行一次 SGD。脚本在更新前检查同权重下旧新 logprob 是否接近，在更新后用相同 rollout 和旧 logprob 再测一次。输出包含原始回答、每条回答的前后 logprob、整组 loss、梯度范数，以及最后一层下投影权重的实际变化。

在容器里使用原实验虚拟环境，把上游源码目录加入 `PYTHONPATH`。传入现有模型快照目录和一个新的输出目录。`--trainable all` 更新全部参数，`--trainable last-block` 只更新最后一个 Transformer block。两种配置都使用完整 rollout 组。

```bash
HF_HUB_OFFLINE=1 PYTHONPATH=/path/to/torchtitan python -u qwen3_group_step.py \
  --model /path/to/cached/Qwen3-0.6B-Base \
  --device npu:0 --trainable all --output-dir qwen3_group_step_950pr
```

在 WebIDE 使用离线 ZIP 时，运行 `bash run_950pr_group_step.sh --check-only` 做预检，再运行 `bash run_950pr_group_step.sh`。启动脚本默认查找本地缓存、使用全量参数，并给每次运行创建独立的 `results/run.*` 目录。

### 实测采样与梯度

`metrics.json` 记录运行设备为 `npu:0`。PyTorch 版本里的 `2.10.0+cpu` 是核心包版本标记，由 TorchNPU 把张量和计算放到昇腾设备上。seed 41 的第一组采样就得到了混合奖励 `[0, 0, 1, 0]`。四条回答共有 208 个有效 token，其中 10 个带正 advantage，198 个带负 advantage。

| 指标 | 实测值 |
| --- | ---: |
| 纳入优化器的参数量 | 596,049,920 |
| SGD 步数 | 1 |
| 学习率 | 0.00001 |
| 整组参数梯度范数 | 2.946685 |
| `model.layers.27.mlp.down_proj.weight` 的更新量 L2 范数 | 0.00000561634 |

日志用全局参数梯度范数表明整组反向产生了更新信号，用最后一层下投影矩阵的前后差值确认权重实际发生了变化。

### 用同一批回答比较更新前后

| 指标 | 更新前 | 一次 SGD 后 |
| --- | ---: | ---: |
| 整组有效 token | 208 | 208 |
| DAPO loss | 0.201923057 | 0.201838445 |
| 平均 ratio | 0.999999895 | 0.999829258 |
| 最大绝对 logprob 差（相对采样版本） | 0.0000236034 | 0.00867558 |
| ratio 超出裁剪区间的 token 比例 | 0% | 0% |

更新前用原始权重重算的 logprob 与采样记录近乎一致，因此 ratio 接近 1。此时手算整组 loss 可近似写为 `−(10 × 0.75 + 198 × (−0.25)) / 208 ≈ 0.201923`。分母是回答 token 数，长度不同的回答会贡献不同数量的 loss 项。更新后最大 logprob 差给出的 ratio 范围约为 `[0.99136, 1.00871]`，整体仍在 `[0.80, 1.28]` 内，裁剪比例为 0。

| Rollout | Reward | Advantage | 回答 token | 步前平均 logprob | 步后平均 logprob | 变化 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | −0.25 | 57 | −0.499180 | −0.499484 | −0.000304 |
| 1 | 0 | −0.25 | 96 | −0.374638 | −0.374834 | −0.000196 |
| 2 | 1 | +0.75 | 10 | −0.165575 | −0.164706 | +0.000869 |
| 3 | 0 | −0.25 | 45 | −0.303580 | −0.303762 | −0.000182 |

在这一批回答上，正确样本的平均 token logprob 提高，三条零分回答的平均 token logprob 下降。整组 loss 减少约 `8.46 × 10⁻⁵`，接近 SGD 的一阶估计 `−学习率 × 梯度范数² ≈ −8.68 × 10⁻⁵`。这次提交的 JSON 是同一批训练样本上的前后对照，记录了内存中的参数更新。更新后的新一轮生成与评分、权重文件重载仍待验证。

有合适的昇腾适配环境后，再跑至少两步完整 TitanRL 训练，关联 Trainer 发布的新版本、Generator 的加载事件和后续 rollout 使用的策略版本。[TitanRL 架构][rl]

## 学习结论回填

面向复盘，优先回答下面三个问题。没有取到证据的字段留为「待核对」。

| 要能解释的问题 | 用什么证明 | 本次结论 |
| --- | --- | --- |
| 同一道题的两条回答为什么得到不同评分？ | 原始回答、最后的盒装答案、ground truth、scorer 返回值或状态 | 四条都先答 323；三条续写了其他题，最后盒装答案改变，因而只剩一条得 1。 |
| 一条回答怎样在 Trainer 里产生梯度？ | 分组 reward、advantage、一个 token 的旧新 logprob、mask、ratio 和 step | 已在 CPU 核对样本构造和裁剪。950PR 上用真实 Qwen3 的 208 个回答 token 完成了一步全参数 SGD，整组梯度范数为 2.946685，最后一层下投影权重的 L2 变化为 0.00000561634。 |
| 如何确定 Generator 已经用上新权重？ | 发布和加载的策略版本、同一前缀和目标 token 的更新前后 logprob | 950PR 上独立生成进程加载版本 1 后，复现了 Trainer 记录的 `−1.177379846572876`。实际生成时目标 token 的首步概率从约 19.68% 升到 30.81%。 |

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
[batcher]: https://github.com/pytorch/torchtitan/blob/main/torchtitan/rl/trainer/batcher.py
[loss]: https://github.com/pytorch/torchtitan/blob/main/torchtitan/rl/trainer/losses/dapo.py
[compute-logprobs]: https://github.com/pytorch/torchtitan/blob/main/torchtitan/components/loss.py
[builder-replay-commit]: https://github.com/pytorch/torchtitan/commit/f432f8c575d40e7e90da2ff3fabb20dd8e58b5e9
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
[tokenizer-loading]: https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/tokenization_utils_base.py#L2429
[hf-offline]: https://huggingface.co/docs/huggingface_hub/en/package_reference/environment_variables#hfhuboffline
