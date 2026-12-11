# 各种 LLM 训练作业：健康时的指标签名

> **这份文档要解决的问题**：Odin 的判据是从**本集群数据**反推出来的。数据只覆盖一种作业（verl + Megatron 的 RL 后训练），于是"没见过的形态"一律被读成故障：异步 RL 的 trainer 在等队列，util 是 0，被判成 idle；rollouter 每分钟打一遍状态块，被判成错误风暴。
>
> 正确的做法是**先有预期，再看数据**：每种作业形态在健康时应该长什么样，是公开知识（论文 / 框架源码 / 官方文档）能回答的。数据只用来校准阈值，不用来定义形状。
>
> **三条纪律**
>
> 1. 每一条"健康时的样子"都要有来源：论文、框架源码（带 tag/commit 与行号）、或官方文档。没有的写 **推断，未验证**，并说明依据。
> 2. 不写"印象正则"、不写"应该是这样"。查不到就写查不到。
> 3. 本集群**没有**跑过本文 90% 的形态（宿主机没有 torch/verl，节点上也没有这些作业）。除 §3.6 的异步 RL 外，"本集群验证"一栏默认是**未验证**。

## 0. 先把"util"这个词拆开，否则后面全是废话

Odin 的 `devices.util_p50/p99` 来自 DCGM 的 `DCGM_FI_DEV_GPU_UTIL`。这个字段的官方语义是：

> `DCGM_FI_DEV_GPU_UTIL` reports the fraction of time during which **at least one kernel is running** on the GPU. It's an occupancy signal: it indicates that the GPU is busy, not how much of its compute capacity the workload uses. A GPU running a tiny kernel can report high `DCGM_FI_DEV_GPU_UTIL` while doing little useful math.
>
> — [Measure MFU and job performance, CoreWeave Docs](https://docs.coreweave.com/products/sunk/optimize_workloads/measuring-mfu-and-job-performance)

同一页给出的对照字段是 `DCGM_FI_PROF_SM_ACTIVE`（SM 占用率）与 `DCGM_FI_PROF_PIPE_TENSOR_ACTIVE`（Tensor pipe 活跃时间占比），并明确写了：

> high `DCGM_FI_DEV_GPU_UTIL` with low `DCGM_FI_PROF_PIPE_TENSOR_ACTIVE` is normal for some workloads, especially those that are **memory-bound, communication-bound, or dominated by non-Tensor kernels**.

**这一句是整份文档的地基**：`util` 回答"卡上有没有 kernel 在跑"，不回答"跑得值不值"。所以它天然**不能**用来判 health。用它判 health，等于用一个只会说"忙/不忙"的仪表判断"对不对"。

### 0.1 真正的效率刻度是 MFU，公开数值可以拿来当预期

MFU = 模型 FLOPs / (峰值 FLOPs × 卡数)，定义与 6ND 估算见上引 CoreWeave 页（6ND 出自 PaLM 论文，且**忽略 attention 项**——长上下文作业不能直接用 6ND）。

| 作业 | 规模 | MFU | 来源 |
|---|---|---|---|
| PaLM 540B 稠密预训练 | 6144 TPU v4 | **46.2%**（HFU 57.8%） | [PaLM, arXiv:2204.02311](https://ar5iv.labs.arxiv.org/html/2204.02311) |
| Megatron 1T MoE，PTD-P | 3072 A100 | **52% of theoretical peak** | [Megatron-LM, arXiv:2104.04473](https://ar5iv.labs.arxiv.org/html/2104.04473) |
| Megatron 最小模型，PTD-P | 3072 A100 | **44%** | 同上 |
| 530B GPT，TP+SP+选择性重算 | 2240 A100 | **54.2%**（纯重算方案 42.1%） | [Reducing Activation Recomputation, arXiv:2205.05198](https://ar5iv.labs.arxiv.org/html/2205.05198) |

结论：**大规模稠密预训练的健康区间是 MFU 40%–55%**，对应 `DCGM_FI_DEV_GPU_UTIL` ≈ 100%。也就是说 util 满格而 MFU 只有一半，是**正常**的，不是故障。

### 0.2 Odin 现在的口径

- `activity=computing` 判据是"卡上 p99 利用率 ≥ 2%，**或** `rollout_sample` 变化"（[`docs/METRICS.md:92`](METRICS.md)、[`pkg/insight/insight.go:1391`](../pkg/insight/insight.go#L1391)）。
- `jobGPUFloor = 0.02`（[`pkg/detector/job_signals.go:86`](../pkg/detector/job_signals.go#L86)），注释写"an H200 under load reads 0.99, an idle one reads 0.000"。
- 这句话对**计算密集**的作业成立；对本文 §2.4（MoE A2A）、§3.6（异步 RL）、§4.3（embedding）、§5（推理/预处理）**不成立**。下面逐条说。

## 1. 进度信号：不是每种作业都有 step

判 activity 与 health 之前，先问"这个作业会不会产生进度信号"。Odin 认识的进度事实只有三种（[`pkg/detector/job_signals.go:858-863`](../pkg/detector/job_signals.go#L858-L863)）：`step_index`、`step_duration_ms`、`rollout_sample`。

| 形态 | 有 step 行吗 | 有什么可观测的进度 |
|---|---|---|
| DDP / FSDP / ZeRO / TP / PP / SP 预训练 | 有（Megatron iteration 行、DeepSpeed `step=`） | `iteration N/M`、`consumed samples` |
| MoE / EP | 有（同上） | 同上，另有 `tokens_per_expert` |
| SFT / LoRA / DPO / RM | 取决于框架：verl/Megatron 有，纯 PyTorch 没有 | 无标准格式（见 [`FRAMEWORK_FORMATS.md`](FRAMEWORK_FORMATS.md)） |
| 同步 RL（PPO/GRPO） | 有（verl `training/global_step`） | 每 PPO iteration 一步 |
| 异步 RL（verl fully-async） | 有，但稀疏 | `total_generated_samples`、trainer batch |
| 拒绝采样 / 批量推理 / 评测 | **没有** | 只有生成条数（要自己解析） |
| 纯推理服务 | **没有** | 只有请求数（Odin 没有这个事实） |
| 数据预处理 | **没有** | 只有 CPU 吞吐 |

**这张表本身就是一条判据**：对最后四行，"没有 step"是**设计**，不是停滞。任何以"step 不动"为核心的规则，在它们身上都必须沉默或改口径。

---

# 2. 预训练阶段

## 2.1 同步数据并行（DDP / FSDP / ZeRO-1）

**它是什么**：每张卡持有完整模型、吃不同的数据分片，反向时用 all-reduce 同步梯度。

**健康时的样子**

- **GPU util**：单步内接近满格，**看不到周期性平台**。原因是 DDP 把梯度按 bucket 切分，all-reduce 与 backward 计算重叠：*"DDP's performance advantage comes from overlapping allreduce collectives with computations during backwards"*，*"the Reducer organizes parameter gradients into buckets, and reduces one bucket at a time"*（[PyTorch DDP 设计说明](https://docs.pytorch.org/docs/2.15/notes/ddp.html)）。暴露在 util 上的通信只有最后一个 bucket 的尾部 all-reduce + optimizer step。
- **MFU**：稠密预训练 40%–55%（§0.1 四个来源）。util 满格 + MFU 40% 是健康，不是异常。
- **显存**：**平台型，一条水平线**。参数 + 梯度 + 优化器状态常驻；ZeRO-1 只切优化器状态，所以显存比纯 DDP 低但仍是平台。**推断，未验证**：具体字节数取决于精度与是否 offload，本文不给数字。
- **IO**：平稳，除了 checkpoint。checkpoint 是**周期性大突发**：Megatron 1T 模型的 checkpoint 是 13.8 TB，全 384 节点同时读时打满 1 TB/s，"checkpoint saves reach 40% of peak write bandwidth"（[Megatron-LM 论文 §5](https://ar5iv.labs.arxiv.org/html/2104.04473)）。
- **网络**：all-reduce，**每步一次**，周期性；与 backward 重叠，所以 NIC 上是"斜升—平台"而不是方波。**推断，未验证**：本文没有找到公开的 DDP NCCL 流量时序图。
- **进度信号**：`training/global_step` 或 Megatron `iteration N/M`，**每步一行、间隔稳定**。

**常见故障的偏离**

- **集合通信卡死（NCCL hang）**：所有 rank 一起停。util 有两种形态：卡在 `nccl` 自旋时 util 可能仍然 100%（kernel 在跑），卡在等待时 util 归 0。**这是 `job_compute_stalled` 与 `job_idle` 的分界**：同一个故障，两种 util。
- **单卡慢（straggler）**：同步 DP 里 slow rank 会让**所有**卡在 collective 里等，于是**全作业 util 一起掉**，而不是只有一张卡掉。这是与 `gpu_straggler` 假设（"少数卡低、中位数高"）**正好相反**的形态。
- **dataloader 饿死**：util 周期性掉 0，step time 上升，`io.read_lat_p99` 上升。
- **OOM / loss 溢出**：step 停在一个固定值，进程退出或反复重启。

**判据建议**

- 用 `progress.step` 与 `step_duration_ms` 判 health，**不用 util**。
- 同步 DP 的"全体一起掉"和 `gpu_straggler` 的"少数卡低"是互斥形态；两者同时出现说明是两个问题。
- checkpoint 突发要能从 step time 里扣掉（周期性、可预测），否则 `step_jitter` 会把每次 checkpoint 都报一遍——`step_time.go` 的注释已经承认这一点：*"Periodic checkpoints are repeated jitter by construction"*（[`pkg/detector/step_time.go:52`](../pkg/detector/step_time.go#L52)）。

## 2.2 TP + DP（Megatron 风格，层内切分）

**它是什么**：把单层内的矩阵乘按列/行切开，每层前后各要一次 all-reduce；TP 组内是强同步。

**健康时的样子**

- **GPU util**：满格，但**毛刺比纯 DP 多**。原因：TP 每层要 2 次 all-reduce（前向）+ 2 次（反向）——*"tensor model parallelism, on the other hand, uses all-reduce communication (two all-reduce operations each in the forward and backward pass)"*（[Megatron-LM 论文 §2.3](https://ar5iv.labs.arxiv.org/html/2104.04473)）。这些 all-reduce 在层边界上是**同步点**，不与计算重叠时会在 util 上留下**每层一次**的高频浅坑。
- **MFU**：TP 让矩阵变小、通信占比变高，所以 MFU 低于同规模纯 DP。论文的定量结论是 TP 应限制在单机内（*"tensor model parallelism should generally be used up to degree g when using g-GPU servers"*，Takeaway #1）。
- **显存**：激活按 TP 切分，但 LayerNorm/dropout 区域**不切**——这正是 sequence parallel 要解决的问题（[arXiv:2205.05198 §4.2](https://ar5iv.labs.arxiv.org/html/2205.05198)：*"there are parts of the transformer where activations are not split across tensor parallel ranks, adding to activation memory overhead"*）。所以显存平台比"参数量/TP"算出来的要高。
- **网络**：all-reduce 是**层粒度高频率**小消息，走 NVLink；一旦 TP 跨节点，立刻变成通信瓶颈（论文 Takeaway #1）。
- **进度信号**：与 2.1 相同，`iteration N/M`。

**常见故障的偏离**

- **TP 组内单卡慢**：整个 TP 组等它，**同一 TP rank 组的所有卡 util 一起掉**，其他 TP 组可能正常。这时 job 级 p50 会掉但不到 0。
- **TP 跨节点**：step time 大涨，util 仍高（在等网络时 kernel 已结束 → util 反而掉），NIC 打满。
- **NCCL hang 在某个 all-reduce**：全体停。

**判据建议**

- 按 **TP 组**聚合 util，不要按整作业聚合。整作业 p50 会把"一个 TP 组挂了"平均成"稍微有点低"。
- `gpu_straggler` 的"低于本作业中位数 60% 的卡数 ≥ 25%"（[`pkg/detector/gpu_straggler.go:78`](../pkg/detector/gpu_straggler.go#L78)、[`:82`](../pkg/detector/gpu_straggler.go#L82)）在 TP 下会因为**按组**掉而误命中——它没有 TP 组的概念。

## 2.3 PP + TP + DP（流水线，bubble）

**它是什么**：模型按层切成 p 段，micro-batch 在段间流动；为了 strict optimizer semantics，每个 iteration 首尾要 flush，flush 期间设备空闲。

**健康时的样子**

- **GPU util**：**周期性锯齿，周期 = 一个 optimizer step**。原文把机制写死了：*"To retain strict optimizer semantics exactly, we introduce periodic pipeline flushes ... **At the start and end of every batch, devices are idle.** We call this idle time the pipeline bubble"*（[Megatron-LM 论文 §2.2](https://ar5iv.labs.arxiv.org/html/2104.04473)）。
- **幅度**：bubble 占 ideal 时间的比例是 **(p-1)/m**（m = micro-batch 数），交错调度（interleaved, v 个 chunk）降到 **(1/v)·(p-1)/m**（论文 §2.2.1 / §2.2.2 的两个公式）。m ≫ p 时才能小。
- **每张卡看到的是**：**两段**空窗，一段在开头（等上游的激活）、一段在结尾（没有 micro-batch 可做了），合计 `p-1` 个 slot。**长度换算要小心**：一个 iteration 在流水线上有 `m + p - 1` 个 slot，每张卡只忙 `m` 个，所以单卡的空窗是 `(p-1)/(m+p-1)` × iteration（**不是** `(p-1)/m`——后者是相对 ideal 时间的比例）。填谷（fill）和排空（drain）在**不同 rank 上错开**，所以：
  - **单卡**：util 从 100% 掉到 0，再回 100%，每个 iteration 一次；
  - **作业中位数**：只掉一部分（错开的卡互相掩护）；
  - **作业最小值**：每轮都会看到 0。
- **代码证据**：warmup 的 micro-batch 数就是 `pipeline_parallel_size - pipeline_parallel_rank - 1`（[`megatron/core/pipeline_parallel/schedules.py:995`](https://github.com/NVIDIA/Megatron-LM/blob/e62a22495734e9628ea726ddceece0996e634dae/megatron/core/pipeline_parallel/schedules.py#L995)），交错时 `* 2 + (num_model_chunks - 1) * group_size`（[`:1002-1003`](https://github.com/NVIDIA/Megatron-LM/blob/e62a22495734e9628ea726ddceece0996e634dae/megatron/core/pipeline_parallel/schedules.py#L1002-L1003)）。**这个数是"每 iteration 有多少个 micro-batch 只有前向没有反向"，也就是 bubble 的形状**。
- **显存**：1F1B 把在飞的 micro-batch 限制到 p 个，而不是 m 个——*"This schedule limits the number of in-flight microbatches ... to the depth of the pipeline"*（论文 §2.2.1）。所以 PP 的显存**不随 m 线性增长**，这是一条重要的健康特征（显存涨说明泄漏或 m 被人为放大）。
- **网络**：段间点对点（P2P），量小；交错调度让通信量 ×v（论文 §2.2.2：*"the amount of communication also increases by v"*）。
- **进度信号**：`iteration N/M` 每 optimizer step 一行；step 内部有 m 个 micro-batch，但**日志只报 step**。

**常见故障的偏离**

- **p 大 m 小**：bubble 占比高。p=8、m=8 时 (p-1)/m = **87.5%**（相对 ideal 时间）；换算成墙钟是 `1 - m/(m+p-1) = 1 - 8/15 ≈ **47%**` 的时间没有计算。这是**配置**，不是故障。
- **段间失配（一个 stage 比邻居慢）**：bubble 从"首尾"扩散到"每步"，util 锯齿变成持续下移，step time 上升。
- **P2P 卡住**：某个 stage 永远等不到激活，util 0，且**只有它 0**（其余 stage 在 flush 后也停）。这是 PP 特有的"部分卡死"形态。

**判据建议**

- **绝对不要用 per-round 的 util 最低值判 PP**。它会每轮都看到 0。
- 判据用 **step time 的稳定性** + **bubble 比例是否等于配置值**（(p-1)/m）。偏离配置值才是故障。
- `gpu_straggler` 在 PP 上必须关闭或按 stage 聚合：它要求"低卡占比 ≥ 25% 连续 6 轮"，而 m ≈ p 的 PP 作业**每一轮**都满足。

## 2.4 MoE / EP（AllToAll）

**它是什么**：专家按 EP 切开，token 要按路由结果跨卡搬运，搬运用 all-to-all。

**健康时的样子**

- **GPU util**：**每个 MoE 层两次 all-to-all，期间 SM 不干计算活**。Megatron 的 dispatcher 里能直接数出来：`all_to_all(tokens)` 与 `all_to_all(probs)` 各一次（[`megatron/core/transformer/moe/token_dispatcher.py:721`](https://github.com/NVIDIA/Megatron-LM/blob/e62a22495734e9628ea726ddceece0996e634dae/megatron/core/transformer/moe/token_dispatcher.py#L721)、[`:734`](https://github.com/NVIDIA/Megatron-LM/blob/e62a22495734e9628ea726ddceece0996e634dae/megatron/core/transformer/moe/token_dispatcher.py#L734)），反向再两次。
- **会掉多少**：这是本文 §6.3 的专项，结论写在那边。一句话：**不重叠时按通信占比掉，公开测得的占比是 40% 到 75%，DeepSeek-V3 自己报的是 1:1**。重叠之后 util 不掉，掉的是 MFU。
- **显存**：专家参数按 EP 切分；all-to-all 的收发缓冲是**瞬时**的，大小 ∝ `tokens_per_expert`，所以显存是**平台 + 尖峰**，不是一条直线。
- **网络**：这是全篇网络压力最大的形态。DeepSeek-V3 明确说要为通信**保留 SM**：*"conserve the number of SMs dedicated to communication"*，并给出 *"the communication overhead introduced by cross-node expert parallelism results in an inefficient computation-to-communication ratio of approximately **1:1**"*（[DeepSeek-V3, arXiv:2412.19437 §3.2](https://ar5iv.labs.arxiv.org/html/2412.19437)）。
- **进度信号**：`iteration N/M` 正常；另有 `tokens_per_expert`（Megatron 在 A2A 前同步它，[`token_dispatcher.py:718-720`](https://github.com/NVIDIA/Megatron-LM/blob/e62a22495734e9628ea726ddceece0996e634dae/megatron/core/transformer/moe/token_dispatcher.py#L718-L720)）——**这是 MoE 独有的健康指标**。

**常见故障的偏离**

- **专家负载倾斜**：某个 expert 收到 70% 的 token（[EfficientMoE, IEEE TPDS 2025](https://ieeexplore.ieee.org/document/10876795) 的实测："70% of tokens handled by two experts"），该 EP rank 的 A2A 与 GEMM 都变长，全局等它。
- **A2A 与计算不重叠**：util 出现**每层一次的深坑**，MFU 掉到通信占比以下。
- **EP 跨节点带宽不足**：A2A 时间线性上涨，step time 涨，util 不变（在等网络）。
- **all-to-all 缓冲 OOM**：显存尖峰打满。

**判据建议**

- MoE 的 util 下跌**默认是设计**。判 health 看：step time、`tokens_per_expert` 的偏斜度、A2A 窗口内的 NIC 计数。
- `job_compute_stalled` 在 MoE 上有个真实风险：如果 step 行解析不到（框架不打印），高 util + 无进度 → 但该规则要求 `progressObserved()`（[`pkg/detector/job_compute_stalled.go:161`](../pkg/detector/job_compute_stalled.go#L161)），所以会沉默。**这是对的**，别改。

## 2.5 长上下文训练（SP / CP / Ring）

**它是什么**：序列维度过长，激活显存爆掉，于是把序列维切开（sequence parallel / context parallel），attention 用分块 + 环状通信。

**健康时的样子**

- **GPU util**：满格或接近满格，但**更 memory-bound**。SP 的官方收益是显存：*"reduces activation memory by 5×, while reducing execution time overhead from activation recomputation by over 90%"*，530B 模型上 MFU **54.2% vs 42.1%**（[arXiv:2205.05198](https://ar5iv.labs.arxiv.org/html/2205.05198)）。
- **显存**：**这是长上下文的主要约束**，不是算力。激活 ∝ s（线性项）与 attention 的 s² 项；SP/CP 把 s 切到多卡上。
- **step time**：**随序列长度超线性增长**。6ND 公式忽略 attention（CoreWeave 页原文：*"ignores the attention term, which grows with sequence length"*），所以长上下文**不能**用 6ND 反推 MFU，也不能拿短序列的 step time 当基线。
- **网络**：Ring/CP 的通信**与计算重叠**是设计目标（Ring Attention 的 blockwise 计算就是为了 overlap，[arXiv:2310.01889](https://ar5iv.labs.arxiv.org/html/2310.01889)）。所以健康时 NIC 忙、util 不掉。
- **进度信号**：`iteration N/M`，但**每步更慢**。

**常见故障的偏离**

- **序列变长但 step time 只涨一点**：可能是 padding/截断，不是好事。
- **显存打满 → 降 batch → step 变短**：看起来"变快了"，实际是配置退化。
- **CP 组内失配**：环上最慢的一段决定全局。

**判据建议**

- **step 时间的基线必须带上 seqlen**。跨 seqlen 比较 step time 是无意义的，`step_regression`（1.5×，[`pkg/detector/step_time.go:132`](../pkg/detector/step_time.go#L132)）在"长上下文扩到 2 倍序列"时会必然命中——那不是回归，是配置变更。
- **`stallAfter=10m` 对长上下文是硬伤**，见 §7。

## 2.6 继续预训练 / domain-adaptive

**它是什么**：在已有 checkpoint 上换数据分布继续预训练，算子和并行策略与预训练完全一样。

**健康时的样子**

- **GPU util / 显存 / 网络**：与 §2.1–2.5 **逐项相同**，因为跑的是同一套 kernel。**推断，未验证**：我没有找到"继续预训练会改变 util 形状"的任何来源，按物理也不该改变。
- **进度信号**：`iteration N/M` 从 checkpoint 的 step 接着数，**第一步的 step 会跳变**（从 0 跳到 N），任何"step 必须从 0 开始连续增长"的判据都会在这里误报。
- **loss**：**换数据分布的瞬间 loss 会跳升再回落**。这是数据分布变化，不是数值故障。**推断，未验证**：没有找到公开的"domain shift 导致 loss 跳升幅度"的定量来源；依据是交叉熵在新分布上的期望值不同。

**常见故障的偏离**

- 学习率调度器没重置 → loss 直接崩（真实故障）。
- checkpoint 只加载了权重没加载 optimizer → 前几步 loss 抖动。

**判据建议**

- `train_numerics` 的 loss spike（3× 中位数，[`pkg/detector/train_numerics.go:90`](../pkg/detector/train_numerics.go#L90)）在"换数据"的那一步会命中。**应该在 step 重启/数据切换点加一个宽限窗口**，现在的实现没有。
- step 从 N 开始不是异常；`step_total` 读不到时不要拿 0 当分母。

## 2.7 蒸馏（teacher-student，双模型同时跑）

**它是什么**：teacher 前向出软标签，student 用软标签 + 硬标签训练（Hinton 等，[arXiv:1503.02531](https://arxiv.org/abs/1503.02531)）。

**健康时的样子**

- **GPU util**：**两拨卡、两种形状**。student 卡是正常训练（前向+反向）；teacher 卡**只有前向**（no_grad），所以：
  - teacher 卡 util 高但**没有 step 事实**；
  - teacher 卡的显存是**推理级**（无优化器状态、无梯度），比 student 卡低很多。
- **显存**：如果 teacher/student 同卡，显存 ≈ 两套权重 + 一套激活 + 一套优化器；如果分卡，各自独立。
- **网络**：teacher→student 的 logits 传输，量 = batch × seq × vocab × dtype，**可能很大**（vocab 128k、fp16、batch×seq = 8192 → 2 GB/step）。**推断，未验证**：这个量级是算术推的，没有找到公开实现的具体传输方式（同卡则不走网络）。
- **进度信号**：只有 student 有 step；teacher 没有。

**常见故障的偏离**

- teacher 卡被判 idle（它们只在前向时忙，且没有 step 计数）。
- teacher 比 student 慢 → student 等 logits，util 掉。
- 两模型同卡 OOM。

**判据建议**

- **按 pod/角色区分**：teacher pod 的 activity 应该看"前向计数 / logits 产出"，不是 step。Odin 现在没有这个区分，teacher pod 会走"无 step 事实 → job_idle"的路径（[`pkg/detector/job_idle.go:83-91`](../pkg/detector/job_idle.go#L83-L91)）。

---

# 3. 后训练阶段

## 3.1 SFT（监督微调，全参）

**它是什么**：标准的 next-token 交叉熵，没有 rollout、没有 reward、没有 reference model。

**健康时的样子**

- **GPU util**：满格。每步就是 fwd+bwd，没有额外阶段。
- **显存**：**平台**，主要被激活占（不是优化器）。复杂度 O(batch × seq × hidden × layers)。
- **IO**：数据是预先 tokenize 好的，**读得很快**；瓶颈通常不在盘上。真正的 IO 风险在**变长序列的 padding**：不 packing 时短样本被 padding 到 batch 内最长，GPU 在算 padding。**推断，未验证**：padding 浪费的比例 = 1 - mean_len/max_len，我手算的，没有公开测量。
- **网络**：DP 的 all-reduce（同 §2.1），量小。
- **进度信号**：step 行，间隔稳定；**step time 方差小**。`step_time.go` 的注释给了一个经验值：*"Healthy DDP step times are tight: scheduling and collective variance move them by tens of percent, not by multiples"*（[`pkg/detector/step_time.go:96`](../pkg/detector/step_time.go#L96)）。

**常见故障的偏离**

- **dataloader 饿死**（SFT 第一大故障）：util 周期性掉 0，step time 抬升，`io.read_lat_p99` 上升。形态是**方波**，不是锯齿。
- **长尾样本**：一个 batch 里混进 32k token 的样本，step time 尖峰。
- **loss 不降**：不是系统故障，是算法问题；Odin 没有 loss 趋势判据。

**判据建议**

- SFT 是"最标准"的形态：`step_time` + `train_numerics` + `io` 三件事就够。
- 唯一要小心的是 **checkpoint 与 validation 的周期性尖峰**会命中 `step_jitter`。

## 3.2 LoRA / QLoRA / adapter

**它是什么**：冻结基座权重，只训练低秩分解矩阵；QLoRA 再把基座量化到 4-bit。

**健康时的样子**

- **GPU util**：**接近满格，和全参微调没有本质区别**。原因很简单：前向和反向仍然要过整个基座模型，LoRA 只是**不更新**基座权重。LoRA 论文的收益是参数与显存，不是算力：*"reduce the number of trainable parameters by 10,000 times and the GPU memory requirement by 3 times"*，且 *"a higher training throughput"*（[arXiv:2106.09685](https://ar5iv.labs.arxiv.org/html/2106.09685)）。**所以"LoRA 的 util 天生上不去"这个说法不成立**——上不去的是 **MFU / tensor-pipe 活跃度**，因为 rank-16 的适配器矩阵算术强度极低，主计算是 memory-bound 的基座 GEMM。
- **显存**：**低且平**。优化器状态只覆盖 adapter（QLoRA 更进一步：65B 模型单卡 48GB 可训，[arXiv:2305.14314](https://ar5iv.labs.arxiv.org/html/2305.14314)）。显存曲线几乎是直线，**不会出现全参那种"随 batch 线性抬升"**。
- **IO**：与 SFT 相同。
- **网络**：DP all-reduce 只同步 adapter 梯度，**量比全参小几个数量级**。所以 LoRA 的 NIC 流量很低——这会让 `throughput_monitor` 的"同作业内端口对比"更容易被噪声主导。
- **进度信号**：step 行；**step time 很短**（GEMM 小、优化器步几乎免费）。

**常见故障的偏离**

- **batch 太小**：LoRA 的实践共识是小 batch 质量更好（[ALTO, arXiv:2604.05426 §Observation 2](https://ar5iv.labs.arxiv.org/html/2604.05426v1)：*"smaller batch sizes consistently achieve superior results"*）。小 batch → 每步几百毫秒 → **计时噪声占比大**。
- **rank 太小**：loss 降不下去（不是系统故障）。
- **4-bit 反量化开销**：QLoRA 的 step time 比 LoRA 长，util 反而更高（在做反量化 kernel）。

**判据建议**

- **`gpu_straggler` 在 LoRA 上风险不大**（util 高），但 **`step_jitter` 风险很大**：短步 + 相对阈值 3×，会让正常的调度抖动命中。
- **不要用显存低判"没在训练"**。LoRA 的显存天生低。
- 如果要做效率判据，用 `PROF_PIPE_TENSOR_ACTIVE`（Odin 现在没有采这个字段），不要用 `GPU_UTIL`。
- **和"LoRA util 天生低"这个说法对齐一下**：如果实测到某个 LoRA 作业 util 长期 < 2%，**归因应该是 batch 太小 / 数据管道供不上 / 序列太短**，不是"LoRA 这个形态"。两者的修法完全不同：前者要改 dataloader 判据，后者要给 LoRA 开白名单。用错归因，就会给一类健康的作业永久豁免掉 `job_idle`。

## 3.3 偏好优化：DPO / KTO / ORPO / SimPO（离线 RL）

**它是什么**：**离线**偏好优化。数据是 (prompt, chosen, rejected) 三元组，**没有 rollout，没有采样**。

- DPO：*"allowing us to solve the standard RLHF problem with only a simple classification loss ... stable, performant, and computationally lightweight"*（[arXiv:2305.18290](https://ar5iv.labs.arxiv.org/html/2305.18290)）。**需要 reference model**（除非预计算 ref logprob）。
- ORPO：*"Monolithic Preference Optimization without Reference Model"*（标题，[arXiv:2403.07691](https://ar5iv.labs.arxiv.org/html/2403.07691)）——单模型、单次前向。
- SimPO：*"eliminates the need for a reference model, making it more compute and memory efficient"*（[arXiv:2405.14734](https://ar5iv.labs.arxiv.org/html/2405.14734)）。
- KTO：只需二元"好/坏"信号，不需要成对（[arXiv:2402.01306](https://ar5iv.labs.arxiv.org/html/2402.01306)）。

**健康时的样子**

- **GPU util**：满格，形状同 SFT。
- **显存**：**两套权重**（DPO 带 ref model）或**一套**（ORPO/SimPO/预计算 logprob）。这是 DPO 与 SFT 最大的资源差别。
- **网络**：DP all-reduce，量小。
- **进度信号**：step 行，间隔稳定。
- **形态判据**：**没有 `timing_s/gen`，没有 `rollout_sample`**。看到这两个事实就说明不是离线偏好优化。

**常见故障的偏离**

- DPO 的 ref model 没开 `no_grad` → 显存翻倍 + 变慢。
- 偏好对长度失衡 → 长度偏置（算法问题，非系统）。
- loss 正常范围是 **0.69 附近起步**（初始 policy=ref → margin=0 → -log σ(0)=ln2，由 DPO 公式直接推出），不是 0。

**判据建议**

- **`rl_*` 系列检测器在离线偏好优化上全部沉默**（它们要 verl 的 `rl.ppo_kl` / `perf.gen_s` 等指标），这是**正确的沉默**，别把沉默当健康——要报 `unknown` 而不是 `ok`。
- `train_numerics` 的 loss 阈值是按"loss 会下降"设计的；DPO 的 loss 有下界（0），且 `rewards/margins` 可以是负数，**不要把它当 loss 喂进去**。

## 3.4 Reward model 训练

**它是什么**：把 LLM 换成一个标量头，用成对偏好做二分类。InstructGPT 的 RM loss 就是成对 log-sigmoid：`-E[log σ(r(x,y_w) - r(x,y_l))]`（[arXiv:2203.02155 公式 1](https://ar5iv.labs.arxiv.org/html/2203.02155)）。

**健康时的样子**

- **GPU util**：满格，形状同 SFT/RM（fwd+bwd）。
- **显存**：模型 + 标量头，**没有 KV cache**，比同规模 PPO 低得多。
- **IO / 网络**：同 SFT。
- **进度信号**：step 行；**step time 短**（序列通常比预训练短，且只要最后一个 token 的表示）。
- **loss**：下界 ln2 ≈ 0.693；健康时从 0.69 缓慢下降。

**常见故障的偏离**

- RM 与 PPO 抢卡（同一集群常见）→ 两作业的 util 互相挤压，**这是资源问题，不是任一作业的故障**。
- 偏好对标注噪声 → loss 不降。

**判据建议**

- 与 SFT 相同的一套判据即可。
- 注意 **RM 的 loss 永远不会到 0**；任何"loss 必须下降 X%"的判据都会误报。

## 3.5 同步 RL（PPO / GRPO，rollout 与 train 交替）

**它是什么**：一个 iteration = 生成（rollout）→ 打分 → 算 advantage → 更新 actor（+ critic）。同步的含义是**下一步的训练必须等这一步的生成全部结束**。

**健康时的样子**

- **GPU util**：**阶段化**。同一个 iteration 内交替出现"推理满载"和"训练满载"，两者之间有一次权重同步。verl 把每个阶段都打了 timing：`timing_s/gen`、`timing_s/update_actor`，Odin 的实测（[`docs/CALIBRATION.md:21-25`](CALIBRATION.md)）是 gen 16.9–21.8 s、update_actor 93.6–251.2 s，**gen 只占 6.9%–15.7%**。
- **显存**：colocate 模式下 **KV cache 与训练状态共存**，显存接近峰值且**平台**。这是同步 RL 最显著的特征：训练和推理抢同一块显存。
- **网络**：两个阶段两种流量——生成阶段是推理的 KV/权重，训练阶段是 DP all-reduce，中间夹一次**权重同步**（NCCL broadcast，verl `update_weights`）。权重同步期间 util 会掉到 0。
- **进度信号**：`training/global_step` **每个 PPO iteration 涨 1**；step time = gen + update，**分钟级**。
- **健康的关键比值**：`gen/(gen+update)`。本集群实测 0.069–0.157（[`docs/CALIBRATION.md:25`](CALIBRATION.md)）。

**常见故障的偏离**

- **长尾生成**：一个 batch 里有一条 32k 的 chain-of-thought，整轮 gen 被它拖住，util 在 gen 尾部掉到很低（其他卡都生成完了）。这是**同步 RL 的第一大 util 形态**，且是设计使然。
- **gen 阶段超过 10 分钟**：长 CoT（32k+ token、单条几分钟）叠加 batch 尾部，**一轮 gen 可以超过 10 分钟**。这时 `training_stalled` 的 `stallAfter=10m` 会命中。**推断，未验证**：我没有公开的"长 CoT RL 单轮 gen 墙钟"分布；依据是 decode 吞吐与 token 数的算术。
- **权重同步卡住**：util 全 0，step 不动，NCCL 等待。
- **KL 爆炸**：`actor/ppo_kl` 从 1e-6 涨到 1e-3（[`docs/CALIBRATION.md:37-43`](CALIBRATION.md)），但 `rl_divergence` 的绝对地板 0.05 看不见。

**判据建议**

- 同步 RL 的 util 是**阶段信号**，不是健康信号。判 health 用 step time 的**分阶段分解**（gen 时间 vs update 时间各自是否异常）。
- `rl_phase_imbalance` 的方向是对的（相对基线 1.4×，[`pkg/detector/rl_health.go:296`](../pkg/detector/rl_health.go#L296)），但它只在**同步** RL 上有数据；异步 RL 没有 `timing_s/gen`。
- `step_jitter`（3×）在长尾生成上会误报，见 §7。

## 3.6 异步 RL（rollout 与 train 并发，trainer 等队列）

**它是什么**：Rollouter 和 Trainer 是两组独立资源，各自跑自己的循环，中间用一个消息队列连起来。Trainer 不训练的时候就**阻塞在取样本上**。

**健康时的样子**（本节有本集群实测，不是推断）

- **GPU util**：**trainer 侧 p50 极低，rollout 侧 p99 高**，而且**这是设计**。实测（[`docs/IMPLEMENTATION.md:342`](IMPLEMENTATION.md)）：`bt-fxpan-e8934527-e800` 上 16/16 rank 停在 `futex_wait_queue`，util p50 只有 **0.006%**，同一时刻 `total_generated_samples` 在涨、`dropped_stale_samples=0`。
- **为什么低**：trainer 在 `await message_queue_client.get_sample()` 上等（[`fully_async_trainer.py:402-404`](https://github.com/verl-project/verl-recipe/blob/d0c3723980b98543b00d0e9feb4c0379dbcf808e/fully_async_policy/fully_async_trainer.py#L402-L404)），等的时候不发 kernel。
- **step 推进**：**慢但稳定**；rollout 样本计数持续增长（`count/total_generated_samples`，单调，实测 137 个快照 63→2368、零下降，见 [`pkg/logtail/parse_async.go:34-40`](../pkg/logtail/parse_async.go#L34-L40)）。
- **wchan**：trainer 大量 `futex_wait_queue`——**这是条件变量等待，不是死锁**。
- **显存**：rollout 占大头且平稳（KV cache 预分配），trainer 侧小且平。
- **网络**：rollout 侧是推理流量；trainer 侧只在参数同步时爆发。

**常见故障的偏离**

- **rollout 队列堆积**（`mq_queue_size` 持续顶到 `max_queue_size`）→ 推理侧跟不上。verl 到时会主动 pause 生成（[`fully_async_rollouter.py:1147-1153`](https://github.com/verl-project/verl-recipe/blob/d0c3723980b98543b00d0e9feb4c0379dbcf808e/fully_async_policy/fully_async_rollouter.py#L1147-L1153)），util 掉、样本计数不涨。
- **staleness 上升**：`count/staleness_samples` 逼近 `static/max_required_samples`，说明训练落后于生成，样本在变旧。
- **`dropped_stale_samples` 开始增长**：队列满导致样本被丢（[`fully_async_rollouter.py:1007-1014`](https://github.com/verl-project/verl-recipe/blob/d0c3723980b98543b00d0e9feb4c0379dbcf808e/fully_async_policy/fully_async_rollouter.py#L1007-L1014)）——**这是异步 RL 最重要的健康指标**，比 util 重要一万倍。
- **util 全 0 且 rollout 计数不动** → 真卡死。

**判据建议**

- **activity 用 rollout 增长，不用 util**（Odin 已经这么做了：`rollout_sample` 变化 → `computing`，[`docs/METRICS.md:84-88`](METRICS.md)）。
- **health 看队列深度和 staleness，不看 util 中位数**。
- **`job_idle` 的 20 轮窗口对异步 RL 是危险的**：一次 rollout 阶段如果超过 10 分钟（长 CoT），且计数行没被解析到，就会命中。

## 3.7 拒绝采样 / best-of-n 数据生成

**它是什么**：**不是训练**。对每个 prompt 生成 N 条，用 verifier 打分，留下正确的当训练数据。RFT 就是这么干的：*"RFT uses supervised models to generate and collect correct reasoning paths as augmented fine-tuning datasets"*（[arXiv:2308.01825](https://ar5iv.labs.arxiv.org/html/2308.01825)）。

**健康时的样子**

- **GPU util**：**推理满载**，util 高；批次之间会掉 0（等下一批 prompt）。
- **显存**：**只有 KV cache**，没有优化器、没有梯度、没有激活保存。显存平台由 `gpu_memory_utilization` 决定（见 §5.1）。
- **IO**：写生成结果是**大 IO**（每条几 KB 到几十 KB，几十万条）。
- **网络**：纯推理，东西向流量小。
- **进度信号**：**没有 step**。只有"已生成条数"。

**常见故障的偏离**

- verifier 是 CPU/远程服务 → 生成完等打分，util 掉 0。
- 生成吞吐下降 → 只有条数能看出来。

**判据建议**

- **禁止用 step 判活**。这条作业没有 step。
- 有生成计数就用计数；没有就**报 `unknown`**，不要报 `ok`。

## 3.8 迭代式自蒸馏（teacher 冻结 + student 训练）

**它是什么**：teacher 生成/打分，student 学，然后 teacher 更新（或固定），循环。形态是 §2.7 与 §3.7 的交替。

**健康时的样子**

- 两个阶段交替：teacher 推理（util 高、无 step）→ student 训练（util 高、有 step）。**phase 边界上 util 掉 0**（换权重/换角色）。
- 显存：如果 teacher/student 同卡，两套权重 + 一套优化器。
- **进度信号**：student 侧有 step，teacher 侧没有——**同一个 sid 下两种节奏**。

**常见故障的偏离**

- teacher 与 student 抢卡 → 阶段变长。
- teacher 权重没更新 → 蒸馏退化（算法问题）。

**判据建议**

- 必须能区分"这个 pod 在生成"和"这个 pod 在训练"。Odin 现在只按 sid 聚合，会把两者的 util 平均成一个没有意义的数。

---

# 4. 多模态与其他

## 4.1 VLM 训练（视觉编码器 + LLM）

**它是什么**：图像过一个视觉编码器，投影到词嵌入空间，再送进 LLM。LLaVA 是两阶段：**阶段 1 只训投影矩阵（视觉编码器与 LLM 都冻结）**，阶段 2 训 LLM + 投影（[arXiv:2304.08485](https://ar5iv.labs.arxiv.org/html/2304.08485)：*"we apply a trainable projection matrix W"*、*"a two-stage instruction-tuning procedure"*）。

**健康时的样子**

- **GPU util**：**两个计算阶段**——视觉编码器（ViT，计算密集）与 LLM（长序列）。两者串行，util 都高。
- **显存**：**图像 token 数量不定**（一张图 576 个 token 起，高分辨率更多），所以显存随 batch 内图像分辨率波动。
- **IO**：**图像解码在 CPU 上**（JPEG/PNG decode + resize），这是 VLM 最典型的 dataloader 瓶颈。**推断，未验证**：解码开销取决于分辨率与解码库，没有公开的统一数字。
- **网络**：DP all-reduce，量小。
- **进度信号**：step 行；**step time 随图像分辨率/数量波动**，比纯文本 SFT 方差大。

**常见故障的偏离**

- **CPU 解码跟不上**：util 方波，step time 抬升，`io.read_lat` 不一定上升（解码是 CPU，不是盘）。
- **阶段 1 冻结太多**：只有投影矩阵有梯度，显存低、step 快——**看起来像 LoRA**。
- **变分辨率**：step time 抖动会被 `step_jitter` 命中。

**判据建议**

- 判据按"图像数/秒"而不是"step/秒"更稳。
- `step_jitter` 的 3× 阈值对 VLM 太紧。

## 4.2 VLA / 具身（视频解码占大量 IO 和 CPU）

**它是什么**：视觉-语言-动作模型，输入是机器人轨迹（多帧图像 + 状态），输出是动作 token/块。OpenVLA 是 7B VLM 加动作 token（[arXiv:2406.09246](https://ar5iv.labs.arxiv.org/html/2406.09246)）。

**健康时的样子**

- **GPU util**：**比 VLM 更低、更抖**。视频帧解码 + 轨迹重放是 CPU/IO 密集，GPU 经常在等。
- **显存**：多帧图像 → 序列长；但模型通常比 LLM 预训练小。
- **IO**：**这是主要瓶颈**。视频/帧序列的读取与解码是持续的、大块的 IO。
- **网络**：小。
- **进度信号**：step 行；**step time 方差很大**（取决于 clip 长度）。

**常见故障的偏离**

- 存储带宽不够 → util 长期低，`io.read_lat_p99` 高。
- 轨迹长度不齐 → padding 浪费。

**判据建议**

- **这类作业的"util 低"是常态**。用 `io.read_lat` + step time 判，不要用 util。
- `job_idle` 的 20 轮窗口在 VLA 上会命中（见 §7）。

## 4.3 Embedding / reranker 训练

**它是什么**：双塔/交叉编码器，输出向量或相关性分数，用对比/排序损失训练。SBERT 的形态是 bi-encoder + cosine（[arXiv:1908.10084](https://ar5iv.labs.arxiv.org/html/1908.10084)）。

**健康时的样子**

- **GPU util**：**可以很低，而且正常**。原因是：模型小（110M–1B）、序列短（32–512 token）、每步计算量小，**CPU collate 与主机到设备拷贝占比高**。
- **显存**：**很小**，几百 MB 到几 GB。**显存低不代表没在训练**。
- **IO**：文本数据，读得快；瓶颈在 **tokenize/collate**（如果没预 tokenize）。
- **网络**：极小。in-batch negative 需要跨卡 all-gather 向量，但向量只有几百维。
- **进度信号**：step 行；**step time 几十毫秒到几百毫秒**。

**常见故障的偏离**

- 小 batch + 短序列 → util 长时间 < 2%，被读成 idle。
- all-gather 卡住 → 全体停。
- 负样本采样偏向 → 指标不涨（算法问题）。

**判据建议**

- **`job_idle` 必须对"小模型 + 短序列"豁免**，否则这类作业永远在报。
- `gpu_straggler` 要求 ≥ 8 张卡 + 中位数 ≥ 2%（[`pkg/detector/gpu_straggler.go:73`](../pkg/detector/gpu_straggler.go#L73)、[`:171`](../pkg/detector/gpu_straggler.go#L171)），embedding 作业经常正好卡在这条线下面——**沉默，但沉默不等于健康**。
- `step_jitter` 在几十毫秒的步长上会被调度噪声打穿（`jitterMinDeltaMS=1.0` 只挡绝对 1ms）。

## 4.4 语音 / 音频模型训练

**它是什么**：Whisper 形态是 30 秒 log-mel → encoder-decoder，序列长度固定（1500 帧），训练数据 68 万小时（[arXiv:2212.04356](https://ar5iv.labs.arxiv.org/html/2212.04356)）。

**健康时的样子**

- **GPU util**：满格（固定长度、稠密卷积/注意力）。
- **显存**：平台，**因为序列长度固定**——这是语音与文本最大的差别，显存抖动小。
- **IO**：音频解码（ffmpeg）在 CPU，**是主要 dataloader 成本**。
- **网络**：DP all-reduce。
- **进度信号**：step 行，**step time 非常稳**（长度固定）。

**常见故障的偏离**

- 音频解码跟不上 → util 方波。
- 变长音频没 padding 到 30s → 形状错误（会崩，不会静默）。

**判据建议**

- 语音是**最适合 `step_jitter` 的形态**（步长稳）。反过来，`step_jitter` 在这里命中就是真信号。

## 4.5 扩散模型训练

**它是什么**：去噪目标，**没有自回归、没有 KV cache**。DiT 用 Gflops 衡量前向复杂度并证明它与 FID 单调相关（[arXiv:2212.09748](https://ar5iv.labs.arxiv.org/html/2212.09748)）。

**健康时的样子**

- **GPU util**：满格；每步是一次完整的前向+反向（UNet/DiT），**没有 decode 阶段**。
- **显存**：激活占主导，随分辨率（latent 空间大小）增长。
- **IO**：图像/潜变量读取，中等。
- **网络**：DP all-reduce。
- **进度信号**：step 行，但**框架与 LLM 完全不同**（没有 Megatron/verl 的行）。Odin 的 parser 大概率解析不到 → 无 step 事实。

**常见故障的偏离**

- 分辨率变大 → 显存与 step time 同时涨。
- 采样（inference）与训练混跑 → util 形态混杂。

**判据建议**

- 扩散作业在 Odin 里**没有 step 事实**，会走 `job_idle` 的"无 step 就报"路径。**这是当前最大的误报面之一**。

---

# 5. 非训练但占卡的作业

## 5.1 纯推理服务（sglang / vllm server）

**它是什么**：长驻进程，加载权重、开 KV cache、等请求。**没有 optimizer，没有 step，只有请求。**

**健康时的样子**

- **GPU util**：**随流量波动**。有请求时高，没请求时低到 0。凌晨三点的 0% 是健康的。
- **显存**：**启动时按配置预占，然后一条直线**。vLLM 的 `gpu_memory_utilization` 文档写明：*"If unspecified, 1.0 with the extensible KV cache (sized from measured memory) and 0.92 otherwise"*（[vLLM Engine Arguments](https://docs.vllm.ai/en/latest/configuration/engine_args.html)）。也就是说，**一个健康的 vLLM 进程会把显存吃到 92%–100%**。
- **IO**：请求日志、权重加载（启动期一次性）。
- **网络**：请求进出，东西向小。
- **进度信号**：**没有 step**。有请求数、排队长度、TTFT，但 **Odin 一个都没采**。

**常见故障的偏离**

- 进程 OOM 后重启 → 显存从 0 重新爬到 92%，`gpu_memory_pressure` 命中。
- 请求堆积 → 吞吐掉，但 **util 可能仍然满**（在算）。
- 权重加载卡住 → 显存停在中间值，util 0。

**判据建议**

- **不能判。** 没有请求侧的事实时，`activity` 只能回答"卡忙不忙"，而"卡不忙"对一个服务是**正常**的。这类作业应该直接 `unknown`，不是 `idle`。
- `gpu_memory_pressure` 必须对"显存平台在 90% 以上但**不涨**"的进程豁免。现在的规则要求"6 轮连续上升"（[`pkg/detector/gpu_memory_pressure.go:74`](../pkg/detector/gpu_memory_pressure.go#L74)），**启动爬升期会命中**，之后不会。这是一个 6 轮窗口的假警报，不是永久误报。

## 5.2 批量推理 / 数据生成（eval、合成数据）

**它是什么**：一次性跑完 N 条，跑完退出。形态与 §3.7 相同，只是不写成训练集。

**健康时的样子**

- **GPU util**：批内满载，批间掉 0。
- **显存**：KV cache 平台（同 §5.1）。
- **IO**：写结果是大 IO。
- **进度信号**：没有 step；有已处理条数（要解析）。

**常见故障的偏离**

- 长尾样本：最后几条跑很久，util 从满掉到接近 0，看起来像"卡住了"，其实在等一个 32k 的输出。

**判据建议**

- 同 §3.7。**没有计数就 `unknown`**。

## 5.3 数据预处理（tokenize / packing）

**它是什么**：纯 CPU 作业。Megatron 的 `tools/preprocess_data.py` 用 `multiprocessing.Pool(self.workers)` 做 tokenize（[`tools/preprocess_data.py:138`](https://github.com/NVIDIA/Megatron-LM/blob/e62a22495734e9628ea726ddceece0996e634dae/tools/preprocess_data.py#L138)），`--workers` 的帮助文本直接写 *"is: (workers * partitions) = available CPU cores"*（[`:232-235`](https://github.com/NVIDIA/Megatron-LM/blob/e62a22495734e9628ea726ddceece0996e634dae/tools/preprocess_data.py#L232-L235)）——**它按 CPU 核数配置，与 GPU 无关**。

**健康时的样子**

- **GPU util**：**0，全程 0**。
- **显存**：**0**（或只有驱动占用）。
- **IO**：**这是它的主战场**，读写都很重。
- **网络**：如果读写走网络存储，会有持续流量。
- **进度信号**：没有 step；有处理的文档数。

**常见故障的偏离**

- 磁盘打满 / NFS 卡住 → 进程挂在 IO 上。
- **如果这个作业申请了 GPU**（平台配额策略导致），它会"占着卡不干活"——这是**配额问题，不是作业故障**。

**判据建议**

- **`job_idle` 在这类作业上是必然命中的**，因为它的判据是"占卡 + util 0 + 无进度 + 无 wchan + 显存平"（[`pkg/detector/job_idle.go:48-63`](../pkg/detector/job_idle.go#L48-L63)）。四个条件全满足。
- 正确做法：**先判"这个 pod 有没有 CUDA 上下文"**。没有 CUDA 上下文的 pod 不是 GPU 作业，`activity` 应该是 `waiting`（在等 CPU/IO），不是 `idle`。

## 5.4 评测作业（VLMEvalKit 之类）

**它是什么**：加载模型 → 跑 benchmark → 写分数。本质是批量推理 + 打分，常常带模型重载与多进程。

**健康时的样子**

- **GPU util**：按样本波动；长尾严重（一道数学题可以跑几分钟）。
- **显存**：模型 + KV cache；如果按子集重载模型，显存会**跳变**。
- **IO**：读 benchmark 数据、写预测结果。
- **进度信号**：没有 step；有"已完成样本数"。

**常见故障的偏离**

- 单样本死循环（生成不收敛）→ util 满但样本数不动。
- 打分服务超时 → util 掉 0。

**判据建议**

- 同 §5.2。**`activity` 只能靠 util，`health` 只能靠样本计数——两个都不够，应该 `unknown`。**

---

# 6. 三个专项查证

## 6.1 verl 的 fully-async：队列与 staleness 机制

**架构**：`FullyAsyncTaskRunner` 里同时起 `FullyAsyncRollouter`、`FullyAsyncTrainer` 和一个 `MessageQueue`（[`fully_async_main.py`](https://github.com/verl-project/verl-recipe/blob/d0c3723980b98543b00d0e9feb4c0379dbcf808e/fully_async_policy/fully_async_main.py)）。三者是独立的 Ray actor，rollouter 与 trainer **不共享 GPU**。

### 队列

- 队列是一个 `deque(maxlen=max_queue_size)`，默认 **1000**（[`message_queue.py:32-37`](https://github.com/verl-project/verl-recipe/blob/d0c3723980b98543b00d0e9feb4c0379dbcf808e/fully_async_policy/message_queue.py#L32-L37)）。
- **取样本会阻塞**：`get_sample` 在 `while len(self.queue) == 0: await self._consumer_condition.wait()` 上等（[`message_queue.py:92-94`](https://github.com/verl-project/verl-recipe/blob/d0c3723980b98543b00d0e9feb4c0379dbcf808e/fully_async_policy/message_queue.py#L92-L94)），docstring 直说 *"wait until one is available"*。**这就是 trainer 的 futex 等待，它是设计。**
- **队列满会丢最老的样本**：`popleft()` + `dropped_samples += 1` + 返回 `False`（[`message_queue.py:66-72`](https://github.com/verl-project/verl-recipe/blob/d0c3723980b98543b00d0e9feb4c0379dbcf808e/fully_async_policy/message_queue.py#L66-L72)、[`:81-82`](https://github.com/verl-project/verl-recipe/blob/d0c3723980b98543b00d0e9feb4c0379dbcf808e/fully_async_policy/message_queue.py#L81-L82)）。

### staleness

`README` 把语义写死了（[README.md:158-177](https://github.com/verl-project/verl-recipe/blob/d0c3723980b98543b00d0e9feb4c0379dbcf808e/fully_async_policy/README.md#L158-L177)）：

- `staleness_threshold = 0` → **同步训练**：两次参数更新之间生成固定条数。
- `staleness_threshold > 0` → 异步，生成上限 `rollout_num = (1+threshold) × (trigger_parameter_sync_step × require_batches × ppo_mini_batch_size) - num_staleness_sample`。
- 推荐值 `< 1`（*"To avoid too many expired samples affecting training accuracy, it is recommended to set this value to less than 1"*）。

代码里的三处对应：

| 机制 | 代码 | 含义 |
|---|---|---|
| `staleness_samples` 的重置 | [`fully_async_rollouter.py:605`](https://github.com/verl-project/verl-recipe/blob/d0c3723980b98543b00d0e9feb4c0379dbcf808e/fully_async_policy/fully_async_rollouter.py#L605)：`= len(active_tasks) + queue_size` | **每轮参数更新后，把"在飞 + 队列里"全算成 stale** |
| 生成上限 | [`:491-497`](https://github.com/verl-project/verl-recipe/blob/d0c3723980b98543b00d0e9feb4c0379dbcf808e/fully_async_policy/fully_async_rollouter.py#L491-L497)：`max_required_samples = required × (threshold+1) × sync_step` | 超过就 **pause** |
| pause 条件 | [`:1147-1163`](https://github.com/verl-project/verl-recipe/blob/d0c3723980b98543b00d0e9feb4c0379dbcf808e/fully_async_policy/fully_async_rollouter.py#L1147-L1163)：`queue_size >= max_queue_size` **或** `staleness_samples >= max_required_samples` | 两种暂停，日志前缀 `[FullyAsyncRollouter][ShouldPause]` |
| 丢弃计数 | [`:1007-1014`](https://github.com/verl-project/verl-recipe/blob/d0c3723980b98543b00d0e9feb4c0379dbcf808e/fully_async_policy/fully_async_rollouter.py#L1007-L1014)：`put_sample` 返回 False → `dropped_stale_samples += 1` | **样本变旧的实际度量** |
| 统计块 | [`:1166-1186`](https://github.com/verl-project/verl-recipe/blob/d0c3723980b98543b00d0e9feb4c0379dbcf808e/fully_async_policy/fully_async_rollouter.py#L1166-L1186)：8 个 key | 见下表 |

统计块里的 8 个 key 就是异步 RL 的仪表盘：

```
monitor/active_tasks_size        在飞的生成任务数
monitor/queue/pending_queue_size 本地待处理队列
monitor/queue/mq_queue_size      消息队列长度   ← 队列堆积看这个
count/total_generated_samples    累计生成条数   ← activity 看这个
count/staleness_samples          stale 计数     ← 新鲜度看这个
count/dropped_stale_samples      被丢掉的条数   ← 最重要的健康指标
static/max_required_samples      上限
static/staleness_threshold       配置
```

**判据映射（这是本节要的结论）**

| 问题 | 看哪个 | 健康值 |
|---|---|---|
| 流水线还活着吗 | `count/total_generated_samples` 是否单调涨 | 涨（实测 63→2368 无回退） |
| 推理侧跟得上吗 | `monitor/queue/mq_queue_size` 是否长期顶格 | 不顶格；顶格时会出现 `[ShouldPause] due to full queue` |
| 训练落后于生成吗 | `count/staleness_samples` / `static/max_required_samples` | **比值低**；逼近 1 说明要 pause |
| 样本在过期吗 | `count/dropped_stale_samples` | **平**（0 或极慢增长） |
| trainer 卡住了吗 | `total_generated_samples` 不涨 **且** util 全 0 | 两者同时成立才是真卡 |

## 6.2 PP 的 bubble 在 GPU util 上到底长什么样

**周期**：**一个 optimizer step 一次**。不是每个 micro-batch，也不是每层。原文：*"At the start and end of every batch, devices are idle"*（[Megatron-LM 论文 §2.2](https://ar5iv.labs.arxiv.org/html/2104.04473)）。所以 util 的锯齿周期 = iteration 时间 = `step_duration_ms`。

**宽度**：bubble 时间占 ideal 时间的比例 = `(p-1)/m`（论文 §2.2.1 公式）。交错调度（v 个 chunk）是 `(1/v)·(p-1)/m`（§2.2.2）。**注意分母是 m（micro-batch 数），不是 batch size**——`m = B/(b·d)`（论文 §3.1）。

**换算成墙钟**：`(p-1)/m` 是相对 **ideal** 时间的比例，不是 util 的跌幅。一个 iteration 有 `m + p - 1` 个 slot，每卡只忙 `m` 个，所以 **util 看到的是 `m/(m+p-1)`**。m=p=8 时 `(p-1)/m = 87.5%`，但 util 是 `8/15 ≈ 53%`，不是 12.5%。这两个数混淆是 PP 判据最容易犯的错。

**幅度（每张卡）**：0 → 100% → 0。fill 阶段该 rank 有 `p-1-pp_rank` 个 micro-batch 只有前向；drain 阶段同样数量只有反向；中间 1F1B 是满的。代码就是这个公式（[`schedules.py:995`](https://github.com/NVIDIA/Megatron-LM/blob/e62a22495734e9628ea726ddceece0996e634dae/megatron/core/pipeline_parallel/schedules.py#L995)）。**注意：fill 期间 kernel 仍在跑（前向），所以"util=0"只发生在等激活的空窗，不是整个 fill。**

**相位（不同卡之间）**：错开。rank 0 最先开始填、最后排空；rank p-1 相反。所以：

| 统计量 | 会看到什么 |
|---|---|
| 单卡 util 时间序列 | 每 iteration 一个方波低谷 |
| 作业 `util_p99` | 仍然接近 1（总有卡在忙） |
| 作业 `util_p50` | 比 1 低，低多少 ≈ bubble 占比的函数 |
| 作业最小值 | 每轮都会看到 0 |

**与 Odin 的 30 秒采样窗口的交互**：`util_p50/p99` 是**一轮内跨卡的分位数**（[`pkg/insight/insight.go:1125-1132`](../pkg/insight/insight.go#L1125-L1132)），不是单卡时间序列。所以：

- 如果 iteration ≪ 30 s（小模型），bubble 被平均进一次 DCGM 采样，`p50` 只是轻微下移；
- 如果 iteration ≈ 30 s 或更长，**某一轮会整体落在 bubble 里**，那一轮 `p50` 接近 0，下一轮又满——**看起来像作业在"抽风"，其实是采样与周期拍频**。

这条拍频是 `job_idle`（20 轮 = 10 min）在 PP 上不命中的原因，也是 `gpu_straggler`（6 轮）偶尔命中的原因。

**推论（判据）**：

1. **per-round 最小值对 PP 无意义**。
2. `p50` 与 `p99` 的**差**是 bubble 的代理指标；它稳定就说明配置没变，它突然变大才是故障。
3. 真故障的形态是"bubble 从首尾扩散到全程"：`p50` 持续下移且 `step_duration` 上升，而不是"某一轮掉到 0 又回来"。

## 6.3 MoE 的 AllToAll 期间 util 掉多少算正常

**先数次数**：每个 MoE 层、每个方向（前向）**两次** all-to-all——token 一次、routing probs 一次（[`token_dispatcher.py:721`](https://github.com/NVIDIA/Megatron-LM/blob/e62a22495734e9628ea726ddceece0996e634dae/megatron/core/transformer/moe/token_dispatcher.py#L721)、[`:734`](https://github.com/NVIDIA/Megatron-LM/blob/e62a22495734e9628ea726ddceece0996e634dae/megatron/core/transformer/moe/token_dispatcher.py#L734)），反向再两次。所以一个 32 层的 MoE 模型，**每步 128 次 all-to-all**。

**公开的"占多少时间"**：

| 来源 | 数值 | 口径 |
|---|---|---|
| DeepSeek-V3 §3.2.1 | **1:1**（*"an inefficient computation-to-communication ratio of approximately 1:1"*） | 跨节点 EP，未重叠时 |
| Occult (ICML'25) | *"consuming over 40% runtime in large-scale training"* | 大规模训练 |
| EfficientMoE (IEEE TPDS'25) | *"up to 75% of iteration time"* | 静态图训练 |

**所以"掉多少算正常"的答案是：取决于重叠。**

- **不重叠**：util 在 A2A 期间掉到接近 0，跌幅 ≈ 通信占比，即 **40%–50%**（甚至 75%）。这是**设计**，不是故障。
- **重叠**（DualPipe / shared-expert 与 dispatch 重叠）：util **不掉**，掉的是 MFU。Megatron 的代码就是干这个的：*"Make sure the shared experts fc1 is overlapped with dispatch A2A"*（[`token_dispatcher.py:713-714`](https://github.com/NVIDIA/Megatron-LM/blob/e62a22495734e9628ea726ddceece0996e634dae/megatron/core/transformer/moe/token_dispatcher.py#L713-L714)）。DeepSeek-V3 的 DualPipe 目标是 *"near-zero all-to-all communication overhead"*，代价是保留 SM 给通信（*"conserve the number of SMs dedicated to communication"*）。

**判据**：

1. **不要给 MoE 设 util 绝对阈值。** 40% 的 util 在未重叠的 EP 作业上完全健康。
2. 真故障的形态是**周期性消失**（A2A 时间变长且不再回到基线）或 **`tokens_per_expert` 偏斜**。
3. 一个可用的相对判据：`util` 的低谷**是否与 NIC 峰值同时出现**。同时在 → A2A，正常；低谷时 NIC 也空 → 在等别的东西（锁、CPU、对端），是故障。

---

# 7. Odin 当前判据的对照检查

这一节是本文的目的。**下表把 `pkg/detector` 里每个检测器对到它假设的作业形态，并标出在哪种形态下会误报。**

## 7.1 检测器清单与它假设的形态

| 检测器 | 关键判据（代码位置） | 它隐含假设的形态 |
|---|---|---|
| `job_idle` | 占卡 + peak util < 2% **连续 20 轮** + 无进度 + 无 non-futex wchan + 显存平（[`job_idle.go:113`](../pkg/detector/job_idle.go#L113)、[`job_signals.go:86`](../pkg/detector/job_signals.go#L86)） | 所有占卡作业都**应该**在算，且都有进度信号 |
| `job_waiting` | 无计算 + 同一个 **non-futex** wchan **连续 6 轮** + 无进度（[`job_waiting.go:48`](../pkg/detector/job_waiting.go#L48)） | 阻塞在 futex 之外的等待点 = 被外部挡住 |
| `job_compute_stalled` | 中位 util ≥ 2% + 无进度 **连续 10 轮** + `progressObserved()`（[`job_compute_stalled.go:90`](../pkg/detector/job_compute_stalled.go#L90)、[`:161`](../pkg/detector/job_compute_stalled.go#L161)） | 高 util 却不前进 = 空转 |
| `training_stalled` | `step_duration_ms` 静默 > **10 min**；或 rollout `step_index` 冻结 > 10 min（[`training_stalled.go:138`](../pkg/detector/training_stalled.go#L138)、[`:313`](../pkg/detector/training_stalled.go#L313)） | 健康作业**每 2–5 分钟**有一行 step |
| `log_error_storm` | 同一签名 > **100 次/30 min** + 含 error 词 + 无进度 + **2 轮**（[`log_storm.go:74`](../pkg/detector/log_storm.go#L74)、[`:75`](../pkg/detector/log_storm.go#L75)、[`:101`](../pkg/detector/log_storm.go#L101)） | 重复的错误行 = 故障；重复的非错误行 = 状态 |
| `gpu_straggler` | ≥ **8** 卡、低卡（< 中位数 **60%**）占比 ≥ **25%**、中位 ≥ 2%、**6 轮**；rollout 变化时抑制 6 轮（[`gpu_straggler.go:69`](../pkg/detector/gpu_straggler.go#L69)、[`:73`](../pkg/detector/gpu_straggler.go#L73)、[`:78`](../pkg/detector/gpu_straggler.go#L78)、[`:82`](../pkg/detector/gpu_straggler.go#L82)、[`:88`](../pkg/detector/gpu_straggler.go#L88)） | 卡与卡之间**应该**均匀；不均匀 = 有卡拖后腿 |
| `step_jitter` | 步长 > **3×** 中位数、持续 3 步、窗口 32（[`step_time.go:102`](../pkg/detector/step_time.go#L102)、[`:118`](../pkg/detector/step_time.go#L118)） | 步长方差**只能是几十个百分点** |
| `step_regression` | 步长中位数 > **1.5×** 前段、持续 8（[`step_time.go:132`](../pkg/detector/step_time.go#L132)、[`:145`](../pkg/detector/step_time.go#L145)） | 步长的基线**不随配置变** |
| `train_numerics` | grad > **10×** 中位、loss > **3×** 中位、NaN/Inf、**2 轮**（[`train_numerics.go:79`](../pkg/detector/train_numerics.go#L79)、[`:90`](../pkg/detector/train_numerics.go#L90)、[`:106`](../pkg/detector/train_numerics.go#L106)） | loss 单调下降、grad 平稳 |
| `rl_divergence` | KL 6σ + 5 个中位数，绝对地板 **0.05**（[`rl_health.go:149`](../pkg/detector/rl_health.go#L149)、[`:189`](../pkg/detector/rl_health.go#L189)） | KL 在 1e-2 量级（实测 1e-6） |
| `rl_reward_saturation` | `all_right ≥ 0.95` 连续 5 点（[`rl_health.go:243`](../pkg/detector/rl_health.go#L243)） | 有 `rl.all_right` 的 RL |
| `rl_phase_imbalance` | gen 占比 1.4× 基线 + gen 自身 1.25×（[`rl_health.go:292`](../pkg/detector/rl_health.go#L292)） | 有 `perf.gen_s` / `perf.update_actor_s` 的**同步** RL |
| `rl_seq_imbalance` | 实际/均衡比 ≥ 2.0 且实际比 ≥ 3.0（[`rl_health.go:324`](../pkg/detector/rl_health.go#L324)、[`:331`](../pkg/detector/rl_health.go#L331)） | 有 `seq.*` 的 RL |
| `ckpt_stalled` | checkpoint 停滞 2 轮或年龄 > 4h（[`ckpt_stalled.go:59`](../pkg/detector/ckpt_stalled.go#L59)、[`:63`](../pkg/detector/ckpt_stalled.go#L63)） | 作业**会**写 checkpoint |
| `gpu_memory_pressure` | 显存 ≥ 90%、**6 轮连续上升**、起点 ≥ 80%（[`gpu_memory_pressure.go:74`](../pkg/detector/gpu_memory_pressure.go#L74)、[`:79`](../pkg/detector/gpu_memory_pressure.go#L79)、[`:87`](../pkg/detector/gpu_memory_pressure.go#L87)） | 显存上升 = 泄漏/压力 |
| `gpu_throttle` | 时钟比 < 0.80 且 util ≥ 0.20、≥ 2 卡、6 轮（[`gpu_throttle.go:93`](../pkg/detector/gpu_throttle.go#L93)、[`:100`](../pkg/detector/gpu_throttle.go#L100)、[`:107`](../pkg/detector/gpu_throttle.go#L107)） | 卡应该跑满频 |
| `gpu_unattributed` | 显存在用但 pod 没申请卡（[`gpu_unattributed.go:184`](../pkg/detector/gpu_unattributed.go#L184)） | 卡的使用者一定在 k8s 里 |
| `rank_integrity` | 看见的 rank 数 ≠ 期望，2 轮（[`rank_integrity.go:118`](../pkg/detector/rank_integrity.go#L118)） | 进程按 torchrun rank 编号 |
| `throughput_monitor` | 端口吞吐 < 同 device 组中位数的 **50%**（[`throughput_monitor.go:161`](../pkg/detector/throughput_monitor.go#L161)） | 同作业内各端口流量**可比** |
| `peer_deviation` / `peer_group` / `peer_graph` | 与 ≥ 3 个 peer 比（[`peer_deviation.go:146`](../pkg/detector/peer_deviation.go#L146)） | 同构 peer |
| `net_fabric` | fabric 告警 ≥ 3、2 轮（[`net_fabric.go:18`](../pkg/detector/net_fabric.go#L18)） | 与作业形态无关 |
| `hw_fault` / `hw_degradation` / `ecc_burst` / `kernel_anomaly` / `kernel_cdf` | 硬件/内核计数 | 与作业形态无关 |
| `job_unschedulable` / `job_startup_failed` / `job_failed` / `job_lifecycle` | pod 相位、退出码 | 与作业形态无关 |

## 7.2 已证明会在特定形态下误报的判据

按"证据强度 × 影响面"排序。**每一条都能指出是哪一行代码假设了哪种形态。**

### ① `job_idle`：对"没有 step 的 GPU 作业"必然误报

代码自己承认了这一点：

> "Some jobs never produce a step fact ... For those, 'no progress' is the honest observation ... **They are exactly the population the view has been calling idle for hours, so they are reported**" — [`job_idle.go:83-91`](../pkg/detector/job_idle.go#L83-L91)

也就是说：**扩散训练、纯推理服务、批量推理、评测、数据预处理**——只要占着卡、util < 2%、没有 step 事实、显存平，20 轮（10 分钟）后一律报 `job_idle`。

**依据**：判据的四个合取项（[`job_idle.go:48-57`](../pkg/detector/job_idle.go#L48-L57)）里没有一项问"这个作业是否**应该**有 step"。唯一的两个豁免是 `rollout_sample`（只对 RL 有意义）与 non-futex wchan（只对阻塞有意义）。

**修法方向**：先分类。有 CUDA 上下文但**没有 step 解析结果**的作业，`activity=idle` 是**观测**，`health` 必须是 `unknown`，不能升级成 `job_idle` 事故。

### ② `job_idle`：异步 RL 的 rollout 事实不在同一个 sid 上时误报

`progressBaseline.observe` 只读**本作业**的 `jobSignal`（[`job_signals.go:913-975`](../pkg/detector/job_signals.go#L913-L975)）。异步 RL 的 `total_generated_samples` 是 **rollouter 进程**打的日志；如果 rollouter 在另一批 pod/节点上，而那批节点没有 agent（本集群 118/131 节点没有 agent，[`docs/IMPLEMENTATION.md`](IMPLEMENTATION.md) §9），trainer 侧就**收不到任何进度事实**。

此时 trainer 的卡：util p50 ≈ 0.006%（实测）、无 step、显存平 → **20 轮后 `job_idle` 命中**。而这是健康流水线。

**依据**：事实按 sid 归集，不按"这个作业的另一个进程"归集；跨节点无 agent 时 rollouter 的事实根本进不来。

### ③ `job_waiting`：队列等待从 futex 变成 `ep_poll` 就误报

`job_waiting` 明确**排除** futex（[`job_waiting.go:25-33`](../pkg/detector/job_waiting.go#L25-L33)：*"futex is where an idle thread pool sleeps ... Reporting it would page on every job whose pool is between batches"*）。本集群实测异步 trainer 的 16/16 rank 在 `futex_wait_queue`（[`docs/IMPLEMENTATION.md:342`](IMPLEMENTATION.md)），所以今天不误报。

**但这是实现细节，不是设计保证**：verl 的 `get_sample` 等的是 `asyncio.Condition`（[`message_queue.py:92-94`](https://github.com/verl-project/verl-recipe/blob/d0c3723980b98543b00d0e9feb4c0379dbcf808e/fully_async_policy/message_queue.py#L92-L94)），换成 socket/pipe 实现（Ray 的 object store、TCP 消息队列）就会停在 `ep_poll` / `poll` / `tcp_recvmsg`——**这三个都是 non-futex**，6 轮（3 分钟）后 `job_waiting` 命中一个健康的 trainer。

**依据**：判据的豁免名单是"futex 之外的一切"，而不是"设计上会等的点"。

### ④ `gpu_straggler`：PP 在 m ≈ p 时必然误报

bubble = `(p-1)/m`（相对 ideal 时间）。p=8、m=8 时是 **87.5%**；换算成墙钟，一次 iteration 有 `m+p-1 = 15` 个 slot，只有 8 个在算 → **约 47% 的墙钟是空的**。空窗在 stage 间错开，所以任一时刻大约有 `(p-1)/2 ≈ 3.5` 张卡 util=0、其余接近 100% —— 中位数仍是满的，**低卡占比 ≈ 44%**。`gpu_straggler` 要的是"低于本作业中位数 60% 的卡 ≥ 25%，连续 6 轮"。

**这个条件在 PP 上不是故障信号，是 (p-1)/m 的直接后果**：fill/drain 期间部分 stage 的 util 是 0，另外一些是满的，低卡占比轻松超过 25%。唯一挡住它的是"中位数 ≥ 2%"（[`gpu_straggler.go:171`](../pkg/detector/gpu_straggler.go#L171)）——而 bubble 大的作业中位数确实可能掉到 2% 以下，于是**沉默**。也就是说：**要么误报，要么沉默，没有正确答案**。

**依据**：`(p-1)/m` 公式 + `gpu_straggler` 没有 stage/PP 组的概念。

### ⑤ `gpu_straggler`：MoE 专家不均衡被判成"卡拖后腿"

EP 的负载由路由决定。公开测量里 70% 的 token 落到 2 个专家（[EfficientMoE](https://ieeexplore.ieee.org/document/10876795)）。接收热专家的 rank 的 A2A 与 GEMM 都更长，它的**邻居卡在等它** → 低卡占比上升。

这是**模型/数据分布问题**，不是卡的问题。`gpu_straggler` 的措辞（"哪张卡拖后腿"）会把人引到错误的方向。

**依据**：所有卡在 all-to-all 上同步；热点是 token 分布，不是硬件。

### ⑥ `step_jitter`：同步 RL 的长尾生成、VLM 的变分辨率、LoRA 的短步

`jitterRatio = 3.0`，窗口 32 步。这个阈值的前提写在注释里：*"Healthy DDP step times are tight: scheduling and collective variance move them by tens of percent, not by multiples"*（[`step_time.go:94`](../pkg/detector/step_time.go#L94)）——**它说的是 DDP**。

- 同步 RL 的一步 = gen + update。gen 的长度由**输出长度**决定，长尾是生成任务的固有属性：一个 batch 里混一条 8k token 的输出，gen 时间翻几倍 → **整步 3× 是正常的**。
- VLM 每张图的 token 数不同，也会 3×。
- LoRA/embedding 的步长是几十到几百毫秒，调度噪声就能到 3×（`jitterMinDeltaMS=1.0` 只挡 1ms 的绝对抖动）。

**依据**：阈值来自 DDP 的步长方差，被套到了生成长度可变的作业上。

### ⑦ `training_stalled`：任何"单步 > 10 分钟"的作业

`stallAfter = 10 * time.Minute`，注释给的依据是实测节奏 *"one trainer line every 2-5 minutes"*（[`training_stalled.go:130-137`](../pkg/detector/training_stalled.go#L130-L137)）。

**这条依据只对一个作业成立。** 会让单步超过 10 分钟的形态：

- **长上下文预训练**：attention 项 ∝ s²，序列翻 4 倍，step 时间可能翻 10 倍以上。**推断，未验证**：没有公开的"128k 单步墙钟"数字，依据是 6ND 之外还有 s² 项（CoreWeave 页也明说 6ND 忽略 attention）。
- **长 CoT 的同步 RL 生成阶段**：一轮 gen 要等最慢的那条轨迹。
- **超大模型的 PP + 小 m**：`(p-1)/m` 大，单步长。

这些作业会被报 `training_stalled`（critical），而它们只是**慢**。

**依据**：固定 10 分钟的阈值把"日志节奏"当成了"作业属性"。

### ⑧ `job_compute_stalled`：同步 RL 的生成阶段（高 util + step 不动），在长 CoT 下命中

判据是"中位 util ≥ 2% + 无进度连续 10 轮"。同步 RL 在 gen 阶段：推理引擎**就在同一批卡上**跑，util 高；`step_index` 不动（要等整轮 gen 完）；`step_duration_ms` 也没有（一步没完成）。**10 轮 = 5 分钟**。

本集群实测 gen 是 16.9–21.8 s（[`docs/CALIBRATION.md:21`](CALIBRATION.md)），**远小于 5 分钟，所以今天不误报**。但长 CoT（32k 输出、单条几分钟）叠加长尾，一轮 gen 超过 5 分钟完全可能。

**依据**：该判据无法区分"在生成"与"在空转"，只看 util 与进度。

### ⑨ `gpu_memory_pressure`：推理服务启动时的正常预占

vLLM 的 `gpu_memory_utilization` 默认会吃到 **0.92–1.0**（[vLLM 文档](https://docs.vllm.ai/en/latest/configuration/engine_args.html)）。启动时显存从 0 爬到 92%，**6 轮连续上升**且越过 90% 线 → `gpu_memory_pressure` 命中。

这条**只误报一次**（启动期），之后持平就不再命中。但它会稳定地在每个新起的服务上产生一条事故，而且**每个作业都会有一次**。

**依据**：规则把"预分配到目标水位"读成了"压力"。

### ⑩ `log_error_storm`：残余误报是"状态行里带 error 词"

已经修过的部分：签名必须含 `error/exception/traceback/failed/failure/panic/fatal/abort` 之一（[`log_storm.go:101-110`](../pkg/detector/log_storm.go#L101-L110)），所以 `[Statistics]` 块不再命中——这一点在 [`docs/IMPLEMENTATION.md`](IMPLEMENTATION.md) 第 13 条有实测记录。

**残余风险**：匹配是**子串**，不是词边界，代码注释也承认了（*"a status line that happens to contain one of these tokens still qualifies"*，[`log_storm.go:97-100`](../pkg/detector/log_storm.go#L97-L100)）。周期状态行里带这些子串的键很常见：

- `error_rate: 0.0`
- `count/error_samples: 0`
- `actor/kl_error: 0`
- `failed_requests: 0`

一个**零错误**的状态行，只要每 30 分钟打 100 次以上，就会变成一个 `log_error_storm`。

**依据**：`looksLikeAnError` 是子串匹配，且不区分"值"与"键"。

### ⑪ `throughput_monitor`：并行度决定的流量不对称

判据是"端口吞吐 < 同 device 组中位数的 50%"。它按**作业**分桶（[`throughput_monitor.go:64-95`](../pkg/detector/throughput_monitor.go#L64-L95)），但没有按**通信图**分桶。

- PP 的 P2P 只走相邻 stage 的链路 → 部分端口天然低。
- EP 的 all-to-all 只走部分 rail → 部分端口天然低。
- TP 限制在单机内 → 跨节点端口天然低。

这些端口的流量**不是 0**（所以不会被"nonzero"守卫挡掉），只是比别的端口低一半以上。

**依据**：同作业 ≠ 同通信模式。

### ⑫ `rank_integrity`：推理/评测进程没有 torch rank

规则是"看见的 rank 数 ≠ 期望的 world size"。推理服务与评测作业的进程不是 torchrun 拉起来的，没有 `RANK` 环境变量；如果 agent 从命令行/环境里认出了进程但编号对不上，就会报 rank gap。

**依据**：rank 的概念只对 `torch.distributed` 作业成立。

### ⑬ `trainer_batch` 事实已经产出，但**没有任何检测器读它**

最近一次提交（`4606a13` / `2f4087f`）为了异步 RL 新增了 `trainer_batch` 事实：常量在 [`pkg/logtail/event.go:80`](../pkg/logtail/event.go#L80)，构造在 [`event.go:277-286`](../pkg/logtail/event.go#L277-L286)，agent 侧在 [`cmd/odin-agent/logtailfact.go:498`](../cmd/odin-agent/logtailfact.go#L498) 发布。

但 `jobSignal` 只有 `stepIndex` / `hasStepDur` / `hasRollout` 三个进度字段（[`job_signals.go:136-152`](../pkg/detector/job_signals.go#L136-L152)），`progressBaseline` 的进度种类也只有三个（[`job_signals.go:858-863`](../pkg/detector/job_signals.go#L858-L863)）。

**后果**：一个只打 batch 行、不打 `[RolloutServerStatus]` 也不打 `total_generated_samples` 的异步 trainer，在检测器眼里**没有任何进度事实**。它会走 `job_idle` 的"无 step 就报"路径，或者被 `training_stalled` 的规则二直接跳过（规则二要 `everRollout && hasStepIndex`，[`training_stalled.go:468-470`](../pkg/detector/training_stalled.go#L468-L470)）。

**依据**：解析层已经能读出"完成了一个 batch"，判决层还没用它。

### ⑭ `rl_*` 系列：不是误报，是**盲区**

`rl_divergence` / `rl_reward_saturation` / `rl_phase_imbalance` / `rl_seq_imbalance` 只认 verl 的指标名（`rl.ppo_kl`、`perf.gen_s`、`seq.*`）。对**任何非 verl 的 RL**（TRL、OpenRLHF、自研），它们**全部沉默**。

沉默被 `health=ok` 吃掉，就是"没证据 = 健康"。这是比误报更危险的一类错误。

**依据**：`rlMetricNames` 是白名单（[`rl_health.go:1090`](../pkg/detector/rl_health.go#L1090)）。

### ⑮ `activity` 本身：`util p99 ≥ 2%` 对三类作业是错的

`activity` 的默认判据是"p99 ≥ 2% → computing"（[`docs/METRICS.md:90-96`](METRICS.md)、[`pkg/insight/insight.go:1569`](../pkg/insight/insight.go#L1569)）。

| 形态 | 实际在做什么 | 会被判成 | 对不对 |
|---|---|---|---|
| 推理服务无流量 | 等请求 | `idle` | **错**。这是 `waiting`，且健康 |
| 数据预处理占卡 | 跑 CPU | `idle` | 观测对，语义错（不是 GPU 作业） |
| 异步 RL trainer | 等队列 | `idle` | 已有 `rollout_sample` 豁免；**事实没到就还是错** |
| LoRA/embedding 小作业 | 在训练 | `idle`（util < 2%） | **错** |

## 7.3 Odin 现在完全无法判断的作业类型

以下类型**没有一条判据能给出正确答案**，正确输出是 `activity=unknown` / `health=unknown`，而不是 `ok`：

| 类型 | 为什么无法判断 | 缺什么事实 |
|---|---|---|
| 纯推理服务（§5.1） | 无 step；util 随流量；显存按配置预占 | 请求数、队列长度、TTFT |
| 批量推理 / 拒绝采样（§3.7、§5.2） | 无 step；只有"生成了多少条" | 生成条数计数 |
| 数据预处理（§5.3） | 没有 CUDA 上下文 | "这个 pod 有没有 GPU 工作" |
| 评测（§5.4） | 无 step；样本计数不在标准日志里 | 已完成样本数 |
| 扩散（§4.5） | 没有 parser 认它的 step 行 | 一个通用 step 格式或用户约定 |
| Embedding / reranker（§4.3） | util 天生低；step 短到被噪声淹没 | MFU 或 tensor-pipe 活跃度 |
| 蒸馏的 teacher pod（§2.7） | 只有前向、没有 step | 前向计数 |
| 任意"日志格式未被解析"的作业 | 有 step 但 Odin 看不见（[`FRAMEWORK_FORMATS.md`](FRAMEWORK_FORMATS.md) §2：FSDP/ColossalAI/Paddle 无标准格式） | 用户的 `step=N loss=X` 约定 |

**这条比误报更值得写进设计**：Odin 现在把"没测到"和"没问题"分开（`null` vs `0`，[`docs/METRICS.md:285-291`](METRICS.md)），但**只在字段层分开了，没在判决层分开**——`health=ok` 在"有证人但没判据"时也会给出。

---

# 8. 结论表

## 8.1 按作业类型

| 作业类型 | `activity` 应该看什么 | `health` 应该看什么 | 现有判据的误报风险 |
|---|---|---|---|
| 同步 DP 预训练 | util p99（有效） | step 推进 + step time + MFU | 低。`gpu_straggler` 在"全体一起掉"时沉默（形态相反） |
| TP + DP | util **按 TP 组**聚合 | step time + NIC | 中。`gpu_straggler` 无 TP 组概念 |
| PP + TP + DP | util p99（不是 min） | step time；bubble 比例是否符合 `(p-1)/m` | **高**。`gpu_straggler`、`job_idle`（m≈p 时） |
| MoE / EP | util p99 | step time + `tokens_per_expert` 偏斜 + A2A 窗口 NIC | **高**。util 跌 40%–75% 是设计；`gpu_straggler` 会把不均衡当硬件 |
| 长上下文（SP/CP） | util p99 | step time（**带 seqlen 基线**）+ 显存 | **高**。`training_stalled`（10 min）、`step_regression`（seqlen 变更） |
| 继续预训练 | 同预训练 | 同预训练；step 从 N 开始 | 中。`train_numerics` 在数据切换点 |
| 蒸馏（student） | util p99 | step 推进 | 低 |
| 蒸馏（teacher pod） | **前向计数** | 前向计数 | **高**。会被判 `job_idle` |
| SFT 全参 | util p99 | step time + io | 低 |
| LoRA / QLoRA | util p99（通常满格） | step time；**MFU/tensor pipe** | 中。`step_jitter`（短步） |
| DPO / KTO / ORPO / SimPO | util p99 | step 推进 + 显存（ref model） | 低。`rl_*` 沉默 → 会被 `ok` 吃掉 |
| Reward model | util p99 | step 推进 | 低 |
| 同步 RL（PPO/GRPO） | 阶段化：gen 看 `rollout_sample`，train 看 util | step time 分解 + gen 占比 + KL | **高**。`step_jitter`（长尾）、`job_compute_stalled`（长 gen）、`training_stalled`（长 gen） |
| 异步 RL | **`rollout_sample` 增长** | **队列深度 + staleness + `dropped_stale_samples`** | **高**。`job_idle`（事实没到）、`job_waiting`（等待点变为 ep_poll） |
| 拒绝采样 / best-of-n | **生成条数** | 生成条数 + 吞吐 | **高**。无计数就是 `job_idle` |
| 迭代自蒸馏 | 按 pod 分角色 | 两侧各自的计数 | **高**。同 sid 混两种节奏 |
| VLM | util p99 | step time + 图像解码 CPU | 中。`step_jitter`（变分辨率） |
| VLA | **io + step time**，不是 util | io + step time | **高**。`job_idle` |
| Embedding / reranker | **不能只看 util**（会 < 2%） | step time（短）+ 吞吐 | **高**。`job_idle`、`step_jitter`、`gpu_straggler` 沉默 |
| 语音 | util p99 | step time（很稳） | 低。这是 `step_jitter` 最合适的形态 |
| 扩散 | **无法判断**（无 parser） | 无 | **高**。`job_idle` |
| 纯推理服务 | **请求数**（没有 → `unknown`） | 请求数 / 队列 / TTFT | **高**。`job_idle`、`gpu_memory_pressure`（启动期）、`rank_integrity` |
| 批量推理 | 生成条数 | 生成条数 | **高**。同拒绝采样 |
| 数据预处理 | **CPU/IO**（不是 GPU） | io + 进度 | **高**。`job_idle` 必然命中 |
| 评测 | 样本计数 | 样本计数 | **高**。同批量推理 |

## 8.2 一句话结论

**`util` 只能回答"卡上有没有 kernel"，回答不了"这个作业该不该有 kernel"。** Odin 现在所有以 util 为核心的判据（`job_idle`、`job_compute_stalled`、`activity` 默认分支、`gpu_straggler`）都建立在一个只有 DDP 成立的假设上：**"占着卡就应该在算，在算就应该在推进"**。

对预训练它成立；对本文列出的其余 20 多种形态，它至少有一半不成立。修法不是调阈值，是**先给作业分类，再选判据**。

---

# 9. 来源清单

## 论文 / 官方文档

| 主题 | 来源 |
|---|---|
| DCGM util 语义、MFU 定义、6ND 公式 | [Measure MFU and job performance, CoreWeave Docs](https://docs.coreweave.com/products/sunk/optimize_workloads/measuring-mfu-and-job-performance) |
| DP：allreduce 与 backward 重叠、bucket | [PyTorch DDP 设计说明](https://docs.pytorch.org/docs/2.15/notes/ddp.html) |
| TP/PP/DP 组合、bubble `(p-1)/m`、交错 `/v`、52%/44% peak | [Megatron-LM, arXiv:2104.04473](https://ar5iv.labs.arxiv.org/html/2104.04473) |
| SP：激活显存 5×、MFU 54.2% vs 42.1% | [arXiv:2205.05198](https://ar5iv.labs.arxiv.org/html/2205.05198) |
| PaLM：MFU 46.2% | [arXiv:2204.02311](https://ar5iv.labs.arxiv.org/html/2204.02311) |
| Ring Attention / CP 的重叠 | [arXiv:2310.01889](https://ar5iv.labs.arxiv.org/html/2310.01889) |
| MoE EP 的 1:1 计算通信比、DualPipe、保留通信 SM | [DeepSeek-V3, arXiv:2412.19437](https://ar5iv.labs.arxiv.org/html/2412.19437) |
| MoE A2A 占 40%+ runtime | [Occult, ICML 2025](https://icml.cc/virtual/2025/poster/43659) |
| MoE A2A 占 75% iteration、专家倾斜 70% | [EfficientMoE, IEEE TPDS 2025](https://ieeexplore.ieee.org/document/10876795) |
| LoRA：参数 1/10000、显存 1/3 | [arXiv:2106.09685](https://ar5iv.labs.arxiv.org/html/2106.09685) |
| QLoRA：65B on 48GB | [arXiv:2305.14314](https://ar5iv.labs.arxiv.org/html/2305.14314) |
| DPO：分类损失、无需采样、稳定 | [arXiv:2305.18290](https://ar5iv.labs.arxiv.org/html/2305.18290) |
| ORPO：无 reference model | [arXiv:2403.07691](https://ar5iv.labs.arxiv.org/html/2403.07691) |
| SimPO：无 reference model、更省算力 | [arXiv:2405.14734](https://ar5iv.labs.arxiv.org/html/2405.14734) |
| KTO：只需二元信号 | [arXiv:2402.01306](https://ar5iv.labs.arxiv.org/html/2402.01306) |
| GRPO：省掉 value model | [arXiv:2402.03300](https://ar5iv.labs.arxiv.org/html/2402.03300) |
| RFT：拒绝采样造数据 | [arXiv:2308.01825](https://ar5iv.labs.arxiv.org/html/2308.01825) |
| InstructGPT：RM 的成对 loss | [arXiv:2203.02155](https://ar5iv.labs.arxiv.org/html/2203.02155) |
| KD：teacher-student | [arXiv:1503.02531](https://arxiv.org/abs/1503.02531) |
| vLLM：PagedAttention、KV cache | [arXiv:2309.06180](https://ar5iv.labs.arxiv.org/html/2309.06180) |
| vLLM `gpu_memory_utilization` 默认 0.92/1.0 | [vLLM Engine Arguments](https://docs.vllm.ai/en/latest/configuration/engine_args.html) |
| SBERT：bi-encoder + cosine | [arXiv:1908.10084](https://ar5iv.labs.arxiv.org/html/1908.10084) |
| Whisper：68 万小时、30s log-mel | [arXiv:2212.04356](https://ar5iv.labs.arxiv.org/html/2212.04356) |
| LLaVA：两阶段、投影矩阵 | [arXiv:2304.08485](https://ar5iv.labs.arxiv.org/html/2304.08485) |
| OpenVLA：7B VLA | [arXiv:2406.09246](https://ar5iv.labs.arxiv.org/html/2406.09246) |
| DiT：用 Gflops 衡量 | [arXiv:2212.09748](https://ar5iv.labs.arxiv.org/html/2212.09748) |

## 源码（行号对应下列 commit）

| 仓库 | commit | 文件 |
|---|---|---|
| `verl-project/verl-recipe` | `d0c3723980b98543b00d0e9feb4c0379dbcf808e` | `fully_async_policy/{fully_async_rollouter,fully_async_trainer,message_queue}.py`、`README.md` |
| `NVIDIA/Megatron-LM` | `e62a22495734e9628ea726ddceece0996e634dae` | `megatron/core/pipeline_parallel/schedules.py`、`megatron/core/transformer/moe/token_dispatcher.py`、`tools/preprocess_data.py` |

## 本仓库

- [`docs/CALIBRATION.md`](CALIBRATION.md) — 一个 verl RL 作业的实测区间
- [`docs/IMPLEMENTATION.md`](IMPLEMENTATION.md) — 异步 RL 的 futex 与状态块两条反例
- [`docs/FRAMEWORK_FORMATS.md`](FRAMEWORK_FORMATS.md) — 哪些框架根本没有 step 行
- [`docs/METRICS.md`](METRICS.md) — `activity` / `health` / `null` 的口径

> **未验证声明**：除 §3.6 的异步 RL（本集群有实测）与 §7 的代码引用外，本文所有 util/显存/IO 的**数值区间**都没有在本集群跑过。标了 **推断，未验证** 的段落是按物理与公开设计推的，不是测量。

