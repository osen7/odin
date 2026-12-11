# Odin 架构

训练集群的只读诊断系统。它不参与训练，只观察训练，回答两个问题：**这个作业还正常吗**，以及**不正常的话卡在哪**。

---

## 1. 两个进程，一条事实流

```
┌─ 每个节点 ───────────────────────────────────┐
│  odin-agent   DaemonSet, hostPID + hostNetwork │
│  · 每 15s 扫 /proc 与 /sys                     │
│  · 产出「事实」facts                           │
│  · :9101/events 暴露                            │
└──────────────────┬────────────────────────────┘
                   │ HTTP 拉取（hub 拉，agent 不推）
┌──────────────────▼────────────────────────────┐
│  odin-hub     Deployment, 单副本               │
│  · 每 30s 抓全部 agent + K8s API + DCGM        │
│  · facts → 16 个检测器 → 场景                   │
│  · 写 CRD                                       │
└──────────────────┬────────────────────────────┘
                   │
        ┌──────────┴──────────┬──────────────────┐
        ▼                     ▼                  ▼
    Incident              JobInsight         JobRecord
  （出事才有）         （活作业的持续视图） （结束后写一次的档案）
```

**为什么 hub 主动拉、agent 不推**

节点上的 agent 不该知道集群里有谁，也不该持有 hub 的地址。拉取让 agent 保持成一个纯只读的 HTTP 服务，也让收集节奏由 hub 一处决定。agent 侧没有 K8s 客户端（这一步曾把二进制从 46 MB 降到 9 MB）。

---

## 2. 数据来源（全部只读）

| 层 | 来源 | 拿到什么 |
|---|---|---|
| **内核文件系统** | `/proc/<pid>/{environ,cgroup,cmdline,fd,stat}`、`/proc/net/*`、`/sys/class/infiniband/*` | RANK、WORLD_SIZE、CUDA_VISIBLE_DEVICES、pod UID、持有的设备、通信对端、RDMA 端口状态、线程等待通道 |
| **eBPF** | kprobe `vfs_read`/`vfs_write`、`tcp_retransmit_skb` | 进程级 IO 延迟直方图（p50/p99、ops、bytes）、TCP 重传（含 10 秒单秒峰值） |
| **K8s API** | pods、ownerReferences、`nvidia.com/gpu` 申请、Events | 作业类型、调度归属、卡数、失败原因 |
| **本地日志文件** | 进程 fd 指向的文件、run 目录、`/var/log/pods/...` | 步号、步时长、token 数、hydra / driver 配置 |

**本地日志的取舍**：不依赖 Elasticsearch 与 filebeat，直接 tail 进程自己在写的文件。代价是日志行本身没有时钟，事件时间只能取「读到它的那一轮」；收益是换任何集群都能用，因为进程写的文件是 POSIX 的，ES 不是。

**唯一的外部组件是 `dcgm-exporter`**。它是 GPU 集群的底座（和 kubelet 一样），读的是 NVML。自己重写一遍 NVML 采集器会多出 XID/ECC 解码、MIG、驱动版本差异，并且每次 `nvidia-smi` 调用都是一次上下文初始化——实测 150 ms，会和训练进程争驱动锁。因此不重写，不可用时显式降级。

---

## 3. 身份模型（四级降级，最后一级是「不认识」）

```
pod UID
  → 调度器作业号（RAY_JOB_ID / SLURM_JOB_ID / PBS_JOBID / LSB_JOBID）
    → cmdline + cwd（entry.sh / torchrun / *.py）
      → 未识别：只计数，绝不猜
```

**「未识别」是设计的一部分。** 集群里总有一批进程无法归属（DataLoader、临时脚本、用户的调试进程），它们被计数、被报告为未归属，但不会被安到某个作业头上。把 2127 个继承 `CUDA_VISIBLE_DEVICES` 的 pytest 进程当成 GPU 使用者，是这条规则存在的原因。

---

## 4. 事实（facts）

事实是带实体与类型的观测，是系统里唯一的数据形态：

```
rank                 = 17            pod=<uid> node=node-h
gpu_device           = "nvidia3"     （设备由 fd 扫描确认，不是环境变量推断）
user                 = "bob"         （HOME 的 basename，用 uid 核对属主）
wchan_self           = "ep_poll"     （主线程等待点）
config.cp            = 4
config.world_size    = 32
step_index           = 128           （只在变化时发布，时间戳即"最后一次推进"）
step_duration_ms     = 163700
job.framework        = "megatron+sglang+tokenflow+uni-agent+verl"
io_read_lat_us_p99   = 650
tcp_retransmits      = 12
```

**事实必须自带归属**。pod 维度的事实（`config.*`、`step_index`、`job.framework`、`wchan`）在消费侧通过「pod → 作业」的映射归位；这条映射的唯一来源是 k8s-status 发布的 `pod.phase` 事实（entity 是作业，PodName 是 pod）。

> 教训：同一个 bug 出现过三次。`job.framework`、`step_index`、`config.*` 都是 pod 维度发布、作业维度消费，被静默丢弃。修法不是逐个打补丁，而是给消费侧一条按**实体形状**判断的规则（`podScoped()`），这样下一个 pod 维度的事实不会再犯。

---

## 5. 检测器

16 个检测器消费事实，产出场景（Scene）：

| 类别 | 检测器 |
|---|---|
| 硬件 | HWFault、ECCBurst、GPUUnattributed |
| 性能 | ThroughputMonitor、StepTime |
| RL 专项 | RLDivergence、RLRewardSaturation、RLPhaseImbalance、RLSeqImbalance |
| 拓扑 | RankIntegrity、PeerGraph |
| 生命周期 | TrainingStalled、JobUnschedulable、JobStartupFailed、JobFailed |

**判据的几条硬规则**

- **`gpu_memory_unattributed` 不用 DCGM 的 pod 标签判归属**。那个字段为空有两种含义——「真的没有 pod」和「exporter 没解析出来」——单看它区分不了。改用不等式：`该节点 pod 申请的 GPU 数 < 实际在用的卡数` 才算调度器看不见。equal 关系在「先申请后使用」的正常状态下会误报。
- **`rank_integrity` 按作业分组，不按 pod**。世界大小是作业级数字，拿单 pod 的 rank 数去比它，会让每个 pod 都报「8 of 32」。
- **`training_stalled` 覆盖两个方向**：曾经有步然后停住；以及从第 0 步就没动过（靠 `training_step` 计数器变化）。
- **`GPU 空闲` 不用 `nvidia-smi` 的 util**。util 是「采样窗口内有没有 kernel 在跑」，100% 不代表在算，0% 才说明没 kernel。判「分配了但没干活」用 `SM_ACTIVE == 0 && TENSOR_ACTIVE == 0 && 功耗接近空闲基线`，并且要**连续 3 轮**。

---

## 6. 两种输出

**Incident** —— 出事才有，带证据链、严重度、可恢复状态。

```
gpu_memory_unattributed  critical  node-c
  gpu-0: 121.6 GiB used, pod="" namespace="" (no pod attribution)
```

**JobInsight** —— 活着的作业一个对象，每轮更新。作业结束后删除，最后一份观察写成
**JobRecord**（写一次、无 status、保留 24h）。`kubectl get jobinsights` 因此天然只有活作业，
历史要显式 `kubectl get jobrecords`。

```
NAME                      STACK                                            INTENT        RANKS   STEP   WALL   CARDS  GPU           STUCK         ACTIVITY   HEALTH
job-1237                  verl(orch) sglang(rollout) megatron(train) ...    rl-posttrain  32/32   ?/?    -      32     1.00/1.00/0   pipe_read×32  unknown    unknown
```

这一行的两个结论是正交的：`ACTIVITY` 是「它在做什么」（`computing` / `waiting` / `idle` /
`ended` / `unknown`），`HEALTH` 是「有没有问题」（`ok` / `degraded` / `failed` / `unknown`）。
旧模型把它们压进一个 `STATE`，于是 `degraded` 成了垃圾桶，而「在算但不前进」没有词可用。
`ACTIVITY` 只允许读全集群可见的信号（DCGM、K8s API），否则同一个作业在有无 agent 的节点上
会得到两个答案；`HEALTH` 可以读 agent 的发现，具体原因在 `status.reasons`。

`STACK` 按层排列（agent → 编排 → rollout → kv → 训练），而不是一串字母序名字：一个编排器加它的可插拔后端，读的人不需要先懂生态。

`INTENT` 是从技术栈推断的**推断结果**：`agentic-rl` / `rl-posttrain` / `pretrain-sft` / `inference`，栈里看不出来就是空。

---

## 7. 设计原则

**① 零侵入**
不 ptrace、不 LD_PRELOAD、不改用户代码、不改镜像、不要求重启。只有只读。

**② 每层有界**
每轮最多 64 进程 × 32 线程、每作业 8 个日志源、每轮 4 MiB、IO 直方图 16 桶。诊断功能不能自己变成负担。

**③ 缺失必须显式**
`-`、`unknown`、notes 写清楚缺什么。**把「看不见」显示成「健康」是这个系统最坏的失败方式**，比报错严重得多。

**④ 只用证据，不猜**
框架来自 `PYTHONPATH`、`/proc/<pid>/maps`、配置的 `model_engine`；作业类型来自 `ownerReferences`；拿不到就是 `unknown`。按名字猜（sid 里含 "verl"、pod 名解析作业名）在这套集群上已经错过两次。

**⑤ 可移植**
不依赖 VM / Thanos / ES。历史放在 CRD 里（etcd），诊断窗口是分钟级，不是周级。

---

## 8. 已印证的案例

| 案例 | 结论 |
|---|---|
| 126 调度失败 | SSH 起的 eval 作业占 92 GB/卡，调度器完全看不见 |
| 114 | 用户用 SSH 跑 Megatron，8 卡 92 GB，`user.slice` |
| alice | 卡在第 0 步 88 分钟、32 卡空转，根因 `WebSocket connection closed unexpectedly` |
| rank_integrity 误报 | 单 pod 的 8 个 rank 比作业的 32 个，每作业 4 条 critical |

---


## 9. 诊断链：一条事实要经过五道关

分层不是代码结构，是**你看一个作业时眼睛走的顺序**。每一关的产出是下一关的唯一输入，所以任何一关断掉，下游只能显示「看不见」。

| 关 | 做什么 | 输入 | 产出 | 断了会怎样 |
|---|---|---|---|---|
| **① 观测** | 从节点和集群读出事实 | `/proc`、`/sys`、eBPF、K8s API、本地日志 | `rank=17`、`io_read_lat_us_p99=650` | 没有事实，后面全空 |
| **② 归属** | 把事实绑到作业和 rank | pod UID、`RANK`、cgroup、cmdline | 「这条事实属于 `job-1234` 的 rank 3」 | 归不上的计入 `unattributed`，作业视图里那一格是 `-` |
| **③ 快照** | 按作业聚合 | 已归属的事实 | `UTIL 0.92/0.98`、`STEP 9`、`STUCK pipe_read×16` | 缺列就判不了，状态只能 `unknown` |
| **④ 判定** | 阈值 + 跨轮确认 | 快照 | 场景：`job_idle`、`job_compute_stalled`、`net_fabric` | 没有消费方的指标等于白采 |
| **⑤ 事故** | 稳定对象 + 证据链 | 场景 | `Incident`：名字由 `(场景, 主体)` 决定，复发复用并累加 `occurrences` | 每次复发开新对象，列表失去意义 |

### 一条真实链路

```text
① 观测   节点上的 rank 进程稳定在 pipe_read，IO p99 = 650µs
② 归属   cgroup 的 pod UID → 作业；RANK → 第几号
         → 「16 个 rank 卡在管道读，属于同一个作业」
③ 快照   UTIL 0.92/0.98（在算）、STEP 9（11 分 45 秒未动）、STUCK pipe_read×16
④ 判定   在算(p99 ≥ 2%) 且 连续 10 轮无推进  → job_compute_stalled
⑤ 事故   对象 odin-job-compute-stalled-<hash>，连续 2 轮确认后创建
```

读出来的一句话：**在算，但流水线堵住了**——不是 GPU 慢，不是数值炸，也不是网络。

### 断在哪一关，就查哪一关

| 现象 | 断在 | 先看什么 |
|---|---|---|
| 整列都是 `-` | ① | 这个节点有没有 agent、`tail_sources` 是多少 |
| IO/TCP 没进任何作业 | ② | `unattributed` 的**分类**（系统进程 / 已退出 / pod 内无 rank） |
| 有数据但 `ACTIVITY=unknown` | ③ | `coverage.witnesses` 是否为空、`Progressing` 的 reason |
| 采到了却从不报警 | ④ | 规则是否注册、阈值是否永远够不到 |
| 每次复发都是新对象 | ⑤ | 对象名是否由 `(场景, 主体)` 决定 |

## 10. 已知缺口

| 缺口 | 影响 |
|---|---|
| 大部分节点没有部署 agent | rank、设备、日志、IO、网络只在装了 agent 的节点上可见 |
| 步数据依赖日志格式 | 目前认 verl trainer 行、Megatron `iteration N/M`、rollout `training_step` |
| `dcgm-exporter` 不可用 | GPU 列全空并降级为 unknown |
| 事件真实性核验、自动处置 | 未实现 |

---

## 11. 三个必须记住的坑

1. **实体维度不一致会静默丢数据**：发布方在 pod 上、消费方在作业上，双方都不报错，结果是「功能都在、线上全空」。
2. **按命名规范猜身份**：`job-1234-rc-workers-worker-62j2x-1-rcq9b` 这类带生成后缀的名字解析不出来，退化成「每 pod 一个作业」。
3. **序列化边界吃语义**：`pkg/event` 的兼容升级把文本字段重写成枚举，`Text` 直接丢弃——单测过，因为单测不过 wire。真机 payload 才暴露。
