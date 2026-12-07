# Odin 架构

本文是唯一有效的架构描述。旧的 Rust 版本文档已删除。

## 0. 硬约束

四条约束是设计前提，不是优化目标。任何方案如果违反其中一条，无论效果多好都不采用。

| 约束 | 含义 | 因此**不做** |
|---|---|---|
| **通用** | 框架无关（PyTorch/TF/JAX/Megatron/DeepSpeed）、硬件无关（NVIDIA/昇腾）、调度无关（K8s/Slurm/裸机） | 不依赖某个框架的内部 API；不假设集群一定是 K8s |
| **零侵入** | 不 ptrace、不注入、不改用户进程、不 ioctl、不写设备 | 不用 `LD_PRELOAD`、不用 CUPTI 注入、不用 py-spy、不做 ABFT |
| **零改动** | 用户不改代码、不改启动命令、不装 SDK、不改日志格式 | 不要求 `NCCL_DEBUG` 之类的环境变量；不要求训练脚本加载 hook |
| **低开销** | 常开采集 <1% CPU/节点；kernel 级信号必须压缩后才能落盘 | 不常开全量 kernel trace（按 ARGUS 的量级，裸 trace 是 10MB/rank/step） |

现有 agent 已经按这套写：`cmd/odin-agent/main.go:19` 明确「no ioctl, no ptrace, no device reset, no write path」，DaemonSet 里 `privileged: false`、非 root、只要 `hostPID`。这条线不能破。

## 1. 分层

```
L0 采集    进程外 + 内核态 + 已有日志（见 §2 矩阵）
L1 发现    时间序列：抖动 vs 阶跃回归                      ← 未实现，且来源未定（见 §3）
L2 归因    并行组路由 + peer 比较；CDF + W1 距离             ← 已实现
L3 验证    候选集内主动测试/重放，把"可疑"变成"确认"          ← 未实现
L4 事故    Scene{ID,Subject} → Key → 跨时间收敛成一个对象     ← 已实现
L5 处置    S1..S4 分级 + 成本模型 + 动作结果回写              ← 未实现
```

L2/L4 有实现，L1/L3/L5 是空的。每层的论文依据见 [papers/README.md](papers/README.md)。

## 2. 数据源矩阵

「侵入」一列是相对 §0 的判断：**合规** = 进程外只读；**不合规** = 需要改动或附着到用户进程。

| 源 | 采什么 | 侵入 | 开销 | 依赖 | 状态 |
|---|---|---|---|---|---|
| `dcgm.go` | GPU 遥测：XID、ECC、温度、时钟、显存 | 合规 | 低 | NVIDIA dcgm-exporter | 已实现 |
| `nodeexporter.go` | 主机 CPU/内存/IO/网络 | 合规 | 低 | node-exporter | 已实现 |
| `cadvisor.go` | 容器级资源，把"节点 98% 内存"归到具体 pod | 合规 | 低 | RBAC `nodes/proxy` | 已实现 |
| `agent.go` + `rdma.go` + `proc.go` | RDMA 端口状态与计数（`/sys`）、训练进程状态（`/proc`） | 合规 | 极低 | hostPID | 已实现 |
| `training_log.go` | 容器 stdout 里的 rank/step/loss | 合规 | 中 | 作业有 stdout | **实测零产出**，见 §3 |
| `elasticsearch.go` | 训练日志（按 sid/pod + 时间窗查 ES） | 合规 | 低（有窗口和条数上限） | ES 只读账号 | 客户端已实现，尚未接线 |
| `cupti_kernel*.go` | GPU kernel 级执行时间 | **不合规**（cgo 库必须被加载进训练进程） | 高（全开 5–30%） | CUDA/CUPTI | 未接线，按约束应降级或删除 |
| `pkg/source/ebpf*.go`（`-tags ebpf`） | 内核态调度延迟（`sched_wakeup`→`sched_switch`），按 pid 聚合出 p50/p99/max | 合规 | 内核侧 1/16 采样，用户态固定直方图 | `CAP_BPF`+`CAP_PERFMON`、tracefs | sched 探针已实现并在真机验证（单窗口 390–575 个样本）；默认构建是 stub；块 IO 只有聚合层，无 C 探针；未接进 agent |
| `pkg/uprobe` + `pkg/nccl` | 集合通信：符号定位、entry/exit 配对、10s 窗口的 p50/p99/call_count/interval_p50 | 合规 | 低（每窗口 128 key × 2 直方图 ≈ 225KB） | 符号未被 strip | 机制层已实现（54 个测试）；加载器在 ebpf 分支，尚未接进 agent |
| UFM（IB 交换机） | 交换机侧端口错误、链路事件、fabric 拓扑 | 合规 | 低 | UFM REST 权限 | 待接（§4） |
| RoCE 交换机 | 同上，以太网侧 | — | — | 待定 | 待定 |

eBPF 这部分依赖 `github.com/cilium/ebpf`（Apache-2.0），生成的 `sched_bpfel.o` 与 bindings 一并入库，所以 `go build` 不需要 clang；只有 `go generate` 重新生成时才需要。默认构建（不带 `-tags ebpf`）编译进 stub，`Scrape` 返回空且不报错，`Status()` 给出明确原因——这是为了不让一个可选的采集器把整个 agent 拖崩。

**为什么集合通信必须走 uprobe 而不是 `LD_PRELOAD`**：FALCON 用 preload 挂 NCCL，ARGUS 在框架里打点，两者都违反「零改动」。uprobe 附着在 `ncclAllReduce` 这类导出符号上，不重启、不改代码、不要环境变量；PyTorch/TF/JAX 只要走 NCCL 都能看见。这是零侵入条件下拿到「迭代时间 + 阶段语义」的唯一路径。

## 3. 盲区（明确不承诺）

写在这里，是为了它们不被误当成"已覆盖"。

- **SDC（静默数据损坏）**：零侵入、零改动下无法检测，只能靠应用侧复算或 ABFT。**按计划停放**，等有思路再说。
- **数值发散（loss/NaN）**：进程外只能从日志拿，而日志里也没有。两次实测：
  1. `training_log.go` 头注释（2026-11-02，114 个 GPU pod）：108 个有 stdout，**没有一行匹配训练进度**——Ray 把 actor/driver 输出重定向到容器内文件，stdout 只有 `ray start --block` 的 banner；
  2. 平台 ES（2026-12-08，最近 6 小时、22 个作业、5000 条日志）：`loss` 命中 3 条、`step` 5 条、`iteration` 0 条。日志语料被 RL 的 rollout/trajectory 输出占据，训练曲线不在里面。

  结论：ES 是拿**失败行**（OOM、NCCL timeout、Ray task error）的正确位置，但它给不了迭代时间序列。L1 只能靠 uprobe 的集合通信时序，不能指望日志。
- **RoCE 交换机侧**：待定。
- **跨层因果**：多源同时异常时谁引起谁，现在没有因果边，只有并列证据。
- **迭代时间（L1）的来源本身未定**。三条路都试过或评估过：
  1. 日志——实测拿不到（上面两次测量）；
  2. 集合通信间隔——**不成立**：DDP 每个梯度 bucket 发一次 allreduce（约 25 次/step），Megatron 每层发 allgather + reduce-scatter，梯度累积再乘一次，所以"两次 allreduce 的间隔"是 bucket/层的周期，不是 step 时间；而且这些序列高度规律，单靠间隔的任何统计检验都无法区分"1 次/step"和"25 次/step"，只能把错 25 倍的数字包装成高置信；
  3. per-step 标记——**找到一个可用的**。在 libtorch 2.5.1+cpu 的 `.dynsym` 里，`c10d::Reducer` 的 `prepare_for_backward` / `finalize_backward` / `prepare_for_forward` 都是 `FUNC/GLOBAL`，`pkg/uprobe.ReadSymbols` 能解析出文件偏移（0x6102230 / 0x61028d0 / 0x60f27c0）。`prepare_for_backward` 在 DDP 里每次前向开始调用一次，是天然的 per-step 锚点。

     限制必须写清：只对 DDP 成立（FSDP / Megatron 是另一套 reducer，要单独验证）；开了梯度累积时它是 per-micro-batch，不是 per-optimizer-step；符号是否导出取决于构建，**必须在集群实际镜像的 libtorch 上重验**——不同 torch 版本和 CUDA 构建的可见性可能不同。验证方法是 `nm -D libtorch_cpu.so | grep -E 'prepare_for_backward|finalize_backward'`，本仓库的 `pkg/uprobe.ReadSymbols` 也能直接给出可用的 offset。

  结论：`pkg/nccl` 只产出 `interval_p50`（"这个 rank 每 37ms 发一次集合通信"），这是真实陈述；**不产出 step 时间**，`TestAggregator_DoesNotClaimStepTime` 是防止以后有人偷偷加上的契约测试。L1 现在的准确状态是：**DDP 上有路，其他并行方式上还没路**——不再是"完全不知道怎么做"，但也还不是"能做了"。

## 4. 待接：UFM（IB fabric）

设计草案，等拿到样例数据后定稿：

- **实体**：`ibswitch:<guid>:<port>`，与主机端 RDMA 端口通过 UFM 的拓扑接口关联，这样「交换机端口出错」能落到具体节点和训练作业。
- **事件**：`link.net`（`symbol_error` / `link_downed` / `port_rcv_errors` / `vl15_dropped` 的增量）、`error.net`（链路 down / 降速）、`config.fact`（fabric 拓扑：哪台主机挂在哪个交换机口）。
- **采集**：优先 UFM 的事件流（Kafka/syslog），其次轮询 REST（`/ufmRest/resources/ports`）；一台 UFM 拉整个 fabric，按分钟级轮询开销可接受。
- **凭据**：UFM 的 token 从 Secret 或环境变量注入，不写进仓库，不进日志。
- **待确认**：UFM 版本、REST 是否开放、样例 JSON 的字段名与单位。

## 5. 诊断对象

`Incident` 是 Odin 唯一的输出，也是它相对论文的增量：论文都停在"定位"，没有"一个故障一个对象"。

现状（`api/v1alpha1/incident_types.go`，已实现）：

```go
type Evidence struct {
    Source string // event.source：谁报的（dcgm / node-exporter / agent）
    Kind   string // event.event_type：报了什么（error.hw / link.net）
    Entity string // event.entity_id：关于谁（gpu-3 / node-a）
    TS     uint64 // 毫秒
    Metric string // Kind 不足以区分时的具体量
}

type Coverage struct {
    Used    []string // 由 evidence[].source 去重得到，不会与 evidence 冲突
    Missing []string // 该用但没拿到的源——尚未实现，恒为空
    Blind   []string // 结构上看不见的（SDC、loss）——尚未实现，恒为空
}
```

`Used` 是派生的，不单独维护；`Missing`/`Blind` 没有生产者，**留空而不是猜值**——一个猜出来的覆盖度比没有更坏，因为读的人分不清哪部分是测出来的。补上它们的唯一前提是先有一张"每个检测器应该看哪些源"的表。

存储上限 `MaxEvidence = 32`，与 `deploy/crd-incident.yaml` 的 `maxItems: 32` 必须一致；超限时保留头部（检测器把主要证据排在前面），并在 `spec.detail` 里写明"kept N of M"。这两条已在真集群验证过：字段不会被 API server 静默裁掉，33 条会被拒（`Too many: 33: must have at most 32 items`）。

有了 `Coverage`，结论才能诚实地说：「判它是 ECC，依据 GPU 遥测 + 主机 RDMA；交换机层没接，所以不排除同时存在链路退化。」没有它，全栈数据源只是把不确定性藏起来。

## 6. 部署形态

同一份 agent，三种装法，不改代码：

- **K8s**：DaemonSet，`hostPID: true`，`privileged: false`，非 root，只读挂载 `/sys`、`/proc`。
- **Slurm**：systemd 单元，每节点一个，参数与 DaemonSet 一致。
- **裸机**：直接跑二进制，`-sys-root /`。

Hub 只需要 kubeconfig 或 in-cluster 身份；写 Incident 走 API server，不监听端口。
