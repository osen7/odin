# Odin 架构

本文是唯一有效的架构描述。旧的 Rust 版本文档已删除。

## 0. 硬约束

四条约束是设计前提，不是优化目标。任何方案如果违反其中一条，无论效果多好都不采用。

| 约束 | 含义 | 因此**不做** |
|---|---|---|
| **通用** | 框架无关（PyTorch/TF/JAX/Megatron/DeepSpeed）、硬件无关（NVIDIA/昇腾）、调度无关（K8s/Slurm/裸机） | 不依赖某个框架的内部 API；不假设集群一定是 K8s |
| **零侵入** | 不调用 ptrace、不注入、不改用户进程、不 ioctl、不写设备 | 不用 `LD_PRELOAD`、不用 CUPTI 注入、不用 py-spy、不做 ABFT |
| **零改动** | 用户不改代码、不改启动命令、不装 SDK、不改日志格式 | 不要求 `NCCL_DEBUG` 之类的环境变量；不要求训练脚本加载 hook |
| **低开销** | 常开采集的单核占用按实测记录，不按估计：10s 间隔在一台 3300 进程、68% churn 的 GPU 节点上是 **3.3%**；kernel 级信号必须压缩后才能落盘 | 不常开全量 kernel trace（按 ARGUS 的量级，裸 trace 是 10MB/rank/step） |

低开销这条最初写的是「<1% CPU/节点」，没有测过。49 分钟的实际采样把它纠正为 3.3%（10s 间隔、约 3300 个 PID、68% 的进程在扫描期间退出）；RSS 稳定在 16–18MB，没有增长。单核占用随扫描间隔近似线性变化，所以调间隔比优化扫描更直接。

「不调用 ptrace」和「不需要 CAP_SYS_PTRACE」是两件事，别混。代码里没有一次 ptrace 调用，但读 `/proc/<pid>/environ` 受内核的 ptrace 访问检查管辖——同 uid 或持有 `CAP_SYS_PTRACE` 才能读。训练进程跑在各自 uid 下，实测同一扫描程序 root 读到 4004 个进程、nobody 只读到 4 个。所以 agent 以 root 运行并只加三个能力：

```
BPF + PERFMON     eBPF 加载与 perf_event_open（宿主 unprivileged_bpf_disabled=2）
SYS_PTRACE        读其它 uid 的 /proc/<pid>/environ，不是用来 ptrace
DAC_READ_SEARCH   同上，而且是实测补的：environ 的属主不是 root 时，VFS 在
                  ptrace 检查之前就把读拒了。第一版只有前三个，现场 3442 个
                  进程里 865 个读不到；加上它之后 EACCES 归零
```

容器还要 `appArmorProfile: Unconfined`：containerd 默认的 CRI profile 拒绝读容器外
进程的 environ，而这个权限组合比 privileged 窄得多。

`privileged: false`、`drop: ALL` 后逐个加回、只读根文件系统、禁止提权、`/host` 只读挂载。不扰动任务的约束没有被放松，放松的只是"能读到多少"。

## 1. 分层

```
L0 采集    进程外 + 内核态 + 已有日志（见 §2 矩阵）
L1 发现    时间序列：抖动 vs 阶跃回归                      ← 组件已实现（步源 + 检测器），尚未接线（见 §3）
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
- **迭代时间（L1）：按负载分多条 provider，没有一条能覆盖全部**。
  1. **日志（默认 provider）**：verl 每一步打印 `step:N - training/global_step:N.0 - ...`，这些行已经在 ES 里。`pkg/logsrc.ParseVerlStep` + `pkg/steplog` 把它拼成步时长。生产窗口实测：400 条含该字段的日志，**400 条解析成功、20 个作业产出步序列**。三个真实格式都覆盖了（整数/浮点 global_step、只有 step 没有 global_step、以及**必须排除的** rollout task runner）。Megatron 自己的 `iteration N/ ... elapsed time per iteration` 也已支持（当前集群没有独立 Megatron 作业，未在真实数据上验证）。
  2. **DDP 符号**：`c10d::Reducer::prepare_for_backward` 等三个符号在 libtorch 2.5.1 上是 FUNC/GLOBAL，偏移已解析，`pkg/stepmark` 实现。对 verl 负载不适用。
  3. **集合通信间隔**：**不成立**，理由见 `pkg/nccl/doc.go`（DDP 每 bucket 一次、Megatron 每层两次，且序列规律到无法用统计区分 1 次/step 与 25 次/step）。

  覆盖率必须如实报：没有 provider 认出的作业就是**未覆盖**，不是"没问题"。`steplog.Detect` 就是用来做这件事的——拿一段日志直接问有哪些 provider 认得出，而不是假设。

  当前未覆盖：没有日志约定的框架（自研训练循环）、纯 Megatron 但关掉了 iteration 日志的作业、stripped 构建且无 DDP 锚点的场景。

L1 现在的准确状态是：**信号源和检测器都有了，缺接线**（agent 要产出 `step_duration_ms` 事件，hub 才能喂给 `StepTimeDetector`）。另外检测器的阈值（3× 抖动、1.5× 回归等）**还没有在任何真实步序列上校准过**——现在有真实数据了，这是下一件该做的事。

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

## 5.5 作业身份

事故对象要跨重启收敛，前提是"同一个作业"每次都得到同一个标识。这一步在 K8s
里是免费的（pod 有 UID、平台有 `ky-sid` 标签），在裸起的环境里不是——而"兼容
所有训练任务"意味着必须覆盖后者。

身份按四层解析，**命中即止，且每一层都记录来源**：

| 层 | 判据 | Entity 形式 | 验证状态 |
|---|---|---|---|
| 1. K8s pod | cgroup 里有 `kubepods-…-pod<uid>` | pod 名或 pod UID | 真机验证 |
| 2. 调度器作业号 | `RAY_JOB_ID` / `SLURM_JOB_ID` / `PBS_JOBID` / `LSB_JOBID` | `<kind>:<id>`，如 `ray:02000000` | Ray 真机验证；Slurm/PBS/LSF 按公开约定实现，**未在真实集群验证** |
| 3. 命令行 | `.sh` 入口 > `--runtime` > `.py`（相对路径按 `/proc/<pid>/cwd` 解析） | `host:<uid>:<路径>` | 真机验证 |
| 4. 识别不出 | argv 被改写（如非 Ray 的 `ray::*`）、编译型程序、`python -c` | —— | 计入 `host_unidentified`，**不猜** |

几条由现场数据逼出来的规则：

- **调度器作业号优先于路径**。Ray worker 的 argv 会被 libray 改写成
  `ray::WorkerDict`，路径规则完全失效；而它的环境里有 `RAY_JOB_ID`。宿主作业
  的 rank 甚至不在环境变量里，而在命令行（`--rank 16`），所以两条都要有。
- **Entity 不含 uid**。一个 Ray 作业的 worker 可能跑在不同容器、不同 uid 下，
  把 uid 拼进去会把一个作业拆成多个。
- **每轮按 `(Entity, Rank)` 去重**。现场有 `timeout 4500s python … --rank 16`，
  wrapper 与子进程落到同一 Entity、都报 rank 16；不去重会让"重复 rank"检测器
  把父子关系误报成两个进程抢一个 rank。去重保留 PID 较大者（真正持有 socket 的
  子进程）；跨实体的重复 rank 仍然由检测器抓到。
- **Ray 的 `ffffffff` 是哨兵**，表示"不属于任何作业的 idle worker"，只计数
  （`rank_nojob`）不发 rank 事实。
- **退出 ≠ 读不到**。`/proc/<pid>` 在进程被回收前一直存在，但 mm 已释放，
  `open(environ)` 返回 `ESRCH`。忙碌节点上一次扫描有 68% 的 PID 处于这个状态
  （实测 3508 个里 2378 个），把它们记成 `unreadable` 会让churn看起来像权限
  故障。两个计数器必须分开。

已知未覆盖：Ray 的 dashboard/monitor/autoscaler 没有 `RAY_JOB_ID`，仍以路径实体
产出 rank 0；Slurm 的数组作业（`123[]`）与带簇前缀的 id 会按字符集判非法并丢弃
（宁可没有，不发布可疑 id）。

## 6. 部署形态

同一份 agent，三种装法，不改代码：

- **K8s**：DaemonSet，`hostPID: true`，`privileged: false`，root + `BPF`/`PERFMON`/`SYS_PTRACE`（理由见 §0），只读挂载 `/sys`、`/proc`。
- **Slurm**：systemd 单元，每节点一个，参数与 DaemonSet 一致。
- **裸机**：直接跑二进制，`-sys-root /`。

Hub 只需要 kubeconfig 或 in-cluster 身份；写 Incident 走 API server，不监听端口。
