# Odin

**零侵入的训练集群观测：只读，不改你的代码、不改镜像、不重启作业。它只回答两个问题——这个作业还正常吗？不正常的话卡在哪？**

每个节点上一个只读 agent 读 `/proc` 与 `/sys`，一个控制面把这些事实、K8s API、DCGM、日志拼成三样东西：**活着的作业每个一行**的 `JobInsight`，**结束后写一条、保留 24 小时**的 `JobRecord`，和**出事才有**的 `Incident`。

它不在观测层和别的系统抢位置，它接在观测之后：把散在几处的观测收敛成**有身份的对象**，跨轮次不重复、不丢，能追到它是从哪一步开始坏的。

---

## 1. 它能给你什么

### ① 活着的作业每个一行：`kubectl get jobinsights`

`JobInsight` 只在作业活着的时候存在：每轮重写，作业一结束就换成一条 `JobRecord` 并删掉。
所以默认的 `kubectl get jobinsights` **天然只有活作业**，不需要 `--field-selector`、也不需要
自己按状态过滤——kubectl 两样都不做，这个设计就不指望它做。

默认九列：谁的作业、整不整齐、动没动。

```console
$ kubectl -n training-pool get jobinsights
NAME                       USER      ACTIVITY    HEALTH     RANKS    GPUS   UTIL        LOW   STEP   AGE
job-1234                   alice     computing   degraded   32/32*   32     0.79/1.00   8     1/?    14h
job-1236                   bob       computing   ok         32/32    32     1.00/1.00   0     ?/?    3h18m
```

这一行为什么长这样：

- `RANKS 32/32*` —— 32 个 rank 都看到了；`*` 表示分母不是配置里的 `world_size`，而是**这个作业实际持有的卡数**——配置没读到时，不假装读到。
- `UTIL 0.79/1.00` —— 全作业卡的 p50/p99，不是平均值。`LOW 8` 是低于本作业中位数 60% 的卡有几张。「有没有在算」和「算得均不均」是两件事，两列分开回答。
- `STEP 1/?` —— 第 1 步；`?` 是「总步数不知道」，不是 0。
- `ACTIVITY computing` / `HEALTH degraded` —— 两个正交维度：「它在做什么」和「有没有问题」。
  `degraded` 不是「我坏了」，而是「有证据说它坏了」，具体原因在 `status.reasons` 和 describe 里。
  一个作业可以同时是 `computing` 和 `degraded`（在算但 stalled），旧模型用一个 `STATE` 说不出这句话。
- 空列 —— 空的是从来没测到，不是 0。
- 这里**没有 ended 行**。作业结束后它的 `JobInsight` 被删除，最后一份真实观察写进
  `JobRecord`（见下一节）。这是两个资源而不是一个资源加 `STATE` 列的全部原因：kubectl
  默认既不能过滤也不能排序，混在一起的表只会让跑过的作业永远压在活作业上面。

宽表（`-o wide`）回答「它到底在跑什么、哪里不对」：

```console
$ kubectl -n training-pool get jobinsights job-1234 -o wide
NAME                       USER      ACTIVITY    HEALTH     RANKS    GPUS   UTIL        LOW   STEP   AGE   TYPE     STACK                                       INTENT       WALL   WPS   FETCH           NET   STUCK          PHASE
job-1234                   alice     computing   degraded   32/32*   32     0.79/1.00   8     1/?    14h   RayJob   uni-agent(agent) verl(orch) tokenflow(kv)   agentic-rl   -      -1    ~0.009/0.65ms   -     pipe_read×32   Active
```

`STACK` 按层排、不按字母排：`uni-agent(agent) verl(orch) tokenflow(kv)` 是「一个编排器 + 它上面的 agent 层 + 它下面的 KV 层」，读的人不需要先懂生态。`STUCK pipe_read×32` 是 32 个 rank 的**主线程**都睡在 `pipe_read`——这是「卡在哪」的答案，不是「利用率低」。

`describe` 会把判断过程摊开（Conditions 只有三个）：

```console
$ kubectl -n training-pool describe jobinsight job-1234
Status:
  Conditions:
    Last Transition Time:  2026-12-10T07:30:15Z
    Message:               6 pod(s) on 4 node(s)
    Reason:                Placed
    Status:                True
    Type:                  Scheduled
    Last Transition Time:  2026-12-10T07:37:21Z
    Message:               4 of 4 node(s) report ranks
    Reason:                AgentCovered
    Status:                True
    Type:                  Observed
    Last Transition Time:  2026-12-10T09:40:52Z
    Message:               no progress for 10m9s
    Reason:                Stalled
    Status:                False
    Type:                  Progressing
```

三个 Condition 分别回答：调度器放了吗、有多少节点在给它作证、还在推进吗。注意 `UTIL 0.79` 与 `Progressing=False / no progress for 10m9s` **同时成立**——卡在算，但十分钟没推进一步。这正是「看着健康、其实卡住」的那类故障，也是这个项目存在的理由。

### ② 结束的作业一条：`kubectl get jobrecords`

作业结束后写一条不可变的档案，保留 24 小时（`-job-record-retention`，默认 `24h`）：它是
最后一份真实观察，写一次就冻结，没有 status，也没有第二轮会去改它。

```console
$ kubectl -n training-pool get jobrecords
NAME       SID        USER    TYPE      REASON     CARDS   STEP      DURATION   ENDED
job-1235   job-1235   root    RayJob    succeeded  32      10/10     6h42m      2h
```

- `REASON` 是 `succeeded` / `failed` / `oom-killed` / `preempted` / `deleted` / `unknown`；
  `unknown` 是一等答案——只看到事实消失、没有终态证据时，不把沉默读成成功。
- `STEP` 是结束前的最后一步 / 总步数（`10/10`），`0` 的总步数表示配置没写。
- `DURATION` 是从第一次见到这个作业（JobInsight 的创建时间）到判定结束；
  `ENDED` 是结束多久了（kubectl 的 date 列，和 `AGE` 一个读法）。
- `describe jobrecord <name>` 有完整的 `StartedAt` / `EndedAt` / `FinishReason` /
  `FinishDetail`（证据句）、节点、卡数、rank 覆盖率和关联的 Incident 名。

### ③ 出事才有的对象：`kubectl get incidents`

```console
$ kubectl get incidents -A | head -6
NAMESPACE                            NAME                                    SCENE                     SEVERITY   NODES                 SEEN   TIMES   PHASE      AGE
odin-system                          odin-gpu-memory-unattributed-069ee07a   gpu_memory_unattributed   critical   ["node-a"]            249            New        149m
odin-system                          odin-gpu-memory-unattributed-17c343c5   gpu_memory_unattributed   critical   ["node-b"]            3              Resolved   114m
odin-system                          odin-gpu-memory-unattributed-19e22876   gpu_memory_unattributed   critical   ["node-c"]            245            New        146m
odin-system                          odin-gpu-memory-unattributed-1bdcedcc   gpu_memory_unattributed   critical   ["node-d"]            29     8       New        142m
odin-system                          odin-gpu-memory-unattributed-401c7e7b   gpu_memory_unattributed   critical   ["node-e"]            142    3       New        148m
```

一个**条件**一个对象，不是一次一个。`TIMES` 是它反复回来的次数，`SEEN` 是这一轮之前被看到多少轮，`PHASE` 是 `New`/`Resolved`（这一轮共 101 个对象，上面是前 5 行）。同一时刻还挂着 `net_fabric`、`job_compute_stalled`、`training_stalled`、`log_error_storm`、`rank_integrity` 等场景。所以一个持续的故障是一行带计数，而不是一夜之间堆出五十七行同样的东西（起因见 [docs/IMPLEMENTATION.md](docs/IMPLEMENTATION.md) §8）。

### ④ 同一份视图，给机器：`/api/v1/jobs`

```console
$ curl -s http://<hub>:8080/api/v1/jobs | jq '.jobs[] | select(.sid=="job-1234")'
{
  "schema": "odin/v1",
  "captured_at": "2026-12-10T09:40:52Z",
  "sid": "job-1234",
  "user": "alice",
  "type": "RayJob",
  "state": {"value": "degraded", "reason": "scene"},
  "coverage": {"pods": 6, "nodes": 4, "witnesses": ["dcgm", "host"]},
  "ranks": {"observed": 32, "expected": 32, "expected_source": "cards"},
  "progress": {"step": 1, "step_total": null, "wall_ms": null, "wps": null},
  "io": {"read_lat_p50_us": 9, "read_lat_p99_us": 650},
  "net": {"tcp_retrans": null, "tcp_retrans_peak": null, "fabric_total": 0, "fabric_signals": []},
  "incidents": ["odin-job-compute-stalled-511543d4", "odin-log-error-storm-3afe0848"]
}
```

（截取，字段名与值照录。）给自动化或 LLM 用时，最要紧的是 **`null`：没测到就是 `null`，不是 0**。`step_total: null` 是「总步数不知道」，`tcp_retrans: null` 是「这一路没有证人」，都不是「零」。`witnesses` 是这一轮真的开口作证的来源，`incidents` 是落在它身上的对象名——都是可回查的指针，不是形容词。

> 说明：上表的 `TIMES` 列、`-o wide` 与 `/api/v1/jobs` 来自线上已部署的 `feat/jobsapi` 版本，尚未合入 `main`；本分支其余命令都可以在 `main` 上原样复现。

---

## 2. 为什么是零侵入

这是硬约束，不是口号：**一个会扰动被测任务的诊断工具，比没有诊断更糟。**

它也是 Odin 与其它训练观测工具最根本的区别：ARGUS 在框架内部记录 CUDA event，FALCON 用 `LD_PRELOAD` 替换 libnccl——两个都要求作业**以不同方式启动**（重新编译，或者设上环境变量再重启一次）。只读观测没有这个要求：今天在跑的是 kprobe 和 `/proc` 读取；需要 uprobe 的那部分（`pkg/nccl`）挂的也是进程**已经映射**的库，同样不需要重启，只是它还没接进 agent（见 §6）。

- **不 ptrace、不 LD_PRELOAD、不注入、不改镜像、不改用户代码、不要求重启。** agent 只 `open()` 内核已经生成的只读文件（`/proc/<pid>/{environ,cgroup,cmdline,fd,stat}`、`/sys/class/infiniband/*`），没有写路径。
- **eBPF 只观测。** 三个 kprobe（`vfs_read`、`vfs_write`、`tcp_retransmit_skb`）只累加内核里的 map，用户态只做 diff；没有 uprobe 注入到用户进程，也不改任何行为。代价是每 pid 392 字节内核状态（[pkg/source/ebpfio/doc.go](pkg/source/ebpfio/doc.go)）。
- **挂载是 `readOnly`。** `/host/sys` 与 `/host/proc` 在 DaemonSet 里都是只读挂载（[deploy/agent-daemonset.yaml](deploy/agent-daemonset.yaml)），这是内核层的兜底，不只靠代码自觉。
- **`SYS_PTRACE` 是为了读文件，不是为了 ptrace。** `/proc/<pid>/environ` 受 ptrace 访问检查管辖（同 uid 或 `CAP_SYS_PTRACE`），而训练进程跑在各自 uid 下：实测同一扫描程序 root 读到 4004 个进程、`nobody` 只读到 4 个。代码里没有一次 `ptrace` 调用。

---

## 3. 它不依赖什么

**没有 Elasticsearch、没有 VictoriaMetrics、没有 UFM、没有 Prometheus。** 每一个缺失都只是**少一个证人**，不改判定——但也绝不被显示成「健康」。

| 缺什么 | 少掉哪个证人 | 判定怎么变 |
|---|---|---|
| Elasticsearch | 历史步数（`logpipe`） | 不变。步数改从节点上进程自己写的日志文件里读，见 [pkg/logtail/logtail.go](pkg/logtail/logtail.go)；只有装了 agent 的节点有这一路 |
| VictoriaMetrics | 指标外送 | 不变。它只是 `-vm-url` 打开时的旁路导出，见 [pkg/vmexport/vmexport.go](pkg/vmexport/vmexport.go)，CRD 才是主存储 |
| UFM | 交换机侧的拥塞/闪断告警 | 不变。RoCE 的 CNP/ECN 在宿主的 `hw_counters/` 里，IB 侧还有 `/sys/class/infiniband` 的端口计数器（[pkg/netobs/host/sysfs.go](pkg/netobs/host/sysfs.go)） |
| Prometheus | 无 | 不变。没有任何组件去 `scrape` 谁，也没有人 `scrape` 它 |
| 某节点上的 agent | 那个节点的 rank / 设备 / 日志 / 等待通道 | **变**：rank 变成 0 观测，`Observed` Condition 会说出来。线上就是 131 个节点、13 个 agent——每轮 118 个节点抓不到（117 个 `connection refused` + 1 个超时），日志里逐条写着 |

这套设计里，缺证人唯一被允许的后果是**列变空、`unknown` 变多、notes 说清缺什么**。把「看不见」显示成「健康」是这个系统最坏的失败方式，比报错严重得多（[api/v1alpha1/jobinsight_types.go](api/v1alpha1/jobinsight_types.go) 顶部的注释）。

线上每轮实际拿到的证人（一轮 12 万级事件）：`dcgm≈19.9k`、`agent≈90–110k`、`cadvisor≈2.8k`、`node-exporter≈2.6k`、`k8s-status≈1.3k`、`ufm-storage=27`、`ufm-compute` 这一轮没有开口。

---

## 4. 它依赖什么（以及为什么不自己实现）

| 依赖 | 为什么非它不可 |
|---|---|
| `/proc`、`/sys` | **只有 `/proc` 知道哪个进程是 rank 3。** 这个集群的 pod spec 里只有 `WORLD_SIZE`；`RANK`、`LOCAL_RANK`、`CUDA_VISIBLE_DEVICES` 是 launcher 和容器运行时在 exec 时加的，只存在于进程环境里（[pkg/rankinfo/rankinfo.go](pkg/rankinfo/rankinfo.go)）。`/sys/class/infiniband` 是唯一不需要装任何东西就能读的端口真相 |
| Kubernetes API | 对象身份与归属：`ownerReferences`（作业类型）、`nvidia.com/gpu` 申请（卡数）、pod phase / Events（生命周期）。它描述**对象**，不描述进程 |
| `dcgm-exporter` | **GPU 指标的唯一来源，不自建。** 重写一遍 NVML 采集器就要接手 XID/ECC 解码、MIG、驱动版本差异；而且每次 `nvidia-smi` 调用都是一次上下文初始化——实测 150 ms，会和训练进程争驱动锁。它是 GPU 集群的底座（和 kubelet 一样），所以复用它，不可用时显式降级 |

除此以外没有任何外部组件。Hub 主动拉 agent（agent 不推），所以 agent 不持有集群里任何地址、也没有 K8s 客户端——这一步曾把二进制从 46 MB 降到 9 MB（[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) §1）。

---

## 5. 三分钟上手

产物是两个**静态二进制**（`CGO_ENABLED=0`）。节点侧镜像只提供运行时：默认用 `pause`，因为**一个 12 MB 的二进制不该让人拉一个 10 GB 的训练镜像**——这是实测过的错误（[deploy/agent-daemonset.yaml](deploy/agent-daemonset.yaml) 里 `image:` 的注释）。

```bash
# 1) 构建（Go 1.24+）
CGO_ENABLED=0 go build -o odin-agent ./cmd/odin-agent
CGO_ENABLED=0 go build -o odin-hub   ./cmd/odin-hub

# 2) 二进制放在节点的 /opt/odin/（DaemonSet 和 Deployment 都从 hostPath 挂它）
#    agent 要放到每一个节点；hub 只需要放在 hub pod 会落到的那个节点
#    scp odin-agent node:/opt/odin/odin-agent
#    scp odin-hub   node:/opt/odin/odin-hub

# 3) 部署控制面 + DaemonSet + CRD
kubectl apply -k deploy/
```

验证（四条都该有输出）：

```bash
kubectl -n odin-system get ds odin-agent          # 期望 READY == DESIRED
kubectl -n odin-system get pods -l app=odin-agent
kubectl get jobinsights -A | head                 # 活着的作业，每个一行
kubectl get jobrecords -A | head                  # 最近 24h 结束的作业
kubectl get incidents -A | head                   # 出事才有
```

单节点、不装集群也能先看 agent 吐出什么：

```bash
sudo ./odin-agent -sys-root / -listen :9101 -interval 15s
curl -s localhost:9101/events | head -c 500      # 一轮的事实
curl -s localhost:9101/healthz                   # 这一轮读到了什么、丢了什么
```

没有 GPU、没有 RDMA 的机器上 `count=0` 是正常的：它只报它看得见的东西。`/healthz` 是本项目最重要的一行输出——它写的是「这一轮扫了多少进程、多少个读不到、几个界被截断」，**不是**「我活着」。

Hub 侧只需要一个 kubeconfig，和一份可选的集群约定（sid 标签、池与角色、DCGM/UFM 地址）：

```bash
# 不写 -config 就用内置默认值
./odin-hub -kubeconfig ~/.kube/config
# 集群约定放文件里；集群内是 /etc/odin/hub.yaml（内容就是 deploy/configmap.yaml 里那个 hub.yaml 键）
./odin-hub -kubeconfig ~/.kube/config -config ./hub.yaml
```

两个坑，第一次部署最容易踩：`/opt/odin` 目录不存在时 pod 会卡在 `ContainerCreating`（`hostPath` 的 `type: Directory` 会做检查）；`/opt/odin` 里的二进制要可执行，且和 `command` 里写的路径一致。

---

## 6. 能力边界

诚实放在前面，不藏最后：

- **不能回答「哪个 rank 打的流」。** 能给你 rank ↔ pid ↔ 设备、进程级 TCP 对端、每 pid 的 IO 延迟直方图；但「这条 RDMA QP 属于哪个 rank」要 uprobe 进 NCCL/UCX 才答得出，`pkg/rdmapeer` 有实现、**没接进 agent**，今天不产出。
- **没有 NCCL 集合级观测。** 设计在（`pkg/nccl`，uprobe 挂在 libnccl 的七个符号上，不需要重建或 `LD_PRELOAD`），代码在，**没接进 agent**。所以「allreduce 慢了」今天只能从侧证推：`STUCK=ep_poll×32`、`NET` 的重传、`FETCH` 的 p99。
- **看不到 checkpoint 的内容完整性。** 能看到写它的进程在 `vfs_write` 里等了多久、写了多少字节（`io_write_*`），看不到写了什么、能不能恢复。
- **没装 agent 的节点上的进程，一概看不见。** 线上 131 个节点里 13 个有 agent：剩下 118 个节点只有 DCGM 和 node-exporter 的视角，rank、设备、日志、等待通道全空，`RANKS` 退化成 `0/N`。
- **日志行没有时钟。** 一行日志不携带写入时间，事件时间只能取「读到它的那一轮」；所以 step 的时间分辨率是抓取间隔，不是行的真实时间。
- **检测阈值仍是先验值。** 第一次校准（一个 verl 作业、8 小时、103 条 trainer 行）就证伪了三条：`rl_phase_imbalance` 的 0.70 地板在这类「更新主导」负载上永远到不了、`rl_divergence` 的 KL 绝对下限 0.05 比现实高 3–4 个数量级、`rl_seq_imbalance` 要的 key 根本不在 trainer 行里。见 [docs/CALIBRATION.md](docs/CALIBRATION.md)。
- **规则包 `rules/` 不参与运行时。** Go 检测器是硬编码的，`rules/` 下那批声明式规则是上一代实现留下的资产，CI 只校验结构。

---

## 7. 文档

- [docs/INDEX.md](docs/INDEX.md) —— 全部文档的入口
- [docs/IMPLEMENTATION.md](docs/IMPLEMENTATION.md) —— **底层实现细节：每条结论和它当初的反例**
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) —— 架构与数据流
- [docs/quickstart.md](docs/quickstart.md) —— 最小可跑路径与排障
- [docs/INCIDENT_CATALOG.md](docs/INCIDENT_CATALOG.md) · [docs/RULES_ENGINE.md](docs/RULES_ENGINE.md) · [docs/API_SCHEMAS.md](docs/API_SCHEMAS.md)
- [deploy/README.md](deploy/README.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [SECURITY.md](SECURITY.md)

```
api/v1alpha1/     Incident / JobInsight / JobRecord / RemediationRequest 的 Go 类型（group odin.io）
cmd/odin-agent/   节点侧：读 /proc、/sys，服务 :9101/events
cmd/odin-hub/     控制面：抓取、拓扑、检测、写 CRD
pkg/detector/     各故障形态的检测器
pkg/incident/     事故身份与生命周期（Key、Tracker）
pkg/insight/      每作业视图的聚合（活的是 JobInsight，结束写 JobRecord）
pkg/netobs/       网络信号的词汇表与证人（host / ethtool / ufm）
pkg/logtail/      从进程自己写的日志里读进度
pkg/source/       DCGM / node-exporter / cAdvisor / agent / eBPF 数据源
pkg/topology/     device → pod → workload → rank 索引
deploy/           kustomize、CRD、RBAC、Dockerfile
```
