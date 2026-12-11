# 底层实现细节

> 这份文档写给半年后的我们自己。它不介绍怎么用（那是 [README](../README.md)），也不介绍架构轮廓（那是 [ARCHITECTURE](ARCHITECTURE.md)）。
> 它记录的是**每一个决定背后的反例**：我们被哪条数据打过脸，才写成今天这样。
>
> 约定：每条结论后面跟「**反例**」。没有反例的结论，要么是常识，要么是我们还没被它打过——后者更值得警惕。

---

## 1. 数据从哪来（四层，每层都有代价和边界）

| 层 | 来源 | 拿到什么 | 代价 | 边界（看不见什么） |
|---|---|---|---|---|
| L0 | `/proc`、`/sys` | rank、world size、CUDA_VISIBLE_DEVICES、pod UID、持有的设备、TCP 对端、RDMA 端口与计数器、线程等待通道 | 每进程一次 fd 遍历；一轮的进程扫描上限 32768 个目录 | 只在装了 agent 的节点上存在；读别的 uid 的 `environ` 需要 `CAP_SYS_PTRACE` 或 `DAC_READ_SEARCH` |
| L1 | eBPF（3 个 kprobe） | 进程级 IO 延迟直方图（p50/p99、ops、bytes）、每 pid 的 TCP 重传与 10 秒峰值 | 每 pid 392 字节内核状态，LRU 4096 个 pid | `vfs_read` 不是「存储」；重传的 pid 归属在软中断里是错的；只支持 amd64 |
| L2 | K8s API | 作业类型（ownerReferences）、卡数（`nvidia.com/gpu`）、pod 生命周期与 Events、拓扑 | 每轮约 1300 条事实；`nodes/proxy` RBAC（cAdvisor） | 它描述**对象**，不描述进程。这个集群的 pod spec 里只有 `WORLD_SIZE` |
| L3 | 本地日志文件 | 步号、步时长、token 数、rollout 计数、异常签名、hydra/driver 配置 | 每轮 4 MiB、每作业 16 个文件、每次发现最多 512 个候选 | 日志行没有时钟；stdout 通常没有 step；文件可能是别的节点通过 NFS 写的 |

### L0：`/proc` `/sys`

读的文件：`/proc/<pid>/{environ,cgroup,cmdline,fd,stat,status,statm,comm,wchan}`、`/proc/net/*`、`/sys/class/infiniband/*`。全部 `open()` + `read`，没有 ioctl、没有 `ptrace`、没有 socket（[pkg/rankinfo/rankinfo.go](../pkg/rankinfo/rankinfo.go) 顶部、[pkg/procinv/procinv.go](../pkg/procinv/procinv.go)）。

**为什么非它不可**：容器里能看到的 pod spec 只有 `WORLD_SIZE`。`RANK`、`LOCAL_RANK`、`CUDA_VISIBLE_DEVICES` 是 launcher 与容器运行时在 exec 时写进环境的，只存在于进程自己的 `environ` 里。API 知道 pod，只有 `/proc` 知道 pod 里哪个进程是 rank 3。

**代价的实测**：一轮进程清单（3341 个目录）单线程 110 ms，8 个 worker 22 ms，16 个 worker **18 ms**——停在 16 是因为再多的收益为零，而每一次读别的进程的 `environ`/`cmdline` 都要拿那个进程的 `mmap_lock`，也就是和它正在描述的训练作业抢锁（[pkg/procinv/procinv.go](../pkg/procinv/procinv.go) `maxWorkers`）。扫描上限从 4096 提到 32768 是因为一个跑 pytest 的节点有 8719 个进程，**其中 4623 个从来没被看过**，而它们只体现为一个截断计数。

**边界**：一个进程打开了 `/dev/nvidia*` 但环境里没有任何 `*_VISIBLE_DEVICES`，就会被漏掉——这是已知的、被接受的漏（替代方案是对每个进程做 fd 扫描，比整轮其余部分都贵）。

### L1：eBPF

三个 kprobe：`vfs_read`、`vfs_write`、`tcp_retransmit_skb`。入口记 `bpf_ktime_get_ns()`，返回时把差值折进内核里的 16 桶直方图；用户态只做 diff（[pkg/source/ebpfio/ebpfprobe/io.bpf.c](../pkg/source/ebpfio/ebpfprobe/io.bpf.c)、[pkg/source/ebpfio/doc.go](../pkg/source/ebpfio/doc.go)）。

**为什么用 map 而不是 ring buffer**：开销由存活 pid 数决定，不由 IOPS 决定。一百万次读是一百万次 map 查找，但**永远不会**变成一百万条 ring 记录。

**边界，逐条**（都在 [pkg/source/ebpfio/doc.go](../pkg/source/ebpfio/doc.go) 里写死）：

- `vfs_read`/`vfs_write` 是文件系统入口，不是块层。命中 page cache 的读看起来就是「很快的文件读」；缓冲写把数据交给 page cache 就返回了。它测的是**进程等 syscall 等了多久**，不是磁盘延迟。
- **没有文件系统类型过滤**：`vfs_read` 也覆盖 pipe、`/proc`、tty、字符设备，所以一条 `io_*` 样本不是「存储」的证据。要过滤得靠 `inode->i_sb->s_type->name`，那需要 CO-RE 和 `vmlinux.h`；这里的 BPF 对象是 header-free 的，能在任何有这三个符号的内核上加载。读 `/proc` 很凶的负载（`nvidia-smi`、GPU exporter）会显示成 IO。
- `tcp_retransmit_skb` 的 pid 归属是**近似的**：重传定时器和 ACK 处理常跑在软中断里，那时 `bpf_get_current_pid_tgid()` 拿到的是 `ksoftirqd` 或被打断的进程。内核自己拥有的 socket（尤其是 NFS 客户端）没有用户进程可归。
- pid 是内核数字 id，不是身份。窗口内 pid 复用会被 diff 检测成下降并重建基线；但一个新进程如果已经计得比旧快照还多，两者不可分辨。
- 只接受 linux/amd64（kretprobe 要读 `struct pt_regs`），缺 `CAP_BPF`/`CAP_PERFMON`、内核不支持、attach 失败时统一退化成 `ErrUnsupported`。

### L2：K8s API

三类用途：身份（`ownerReferences` → 作业类型；`nvidia.com/gpu` → 卡数；pod phase / container 状态 / Events → 生命周期）、拓扑索引（device → pod → workload → rank，每 5 分钟重建）、cAdvisor（经 API server 代理，每轮约 2.8k 条）。

**边界**：API 里没有「哪个进程是 rank 3」；`RANK` 只在 `environ` 里。反过来，`/proc` 里没有「这个 pod 属于哪个作业」——这条只能由 k8s-status 的事实给出（见 §7）。

### L3：本地日志文件

不依赖 Elasticsearch 与 filebeat，直接读进程自己在写的文件。发现规则三条，按优先级（[pkg/logtail/logtail.go](../pkg/logtail/logtail.go) 顶部）：

1. `/proc/<pid>/fd` 下每个普通文件——Ray worker 的 stdout 在这里：实测 `fd 1` 指向 `/tmp/ray/session_.../logs/worker-...-02000000-2179.out`，一个**只存在于容器内**的路径。
2. 进程 cwd 下最近修改的 `*.log`、`*.txt`——run 目录：实测 `.../outputs/2026-12-09/10-38-49/ky.log` 有 17 MB，含 verl trainer 行，而**节点上没有任何进程开着它**（它是另一个节点上的 driver 通过共享 NFS 写的）；fd 规则永远看不见它，cwd 规则是唯一能看见的。
3. `/var/log/pods/<ns>_<pod>_<uid>/<container>/*.log`——只在进程自己的文件什么都没读出来时兜底。

去重键是文件的 `(device, inode)`，按优先级先到先得；同一个文件被两条规则找到时，路径取优先级高的。

两条实践中长出来的细化：

- **先按「还在写」排序，再按规则排序。** 一个 48 KB、三小时没动过的 worker 日志，不该占掉一个作业的 16 个名额而把正在追加的 17 MB 文件挤掉。
- **首 512 字节含 NUL 的文件跳过。** 训练进程的 fd 表里不只有日志：还有正在写的 checkpoint、mmap 的数据、设备节点。tail 一个 checkpoint 就是拿读预算去换一堆不可能构成行的字节。

**代价**：每轮 4 MiB、每作业 16 个文件、每文件 64 KiB、每次发现最多 512 个候选、每进程最多 1024 个 fd、run 目录与 pod 目录各最多 8 个。

**边界**：日志行本身没有时钟，事件时间只能取「读到它的那一轮」；一份日志被拆到多个文件时，step 构建器按文件顺序拼接，不按时间。

---

## 2. 身份模型：四层降级，最后一级是「不认识」

```
pod UID（cgroup 是内核说的）
  → 调度器作业号（RAY_JOB_ID / SLURM_JOB_ID / PBS_JOBID / LSB_JOBID）
    → cmdline + cwd（.sh → --runtime → .py → cwd → -m → exe）
      → 未识别：只计数，绝不猜
```

**为什么是这个顺序**：越靠前越不可能错。pod UID 是内核写的，API 能 join；调度器作业号是调度器分配且全局唯一的；cmdline 是用户产物，只能靠形状推断。

**第二层为什么必须在第一层之后、cmdline 之前**：Ray 会把 worker 的 argv 重写成 `ray::WorkerDict`，命令行动词全丢，而 `RAY_JOB_ID` 还在环境里——那是这个作业唯一还剩的名字（[pkg/hostjob/hostjob.go](../pkg/hostjob/hostjob.go) 顶部）。反过来，有 pod UID 的进程根本不读环境，这也是最便宜的一条路径。

**第三层的顺序不是随意的**：`.sh` 优先于 `.py`，`--runtime <dir>` 优先于 `.py`——因为 launcher 常常同时给出相对的 `code/train.py` 和一个绝对的 `--runtime`，而跨重启稳定的是那个绝对目录，不是相对脚本（相对路径要对着 cwd 解析，而 cwd 往往是输出目录而不是代码仓）。

**第四层为什么必须存在**（这是本节的重点）：

- 一台节点的 3739 个进程里 2290 个在扫描途中退出（这是正常 churn，不该算故障）；另一台 3341 个目录里 2281 个既没有 rank 也没有 accelerator，旧规则把它们压成**一个**跳过计数，节点因此只回答了「哪个 rank 卡住」，回答不了「谁在用这台机器」。
- 一台机器上跑 pytest 套件时，**2127 个进程继承了 `CUDA_VISIBLE_DEVICES`，只有 6 个真的持有设备**。如果「环境里有 CUDA_VISIBLE_DEVICES 就算 GPU 用户」，这台机器会凭空多出 2127 个 GPU 进程，而真正的 6 个淹没在里面。
- 还有一台 3793 个进程的节点，其中 1403 个是宿主机进程；把它们和新识别出来的宿主作业混在同一个 `not_in_pod` 计数里，会让一台完全正常的机器读起来像故障。

所以「未识别」不是失败路径，是**设计的一部分**：集群里永远有一批 DataLoader、临时脚本、用户的调试进程，它们被计数、被报告为未归属，但不会被安到某个作业头上。**猜错的代价不是多一行噪音，是让真的那一行没人看。**

配套的两条硬规则：

- `RANK` 不存在时是 `-1`，不是 0。**0 是合法 rank**，哨兵值不能是 0（[pkg/rankinfo/rankinfo.go](../pkg/rankinfo/rankinfo.go) 的 `Binding`）。
- `RAY_JOB_ID=ffffffff` 不是作业：Ray 的 idle worker pool 继承 `RANK=0`/`WORLD_SIZE=1`，会把它们变成一排幻影「单卡作业」。全 1 的 id 是唯一**可证明**不能命名作业的值（真作业 id 从 1 开始计数，2^32-1 到不了）；两个独立的 Ray 集群都拿它当 idle pool。它们保留身份、不产 rank 事实，落进 `rank_nojob` 计数。

---

## 3. 实体形状：五种，每种都有自己的合并风险

实体字符串是事实的「主语」。形状不同，能回答的问题不同，**能犯的错也不同**。

| 形状 | 谁产生 | 强度 | 合并风险 |
|---|---|---|---|
| `pod:<pod-uid>` | [pkg/procinv/classify.go](../pkg/procinv/classify.go) 第 1 条规则；`jobOf()` 用它给每作业的日志配额计数 | 内核说的，最强 | 不跨 pod 重建：重建的 pod 是新 UID，也就是新实体。**这是对的**，但意味着「同一个作业的第 3 次重启」要靠作业号而不是 UID 串起来 |
| `<sched>:<id>`（`ray:`/`slurm:`/`pbs:`/`lsf:`） | [pkg/hostjob/hostjob.go](../pkg/hostjob/hostjob.go) 的 `Entity()` | 调度器分配，全局唯一 | **故意不含 uid**：一个 Ray 作业的 worker 可能跑在不同 uid 下（每个 worker 一个容器），加了 uid 就把一个作业拆成多个。代价是唯一性完全押在调度器发的 id 上——它唯一，合并就不会发生 |
| `host:<uid>:<entry 或 run-root>` | 同上 | 命令行推断 | **cwd 形式会合并**：同一个目录下起的两个作业算一个。实测 95% 的宿主进程命令行上没有任何路径（`python -u -`、`python -B -m pkg`、`node .../dsh`），不退化到 cwd 就只能是「无身份」；而 coarser-but-true 胜过没有 |
| `container:<container-id>` | 同上，第 3 条规则 | 运行时分配 | 不跨重建；容器 id 只在这个容器活着的时候有效。**它也是唯一按「容器」而不是按「账户」聚合的形状**：一次 `docker run` 的推理服务是 13 个 root 进程，它们属于一起 |
| `node:<name>` | [cmd/odin-agent/netobsfact.go](../cmd/odin-agent/netobsfact.go)、[cmd/odin-agent/procinvfact.go](../cmd/odin-agent/procinvfact.go) | 集群自己的命名 | **它不是一个作业**。把每条事实都当作业消费的人，会把节点级事实（网络信号、进程清单）记到一个幻影作业上 |

还有两种线上实际在飞的形状，容易被忽略：

- **pod 名**（[cmd/odin-agent/rankflow.go](../cmd/odin-agent/rankflow.go) 的 `factEntity`）：pod 进程的 rank/设备/日志事实用 pod 名做实体；cgroup 里没有 pod 名时退化成 `pid-<n>`。
- **`pid-<n>`**：**不跨重启**，也不跨轮次稳定。它存在只是因为 kubelet 的 cgroup 路径常常只带 pod UID 不带 pod 名。

> **这里有一个两套词汇表并存的现实**：`pod:<uid>` 与 `container:<id>` 是 procinv 内部的分类键，**没有作为 EntityID 上过 wire**；wire 上是 pod 名、`host:...`、`<sched>:<id>`、`pid-<n>`、`node:...`。唯一的桥是 `podScoped()` 的宽松判断（见 §4）。这不是设计好的，是长出来的——见 §9。

---

## 4. 消费侧：`podScoped()`，同一个 bug 出现过三次

**Bug 的形状**：节点侧把事实发布在**它读到证据的那个 pod** 上，视图去**作业**上找，找不到，什么也不报。功能全在，线上全空。

三次，同一个原因（[pkg/insight/gather.go](../pkg/insight/gather.go) 的 `podScoped`，提交 `c45fb56`）：

1. **`job.framework`**：作业的框架集合永远为空。
2. **`step_index`**：STEP 列在**恰好那些卡住的作业**上永远为空——就是没有 verl trainer 行的那些。
3. **`config.*`**：明明每轮都读到了配置，视图报「config missing」，连带 `STEP` 的分母、`RANKS` 的分母、并行度全部未知。

**修法不是逐个打补丁，而是换判据**：

```go
// 判据是实体自己的形状，不是一份要特殊照顾的 metric 名字清单
func podScoped(e *event.Event) bool {
	if e.PodName != "" {
		return true
	}
	return strings.HasPrefix(e.EntityID, "pod-")
}
```

为什么必须是「形状」：

- 一份 metric 名的白名单，每加一个 pod 维度的事实就要改一次，而**忘了改不会报错**——正是这个 bug 的复现条件。
- metric 名是生产方的字符串，改名是合法的重构；形状是事件结构的一部分。
- 例外留了一条：没有 pod 字段的 config 事实仍然按作业维度处理（老生产方就是这么发的），所以判据是「有没有 pod」，不是「实体像不像 pod」。

**同一课的另一面**：`pkg/insight` 把 k8s-status 的 wire 名字写成字符串常量（它不能反过来改生产方），并用 `TestK8sStatusWireNames` 钉住——生产方改名时测试先红，而不是视图先空。

---

## 5. 有界即设计：每条界都有实测依据

诊断功能不能自己变成负担。所有界都有一条配套计数（`truncated`/`dropped`/`over_cap`/`*_failed`），**没有计数的界就是静默丢失**。

| 界 | 值 | 在哪 | 实测依据 |
|---|---|---|---|
| 每轮等待通道进程数 | **64** | [cmd/odin-agent/wchanfact.go](../cmd/odin-agent/wchanfact.go) `maxWchanProcsPerRound` | 一次线程遍历是 32 次文件读，而 rank/peer/设备三种读加起来才一次 fd 遍历。64 × 32 = 2048 次小读，是这个事实允许给一轮加的上限 |
| 每进程线程数 | **32** | 同上 `maxWchanThreadsPerProc` | 真实训练 rank 的线程是「几十」；这台集群上见过的最坏进程是 **246 个线程**（每核一个线程池），一个进程就变成 246 次读。取**最小的 32 个 tid**，跨轮稳定，不会因为调度顺序不同而每轮报不同的答案 |
| 每进程等待值 | **3** | 同上 `maxWchanValuesPerProc` | 一个进程的线程通常只睡在 1–2 个通道里；第 3 个已经异常，报 10 个就是把 CRD 的 note 写成段落 |
| 每作业日志源 | **16** | [cmd/odin-agent/logtailfact.go](../cmd/odin-agent/logtailfact.go) `maxTailSourcesPerJob` | 原来是 8。**8 个训练节点里有 4 个报不出任何 step**：一个 rank 一个 worker 描述符正好填满 8 个名额，唯一含 step 的 driver 日志 `ky.log` 输给了 8 份闲聊。8 个 rank + driver = 9，所以是 16 |
| 每轮日志读预算 | **4 MiB** | 同上 `tailBytesPerRound` | 约 25000 行 verl，或繁忙节点 1 秒的日志增量。实测要读的 run 日志增长约 **1 KB/s**，一轮就排空。偏移量随读随进，不会重复读 |
| 每源每次 | **64 KiB** | `logtail.DefaultMaxBytes` | 让单个大文件不能饿死同一轮的小文件；多次 pass 直到预算用完 |
| IO 直方图桶数 | **16**（1 µs–10 s） | [pkg/source/ebpfio/histogram.go](../pkg/source/ebpfio/histogram.go) | 几何级数、公比 ≈2.93，分位数最坏误差约 3 倍——够分开 page cache / 网络文件系统 / 卡住的挂载；同时两个直方图只占**每进程 256 字节** |
| 异常签名槽位 | **32** | [pkg/logtail/signature.go](../pkg/logtail/signature.go) `MaxSignatures` | 实测一份 **51 MB** 日志约 **2000 条**归一化后的不同行，最频繁的 32 条覆盖了运维真正处理过的全部故障 |
| 签名幽灵表 | **64** | 同上 `maxGhosts` | 没有幽灵表时，一个稳定出现但当时计数很小的签名被逐出后从 1 重新开始，于是「3321 次 stream failure」永远进不了 top 32 |
| 每作业每轮签名事实 | **5**，最少出现 **3** 次 | `maxSignatureFacts` / `minSignatureCount` | 只出现一次的是事件，不是模式；聚合的意义是那条出现三千次的 |
| 每轮 rank/peer/设备进程数 | **256** | [cmd/odin-agent/rankflow.go](../cmd/odin-agent/rankflow.go) `maxFactProcsPerRound` | 每个进程要一次 fd 遍历，这个数字决定一轮对节点的代价。超出的取最小 pid（跨轮稳定）并计数 |
| 每进程 peer 数 | **32** | 同上 `maxPeersPerProc` | 故意低于 `pkg/flow` 自己的 64：在 agent 这层截断会落进计数并出现在 `/healthz`，在 flow 内部截断调用方看不见 |
| 每进程 fd 数 | **4096** | [pkg/flow/flow.go](../pkg/flow/flow.go) `MaxFDs` | 一个训练进程几百个 fd；这条界是防「泄漏的 fd 表把一轮变成无界的 readlink」 |
| 每节点网络信号 | **64** | [pkg/netobs/host/host.go](../pkg/netobs/host/host.go) `DefaultMaxSignals` | 健康节点 0 条、一个坏端口几条。64 只在病态树上被碰到（驱动把所有口报 down、计数器每次读都重置），没有它一个节点会把其他节点的信号淹掉 |
| 每节点进程扫描上限 | **32768** | `rankinfo.MaxScanPIDs` / `procinv.MaxScanPIDs` | 从 4096 提上来的原因见 §1：8719 个进程的节点有 4623 个从未被检查 |
| eBPF pid 表 | **4096 pid × 392 B** | [pkg/source/ebpfio/doc.go](../pkg/source/ebpfio/doc.go) | 内存是存活 pid 数的函数，不是 IO 速率的函数。超过这个数两张表都会抖动，重建后的窗口被跳过以免造出负增量 |

---

## 6. 六个反直觉的选择

### ① `computing` 用 **max**，不用 median

视图里「这个作业在算吗」用的是 **p99 ≥ 2%**，不是中位数。

**反例**（提交 `f2dd842`）：infra 池上一个持 32 张卡的作业只跑在 2 张上——`nvidia4` 是 0.84，`nvidia0`–`nvidia3` 是 0.00006。全作业中位数是 **0**，视图和 idle 规则都读成「没在算」：作业先被标成 `idle`，然后在**正在产出 rollout 的情况下**被报 idle 五分钟。

一个数字当时在回答三个问题：作业算不算在算（这是 max）、卡用得均不均（这是分布，`LOW` 列已经答了）、有没有进展（这是 step 计数器）。只有第一个该进 `computing`。

**但 `job_compute_stalled` 故意用 median**：它问的是「整个作业是不是在空转」，一张忙卡带着十五张闲卡是掉队者，不是「在计算」。两个问题，两种聚合，**不要因为名字一样就合并**。

### ② 网络计数器用**增量**，不用绝对值

**反例**（提交 `8540265`）：这套集群的 bond 口自开机以来累计 **1,131,147** 次 `packet_seq_err`、**765,862** 次 `out_of_sequence`，而一分钟内**一个都没动**。如果发布读数，一个完全健康的节点上会永久挂着四条 error。

所以发布的是「距上次读数的变化」和变化速率。三条配套规则：

- **第一轮只建基线**：一个在跑了九十天的节点上重启的 agent，不能把九十天的历史报成新错误；安静的节点必须**一条信号都不产生**。
- **读数下降就重建基线**：32 位计数器回绕、驱动重载、换卡，三者都意味着「从头开始」。不这么做，一次回绕会报出 2^32-1 个新错误——那种报告会教会运维忽略这个工具。
- **链路状态是例外**：现在 down 就是现在的事实，不是增量，第一轮就报。

### ③ 归属判定用**不等式**，不用等值

**反例**（提交 `f6c474e`）：DCGM 的 `pod=""` 有两种含义——「真的没有 pod」和「exporter 没能解析出 cgroup」。这台机群上**7 个节点的 8 张卡都由 K8s 作业合法占用**，却因为标签为空被报成「调度器看不见」。

改成比较两个数：`该节点 pod 申请的 GPU 数` vs `实际在用且没有 pod 标签的卡数`。

```
requested >= in_use  → 每张在用的卡都在调度器账上：不报
requested <  in_use  → 差额是在调度器账外的卡：报
```

等值关系的错在于它需要标签**既充分又必要**，而不等式不需要。另外两条同源的教训：

- `node.gpu_allocated` **每个节点都发布，包括 0**。否则「没有这个事实」和「申请了 0 张」不可区分，缺事实时只能报「allocated unknown」的 warning，绝不能报 critical。
- 连击按**节点**计，不按集群计：不等式的两边都是节点级的；某个节点这一轮缺席会打断连击（没观测到 ≠ 观测到没问题）。

### ④ `absent` 就是 `null`，不是 `0`、不是 `-1`

**反例**（提交 `33c16ec`）：`step=0` 是 STEP 列存在的理由，而它在 wire 上被 `omitempty` 吃掉了——`numeric` 字段带 `omitempty`，于是 0 和「没有值」是同一串字节。**这已经是第三次**（前两次是 wall time 和 fetch latency），前两次的修法都是改显示，而不是改发送。

现在：

- 事件值总是写出来（`Kind` 已经说明它是不是数字），0 是 0。
- 数值字段用 `-1` 表示「没测到」：`stepLast`、`wps`、`fetchRatio`、`tcpRetransMax10s`、`trainWallMS`。
- 显示列是字符串，`absent` 打 `-`（`wallDisplay`、`utilDisplay`、`stepDisplay`）。WALL 打 0 会被读成「每步 0 毫秒」，还会在排序里排到最前面变成最快的作业。
- **分位数打印成 `~0.65ms`**：它是直方图桶的**上界**，真值可能小到上界的三分之一。把上界印成精确值是假精度。
- 每个「缺」都要有 note 说清缺什么：`config missing`、`no step_tokens fact: WPS unavailable`、`6980 pids with eBPF io/tcp facts are missing from this round's pid->pod table`。

反过来说：`0` 一旦被写进 CRD，就没有任何读者能分辨它和「没测到」。**这是这套系统最坏的失败方式**，比报错严重得多。

### ⑤ ethtool 能省则省：RoCE 的 CNP/ECN 在 sysfs 里

**反例**（提交 `8540265`）：第一版用 `ethtool -S` 读 RoCE 拥塞。部署后的 agent 上**这个证人根本不存在**——镜像里没有 ethtool，宿主机二进制又需要容器里没有的 libmnl，于是 `/healthz` 报 `net_sources=1`，25GbE 的 bond 完全不可见。结果是：一个 RoCE 端口正在被要求降速的节点，和一个 IB 端口健康的节点，**产生完全相同的数字**——这正是这套词汇表要消除的歧义。

内核自己的表不会缺席：`/sys/class/infiniband/<dev>/ports/<n>/hw_counters/` 里有

```
congestion  np_cnp_sent, np_ecn_marked_roce_packets, rp_cnp_handled
error       packet_seq_err, local_ack_timeout_err, implied_nak_seq_err,
            out_of_sequence, req_transport_retries_exceeded, req_rnr_retries_exceeded
discard     out_of_buffer（与 ethtool 的 rx_out_of_buffer 是不同的计数器，两个都读）
```

实测：去掉 PATH 里的 ethtool 后，`net_sources=1`、`net_counters=163`、`net_signals=0` 连续四轮——163 是整棵树，9 个 IB 口 × 16 个计数器 + 1 个以太口 × 19 个，差的正好是 IB 口没有的那三个 CNP 计数器（28 vs 32）。

ethtool 保留为**可有可无的第二个证人**：每优先级 pause 计数器、phy discard、`rx_crc_errors_phy` 只有它有。它不在时自己报告 unavailable，其余一切不变。**仍然存在的洞**（写在这里而不是藏起来）：RoCE 上 PFC 风暴没有证人；BER 完全没有证人，因为 `symbol_error` 是 IB 链路层计数器，在以太口上不会触发。

### ⑥ `futex_wait_queue` 不进 STUCK 列

**反例**（[pkg/insight/wchan.go](../pkg/insight/wchan.go)）：训练进程的线程池在没活干的时候全都睡在 `futex_wait_queue`，所以**最忙的通道**对健康作业和卡住的作业说的是同一句话。实测：一个卡住的 Ray worker 报 `futex_wait_queue×27,ep_poll×5`，而它自己的主线程在 `ep_poll`；另一个节点上健康的 worker 报 `futex_wait_queue×1,hrtimer_nanosleep×1`，主线程却在 `futex_wait_queue`。只有**主线程**的答案能把两者分开。

于是分成两条事实：`wchan`（线程分布）与 `wchan_self`（tid == pid 那个线程）。视图优先用后者，分布仍保留为 fallback，并且**note 会说明用的是哪一种证据**——「最忙的线程是 futex×217」和「32 个 rank 的主线程都睡在 pipe_read」不是同一句话。

`futex_wait_queue` 不是被过滤掉的：它照样被采集、被打印；它只是不能单独回答「卡在哪」。

---

## 7. 一次端到端追踪：从 `PYTHONPATH` 到 `verl(orch)`

线上真实的一条链路，每一步都标出它用的文件和 join。

```
① /proc/<pid>/environ           PYTHONPATH=.../frozen-source/verl:.../frozen-source/uni-agent:.../frozen-source/tokenflow
② /proc/<pid>/maps              映射了 megatron / sglang 的扩展模块（路径本身在 spark_megatron_sglang 缓存目录下）
③ /proc/<pid>/cgroup            0::/kubepods.slice/.../pod<uid>/...    → pod UID
④ /proc/<pid>/status            Uid: 10010                              → 账户
```

1. **agent 扫一轮**（[pkg/rankinfo/rankinfo.go](../pkg/rankinfo/rankinfo.go)）：pid → env（rank、world size、CUDA_VISIBLE_DEVICES、调度器 id）→ cgroup（pod UID，路径上带 pod 名时也拿）→ comm。这一步产出一个 `Binding`。
2. **定实体**（[cmd/odin-agent/rankflow.go](../cmd/odin-agent/rankflow.go) `factEntity`）：有 pod 名就用 pod 名，否则 `pid-<n>`。**同一个实体字符串会发给 rank、user、gpu_device、peer、wchan、log 这些事实**——这是有意的，否则一个进程会变成多个主语。
3. **读证据推框架**（[pkg/jobconfig/framework.go](../pkg/jobconfig/framework.go)）：只在 `frameworkWords` 词表里的词才算数，按路径分量匹配（`spark_megatron_sglang` 同时命名两个）。`torch` **不在词表里**——这台机器上每个作业都 import torch，算进去等于所有作业都像 torch 作业。得到集合 `{verl, uni-agent, tokenflow}`，作为 `job.framework` 发布在 **pod 实体**上。
4. **hub 抓回来**：一轮 90k–110k 条 agent 事实，每条带 node、entity、pid、metric、value。**事实本身不写作业**——它只有 pid 和 pod。
5. **唯一的那条 join**（[pkg/cluster/k8sstatus.go](../pkg/cluster/k8sstatus.go)）：k8s-status 为每个训练 pod 发一条实体是 **sid**、`PodName` 是 pod 的事实。整条事实流里，这是「进程」与「作业」之间唯一的桥。
6. **建索引**（[pkg/insight/gather.go](../pkg/insight/gather.go) `podIndex`）：`namespace/name → {sid, canonical PodKey}`，另外用**裸 pod 名**再存一份（rank 事实常常没带 namespace）。同名 pod 出现在两个 namespace 的两个作业下时，裸名停止作答，只保留带 namespace 的键——猜一次就会把一个作业的 rank 记到另一个头上。
7. **判实体**（`podScoped`）：`job.framework` 有 `PodName` → pod 维度 → 解析到 sid → 记进该作业的框架集合。**如果这一步按作业维度找，这个事实就静默丢了**（§4）。
8. **排层**（[pkg/insight/insight.go](../pkg/insight/insight.go) `stackDisplay`）：`verl → (orch, rank 1)`、`uni-agent → (agent, 0)`、`tokenflow → (kv, 3)`，按 rank 排序输出 `uni-agent(agent) verl(orch) tokenflow(kv)`。不在注册表里的名字**不丢**，只是不带角色打印——隐藏它会让这一列声称作业只跑了我们认识的部分。
9. **推意图**（`intentOf`）：`uni-agent + verl` → `agentic-rl`；只有 verl → `rl-posttrain`；只有训练后端 → `pretrain-sft`；只有推理引擎且没有 step → `inference`。每一步都在 note 里写明「依据是栈里有谁」。
10. **写 CRD**：每个 sid 一个对象，每轮整份重写（`spec` 是快照，不是累计值），`status` 里放三个 Condition 和显示字符串。

**坏了怎么看出来**（这条链的每一处失败都有一个可观察的症状，不需要读代码）：

| 症状 | 断在哪 |
|---|---|
| `STACK` 空、`TYPE unknown` | 第 3 或第 5 步：没有 pod 维度的证据，或没有 k8s-status 的那条 join |
| `RANKS 0/32*` 且 `Observed=NoAgent` | 第 1 步：节点上没有 agent |
| `RANKS 31/32` | 第 2 步：有一个进程的身份没定上（看 `host_unidentified` / `no_rank`） |
| `RANKS 8/32`（每作业 4 条 critical） | 第 6 步的键退化成 pod 名了——见 §8 第 3 条 |

---

## 8. 被证伪过的假设清单

按「我们当时以为 → 数据怎么说 → 现在怎么做」记。

1. **以为：可以从名字猜框架。**（在 sid、workload 名里搜 `verl`/`megatron`）
   数据：一个作业同时跑三个——verl 编排、megatron 训练、sglang 服务 rollout——按名字只返回一个；不把栈写进名字的作业返回空。
   现在：从 `PYTHONPATH`、`/proc/<pid>/maps`、配置的 `model_engine` 取证据，得到集合；证据不足就是 `unknown`。名字搜索已删除。

2. **以为：作业类型可以从 sid 匹配 CRD 得到。**
   数据：38 个视图里 11 个 `type unknown`，而那些 pod 明明都有 `ownerReference`——这台平台上 PyTorchJob 叫 `<sid>-train-300-ptjob`，按 sid 匹配**永远不可能成功**。
   现在：`ownerReferences` 作为每 pod 一条事实传上来，视图按已有的 sid 键 join。只用 kind，不传 owner 名字（那是命名约定，不是证据）。

3. **以为：可以按 pod 名解析作业。**
   数据：两个 infra 作业每轮各报 4 条 critical `rank_integrity`，每条说「observed 8 of 32」，而 32 个 rank 全在。pod 名长这样：`job-1237-rc-workers-worker-62j2x-1-rcq9b`，带生成后缀解析不出来，兜底逻辑把每个 pod 当成一个作业。
   现在：用 k8s-status 的「实体=作业、PodName=pod」做分组键；命名约定只是最后兜底。**这是这台平台上第二次命名约定给出错误答案**（第一次是第 1 条）。

4. **以为：`vfs_read` 就是存储 IO。**
   数据：它同时覆盖 pipe、`/proc`、tty、字符设备；读 `/proc` 很凶的进程会显示成 IO。命中 page cache 的读看起来也像「很快的磁盘读」。
   现在：只声称「这个进程在文件系统调用里等了多久」，不声称磁盘延迟。没有文件系统类型过滤，这个取舍写在文档里而不是藏起来。

5. **以为：看到了 rank，就等于作业被覆盖了。**
   数据：29 个作业被打成 `degraded`，理由「0 rank(s) observed against 32 expected」——它们跑在没有 agent 的节点上，rank 根本无法被观测。
   现在：`0 观测 ≠ 故障`。`Observed` Condition 分开报 `AgentCovered` / `NoAgent`；`job_compute_stalled` 这类规则对「没有覆盖」的作业拒绝下判断（看得到利用率但没有 step 事实的作业会被明确排除）。

6. **以为：一个条件天然就是一个对象（`GenerateName` 即可）。**
   数据：一夜之间 57 条 `gpu_memory_unattributed` 散在 20 个节点上，其中 10 条是同一个节点；26 条 `training_stalled` 散在 8 个主体上。每一条都是同一个条件又被看见了一次。那张本该说「还有 20 个节点握着调度器看不见的卡」的表，什么也没说。
   现在：对象名由 `(scene, subject)` 派生，唯一性交给 API server；条件复现就复活同一个对象并 `occurrences+1`。一行带计数，而不是十一行。

7. **以为：先验阈值可以先跑起来再说。**
   数据（[CALIBRATION](CALIBRATION.md)，一个 verl 作业、8 小时、103 条 trainer 行）：
   - `rl_phase_imbalance` 要求 gen 占比 ≥ 0.70，实测 **0.069–0.157**，永不触发——这个阈值隐含「生成主导」，而这类负载是**更新主导**（`update_actor` 占 90%）。
   - `rl_divergence` 的 KL 地板 `max(0.05, 3×baseline)`，实测 KL 在 **1e-6 ~ 1e-4**，`max` 永远取 0.05，「相对基线 3 倍」那半句完全失效。
   - `rl_seq_imbalance` 需要的 key 在 `TaskRunnerV1` 那行，不在 `training/global_step` 行，四个序列一个点都没有。
   现在：绝对地板在有相对基线的地方要被消灭；阈值必须按负载形态分档。**这三条结论来自一个作业**，要成为默认值至少还需覆盖预训练/RL/推理三类。

8. **以为：容器里的 root 就是节点的 root。**
   数据：一个 `docker run` 起的 vllm 服务跑 13 个 root 进程，被 uid 规则读成「系统守护进程」——机器上最大的东西藏在 daemon 计数后面。
   现在：容器是单位（`container:<id>`），先于 uid 规则判断。

9. **以为：训练日志在 stdout 里。**
   数据（2026-11-02，全部 114 个在跑的 GPU pod 整日志扫描）：**0/114** 命中任何已知格式；104 个是 Ray worker，整个 stdout 只有 11 行 `ray start --block` 横幅。
   现在：读进程 fd 指向的文件、进程 cwd 下的 run 目录、以及 kubelet 的 per-pod 目录；容器 stdout 那条路干脆不挂。

10. **以为：序列化边界是安全的。**
    数据：`pkg/event` 的一次兼容升级把文本字段重写成枚举，`Text` 被直接丢弃。**单测全过**，因为单测不过 wire；真机 payload 才暴露。
    现在：值带 `Kind`，零值总是写出来（§6④），wire 名字由生产方所在包导出、消费方用常量引用。

11. **以为：`0.65ms` 是个可以打印的数。**
    数据：它是直方图桶的**上界**，真值可能低到它的三分之一。
    现在：打印 `~0.65ms`；`RANKS` 的分母是推导出来的就标 `*`，并在 note 里说「world size 未知，分母是它持有的卡数」。**一个看起来像配置值的推导值，比一个问号更糟。**

12. **以为：futex 等待一定可疑。**
    数据（`bt-fxpan-e8934527-e800`，异步 RL）：16/16 rank 在 `futex_wait_queue`，util p50 只有 0.006%；同一时间 rollout 的 `total_generated_samples` 在涨、`dropped_stale_samples=0`。trainer 等 rollout 队列时本来就阻塞在条件变量上——这是健康流水线的形态，不是死锁。
    现在：util 只用于 `health`（比如 `gpu_straggler`），不再单独决定 `activity`；`rollout_sample` 在窗口内变化就是 `computing`，不看 util 是多少。没有 rollout 事实的作业行为不变。

13. **以为：重复的日志行就是错误风暴。**
    数据（同一个作业）：`[FullyAsyncRollouter][MonitorLoop][Statistics]` 这类状态块被归一化成同一个签名，重复上千次，`log_error_storm` 就报了；真错误一条没有。重复只能证明它在重复，不能证明它是错误。
    现在：`log_error_storm` 的签名必须含 `error` / `exception` / `traceback` / `failed` / `failure` / `panic` / `fatal` / `abort` 之一（大小写不敏感）才计入，周期性状态输出不再算。过滤放在检测器而不是 producer：producer 的职责是「哪些行值得聚合」（它还要把 warning 留给签名视图），一次重复是否构成 incident 是检测器的判断。

---

## 9. 还没有答案的问题

写在最后，因为半年后最需要的可能不是答案，而是「哪些地方我们当时就知道是欠的」。

- **两套实体词汇表并存**：`pod:<uid>` / `container:<id>` 只在 procinv 内部用，从没作为 EntityID 上过 wire；wire 上是 pod 名、`host:...`、`<sched>:<id>`、`pid-<n>`、`node:...`。`podScoped()` 的宽松判断把它们兜住了，但**没有一条测试保证下一个新实体形状不会打破这个假设**。
- **`pid-<n>` 实体是不稳定的**：它只在 cgroup 没带 pod 名时出现，跨重启就变。今天没有消费者依赖它的跨轮稳定性——但这句话本身没有被测试钉住。
- **118/131 个节点没有 agent**：所有 rank 类判定的可信度都受这一条限制。补覆盖的成本不在代码里，在运维里。
- **`pkg/nccl`、`pkg/rdmapeer`、`pkg/uprobe` 都没接进 `cmd/`**：「哪个 rank 打的流」「allreduce 慢不慢」的代码存在，产品里没有。接线成本未知（uprobe 要 attach 到用户库、要处理进程重启、要算窗口）。
- **ES 与 logtail 两条取数路径并存**：ES 关掉时是阶梯式降级，没有端到端测试覆盖「一半节点走 ES、一半走 logtail」这种混合态。
- **阈值只对一个 verl 作业校准过**（§8 第 7 条）。预训练、推理、MoE 三类都没有数据。
