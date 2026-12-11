# Odin 架构与冗余审计

> 只读审计：基线为 `main` 的 `6a9aa20`（`feat/audit2` worktree），审计期间没有改任何代码。
> 方法：`go list ./...` 导入图（生产导入与 test 导入分开做传递闭包）、逐包 `go doc`、全仓 grep、CI/脚本/部署清单与文档交叉核对。
> 范围：38 个 Go 包（含 5 个 `main` 包）、28 个 flag、28 个 `rules/` YAML、4 个 CI job。

## 结论摘要

| 类别 | 条目数 | 一句话结论 |
|---|---:|---|
| 死包 | 6 | 5 个包没有任何二进制 import，1 个（`pkg/storage`）只被死包（及其测试）引用 |
| 重复实现 | 11 | 最重的是 `/proc` 两次 walk、`pkg/insight` 与 `pkg/detector` 两套作业聚合、三套 verl 解析 |
| 过时 | 12 | `rules/`、旧 Helm chart、Rust 时代文档、旧 API 文档仍在 CI/索引/README 里 |
| 未实现 | 10 | `RemediationRequest` 只有 CRD；eBPF/CUPTI/nccl/rdmapeer 有代码但没接进发布二进制 |

计数口径：按“发现条目”计，允许一条同时涉及两类（例如 `pkg/nccl` 既是死包，也是一项未接线的能力）。死包按包计，包内死代码不重复计入死包数。

补充事实：38 个包中，29 个能被两个发布二进制（`odin-agent`、`odin-hub`）到达；3 个 `cmd` 是演示/手工程序；6 个没有任何二进制 import。另有若干“事实死”的包内代码（见①末尾）。

---

## ① 活着的包 vs 死包

判定方法：从 5 个 `main` 包出发，只沿非 test 的 `Imports` 做传递闭包；再单独从所有 `TestImports`/`XTestImports` 做一次闭包，区分“test 用”与“完全没人用”。排除包自身。

| 项 | 类型 | 证据 | 建议 | 风险 |
|---|---|---|---|---|
| `pkg/collector/scheduling` | 死包（完全无人用） | 无任何包 import 它；它自己 import `pkg/storage`、`pkg/types`，`Collector.Run` 监听 Pods/Events 并写旧 storage，但全仓没有构造点。同类能力已由 `pkg/cluster/k8sstatus.go` 的 list+fact 路径覆盖。 | 删 | 丢掉 Volcano gang、PVC、ImagePull、纯 affinity 这几类调度原因的分类，以及旧 storage schema；这些逻辑目前没有运行时入口。 |
| `pkg/jobs` | 死包（完全无人用） | 无任何包 import 它（连 test 也没有）。它实现 PyTorchJob/RayJob/RayCluster 发现、SID 去重、Pod 附着、rank/GPU/log target；`cmd/odin-hub/logwire.go:327` 另有一套只取 SID 的 `discoverActiveJobs`。 | 先记录再删 | 丢掉 Pod 级别的作业→容器→日志 target 设计；如果以后要做“作业对象到 Pod 的完整展开”，这套实现（约 950 行，含测试）是现成参考。 |
| `pkg/nccl` | 死包（完全无人用） | 无任何 import；`README.md:206` 明说“代码在，没接进 agent”。包内有完整的 uprobe 配对、communicator 表、聚合和测试（非测试代码约 1,207 行）。 | 先记录再删 | 丢掉 NCCL 集合级观测（七个符号、rank/peer 归属）的现成实现；这是 README 里明确写出的能力缺口，删掉后只剩设计文字。 |
| `pkg/rdmapeer` | 死包（完全无人用） | 无任何 import；`README.md:205` 明说“有实现、没接进 agent”。非测试代码约 1,076 行。 | 先记录再删 | 丢掉“哪个 rank 开了哪条 RDMA 连接”的 uprobe 实现；与 `pkg/nccl` 同属“设计在、接线不在”的能力。 |
| `pkg/storage/local` | 死包（完全无人用） | 无任何二进制 import；只被自己的测试 import。用 `mattn/go-sqlite3`（`go.mod:7`）做 PVC/SQLite 持久化，而当前架构的持久化是 CRD（etcd）。 | 删 | 丢掉旧的事件/事故/作业 SQLite schema 与查询实现；若未来要做“分钟级之外的历史查询”，需要重新设计（但 CRD 方案已明确替代它）。 |
| `pkg/storage` | 无二进制 import，仅被死包（及其测试）引用 | 只有 `interface.go`（65 行），无自身测试；仅被 `pkg/collector/scheduling`、`pkg/storage/local` 引用，后两者都是死包。 | 删 | 丢掉旧存储接口的抽象；当前没有消费方，删除不会改变运行时。 |

### 包内死代码（不改变上面的“死包”计数）

这些代码在活包里，但没有任何生产调用：

| 位置 | 证据 | 性质 |
|---|---|---|
| `pkg/source/training_log.go` | `NewTrainingLogSource`/`NewTrainingLogSourceAt` 只在自身测试中出现；文件头自述“Kept rather than deleted”，并列出在目标集群上不工作的两个原因。 | 被 `pkg/logtail` 取代的 stdout 日志 tailer。 |
| `pkg/source/ebpf.go`、`ebpf_agg.go`、`sched_bpfel.go`、`ebpf_backend_*.go` | `NewEBPFSource` 在包外 0 引用；`pkg/source/ebpf.go:50-54` 自述“skeleton、block IO kernel 未写、deliberately not wired”。 | 调度延迟 eBPF 源，未接线。 |
| `pkg/source/cupti_kernel*.go`、`cupti_kernel_cgo.c` | `NewCUPTIKernelSource` 仅测试引用；`cupti_kernel_real.go` 需要 `-tags cupti` 和 cgo/libcupti；`pkg/source/CUPTI_IMPLEMENTATION.md` 自述 C++ 部分 TODO。 | CUPTI kernel tracing，未接线。 |
| `pkg/logsrc` 的定位器与 Ray 解析 | `pkg/logsrc/logsrc.go:5` 承诺 Locator，但只有 `Source` 接口（`:58`）和 `Target`（`:44`），全仓没有 `Open` 实现；`Target`/`Stream`/`Kind` 只被死包 `pkg/jobs` 使用；`ParseRayLog`（`parse_ray.go:76`）无生产调用。 | 只有 `ParseVerlStep`/`StripANSI` 是活的；包名和文档比实际能力大。 |
| `pkg/types` 的 Event/Job/Pod 模型 | 只有 `types.Severity` 被死函数 `ParseRayLog` 使用；`types.Event/Job/Pod/HardwareError/SchedulingEvent` 只被死包 storage/scheduling 使用。活的数据模型是 `pkg/event` + `pkg/topology`。 | 旧统一模型，事实死；删 `ParseRayLog` 后会完全消失。 |
| `pkg/detector/peer_deviation.go` | `cmd/odin-hub/main.go:300-307` 明确把注册注释掉（“47 incidents in first two minutes”）；450 行实现 + 测试没有其他调用。 | 已实现但未启用的检测器。 |

---

## ② 重复实现

| 项 | 类型 | 证据 | 建议 | 风险 |
|---|---|---|---|---|
| `pkg/procinv` 与 `pkg/rankinfo`：两次 `/proc` walk | 重复 | 每轮 agent 先 `rankinfo.ScanWithStats`（`cmd/odin-agent/rankflow.go:339`，`pkg/rankinfo/rankinfo.go:335`），随后 `f.procinv.collect`（`rankflow.go:637`，`pkg/procinv/procinv.go:326`）再走一遍 `/proc`。`listPIDs`/`truncatePIDs`/`isDecimal` 在两边逐字节相同（`rankinfo.go:389,412,423` 与 `pkg/procinv/pids.go:16,52,37`）；`parseCgroup`、`podUIDFromSegment`、`normalizePodUID`、`userUIDFromPath`、`validSchedulerID`、`isHexID`、`isHexByte` 也各有一份（`rankinfo.go` 与 `pkg/procinv/classify.go`）。 | 合并 | 两套实现的上限和错误语义不同：rankinfo 有 `Gone/Unreadable/Skipped` 的专门判定，procinv 有 16 worker 池、kernel-thread 集合和 topN。合并会改变 `/healthz` 里 `pids/gone/unreadable/procinv_*` 的含义；必须保留两类计数器并做 golden test。 |
| `pkg/source/rdma.go` 与 `pkg/netobs/host/sysfs.go`：两读 `/sys/class/infiniband` | 重复 | agent 每轮同时调用 `c.rdma.Collect()`（`cmd/odin-agent/main.go:238`）和 `collectNet`→`host.Sysfs`（`:242`，`pkg/netobs/host/sysfs.go:182`）。两者都读 `counters/`、`hw_counters/`、`state/phys_state/rate`，都做 counter delta；`source/rdma.go:235` 的端口计数器发 `link.net`（另有 PCIe/config 事实），`netobs/host` 经 `netobsfact.go` 发 `net.*` 并统一归到 `event.KindLinkNet`。 | 合并 | `RDMASource` 还读 PCIe link/AER、fw_version、numa_node、node_guid、link_layer，`netobs/host` 没有；合并时若只保留 netobs 会丢 PCIe/固件事实，反之会丢 ethtool/UFM 的统一词汇。事件名和消费者（`net_fabric` 检测器）必须一起迁移。 |
| `pkg/source` 与 `pkg/cluster`：节点侧/集群侧边界 | 重复 | 文档边界是清楚的：`pkg/cluster` 的包注释说“Node-local collection lives in pkg/source”。但代码里 `pkg/cluster` 为了 `CounterCache` 反向 import `pkg/source`（`cadvisor.go:26`、`dcgm.go:36`、`nodeexporter.go:26`）；`pkg/insight`（Hub 侧）为了四个 metric 常量 import `pkg/source/ebpfio`（`gather.go:15`、`:626-646`）。共享词汇/计数器没有独立的家。 | 合并 | 把 `CounterCache` 和 wire 常量移到中性包会触及 DCGM/node-exporter/cAdvisor/agent 四个源；如果移到 `pkg/cluster`，agent 会反向依赖集群包；需要新建 `pkg/procfs`/`pkg/metricname` 之类的共享层，改动面不小。 |
| `pkg/insight` 与 `pkg/detector/job_signals.go`：两套每作业聚合 | 重复 | `pkg/insight/gather.go`（1,267 行）和 `pkg/detector/job_signals.go`（900 行）都从同一批事件构造作业级事实：pod→作业 join、卡数、GPU 利用率、step/rollout 进度、wchan、日志签名。`gather.go:32-76` 与 `job_signals.go:58-80` 重复定义 `metricStepIndex`、`metricRolloutSample`、`metricGRUtil`、`metricGPUUtil`、`metricSM`、`metricWchan`、`k8sStatusSource` 等常量。`job_signals.go:15-24` 自述重复是“deliberately not reused”，原因是 `pkg/insight` 依赖 `pkg/detector`（Scene），依赖方向不能反。 | 合并 | 这是本报告里最大的结构性重复：需要把“作业事实”抽成不依赖 Scene 的中性包（或被 `detector` 反向注入），否则 `insight` 和 detector 会继续各自漂移。风险是 2,000+ 行、测试密集，且两边对“未测到/空闲/停滞”的判定必须保持一致。 |
| `pkg/logtail` Parser、`pkg/steplog` Provider、`pkg/logsrc` VerlStep：三套 verl 解析表示 | 重复 | `logsrc.ParseVerlStep`（`parse_verl.go:87`）返回 `VerlStep`；`steplog.Verl.Line`（`providers.go:19`）包一层成 `Marker`；`logtail.parseVerl`（`parse.go:201`）再包一层成 `StepLine`；`logtail.ParseLine`（`:139`）自己再做 rollout→verl→megatron→generic 的优先级分派，和 `steplog.Providers/Detect` 是同一件事的两份实现。`logtail/parse.go:103` 自己承认“mirrors steplog.Provider, duplication is deliberate for now”。 | 合并 | `steplog.Provider` 是 ES 路径（`pkg/logpipe`）的公开契约，`StepLine` 多带 total/tokens/NaN 语义；合并返回类型会波及 logpipe、agent、detector 和大量测试。建议先抽一个“解析结果”结构，再让三个适配器变薄。 |
| `pkg/metrics` 与 `pkg/logtail` 的 `TrainMetric`：同一条 verl 行的两套指标解析 | 重复 | `metrics.Parse`（`metrics.go:146`）按 `" - "` 切分并查 25 项白名单；`logtail.verlTrainMetrics`（`parse.go:305`）用同一分隔符解析 3 个训练键；`logtail/event.go:196` 在发事件时又调用 `metrics.Parse`。同一个原始键 `actor/grad_norm` 在 `metrics` 里映射成 `rl.grad_norm`，在 `TrainMetric` 里映射成 `train.grad_norm`。两者的 NaN/Inf 策略相反：`metrics` 丢弃，`TrainMetric` 保留并用文本编码。 | 合并 | 合并必须保留两个 canonical 名（detector 分别消费 `rl.*` 和 `train.*`），并保留“NaN 要能过 wire”的编码；否则 RL 检测器会静默丢信号。建议统一成一个字段扫描器，策略作为参数，而不是删掉其中一个名字。 |
| `pkg/jobs` 与 `cmd/odin-hub/logwire.go`：作业发现 | 重复 | `pkg/jobs.Discoverer.List`（`discover.go`）和 `logwire.go:327 discoverActiveJobs` 都 list PyTorchJob/RayJob/RayCluster、按 `SidLabels` 取 SID、按 SID 去重；`pkg/jobs` 还多做了 ownerReferences 去重和 Pod 附着，但完全没人调用。 | 删（删死的那份） | 活的那份只取 SID，不展开 Pod；如果以后要用 `pkg/jobs` 的 Pod/rank/GPU 逻辑，需要先把它接进 topology/insight，而不是直接删。当前删掉不改变运行时。 |
| `pkg/collector/scheduling` 与 `pkg/cluster/k8sstatus.go`：Pod/Event 生命周期 | 重复 | 前者 `Run` 用 watch 监听 Pods/Events，`ParseSchedulingMessage` 分类 FailedScheduling/Volcano/PVC/ImagePull；后者 `Scrape` 每轮 list Pods/Events，`k8sStatusReasons` + `podEventFact` 产出 `pod.event` 事实。两者都做 pod→sid 归属，只是一个写旧 storage、一个发事件。 | 删 | `k8sstatus` 只保留了 `k8sStatusReasons` 白名单里的 reason；Volcano gang 的 `GangSize/GangScheduled` 等结构化字段在活路径里没有等价物。若要保留调度学，先把 taxonomy 迁到 `k8sstatus`，否则删掉就丢了。 |
| `pkg/cluster/dcgm.go` 与 `pkg/cluster/promtext.go`：两套 Prometheus text 解析 | 重复 | `dcgm.go:107 parseMetrics` 自己 `bufio.Scanner` + `strings.SplitN("{")` + `parseLabels`；`promtext.go:33 ParsePromText` 也被 node-exporter/cAdvisor 使用，注释明确说“handles the three shapes real exporters emit, which the DCGM-specific parser in dcgm.go does not”。两者都解析 labels、value、尾随 timestamp，且共用 `parseLabels`。 | 合并 | DCGM 的 `DCGM_FI_DEV_/PROF_` 前缀过滤、gauge/fault 的零值策略、`gpu/UUID/pod/namespace` 标签缺省处理都在 `parseMetrics` 里；改用通用 parser 后这些要作为后处理保留，否则 GPU 指标会静默减少。 |
| `pkg/source/training_log.go` 与 `pkg/logtail`：两个日志文件 tailer/parser | 重复 | `training_log.go` 从 `/var/log/containers` 找日志、按正则抓 rank/step；`pkg/logtail` 从 `/proc/<pid>/fd`、cwd、`/var/log/pods` 三路发现，再用 `ParseLine` 解析 step/metrics。前者没有任何生产调用，只有自身测试。 | 删 | 丢掉“stdout 里打印 step 的框架”的解析器（PyTorch DDP/DeepSpeed/Ray 正则）；但文件头已说明目标集群 0/114 命中，且 logtail 已覆盖文件路径。若未来有纯 stdout 集群，需要重新加。 |
| `pkg/types` 的 Event/Job/Pod 与 `pkg/event`/`pkg/topology`：两套数据模型 | 重复 | `pkg/types` 定义统一 Event/Job/Pod/HardwareError/SchedulingEvent；活路径用 `pkg/event.Event` + `pkg/topology.Index` + `v1alpha1`。`types` 的字段（Layer、ApplicationPhase、TimelineFile 等）只被死 storage/scheduling 使用。 | 删 | 旧模型里有 Layer/Phase/Timeline 这套分层语义，活路径用 event.Kind/JobInsight.State 表达；删掉会丢失一套“三层责任边界”的建模，需要先在 docs 记录映射。 |

---

## ③ 已废弃但仍被 CI 或文档引用

### `rules/` 与 CI job

| 项 | 类型 | 证据 | 建议 | 风险 |
|---|---|---|---|---|
| `rules/` 28 个 YAML + 2 个 CI job | 过时 | 28 个 YAML = 15 个平铺规则 + 12 个 pack 规则 + `manifest.yaml`。`rules-change-gate`（`.github/workflows/ci.yml:41`）和 `rules-validate`（`:57`）在每次 push/PR 仍运行；`rules-validate` 的 14 个 fixture 全部通过（本次复跑确认）。但全仓 Go 代码没有任何地方读 `rules/`（grep 只命中注释/测试），`pkg/detector` 是硬编码检测器。`manifest.yaml` 仍把 core/nvidia/ascend/k8s 四个空目录标成 enabled；`rules-change-gate` 禁止新增平铺规则，但 15 个平铺 legacy 规则仍在。 | 先记录再删 | 规则包承载了“场景 catalog/阈值/严重度”的业务知识，删掉会丢失与 papers/INCIDENT_CATALOG 的对应关系；CI 门禁也会消失。先记录哪些规则已被 Go detector 替代、哪些仍是未来需求，再删 YAML 和两个 job。 |
| `deploy/README.md` 的旧控制面描述 | 过时 | `:63-69` 写 8080 WebSocket、8081 HTTP API、`/api/v1/ps`、`--enable-k8s-controller`、`--allow-execute`、`--enable-operator`、`/api/v1/diagnose`；当前 hub 只有 8080 的 `GET /api/v1/jobs` 和 `/healthz`（`cmd/odin-hub/jobsapi.go:39,218-219`），没有 WebSocket、8081、诊断/驱逐 API。 | 删 | 部署者按这份文档会传未定义 flag 导致 CrashLoop；文档里还写有“自动隔离/驱逐”的安全策略，删前应把“不做 remediation”的决策记录到 SECURITY/CONTRIBUTING。 |
| `charts/odin-infra` + `docs/quickstart.md` 的 Helm 路径 + `RELEASE.md` | 过时 | `charts/.../hub-deployment.yaml:28-37` 传 `--ws-listen`、`--http-listen`、`--rules-dir`、`--event-buffer-size`、`--enable-k8s-controller`，这些 flag 在 `cmd/odin-hub` 一个都没定义；Go `flag` 遇到未定义参数直接退出。`values.yaml` 还部署 privileged agent、`odin-probe-rdma-mock.py`、`ws://` hub URL。`docs/quickstart.md:62` 仍推荐 `helm install`，`RELEASE.md:21` 仍把 chart 当发布物。 | 删 | Helm 部署路径彻底失效；若组织只用 Helm，需要重写 chart（本报告不建议保留旧 chart，因为旧值全是 Rust/WebSocket 模型）。删前记录 Helm 用户的替代路径（kustomize）。 |
| `docs/API_SCHEMAS.md` | 过时 | `:5,20,36,59` 定义 `/api/v1/health`、`/api/v1/why`、`/api/v1/incidents`、`/api/v1/diagnose`；实际只有 `/api/v1/jobs` 和 `/healthz`。 | 删 | 对接方会按旧字段实现；删前把 `METRICS.md` 里现行 `/api/v1/jobs` schema 指为唯一契约。 |
| Rust 时代文档集 | 过时 | `docs/WORKSPACE_ARCHITECTURE.md:3`、`docs/RULES_ENGINE.md:3`、`docs/EBPF_NETWORK_PROBE.md:3`、`docs/PERFORMANCE.md:3`、`docs/COMPATIBILITY_MATRIX.md:3` 都带“写于 Rust 版本、待重写”；`docs/SIGNALS.md:20` 仍写 `StateGraph::process_event`。`docs/INDEX.md:3` 却声称“只保留当前版本可用的文档”。 | 先记录再删 | 这些文档记录了 Rust 原型的 graph/rule/signal 设计，与 papers 的 L0-L5 映射有关；整篇删会丢设计史。建议把“哪些概念被 Go 版替代”记进 ARCHITECTURE/IMPLEMENTATION，再删旧文。 |
| `docs/INCIDENT_CATALOG.md` 的未来端点 | 过时 | `:116` 计划 Hub 增加 `/api/v1/scenes` 与 `/api/v1/incidents`；这两个端点不存在。正文的 12 seed scenes/40+ 扩展也不是当前代码状态。 | 先记录再删 | 事故 taxonomy 和 seed scene 是有价值的领域知识；删前把仍然有效的 scene 与 `pkg/detector` 的映射保留下来。 |
| `docs/ARCHITECTURE.md` 的数量与 eBPF 描述 | 过时 | `:20,:90` 写“16 个检测器”；`cmd/odin-hub/main.go:289-378` 实际注册 23 个（另有 `PeerDeviation` 注释掉）。`:41` 把三个 kprobe 列为数据源，但默认构建没有 `-tags ebpf`（见④）。 | 先记录再删 | 这是主架构文档，不能整篇删；只删过时的数字/eBPF 段落，并把“默认不含 eBPF”写清楚。否则读者会以为节点上已经在跑三 kprobe。 |
| `ARGUS_IMPLEMENTATION.md` | 过时 | `:14,:223,:230` 引用不存在的 `pkg/detector/log_pattern.go`、`pkg/detector/log_pattern_parallelism_test.go`；`:254` 引用 `pkg/source/mysql_task_config.go`（实际只剩 `.bak`）；`:219` 声称 `cmd/odin-agent/main.go` 已集成 CUPTI，实际没有引用。 | 先记录再删 | 它记录了 ARGUS L2/L3 的落地/未落地决策；删前把“CUPTI 未接线、log_pattern 已并入 log_storm”等修正写进 docs/papers 或 IMPLEMENTATION。 |
| `README.md` 的两处事实错误 | 过时 | `:104` 说 `/api/v1/jobs` 来自 `feat/jobsapi` 且“尚未合入 main”，但 main 已包含 `cmd/odin-hub/jobsapi.go`（提交 `f2a8fa7` 在 main 上）；`:225` 说 `api/v1alpha1` 有 `RemediationRequest` 的 Go 类型，实际只有 deploy 里的 CRD。 | 删 | 只删这两句，不影响正文结构；删前确认 `RemediationRequest` 是否还有近期实现计划。 |
| 仓库根的两个二进制 | 过时 | `ark-agent` 是 46 MB ELF，`kubectl` 是 360 KB ELF，都被 git 跟踪；`ark-agent` 来自 `71757df refactor: rename Ark to Odin`，全仓无文本引用；`kubectl` 无构建/脚本引用。 | 删 | `ark-agent` 可能是旧 Ark 的交付物；删前确认没有人靠仓库里的这份二进制做回滚。`kubectl` 更像误提交。 |
| `pkg/source/mysql_task_config.go.bak` 与一批过期注释 | 过时 | `.bak` 被 git 跟踪，import 的 `go-sql-driver/mysql` 不在 `go.mod`；`pkg/source/proc.go:34`、`pkg/source/rdma.go:41` 说 agent 不存在（实际 `cmd/odin-agent` 已有）；`pkg/source/ebpf.go:53-54` 说 agent 没有 BPF 能力（`deploy/agent-daemonset.yaml:100` 已给 BPF/PERFMON）；`deploy/agent-daemonset.yaml:135` 说日志从 ES 取（实际 agent 已接 logtail）；`deploy/Dockerfile.hub:27` 说 hub 不监听（实际 8080 jobs API）。 | 删 | 这些注释是设计约束的“口头合同”，删前把仍然有效的约束（只读、无 ptrace、agent 不持 K8s 客户端）保留到 ARCHITECTURE；只删与代码矛盾的句子。 |
| `cmd/test-agent` | 过时 | `cmd/test-agent/main.go` 是手工 smoke 脚本（RDMA/dmesg/NCCL/dcgmi），不 import 任何项目包，不参与 CI/部署；`docs/quickstart.md:26` 仍让读者用它验证解析逻辑。 | 删 | 丢掉一个“无 GPU 机器上手工冒烟”的入口；如果还需要，应改成 `go test` 或 `cmd/odin-agent -once`，而不是单独一个假 agent。 |

### CI job 对照（逐项回答）

| CI job | 对应物是否还在 | 结论 |
|---|---|---|
| `go` | 在 | 正常跑 `gofmt/build/vet/test`；但只测默认 tag，不覆盖 `-tags ebpf` 与 `cupti`，所以本报告④里的 eBPF/CUPTI 死代码不会被它发现。 |
| `rules-change-gate` | 在 | 脚本和 `rules/` 都在，功能正常；但它守的是一个没有 Go 读取方的规则库，且“禁止新增平铺规则”与 15 个现存平铺规则并存。 |
| `rules-validate` | 在 | 14 个 fixture 全部通过；同样只验证结构，不验证运行时。 |
| `doc-links` | 在 | `check-doc-links.sh`/`check-doc-index.sh` 都通过，但只查 Markdown 链接目标是否存在；不查正文声明的端点/flag/路径，所以旧 API 文档、Rust 文档都能通过。 |

**没有“job 对应文件已消失”的情况**：3 个脚本都存在，4 个 job 都能跑。真正的问题是其中 2 个（rules）对应的子系统已经不在运行时，另 1 个（doc-links）只做链接存在性检查。

### `docs/*.md` 引用但不存在的路径

CI 的链接检查通过，因为以下大多是反引号里的代码路径或正文路径，不是 Markdown 链接：

| 文档 | 缺失路径 | 说明 |
|---|---|---|
| `ARGUS_IMPLEMENTATION.md:14,223,230` | `pkg/detector/log_pattern.go`、`pkg/detector/log_pattern_parallelism_test.go` | 文件已不存在；相关逻辑现在在 `pkg/detector/log_storm.go` / `job_signals.go`，但文档仍按旧文件描述。 |
| `ARGUS_IMPLEMENTATION.md:254` | `pkg/source/mysql_task_config.go` | 只剩 `pkg/source/mysql_task_config.go.bak`。 |
| `docs/WORKSPACE_ARCHITECTURE.md:10-13` | `Cargo.toml`、`core/`、`agent/`、`hub/` | Rust workspace 结构，当前仓库没有这些路径。 |
| `docs/EBPF_NETWORK_PROBE.md:13` | `odin-probe-ebpf/` | Rust eBPF 子项目，当前仓库没有。 |
| `docs/RULES_ENGINE.md:195` | `StateGraph` / 规则引擎代码 | 当前 Go 代码没有对应类型；文中命令 `cargo run ...` 也不可执行。 |
| `RELEASE.md:5` | 根 `Cargo.toml` | 当前是 `go.mod`；发布指南仍写 Cargo workspace。 |

---

## ④ 声明了没有实现的

| 项 | 类型 | 证据 | 建议 | 风险 |
|---|---|---|---|---|
| `RemediationRequest` 只有 CRD | 未实现 | `deploy/crd-remediation-request.yaml`、`deploy/operator-remediation-sample.yaml`、`deploy/kustomization.yaml:14`、`deploy/rbac.yaml:100-106` 都在；`api/v1alpha1` 没有 `RemediationRequest` Go 类型，全仓没有 controller/reconciler，也没有 `--enable-operator` flag。`README.md:225` 和 `deploy/README.md:69` 仍宣称有 Go 类型/Operator 模式。 | 先记录再删 | CRD/RBAC 是“声明式处置”的接口契约，删掉会丢 L5 的设计入口；但保留一个没有 controller 的 CRD 会让用户提交 CR 后永远停在 Pending。先记录 L5 的 dry-run/审计/冷却决策，再决定删 CRD 还是补 controller。 |
| 文档/chart 里的 7 个 flag 不存在 | 未实现 | `--ws-listen`、`--http-listen`、`--rules-dir`、`--event-buffer-size`、`--enable-k8s-controller`、`--enable-operator`、`--allow-execute` 只出现在 `deploy/README.md` 和 `charts/.../hub-deployment.yaml`；实际 28 个 flag（`cmd/odin-hub/main.go:46-62`、`cmd/odin-agent/main.go:70-85`、`logwire.go:62-68`）全部被读取，0 个“注册后没读”。 | 删 | 删文档/chart里的幽灵 flag 不会改变运行时；但如果有外部部署脚本已经复制了这些参数，需要先通告。 |
| eBPF IO/TCP 路径默认不编入二进制 | 未实现 | `cmd/odin-agent/ebpffact_stub.go:1` 是 `//go:build !ebpf`，`ebpffact_ebpf.go:1` 是 `//go:build ebpf`；`deploy/Dockerfile.agent:20`、`Makefile:12`、`.github/workflows/ci.yml:33` 的 `go build` 都没有 `-tags ebpf`。`deploy/agent-daemonset.yaml:100-101` 却授予 BPF/PERFMON；`README.md:115` 和 `docs/ARCHITECTURE.md:41` 宣称三个 kprobe 在跑。本次实测 `go build -tags ebpf ./...` 能过，但仓库没有构建路径使用它。 | 先记录再删 | 要么把 `-tags ebpf` 加进 Dockerfile/Makefile 并验证内核兼容性，要么删除 eBPF 代码并从 DaemonSet 收回 BPF/PERFMON。保留“文档说在跑、二进制里是 stub”是当前最坏的组合：节点付出 capability，数据却永远为空。 |
| `pkg/source.EBPFSource`（sched 延迟）未接线 | 未实现 | `pkg/source/ebpf.go:50-54` 自述 skeleton、block IO kernel 未写、未接 `cmd/odin-agent`；`NewEBPFSource` 在包外 0 引用；`ebpf_agg.go` 只有测试。 | 先记录再删 | 丢掉调度延迟直方图和聚合器的设计/测试；它与 `ebpfio` 是两套 eBPF 实现（一个 sched，一个 IO/TCP），保留哪套需要架构决策。 |
| CUPTI kernel tracing 未接线 | 未实现 | `pkg/source/cupti_kernel.go:117,134` 的构造器只被测试引用；`cupti_kernel_real.go:1` 需要 `-tags cupti` + cgo/libcupti；`CUPTI_IMPLEMENTATION.md` 自述 C++ 部分 TODO；`ARGUS_IMPLEMENTATION.md:219` 却写“已集成到 cmd/odin-agent”。 | 先记录再删 | 丢掉 ARGUS L3 的 kernel 级 tracing 设计（KDE 压缩、W1 距离、CDF）；`kernel_cdf.go`/`kernel_anomaly.go` 和 demo 仍在，删 CUPTI 后 demo 只剩模拟数据。 |
| `pkg/logsrc` 的 Locator 没有实现 | 未实现 | `pkg/logsrc/logsrc.go:5` 承诺“a Locator tries each in order”，实际只有 `Source` 接口（`:58`）和 `Target`（`:44`），全仓没有 `Open(ctx, Target)` 实现；`Target/Stream/Kind` 只被死包 `pkg/jobs` 使用。 | 先记录再删 | 丢掉“容器 stdout/节点文件/redirect 三种日志源按优先级尝试”的抽象；当前 `pkg/logtail` 已经用三路发现实现了同一目标，删前应把两者的覆盖差异（kubelet 日志、pod 目录）记下来。 |
| `pkg/nccl` / `pkg/rdmapeer` 未接进 agent | 未实现 | 无任何 import；`README.md:205-206` 明说“有实现、没接进 agent”。两包合计非测试代码约 2,283 行，uprobe 后端/符号表/配对/聚合/测试都完整。 | 先记录再删 | 与①的“死包”重叠计数。删掉会丢失 NCCL 集合级观测和 RDMA 连接归属的实现；保留则继续维护两套没有运行时的 uprobe 代码。需要明确“近期是否接线”，否则建议先记录设计再删。 |
| `PeerDeviationDetector` 被注释掉 | 未实现 | `cmd/odin-hub/main.go:300-307` 注释说明它在生产两分钟开了 47 个 incident，注册被注释；`pkg/detector/peer_deviation.go` 450 行 + 测试没有其他调用。 | 先记录再删 | 丢掉“跨 GPU 功率/tensor 活动比较”的检测器，以及那次误报的校准数据；这些数据对未来重做 peer 比较有价值，应先记录阈值/误报原因。 |
| Ascend NPU 错误码是占位符 | 未实现 | `pkg/event/classify.go:153-162` 写 `TODO: Fill with real codes from Huawei docs`，并注明 `Placeholder examples (NOT REAL, user must fill)`；`ascendTable` 里的 `0x8000001` 等不是真代码。 | 先记录再删 | 如果 NPU 事件真的命中这些占位码，会按错误的 ECC/DeviceLost/Interconnect 语义分类；删掉占位符比保留假映射更安全，但会暂时失去 NPU 分类。 |
| `Coverage.Missing` / `Coverage.Blind` 永远为空 | 未实现 | `api/v1alpha1/incident_types.go` 的字段注释明确说“Both are empty, and stay empty until something can produce them”；`cmd/odin-hub/main.go:1133` 的 `coverageOf` 只根据 evidence 填 `Used`，不填 Missing/Blind。 | 先记录再删 | 删字段会丢掉“这份结论没看过哪些源”的显式位置；保留则消费者可能把空数组读成“没有缺失”。无论删留，都要在 API 文档写清空值的语义。 |

### 明确为 0 的检查项

- **`api/v1alpha1` 里“有类型定义但没有控制器”的 Kind：0 个。** 只有 `Incident` 和 `JobInsight` 两个 Kind，且都有写入方：`Incident` 由 `cmd/odin-hub/main.go` 的 `incident.Tracker` 路径写，`JobInsight` 由 `pkg/insight/reconcile.go:215-291` 的 `Reconciler` 写。仓库没有 controller-runtime manager，两个“控制器”是手写 reconcile，不是 `.SetupWithManager`。
- **定义了但从没被读的 flag：0 个。** 共 28 个注册 flag，全部在代码中有读取点；其中 `-log-window`/`-log-max-docs` 只在 ES 路径启用时生效，但确实被 `trainingLogConfig` / `applyFlagOverrides` 读取。
- **`TODO/FIXME/Deprecated` 标记：6 个 TODO，0 个 FIXME，0 个 `// Deprecated:`。** TODO 分布在：`cmd/odin-hub/main.go:5`（query Prometheus，但当前架构明确不要 Prometheus）、`pkg/source/cupti_kernel.go:122,192`、`pkg/source/cupti_kernel_real.go:113`、`pkg/collector/scheduling/collector.go:262`、`pkg/event/classify.go:153`。前五个都在死代码/死包里，只有 NPU 占位码这一条在活路径上。

---

## 架构现状

### 二进制

`go list ./...` 有 5 个 `main` 包，其中只有 2 个是发布件：

1. **`odin-agent`**（`cmd/odin-agent`）——每节点一个的 DaemonSet，hostPID + hostNetwork，监听 `:9101` 的 `/events` 与 `/healthz`。它不持有 K8s 客户端，也不向 Hub 推送；Hub 主动拉。
2. **`odin-hub`**（`cmd/odin-hub`）——单副本控制面，抓取所有 agent/exporter，跑检测器，写 Incident/JobInsight CRD，并在 `:8080` 提供只读 `GET /api/v1/jobs` 与 `/healthz`。
3. `cmd/kernel-anomaly-demo`、`cmd/parallelism-demo`——演示 `pkg/detector` 的 ARGUS L3 和 `pkg/topology` 的并行组逻辑，不参与部署。
4. `cmd/test-agent`——手工 smoke 脚本，不 import 项目包，不是真的 agent。

### `odin-agent` 的依赖与数据流

依赖（生产）：`pkg/event`、`pkg/flow`、`pkg/hostjob`、`pkg/jobconfig`、`pkg/logtail`、`pkg/netobs/host`、`pkg/procinv`、`pkg/rankinfo`、`pkg/source`、`pkg/source/ebpfio`（仅 `-tags ebpf`）、`pkg/steplog`、`pkg/vmexport`。

一轮采集（`cmd/odin-agent/rankflow.go` 的 `factSource.collect`）：

- `rankinfo.ScanWithStats` 走 `/proc`，产出 pid→RANK/CUDA_VISIBLE_DEVICES/uid/cgroup/pod UID/调度器 job id 的 binding；
- 用 binding 派生 rank 事实、pod/host 实体、user 事实、GPU 设备事实（同一轮 `readFDs` 同时读 socket inode 和 device 节点）；
- `flow.ReadMany` 用同一批 fd 结果解析 `/proc/net/tcp{,6}`，产出 TCP peer 事实；
- `jobconfig.Discoverer` 通过 `/proc/<pid>/root` 读 Hydra 配置，产出并行度/step 预算/序列长度；
- `logtail.Discover/Tailer` 从 `/proc/<pid>/fd`、cwd、`/var/log/pods` 三路找日志，解析 step/metric/checkpoint；
- `source.RDMASource` 读 `/sys/class/infiniband` 的 counters/hw_counters/PCIe，`netobs/host` 再读同一棵树 + ethtool，产出 `link.net`/`net.*` 事实；
- `source.ProcSource` 读 `/proc/<pid>/stat`、cgroup，产出进程状态/线程/CPU 事实；
- `procinv.Inventory` 再走一遍 `/proc`，产出全节点进程清单和 topN；
- 可选 `vmexport` 把本轮有界聚合推到 VictoriaMetrics。

输出是 `{"node", "read_at", "reads", "count", "events", "stats"}` 的 JSON；Hub 按节点 IP + 9101 拉取。

### `odin-hub` 的依赖与数据流

依赖（生产）：`api/v1alpha1`、`pkg/cluster`、`pkg/config`、`pkg/detector`、`pkg/event`、`pkg/incident`、`pkg/insight`、`pkg/jobconfig`（只读常量）、`pkg/logpipe`、`pkg/logtail`（只读常量）、`pkg/topology`。

一轮检测：

- `pkg/cluster` 的 scraper 并行抓：`agent`（HTTP）、`dcgm`、`node-exporter`、`cAdvisor`、`k8s-status`（Pods/Events list）、`ufm`（可选）、`elasticsearch`（可选，经 `pkg/logpipe` 变成 step/metric 事件）；
- `pkg/topology` 每 5 分钟全量重建 device→pod→workload→rank 索引（`pkg/topology/k8s.go`），失败时保留旧索引；
- 23 个 detector（`cmd/odin-hub/main.go:289-378`）消费本轮事件 + topology，产出 `detector.Scene`；
- `pkg/incident.Tracker` 把 Scene 归并成 `(scene, subject)` 稳定的 `Incident`，只 create 一次，之后 patch status；
- `pkg/insight.Reconciler` 用同一批事件 + topology + config 生成每作业 `JobInsight`，每轮重写 spec，结束后标记/删除；
- `cmd/odin-hub/jobsapi.go` 把内存里这一轮的 `insight` 快照序列化成 `/api/v1/jobs`。

持久化只有 CRD（etcd）。没有数据库、没有 Prometheus、没有 WebSocket；`pkg/storage`/`pkg/storage/local` 不在任何数据流里。`rules/` 也不在数据流里——检测逻辑全是 Go 硬编码。

### 数据从哪流到哪（一句话版）

节点 `/proc`、`/sys`、进程自己写的日志 → `odin-agent` 的 facts/events（HTTP 拉取）→ Hub 的 `pkg/cluster` 汇合 DCGM/cAdvisor/node-exporter/k8s-status/UFM/ES → `pkg/topology` 做归属 → `pkg/detector` 出 Scene → `pkg/incident` 写 Incident；同一批事件经 `pkg/insight` 聚合成 JobInsight，再由 `/api/v1/jobs` 暴露。eBPF、nccl、rdmapeer、CUPTI、rules、storage 都不在这条链上。

---

## 我认为最值得删/合并的三处

### 1. 删掉“旧持久化 + 旧调度 + 旧作业发现”这一整簇

**包含**：`pkg/storage`、`pkg/storage/local`、`pkg/collector/scheduling`、`pkg/jobs`、`pkg/types`，以及 `go.mod` 里的 `mattn/go-sqlite3`。

**删了会少什么**：少 5 个没有运行时入口的包、约 1.9k 行非测试代码（连同测试约 2.8k 行）、一套 SQLite/PVC schema、一套 Volcano/PVC/ImagePull 调度分类、一套 PyTorchJob/RayJob→Pod 的完整展开，以及一套 Event/Job/Pod 统一模型。

**风险**：这些代码里有真实的领域知识（调度失败的结构化原因、Pod 级日志 target、三层责任边界）。删之前应把“哪些字段被 `pkg/cluster/k8sstatus.go` + `pkg/event` + `pkg/topology` 替代、哪些仍是未来需求”写进 docs；否则以后要做历史查询或 Pod 级作业展开时会重新发明。当前运行时不受影响。

### 2. 合并 `pkg/procinv` 与 `pkg/rankinfo` 的 `/proc` walk

**删了/合并会少什么**：每轮少一次完整 `/proc` 目录遍历，少 10 个重复的 cgroup/pod UID/uid/PID 辅助函数，`/healthz` 的进程计数会从两套变成一套。

**风险**：两套的边界不同——rankinfo 只关心 rank 绑定，错误分类是 `Gone/Unreadable/KernelThreads`；procinv 关心全节点清单，有 16 worker 池、topN、CPU 基线、kernel-thread 集合。合并时若直接让 procinv 复用 rankinfo 的 binding，会丢掉“没有 rank 的进程”；若让 rankinfo 复用 procinv 的 pool，会改变 rank 读取的并发/权限行为，并可能让 `/healthz` 的 `pids/gone/unreadable` 数字变化。建议先抽一个共享 `procscan`（只负责“列 pid + 读 stat/cgroup/environ + 错误分类”），两个包各自保留语义，再逐步收拢；不要一步合并。

### 3. 合并日志栈：`training_log`、`logsrc` 定位器、`metrics`/`TrainMetric`、三套 verl 解析

**删了/合并会少什么**：少一个没人调用的 stdout tailer（`pkg/source/training_log.go`）、一个没有实现的 Locator 接口（`pkg/logsrc` 的 `Source`/`Target`/`Stream`）、一条重复的指标解析路径（`pkg/metrics` vs `logtail.TrainMetric`），以及 `logtail`/`steplog`/`logsrc` 三套 `VerlStep`/`StepLine`/`Marker` 表示。

**风险**：这是“行为最容易漂移”的一块。`steplog.Provider` 是 ES 路径的契约，`logtail.StepLine` 多带 total/tokens/NaN，`metrics` 和 `TrainMetric` 对 NaN 的处理相反（一个丢弃、一个保留并文本编码）。合并必须保留两个 canonical 指标名（`rl.*` 和 `train.*`）和 NaN 的 wire 编码，否则 RL 检测器会静默丢信号。建议分三步：先删 `training_log.go`（无调用），再把 `logsrc` 的 verl 解析收进 `logtail` 并让 `steplog` 只做适配，最后统一 `metrics`/`TrainMetric` 的字段扫描器；每步都用现有 wire 测试兜底。

**荣誉提名**：`pkg/nccl` + `pkg/rdmapeer` + `pkg/source/ebpf.go` + CUPTI 合计约 4k 行未接线代码。它们不是“坏代码”，而是“设计资产”；如果近期没有接线计划，建议按上面的“先记录再删”处理，而不是继续让它们以死包形式参与编译和测试。

---

## 验证与工作区状态

本次审计只新增 `docs/ARCH_AUDIT.md`，没有改代码、没有删文件。验收命令与结果见提交说明；本文件写完后执行：

```text
go build ./...          # 通过
go vet ./...            # 通过
go test -count=1 ./...  # 通过
git status --short      # 只有 docs/ARCH_AUDIT.md
```

一个已知的 CI 副作用：`scripts/check-doc-index.sh` 要求 `docs/*.md` 都出现在 `docs/INDEX.md` 中；本文件新增后若不在 INDEX 加一行，该检查会失败。按要求本次只改 `docs/ARCH_AUDIT.md`，没有改 INDEX；合并前需要补一行索引。
