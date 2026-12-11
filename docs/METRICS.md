# 作业指标：先问问题，再看字段

这不是字段字典。每一节是一个要被回答的问题，问题下面是能回答它的字段，带单位和 `null`
的含义。字段的完整形状在端点响应里（`GET /api/v1/jobs`）；这里只讲怎么读。

同一份数据有四个入口：

- `kubectl get jobinsights [-o wide]` —— 活着的作业一屏，找哪一行不对劲
- `kubectl get jobrecords` —— 最近 24 小时结束的作业，查历史
- `kubectl get jobinsight <name> -o yaml` 的 `.spec.notes` —— 那个作业的"为什么"
- `GET http://odin-hub.odin-system:8080/api/v1/jobs` —— 同样的数，给程序和 LLM 读

## 活的是 JobInsight，历史是 JobRecord

以前只有一个 `JobInsight`：活的和结束的都在里面，结束的那条冻结后保留 24 小时。这套表在
`kubectl get` 下是坏的，而坏的原因不在显示层：kubectl 默认既不能按状态过滤、也不能按结束
时间排序，于是所有跑过的作业永远压在活作业上面，"今天哪些作业在跑"要人肉在一屏历史里找。

解法是把生命周期拆开，因为**活视图和档案本来就是两种东西**：

| | `JobInsight` | `JobRecord` |
|---|---|---|
| 什么时候存在 | 作业活着的时候 | 作业结束后 24 小时 |
| 写几次 | 每轮重写 | 写一次，冻结 |
| status | 有（phase / 展示列 / conditions） | **没有** |
| 对象名 | sid 规范化 | 同一个名字：先写 record，再删 insight |
| 默认查询 | `kubectl get jobinsights` 天然只有活作业 | `kubectl get jobrecords` 显式查历史 |

关键不变量：**同一时刻，一个作业要么有一条 JobInsight，要么有一条 JobRecord，不会两个都
没有**。写路径的顺序是先 Create JobRecord、再 Delete JobInsight：中间崩了，insight 还在，
下一个进程接着写；反过来就会在崩溃窗口里丢掉这个作业的全部历史。record 的名字就是
insight 的名字，所以重试的 Create 只会拿到 AlreadyExists，不会写出第二条档案。

`JobRecord` 的字段是 `JobInsightSpec` 里结束后仍然有意义的子集：身份（sid / user /
jobType / framework / namespace）、规模（nodes / cards / ranksObserved）、进度
（stepLast / stepTotal）、卡的表现（gpuUtilP50 / gpuUtilP99 / gpuLowCards）、以及结束的
证据（startedAt / endedAt / finishReason / finishDetail）和关联的 Incident 名。只描述
某一轮的测量（延迟、wait channel、notes、conditions）不进来：它们是对一个没人能重读的
瞬间的断言。

`STEP` 和 `DURATION` 是渲染后的字符串，放在对象的 `odin-step` / `odin-duration` 注解里。
CRD 的 printer column 只能求值一个 JSONPath，拼不了 `1200/5000`，也算不了两个时间戳之差；
注解在写对象时生成一次，和它渲染的 spec 字段永远一致。用注解而不是 spec 字段，是因为
spec 是作业的证据，时长只是其中两个字段的显示形式。

`StartedAt` 取的是 **JobInsight 的创建时间**——Odin 第一次有证据这个作业在跑的那一轮，
不是平台记录的提交时间。`EndedAt` 是判定结束的那一轮（CR 终态，或事实消失满 3 轮宽限期）。


## 问题索引

| 我想知道 | 先看 | 再看 |
|---|---|---|
| 作业在做什么？ | `activity` | `notes` |
| 作业有问题吗？为什么？ | `health` | `reasons` + `notes` |
| 是没在算，还是算了不前进？ | `devices.util_p99` | `progress.step` / `progress.wall_ms` |
| 是不是我们看不见？ | `coverage.witnesses` | `coverage.pods` / `ranks.observed` |
| 哪张卡拖后腿？ | `LOW` 列 | `notes` 里的 `low cards:` 行 / `devices.outliers` |
| 网络有问题吗？ | `NET` 列 | `net.fabric_signals` / `net.tcp_retrans` |
| 数据读得慢不慢？ | `io.read_lat_p99_us` | `io.read_lat_p50_us` |
| 作业跑在哪、多大？ | `coverage.nodes` | `ranks.*` / `devices.count` / `type` |
| 有事故吗？ | `incidents` | `kubectl get incidents` |
| 这个 `null` 是什么意思？ | `notes` | `coverage.witnesses` |

## 作业在做什么？有问题吗？

状态拆成两个正交维度，因为一个枚举回答不了两个问题：

| 维度 | 取值 | 回答 |
|---|---|---|
| `activity` | `computing` / `waiting` / `idle` / `ended` / `unknown` | **它在做什么** |
| `health` | `ok` / `degraded` / `failed` / `unknown` | **有没有问题** |

旧模型把两件事压进一个 `state`，`degraded` 因此成了垃圾桶：一个 rank 缺口、一个检测器场景、
一次部分 pod 失败、一次 stall 都叫 `degraded`，而"在算但不前进"根本没有词能表达。
拆开之后同一个作业可以同时是 `activity=computing` 和 `health=degraded`（stalled），
这正是最常见的那种故障。

### `activity`：全集群可见的信号 + 一条只做加法的 rollout 证据

**默认判据**：`activity` 只准依赖 DCGM（卡在不在算）和 K8s API（pod 在不在、ready 没有、
CR 终态是什么）。wchan、日志、框架栈只能在 `notes` / `reasons` 里做解释，不能改变 `activity`。

**一个例外，且只做加法**：`rollout_sample` 在窗口内变化时直接读 `computing`，不看 util。
异步 RL 的 trainer 在 rollout 生成期间按设计空等，p50 利用率天然接近 0，卡的口径答不了
「这条流水线还活着吗」；rollout 计数器是作业自己的证据。它只能把 `idle` 提升为
`computing`，不能把任何作业降级——没有 rollout 事实的作业仍然按卡判断，所以这条例外
只修正有 rollout 证据时的假 `idle`，不会制造新的假 `idle`；没有 agent 的节点行为不变。

| `activity` | 判据 | 说明 |
|---|---|---|
| `computing` | 卡上 p99 利用率 ≥ 2%，**或** `rollout_sample` 在窗口内变化 | 后半句是异步 RL：trainer 空等时卡是闲的，生成计数器还在涨 |
| `waiting` | 没占卡，且 pod 未全部 ready | 调度器、拉镜像、容器初始化还在前面；`notes` 区分是哪一种 |
| `idle` | 占着卡，但没在算 | 分配了没干活 |
| `ended` | CR 终态，或所有已知 pod 都是终态 | 作业结束；**这个值不会写进 JobInsight**，结束的作业变成一条 JobRecord |
| `unknown` | 没有任何集群级信号能回答 | 没测到，不是"健康" |

旧的 `pending` 落在 `activity=waiting`：它唯一的判据是"没占卡 + pod 没就绪"。**不再要求**
`job_unschedulable` 场景，也不再要求 `cards==0 && pods==0` 之外的东西；调度器拒绝和拉镜像
只是 `notes` 里的两句话。

旧的 `waiting`（wchan 说 rank 停在某个内核等待点）不再是 `activity`：有卡就是 `idle`，
没卡就是 `unknown`，wchan 进 `notes`/`reasons`。没有 agent 的节点上，`idle` 和
`computing` 仍然答得出来。

### `health`：有没有问题

| `health` | 判据 |
|---|---|
| `ok` | 本轮没有任何证据说它有问题 |
| `degraded` | 有问题但作业没结束：场景、rank 缺口、部分 pod 失败、stall、持续 crash loop |
| `failed` | 作业已结束且没有成功：**所有 pod 都终止且至少一个非零退出**，或 **CR 终态 Failed**，或 **pod 持续 CrashLoopBackOff 到作业起不来（3 轮）** |
| `unknown` | 没有任何可以判断健康度的证据（没卡、没 rank、没 step、没 CR 状态） |

**一个 pod 失败不等于作业失败。** 32 个 pod 里 1 个重启失败、其余在跑，是 `health=degraded`，
`notes` 写 `1 of 32 pods failed`，`reasons` 里有 `pods_failed`。只有作业真的结束了（或者
CR 判了 Failed、或者 crash loop 已经把启动路径堵死）才写 `health=failed`。

`status.reasons` 是 `health` 不是 ok 的原因 token，已排序去重：

| token | 含义 |
|---|---|
| `job_unschedulable` / `job_startup_failed` / `job_idle` / `gpu_straggler` … | 检测器场景 ID，原样放进来 |
| `stalled` | 超过 stall 窗口没有推进（`training_stalled` 场景归并到这里） |
| `rank_gap` | 看见的 rank 数和 `config.world_size` 对不上 |
| `idle_stuck` | 连续多轮"全卡空闲 + rank 阻塞" |
| `pods_failed` | 有 pod 失败（数量在 `notes`；`job_failed` 场景归并到这里） |
| `crash_loop` | 有 pod 在 CrashLoopBackOff |
| `workload_failed` | 工作负载 CR 终态 Failed |

`health=ok` 或 `unknown` 时 `reasons` 为空；句子的解释在 `notes`。

### 作业结束了，为什么？

作业连续 3 轮 `activity=ended`（CR 终态或所有 pod 终态），**或者**连续 3 轮没有新事实后，
Odin 写一条 `JobRecord`、删掉 `JobInsight`。record 里的 `finishReason` 是判定出的终态原因，
`finishDetail` 是证据句；`startedAt`/`endedAt` 框出作业的观察窗口，`odin-duration` 是两者之差。

记录保留 `-job-record-retention`，默认 `24h`，从 `endedAt` 起算；到期由 Hub 删除。终态 CR
长时间不删不会让作业一直出现：判定后 sid 会被记住，同一条 CR 的后续事实不会再建出一个
活的 JobInsight。

| `finishReason` | 证据 |
|---|---|
| `succeeded` | 所有 pod exit 0，或 CR 终态 Succeeded |
| `failed` | 有 pod 非零退出（`finishDetail` 带退出码），或 CR 终态 Failed |
| `oom-killed` | 容器 reason=OOMKilled，或 exit 137 |
| `preempted` | pod 被 Evicted / DisruptionTarget / Preempted |
| `deleted` | 工作负载对象或 pod 带 deletionTimestamp |
| `unknown` | **只有事实消失，没有任何终态证据** |

`unknown` 是诚实答案，不是失败：pod 和 CR 都被 GC 掉时没有证据可读，猜 `succeeded` 就是撒谎。
`status.finishDetail` 是证据句；`unknown` 时是
`facts stopped 3 rounds ago; no terminal signal from the workload or its pods`。

"卡住"具体到数字：`notes` 里会有 `last step 12m0s ago, stall threshold 10m0s`
或 `cards are idle for 3 rounds while 8 rank(s) block in ep_poll`——读那一条，不要从
`health` 猜。

## 是没在算，还是算了不前进？

| 现象 | 字段 |
|---|---|
| 卡在算 | `devices.util_p99` 高（比例 [0,1]，端点里是原始小数） |
| 算了但 step 不动 | `progress.step` 不涨，`progress.wall_ms` 有值 |
| 没在算 | `devices.util_p99` 低，`activity=idle`/`waiting` |
| 看不见 | `devices.util_p99` 是 `null`（`devices.sampled=0`） |

`progress.step` 是训练器自己的 `step_index`，单位"步"。**`null` = 没有任何事实带这个计数器**；
`0` 是真的第 0 步。`progress.step_total` 是分母，`null` = 配置读不到，**不编**。
`progress.wall_ms` 是单步耗时中位数（毫秒），`null` = 没有完成过一步——
打印 0 会读成"这步不花时间"。`progress.wps` 是 token/秒，两个输入都齐了才有。

计数器在涨但 `wall_ms` 是 `null` 时，`notes` 会明说
`wall and wps unavailable: the step counter advanced to 1200 ... no step_duration_ms fact`。

## 是不是我们看不见？

先看 `coverage.witnesses`。词表封闭，只有四个值：

| 证人 | 出现条件 | 能证明什么 |
|---|---|---|
| `dcgm` | 至少一条 DCGM 事实归到这个作业 | 卡上有 GPU 数据 |
| `host` | 至少一条 node agent 事实（`procfs`/`ebpf-io`/`logtail`/`netobs`）归到它，或它的节点上有节点级网络信号 | 那些机器上有 agent 在读 |
| `ufm` | 至少一条 `source=ufm` 的 fabric 信号落在它的节点上 | fabric 管理器在说话 |
| `es` | 至少一条训练日志管道（`verl-log`）事实归到它 | 日志读到了 |

规则只有一条：**列表里没有的证人，就是对这个作业没有提供任何数据**。所以

- `witnesses=[]` 且 `coverage.pods=0` → Odin 完全不知道这个作业，`activity=unknown`、
  `health=unknown`，所有 `null` 都是"没测"；
- `witnesses=["dcgm"]` → 有 GPU 数据、没有 process/log 视角，`ranks.observed=0` 是
  **看不见**，不是"没有 rank"。

配套字段：

| 字段 | 单位 | 含义 | `null` |
|---|---|---|---|
| `coverage.pods` | 个 | 这一轮归到该作业的 pod 数 | 不会有 |
| `coverage.nodes` | 个 | 这些 pod 落在几个节点上 | 不会有 |
| `ranks.observed` | 个 | 看见的不同 rank 编号数 | 不会有；0 = 一个都没看见 |
| `ranks.expected` | 个 | 分母 | 没有数能当分母 |
| `ranks.expected_source` | — | `config` / `cards` / `null` | 没有分母 |

`cards` 表示"每个 rank 一张卡"是**假设**不是测量（RANKS 列里的 `*` 就是它）。

## 哪张卡拖后腿？

`LOW` 列是一个数：利用率低于**本作业中位数 60%** 的卡数。数字之后的那一行才是可操作的：

```
low cards: nvidia5@f 0.4%, nvidia3@f 0.6%, nvidia0@g 1.2% (+5)
```

- 按 util **升序**，最差的在最前
- **最多 3 个**，其余折成 `(+N)`，一行不换行
- 节点是**短名**（`f`，不是 `node-f`）；短名取"能区分开的最后一个 `-` 段"
- 百分比一位小数（`0.006` → `0.6%`）
- **没有低卡就没有这一行**，不写 `low cards: none`

这行在 `.spec.notes` 里（`-o yaml` 能看到），端点的 `notes` 同步。端点的
`devices.outliers` 是同一批卡的机器版：升序、最多 8 条、原始小数、带完整节点名。

读的时候把两个数一起看：`devices.count` 是作业持有的卡数，`devices.sampled` 是其中有
util 采样的卡数。**32 张卡只有 3 张有采样时，`util_p50` 只代表那 3 张**——`sampled` 就是
为了不让这件事被藏起来。

## 网络有问题吗？

先看 `NET` 列，它是两侧证据的合成：

| NET | 意思 |
|---|---|
| `-` | 两侧都没说话（没有 fabric 信号，也没有可报的重传） |
| `1 fabric` | 只有 fabric 信号 |
| `2 重传` | 只有 host 侧的 TCP 重传 |
| `2 重传 · 1 fabric` | 两侧都有 |

- fabric 信号按**作业的节点**归集：`EntityID=="node:<n>"` 且 `<n>` 属于该作业。
  端口不属于发包的那个 rank，所以一个节点上的所有作业看到同一条信号。
- 同类只给计数，不列计数器名——名字在 `notes`、Incident 和端点的 `fabric_signals` 里。
- 两侧都空是 `-`，**不写 `0/0`**。测到的 0 重传不占列宽，`notes` 里仍有
  `tcp retransmits: 0 total, peak 0/s`。
- 有 fabric 信号时 `notes` 会给一行：条数、落在几个节点上、最坏的那条。

端点里是结构化的：

| 字段 | 单位 | 含义 | `null` |
|---|---|---|---|
| `net.tcp_retrans` | 次 | 这一轮该作业进程的重传增量总和 | 没有 tcp 事实；**0 是测到的干净** |
| `net.tcp_retrans_peak` | 次/秒 | 最近 10s 最坏的一秒 | 同上 |
| `net.fabric_total` | 条 | 该作业节点上不同 fabric 信号数 | 不会有 |
| `net.fabric_signals` | — | 最坏的、最多 32 条：`{node, device, kind, counter, severity, source}` | 不会有；没有就是 `[]` |

## 数据读得慢不慢？

| 字段 | 单位 | 含义 | `null` |
|---|---|---|---|
| `io.read_lat_p50_us` | 微秒 | eBPF 探针看到的读时延 p50 | 没开 eBPF 探针（CAP_BPF/BTF）或没有读 |
| `io.read_lat_p99_us` | 微秒 | 同上 p99；一个进程 400ms 会盖过七个 3ms | 同上 |

FETCH 列会带 `~`：这两个数是直方图桶的上界，不是精确测量。

## 作业跑在哪、多大？

| 字段 | 单位 | 含义 | `null` |
|---|---|---|---|
| `sid` | — | 平台作业标识 | 不会有 |
| `user` | — | 进程属主账号 | 没有 `user` 事实到达 |
| `type` | — | `RayJob` / `PyTorchJob` | 不知道（CRD 里写 `unknown`，端点写 `null`） |
| `coverage.nodes` / `.pods` | 个 | 节点数 / pod 数 | 不会有 |
| `devices.count` | 张 | 作业持有的卡数 | 调度器和设备事实都没点名一张卡 |
| `devices.sampled` | 张 | 有 util 采样的卡数 | 不会有 |

## 有事故吗？

`incidents` 是这一轮证据指向的 Incident 对象名，包括**节点级**事故（例如
`odin-net-fabric-*`）：它们通过"作业的节点"归到所有跑在那个节点上的作业。

有一个窗口：对象名由 `scene + subject` 确定性算出，端点不额外 list API server。某条场景
这一轮刚出现、还没通过 tracker 的确认轮数时，名字已经在列表里而对象还没创建；确认过但
这一轮没再出现的场景，对象正在被 resolve。**"现在到底有哪些事故对象"以
`kubectl get incidents` 为准。**

## 为什么这里是 `null`？

`null` 只有一个意思：**没测到**。它不表示 0、不表示健康、不表示字段还没实现。规则：

- 0 是测量（0 重传、0% 利用率、第 0 步），`null` 是缺席；两个永远不混用。
- 每个 `null` 都能在 `notes` 里找到原因，在 `coverage.witnesses` 里找到"谁本该能测"。
- 端点里数组一律是 `[]`，不是 `null`：`fabric_signals: []` 是"没人报"，不是"不知道"。

## 端点速查

```
GET /api/v1/jobs          # 数据；只读、无鉴权、ClusterIP
GET /healthz              # 第一轮检测跑完之前 503
```

- `-jobs-api-port`，默认 `8080`，`0` 关闭；`-job-insight=false` 时不启动（没有视图可服务）。
- 只列**活跃作业**；作业结束后它的 JobInsight 被删除，最后一份观察写进 `JobRecord`（CRD，
  保留 `-job-record-retention`，默认 24h）。API 的快照是这一轮的视图，所以刚结束的那几轮
  里仍可能出现 `activity=ended` 的行——这是内存里的最后判定，不是 CRD 里的对象。
- 字段顺序就是阅读顺序：`state`（结论）紧接 `coverage`（这个结论有多可信）。

顶层：

| 字段 | 含义 |
|---|---|
| `schema` | 固定 `odin/v1`，只增字段 |
| `captured_at` | 这批数来自哪一轮（RFC3339 UTC）；**没有作业时不出现** |
| `jobs` | 活跃作业数组，没有就是 `[]` |

没有作业时（包括第一轮还没跑）的原文：

```json
{"schema":"odin/v1","jobs":[]}
```

## 作业视图的列口径

| 列 | 口径 |
|---|---|
| `RANKS` | 看见的 rank 数 / 分母；`*` = 分母来自卡数而非配置 |
| `GPUS` | 持有的卡数（调度器 placement，否则设备事实） |
| `UTIL` | p50/p99，没有采样是 `-/-` |
| `LOW` | 低于本作业中位数 60% 的卡数；哪几张在 `notes` 的 `low cards:` 行 |
| `NET` | 见上面"网络有问题吗" |
| `STEP` | `stepLast/stepTotal`；分母读不到时是 `?`，`notes` 写明是 `config.total_steps` 读不到 |
| `WALL` / `WPS` | 单步耗时（秒）/ token 每秒；没有步长数据时是 `-` / `-1`，不为了填而填 |

## 仍然为空、以及为什么

| 字段 | 状态 | 原因 |
|---|---|---|
| `progress.wall_ms` / `wps` | 常空 | 需要日志里成对的 step 行（`step_duration_ms`）；只有 `step_index` 的作业永远算不出来 |
| `progress.step_total` | 常空 | 需要 `config.total_steps`；读不到就保持 `null` |
| `io.*` | 常空 | 依赖 node agent 的 eBPF 探针（CAP_BPF + BTF） |
| `net.tcp_retrans` | 常空 | 同上；TCP 统计来自 eBPF 探针 |
| `user` / `ranks.observed` | 常空 | 需要 agent 在被观测作业的节点上；agent 没覆盖的节点上什么都看不见 |
| `devices.util_*` | 可能空 | 没有 DCGM 归到该作业的卡，或 DCGM 只给了卡没给 util |
