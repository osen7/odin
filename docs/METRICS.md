# 作业指标：先问问题，再看字段

这不是字段字典。每一节是一个要被回答的问题，问题下面是能回答它的字段，带单位和 `null`
的含义。字段的完整形状在端点响应里（`GET /api/v1/jobs`）；这里只讲怎么读。

同一份数据有三个入口：

- `kubectl get jobinsights [-o wide]` —— 一屏作业，找哪一行不对劲
- `kubectl get jobinsight <name> -o yaml` 的 `.spec.notes` —— 那个作业的"为什么"
- `GET http://odin-hub.odin-system:8080/api/v1/jobs` —— 同样的数，给程序和 LLM 读

## 问题索引

| 我想知道 | 先看 | 再看 |
|---|---|---|
| 作业还活着吗？卡住了吗？ | `state.value` | `state.reason` + `notes` |
| 是没在算，还是算了不前进？ | `devices.util_p99` | `progress.step` / `progress.wall_ms` |
| 是不是我们看不见？ | `coverage.witnesses` | `coverage.pods` / `ranks.observed` |
| 哪张卡拖后腿？ | `LOW` 列 | `notes` 里的 `low cards:` 行 / `devices.outliers` |
| 网络有问题吗？ | `NET` 列 | `net.fabric_signals` / `net.tcp_retrans` |
| 数据读得慢不慢？ | `io.read_lat_p99_us` | `io.read_lat_p50_us` |
| 作业跑在哪、多大？ | `coverage.nodes` | `ranks.*` / `devices.count` / `type` |
| 有事故吗？ | `incidents` | `kubectl get incidents` |
| 这个 `null` 是什么意思？ | `notes` | `coverage.witnesses` |

## 作业还活着吗？卡住了吗？

看 `state.value`，再用 `state.reason` 确认它是靠什么判出来的：

| `state.value` | 意思 |
|---|---|
| `running` | 卡在算（p99 利用率 ≥ 2%），或者有 step 在走 |
| `waiting` | 没算力，但 rank 停在一个具名 wchan（阻塞点有名字） |
| `idle` | 卡可见、没在算，也没有 wchan 能解释 |
| `pending` | pod 还没被调度，什么都观察不到 |
| `degraded` | 命中场景、rank 数不符，或连续多轮"全卡空闲 + rank 阻塞" |
| `stalled` | 超过 stall 窗口没有新 step |
| `failed` | 命中 `job_failed` |
| `unknown` | 没有任何证据到达这个作业 |
| `finished` | 作业已经结束（对象还在保留期） |

`state.reason` 是判定规则的 token：

| token | 判定依据 |
|---|---|
| `cards_busy` | 卡在算 |
| `scene_failed` / `scene` | 命中失败场景 / 其它场景（ID 在 `notes`） |
| `stall_window` | 超过窗口没有 step |
| `ranks_blocked` | rank 停在具名等待点 |
| `cards_idle` | 卡可见但没在算 |
| `idle_stuck` | 连续多轮全卡空闲 + rank 阻塞 |
| `rank_gap` | 看见的 rank 数和分母不一致 |
| `pods_not_placed` | 调度器还没放 pod |
| `no_rank_observed` | 有分母、一个 rank 都没看见 |
| `no_evidence` | 没有任何证据 |

`state.value` 永远有值；`state.reason` **`null` 表示没有规则命中**（state 仍是 `unknown`，
这本身是要排查的）。

"卡住"具体到数字：`notes` 里会有 `last step 12m0s ago, stall threshold 10m0s`
或 `cards are idle for 3 rounds while 8 rank(s) block in ep_poll`——读那一条，不要从
`state` 猜。

## 是没在算，还是算了不前进？

| 现象 | 字段 |
|---|---|
| 卡在算 | `devices.util_p99` 高（比例 [0,1]，端点里是原始小数） |
| 算了但 step 不动 | `progress.step` 不涨，`progress.wall_ms` 有值 |
| 没在算 | `devices.util_p99` 低，`state=idle`/`waiting` |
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

- `witnesses=[]` 且 `coverage.pods=0` → Odin 完全不知道这个作业，`state=unknown`，
  所有 `null` 都是"没测"；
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
low cards: nvidia5@088 0.4%, nvidia3@088 0.6%, nvidia0@090 1.2% (+5)
```

- 按 util **升序**，最差的在最前
- **最多 3 个**，其余折成 `(+N)`，一行不换行
- 节点是**短名**（`088`，不是 `xj-gnode-60-088`）；短名取"能区分开的最后一个 `-` 段"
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
- 只列**活跃作业**；finished 的作业在 CRD 里保留 `-job-insight-retention` 那么久。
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
