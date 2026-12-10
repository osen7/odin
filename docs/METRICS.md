# 作业指标契约（odin/v1）

本页是 Hub 的机器可读作业指标端点 `GET /api/v1/jobs` 的字段契约，也是 `kubectl get jobinsights`
里 NET / STEP / WALL 几列的计算口径。改字段名就是改 schema，`cmd/odin-hub/jobsapi_test.go`
的解码测试会挂——这是故意的。

## 端点

```
GET http://odin-hub.odin-system:8080/api/v1/jobs
GET http://odin-hub.odin-system:8080/healthz
```

- `-jobs-api-port`，默认 `8080`，`0` 关闭。
- **只读、无鉴权、ClusterIP**。谁能连上这个 Service，谁就能读到全部训练作业的指标；要暴露到
  集群外请先加鉴权。
- 不新增采集：返回的每个字段都来自 Hub 内存里这一轮已经算好的 `JobInsight` 视图（也就是
  写进 CRD 的那些数），端点只是换了个形状。
- 只列**活跃作业**。finish 掉的作业在 `round.Finished` 里、没有 view，所以不在这里；它们
  的 CRD 会保留 `-job-insight-retention` 那么久，用 `kubectl get jobinsights` 查。没有
  `?all=true`：内存里没有 finished 的视图，加个参数只会让人以为有。
- 一轮算完之后才会有 `captured_at`；新一轮算完之前一直是上一轮的数，端点不缓存
  （`Cache-Control: no-store`）。

### 空集群的响应

没有任何作业时（包括第一轮还没跑）：

```json
{"schema":"odin/v1","jobs":[]}
```

没有 `captured_at`：空列表没什么可标注时间的，需要判断 Hub 活没活着去问 `/healthz`
（第一轮跑完之前 503）。任何情况下都不返回 5xx。

## 顶层

| 字段 | 类型 | 单位 | 含义 | `null` 表示 |
|---|---|---|---|---|
| `schema` | string | — | 文档版本，固定 `odin/v1`。只增字段，改名字要升版本 | 不会有 |
| `captured_at` | string | RFC3339，UTC | 这批数来自哪一轮检测 | 只在 `jobs` 为空时整个字段不出现 |
| `jobs` | array | — | 活跃作业，按 `sid` 排序 | 不会有；空就是 `[]`，不是 `null` |

## 一个作业

| 字段 | 类型 | 单位 | 含义 | `null` 表示 |
|---|---|---|---|---|
| `sid` | string | — | 平台作业标识，贯穿 Odin 所有事实 | 不会有 |
| `user` | string | — | 作业进程的属主账号（node agent 读的 `/proc`） | 没有 `user` 事实到达这个作业 |
| `type` | string | — | `RayJob` / `PyTorchJob`。别的 owner kind 一律不猜 | 不知道。CRD 里写 `unknown`，端点写 `null`：机器只需要一种"不知道" |
| `state.value` | string | — | `running` / `waiting` / `idle` / `degraded` / `stalled` / `failed` / `unknown` / `pending` / `finished` | 不会有 |
| `state.reason` | string | — | 判定这条 state 的规则名，见下表 | 没有规则命中（诊断用） |
| `coverage.pods` | int | 个 | 这一轮归到这个作业的 pod 数 | 不会有；0 是"一个都没看见" |
| `coverage.nodes` | int | 个 | 这些 pod 落在几个节点上 | 不会有 |
| `coverage.witnesses` | array\<string\> | — | 这一轮**真的开口说过这个作业（或它的节点）**的证人，见下节 | 不会有；空数组 = 谁都没说话 |
| `ranks.observed` | int | 个 | 这一轮看见的不同 rank 编号数 | 不会有；0 是"没看见任何 rank" |
| `ranks.expected` | int | 个 | rank 分母：`config.world_size`，拿不到就退化成卡数 | 没有任何数能当分母 |
| `ranks.expected_source` | string | — | `config` = 配置给的；`cards` = 用工卡数推的（每个 rank 一张卡，是假设不是测量） | 没有分母 |
| `devices.count` | int | 张 | 作业持有的卡数：优先调度器 placement 的求和，否则 DCGM/agent 报的不同设备数 | 调度器和设备事实都没点名一张卡。不用 0 冒充：0 张卡和"看不见卡"不是一件事 |
| `devices.sampled` | int | 张 | 其中**带 util 采样**的卡数。3/32 是局部视角，必须和 `count` 一起读 | 不会有 |
| `devices.util_p50` | float | 比例 [0,1] | `gr_engine_active`（没有就用 `gpu_util_ratio`）的 p50 | `sampled == 0`，一张卡都没采到 |
| `devices.util_p99` | float | 比例 [0,1] | 同上 p99：这张卡最忙的时候多忙 | 同上 |
| `devices.outliers` | array | — | util 最低的卡，**升序**，**最多 8 条**；每条 `{node, device, util}` | 不会有；无采样就是 `[]` |
| `progress.step` | int | 步 | 训练器自己的 `step_index`。**0 是真的第 0 步** | 没有任何事实带 `step_index` |
| `progress.step_total` | int | 步 | 分母，来自 `config.total_steps` | 配置读不到或没写。**不编分母** |
| `progress.wall_ms` | float | 毫秒 | 单步耗时中位数，来自 `step_duration_ms` | 没有完成的步。填 0 会读成"这步不花时间" |
| `progress.wps` | float | token/秒 | `step_tokens / wall`，两个都齐了才有 | 缺 `step_tokens` 或缺 `wall_ms` |
| `io.read_lat_p50_us` | int | 微秒 | eBPF 探针看到的读时延 p50 | 没有 eBPF 探针（要 CAP_BPF）或没有读 |
| `io.read_lat_p99_us` | int | 微秒 | 同上的 p99 | 同上 |
| `net.tcp_retrans` | int | 次 | 这一轮该作业进程的 TCP 重传增量总和 | 没有任何 tcp 事实。**0 是测到的干净**，两者不能混 |
| `net.tcp_retrans_peak` | int | 次/秒 | 最近 10s 内最坏的一秒 | 同上 |
| `net.fabric_total` | int | 条 | 该作业节点上不同 fabric 信号的数量 | 不会有；0 = 没有信号 |
| `net.fabric_signals` | array | — | 其中最坏的、**最多 32 条**；每条见下 | 不会有；没有就是 `[]` |
| `incidents` | array\<string\> | — | 这一轮证据指向的 Incident 对象名 | 不会有；没有就是 `[]` |
| `notes` | array\<string\> | — | 视图自己的说明：哪个输入缺了、为什么。上面每个 `null` 的散文版 | 不会有；没有就是 `[]` |

### `coverage.witnesses`：唯一能区分"看不见"和"健康"的字段

证人的词表是封闭的四个值，排好序：

| 值 | 什么时候出现 | 它证明什么 |
|---|---|---|
| `dcgm` | 至少一条 `Source=dcgm` 的事实归到这个作业 | DCGM exporter 在这个作业的卡上出了数 |
| `host` | 至少一条 node agent 事实（`procfs` / `ebpf-io` / `logtail` / `netobs`）归到这个作业，**或者**它的某个节点上有 `netobs` 的节点级信号 | 那些机器上有 agent 在读；后一种情况只证明 agent 活着，不证明它看见了这个作业 |
| `ufm` | 至少一条 `source=ufm` 的 fabric 信号落在它的节点上 | 这个丛集的 fabric 管理器在说话 |
| `es` | 至少一条 `Source=verl-log` 的事实归到这个作业 | 训练日志管道（Elasticsearch）读到了它的日志 |

要点：

- 是"**说过话**"，不是"**装了**"。不在列表里的证人，对**这个作业**没有提供任何数据——
  这正是"看不见"。
- k8s-status、k8s、node-exporter、cAdvisor 不算证人：它们读的是集群和 kubelet，节点上
  agent 死了它们照样有数，把它们算进覆盖率会把盲区伪装成被观测。
- 一个作业 `witnesses=[]` 且 `coverage.pods=0`：Odin 完全不知道它。此时 `state=unknown`，
  所有 `null` 都是"没测"，不是"正常"。

### `state.reason` 词表

| token | 含义 |
|---|---|
| `scene_failed` | 命中 `job_failed` 场景 |
| `stall_window` | 超过 stall 窗口没有新 step |
| `pods_not_placed` | pod 还没被调度，什么都观察不到 |
| `scene` | 命中其它场景（具体 ID 在 `notes`） |
| `idle_stuck` | 连续多轮全卡空闲且 rank 卡在同一个 wchan |
| `rank_gap` | 看见的 rank 数和 `config.world_size` 不一致 |
| `cards_busy` | 卡在算（p99 util 高于 2%） |
| `ranks_blocked` | 没有算力，但 rank 停在一个具名等待点 |
| `cards_idle` | 卡可见但没在算，也没有 wchan 能解释 |
| `no_rank_observed` | 有分母、一个 rank 都没看见 |
| `no_evidence` | 没有任何证据到达这个作业 |

### `net.fabric_signals` 元素

| 字段 | 含义 |
|---|---|
| `node` | 节点名。**join 键是节点，不是作业**：端口不属于正在发包的那个 rank |
| `device` | 端口，如 `mlx5_0`；交换机端口时为空（交换机端口根本没有 node，不会出现在这里） |
| `kind` | `congestion` / `flap` / `ber` / `error` / `discard` / `topology` |
| `counter` | 触发的计数器/告警名，原样，用来 grep，如 `Infiniband_LinkDowned` |
| `severity` | `critical` / `warning` / `info` |
| `source` | 哪个证人：`ufm` / `host` / `ethtool` |

排序是 severity 降序、再按 node/kind/counter。超过 32 条会被截断，`fabric_total` 是截断
前的数量，所以列表永远不会假装自己是全部。

### `incidents` 的边界

对象名由 `scene + subject` 确定性算出（`odin-<scene>-<hash>`），端点不额外 list 一次
API server。因此有一个窗口：某条场景这一轮**刚出现**、还没通过 tracker 的确认轮数（默认
3 轮）时，名字已经在这里，对象还没创建。反过来，确认过但这一轮没再出现的场景，对象正在
被 resolve，这里也不会列。判断"现在到底有哪些事故对象"以 `kubectl get incidents` 为准。

节点级场景（`net_fabric`）的 subject 是节点，不归任何作业；它通过"作业的节点"这个 join
出现在所有跑在那个节点上的作业里，同一份证据、同一个对象名。

## 作业视图（`kubectl get jobinsights`）里的三列

- **NET**：`12/7` = 重传总数 / 最坏一秒；有 fabric 信号时追加 `+2fab`；只有 fabric 没
  TCP 时就是 `2fab`；两边都没有才是 `-`。fabric 信号来自 `net.*` 事实，按作业的节点归集。
- **STEP**：`1200/5000`，分母来自 `config.total_steps`。配置读不到时保持 `?`，`notes` 会
  写明是 `config.total_steps` 读不到（不是这个作业没有总步数）。
- **WALL / WPS**：只有日志里出现过 step 行（步时长）才有；没有就保持 `-` / `-1`，不为了
  填而填。如果 `step_index` 在涨而 `wall` 为空，`notes` 会写明"计数器在动，但没有步长
  数据"。

## 仍然是空、以及为什么

| 字段 | 状态 | 原因 |
|---|---|---|
| `progress.wall_ms` / `progress.wps` | 常空 | 需要日志里成对的 step 行（`step_duration_ms`）；只有 `step_index` 的作业（rollout 类）永远算不出来 |
| `progress.step_total` | 常空 | 需要 `config.total_steps`；配置读不到的作业保持 `null`，不编分母 |
| `io.read_lat_p50_us` / `p99` | 常空 | 依赖 node agent 的 eBPF 探针（CAP_BPF + BTF），没开就永远没有 |
| `net.tcp_retrans` | 常空 | 同上，TCP 重传统计来自 eBPF 探针 |
| `devices.util_p50` / `p99` / `outliers` | 可能空 | 没有 DCGM 归到该作业的卡，或者 DCGM 只给了卡没给 util |
| `user` / `type` | 可能空 | 需要 k8s-status 的 pod→sid join 或 node agent 的 `user` 事实 |
| `state.reason` | 可能空 | 没有任何 state 规则命中；state 还是 `unknown` |

这些空缺一律是 `null` + `coverage.witnesses` + `notes` 三件套，不写 0 冒充。
