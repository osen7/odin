# Ark 重构方案（基于实际环境确认）

## 定位（最终确认版）

**Ark = 训练作业的故障归因引擎**，专注解决 K8s 看不到的两类问题：

1. **训练 hang**：NCCL/HCCL allreduce 卡死，进程活着但永远不返回，几百卡空转
2. **硬件故障 ↔ 作业症状的关联**：XID 48 在 node-a 的 gpu-3 → 这是 job-x 的 rank 47 → rank 47 正在 allreduce 里等待

现有工具盲区：
- DCGM / npu-exporter：只知道"gpu-3 坏了"，不知道影响了哪个作业
- Kubeflow training-operator：只知道"作业 hang 了"，不知道是硬件还是代码
- Prometheus Alertmanager：不能表达"同一节点 + 时序因果"

Ark 的价值：跨层关联 + 时序推理，输出"作业 X 的 rank Y 因为节点 Z 的硬件故障 W 而 hang"。

**Phase 1（当前目标）**：只出结论，不自动处理。用真实数据验证归因准不准。

---

## 环境事实（已确认）

| 项 | 实际情况 | 对设计的影响 |
|---|---|---|
| 集群 | K8s 1.20+，NVIDIA + 昇腾混部 | 语义归一化必需 |
| 训练提交 | Kubeflow PyTorchJob/MPIJob + Volcano gang | 有标准 CRD，rank 拓扑可得 |
| 昇腾软件栈 | device-plugin + npu-exporter | 采集层现成，需故障码翻译表 |
| NVIDIA 侧 | 假设有 dcgm-exporter | 需核实，没有就补 |
| 监控 | 假设有 Prometheus | 需核实 |
| 负载优先级 | 训练 > 推理 | 关联引擎先支持 gang 作业 |
| 自动化边界 | Phase 1 零自动化 | 执行层设计但不实现 |

---

## 架构（最简化版）

```
┌─ 已有组件（零自研）─────────────────────────────────┐
│ dcgm-exporter       NVIDIA XID + 指标              │
│ npu-exporter        昇腾故障码 + 指标               │
│ node-problem-detector  OOM / 内核错误              │
│ Prometheus          时序存储                        │
│ Kubeflow CRD        PyTorchJob / rank annotation   │
│ K8s API             pod/node/device 拓扑           │
└─────────────────────────┬───────────────────────────┘
                          ↓
┌─ Ark（Phase 1 实现范围）────────────────────────────┐
│ ① 语义归一化                                        │
│    XID / 昇腾故障码 → HWFault{class, severity...}  │
│                                                     │
│ ② 拓扑索引（内存，实时构建）                        │
│    device ←→ pod ←→ PyTorchJob ←→ rank            │
│    从 K8s API 和 exporter 标签构建                  │
│                                                     │
│ ③ 关联判定（核心）                                  │
│    时序窗口 + 实体绑定                              │
│    专用检测器，不要通用求解器                       │
│                                                     │
│ ④ 结论输出                                          │
│    CRD: ArkIncident{scene, evidence, rootCause}    │
│    Alertmanager annotation                         │
└─────────────────────────────────────────────────────┘
```

**不做的**：
- eBPF 探针（后续可选）
- NVML/CANN FFI（exporter 已覆盖）
- 自研时序库（用 Prometheus）
- 执行器（Phase 1 不自动处理）
- 通用规则语言（专用检测器够了）

---

## 删减决策（对比之前的 2228 行实现）

### 保留（真价值）

| 组件 | 当前行数 | 理由 |
|---|---|---|
| `pkg/event` HWError + XID 表 | ~300 | DCGM 给 XID 号，需要翻译成 (class, severity, scope, correctable) |
| 实体绑定概念 | - | "同一节点 + 时序"是真需求，但实现要简化 |

### 砍掉（过度设计）

| 组件 | 当前行数 | 为什么砍 |
|---|---|---|
| 通用回溯求解器 + MinDistinct | 365 | 训练场景 95% 是"同节点 + A 先于 B"，不需要通用约束语言。写死 5 个专用检测器更清晰 |
| ActionSpec 六个门禁字段 | 199 | Phase 1 不执行，保留接口即可 |
| 拓扑排序 + 依赖图 | ~80 | 专用检测器按固定顺序跑，不需要图 |
| `pkg/event` 8 个文件 | 1045 | 合并到 3 个：`event.go`（类型）、`classify.go`（XID表 + 昇腾表）、`event_test.go` |

**目标代码量**：从 2228 行砍到 ~800 行（不含测试），其中一半是两张翻译表（NVIDIA 150 行 + 昇腾 150 行）。

---

## 数据模型（简化版）

### Event（保留强类型，简化字段）

```go
type Event struct {
    TS       uint64    // ms timestamp
    Kind     Kind      // compute.util / error.hw / ...
    Source   string    // "dcgm" / "npu-exporter" / "npd"
    EntityID string    // "gpu-3" / "npu-1" / "node-a"
    Value    Value     // 强类型 union
    
    // K8s 关联（从 exporter 标签或 API 推导）
    NodeID    string
    PodName   string
    Namespace string
}

type Value struct {
    Kind      ValueKind  // hw_error / net_error / numeric / ...
    HWError   *HWError
    NetError  *NetError
    Numeric   float64
    // ... 其他
}

type HWError struct {
    Class       HWErrorClass  // ecc_uncorrectable / device_lost / ...
    Severity    Severity      // info / warning / critical / fatal
    Scope       Scope         // app / device / node
    Correctable bool
    VendorCode  string        // "XID_48" / "NPU_ERR_0x123"
    Detail      string        // 原始文本
}
```

**关键设计点**：
1. **`Scope`** 字段是核心：`app` = 应用 bug 别碰硬件，`device` = 单卡坏了别驱逐节点，`node` = 整节点嫌疑才能隔离
2. **`Correctable`**：可纠正错误（XID 92）不能触发任何干预
3. **`VendorCode`** 保留：审计时人要看到原始 XID/NPU_ERR

### 翻译表（两张，人工维护）

#### NVIDIA XID 表（已有基础，补全即可）

```go
var xidTable = map[int]xidFact{
    // 应用错误，硬件健康
    13: {HWClassAppFault, SeverityWarning, ScopeApp, true},
    31: {HWClassAppFault, SeverityWarning, ScopeApp, true},
    43: {HWClassAppFault, SeverityWarning, ScopeApp, true},
    
    // 可纠正，跟踪但不干预
    92: {HWClassECCCorrectable, SeverityWarning, ScopeDevice, true},
    63: {HWClassPageRetirement, SeverityWarning, ScopeDevice, true},
    
    // 不可纠正，需隔离设备
    48: {HWClassECCUncorrectable, SeverityCritical, ScopeDevice, false},
    94: {HWClassECCUncorrectable, SeverityCritical, ScopeDevice, false},
    
    // 致命，整节点下线
    79: {HWClassDeviceLost, SeverityFatal, ScopeNode, false},
    95: {HWClassECCUncorrectable, SeverityFatal, ScopeNode, false},
    // ... 补全到 ~30 个常见 XID
}
```

#### 昇腾故障码表（需你补全）

```go
// 占位，你对着华为文档和 npu-smi 输出填
var ascendFaultTable = map[string]ascendFact{
    // 示例（我编的，肯定不对）
    "0x8000001": {HWClassECCUncorrectable, SeverityCritical, ScopeDevice, false},
    "0x8000010": {HWClassDeviceLost, SeverityFatal, ScopeNode, false},
    // ... 你来填
}
```

**我对昇腾的了解边界**：知道有 npu-smi、MindX DL、HCCL、HCCS，但**故障码的具体含义我无法编造**。这张表是整个项目里最需要你填的部分。

### 拓扑索引（内存实时构建，不持久化）

```go
type Topology struct {
    // device → pod：从 exporter 标签 或 kubelet PodResources API
    DeviceToPod map[string]string  // "gpu-3@node-a" → "pod-x/ns"
    
    // pod → workload：从 ownerReferences
    PodToJob map[string]JobInfo  // "pod-x/ns" → {kind: PyTorchJob, name: "train-1"}
    
    // workload → rank：从 PyTorchJob .status.replicaStatuses 和 pod label
    JobToRanks map[string][]RankInfo  // "PyTorchJob/train-1" → [{rank:0, pod:...}, ...]
    
    // 反向索引
    NodeDevices map[string][]string  // "node-a" → ["gpu-0", "gpu-1", ...]
}
```

**构建时机**：
- 启动时全量构建（list pod/node/pytorchjob）
- 运行时 watch 增量更新
- 内存即可，不持久化（重启重建，秒级完成）

**难点验证**：dcgm-exporter 和 npu-exporter 是否已经给指标打上 pod 标签？需要你在 Prometheus 里查一条 DCGM_FI_DEV_XID_ERRORS 看 label 有没有 `pod` / `namespace`。如果有，`DeviceToPod` 直接从指标拿；如果没有，读 kubelet 的 PodResources API 或 device manager checkpoint。

---

## 关联判定（核心逻辑）

### 不要通用求解器，写 5 个专用检测器

之前的 365 行 matcher 支持任意绑定 + 拓扑排序 + MinDistinct，但实际需求就这几种：

#### 1. 单节点硬件故障 → 作业症状（最常见）

```
条件：
  - error.hw (severity >= critical, scope >= device, !correctable)  // 硬件真坏了
  - 同一节点
  - 10 分钟内

输出：
  Scene: hardware_fault_impact
  RootCause: "node-a gpu-3 XID 48 (不可纠正 ECC)"
  Affected: job-x rank 47
```

**实现**：100 行，遍历窗口内 error.hw，查拓扑找受影响的 pod/job，时间窗口 filter。

#### 2. NCCL/HCCL hang（训练最痛的）

```
条件：
  - 作业的多个 rank 同时卡在 collective op（从 pod phase / metrics 推断）
  - 持续 > 5 分钟
  - 排除：最近 10 分钟内有硬件/网络故障（那个优先）

输出：
  Scene: collective_hang
  RootCause: "job-x 的 8 个 rank 同时卡在 allreduce，无硬件故障关联"
  Suggestion: "检查 NCCL_DEBUG 日志 / 代码死锁"
```

**实现**：150 行。难点是"卡在 collective"的判断 —— Phase 1 可以简化为"pod Running 但 GPU util = 100% + 无进展"，后续接 PyTorch Flight Recorder 精确到算子。

#### 3. 可纠正 ECC 频发（预警）

```
条件：
  - 同一设备 10 分钟内 >= 10 次 correctable ECC (XID 92)

输出：
  Scene: ecc_correctable_burst
  Severity: warning（不触发任何自动处理）
  RootCause: "node-a gpu-3 显存可能退化"
```

**实现**：50 行，窗口计数。

#### 4. 网络故障 + collective hang 的关联

```
条件：
  - error.net (link_down / pfc_storm)  // 先
  - 同节点的 rank 随后 hang            // 后，30s 内

输出：
  Scene: collective_hang_due_to_network
  RootCause: "node-a 的 mlx5_0 link down → rank 5 allreduce 超时"
```

**实现**：80 行。

#### 5. 训练作业反复重启（调度/资源问题）

```
条件：
  - 同一 PyTorchJob 1 小时内重启 >= 3 次
  - 无硬件故障关联

输出：
  Scene: job_restart_loop
  RootCause: "可能是 OOM / 代码 bug / 资源不足"
```

**实现**：60 行。

**总计**：5 个检测器 ~440 行，比通用求解器简单 10 倍，也不会有 MinDistinct 那种概念冲突。

---

## 目录结构（重新规划）

```
pkg/
  event/           # 事件类型 + 分类（~400 行）
    event.go         类型定义
    classify.go      XID 表 + 昇腾表 + 分类函数
    event_test.go    
  
  topology/        # 拓扑索引（~300 行）
    topology.go      内存索引 + 构建逻辑
    k8s.go           watch PyTorchJob/Pod/Node
    topology_test.go
  
  detector/        # 5 个专用检测器（~500 行）
    detector.go      接口定义
    hw_fault.go      检测器 1
    collective_hang.go  检测器 2
    ecc_burst.go     检测器 3
    net_hang.go      检测器 4
    restart_loop.go  检测器 5
    detector_test.go
  
  incident/        # 输出模型（~100 行）
    incident.go      ArkIncident CRD 类型
    alertmanager.go  转换到 Alertmanager annotation

cmd/
  ark-hub/         # 单体二进制
    main.go          启动 topology watch + 定时跑 detector
                     Phase 1 不需要 agent

api/               # K8s API 类型
  v1alpha1/
    arkincident_types.go   CRD 定义（kubebuilder 生成）

deploy/
  crd.yaml         ArkIncident CRD
  rbac.yaml        ClusterRole: get/list/watch pod/node/pytorchjob
  deployment.yaml  ark-hub
```

**关键简化**：
- **没有 agent**：hub 直接查 Prometheus，不需要采集进程
- **没有 pkg/rules**：专用检测器不需要规则引擎
- **没有 pkg/policy**：Phase 1 不执行，Phase 2 再加

---

## 数据流（Phase 1）

```
1. Prometheus 里的指标（dcgm / npu-exporter / npd）
   ↓ PromQL 查询
2. ark-hub 定时（10s）拉取最近 10 分钟的异常
   ↓ classify
3. Event{HWError{class, severity, scope, correctable}, ...}
   ↓ + Topology
4. 5 个 detector 各自检测
   ↓ 命中
5. ArkIncident CRD
   {
     scene: "hardware_fault_impact",
     rootCause: "node-a gpu-3 XID 48",
     affectedJobs: ["PyTorchJob/train-1"],
     affectedRanks: [47],
     evidence: [Event{...}, Event{...}],
     timestamp: ...
   }
   ↓
6. Alertmanager (通过 annotation API)
```

**Phase 1 不需要的**：
- agent 进程
- JSONL 事件流
- 实时 WebSocket
- WAL

全部走 Prometheus + CRD，够了。

---

## 实现顺序（5 步，每步可验证）

### Step 1: Event 模型 + XID 表（1-2 小时）

- [x] `pkg/event/event.go`：类型定义（已有，需简化）
- [x] `pkg/event/classify.go`：XID 表（已有 80%）
- [ ] 昇腾故障码表（**你来填，我只能占位**）
- [ ] 测试：给一个 XID 48，输出 `{class: ecc_uncorrectable, severity: critical, scope: device, correctable: false}`

**验收**：`go test ./pkg/event -v` 全绿，包括 XID 13/48/79/92 的分类测试。

### Step 2: Topology 索引（2-3 小时）

- [ ] `pkg/topology/topology.go`：内存索引结构
- [ ] `pkg/topology/k8s.go`：watch PyTorchJob/Pod, 构建 device→pod→job→rank
- [ ] 测试：mock 一个 PyTorchJob + 2 个 pod，查 rank 0 在哪个 node 的哪个 device

**验收前置条件**：你需要给我一个真实 PyTorchJob 的 YAML（`kubectl get pytorchjob xxx -o yaml`），我照着它设计 API 解析。

**难点**：dcgm-exporter 的指标有没有 pod 标签？你在 Prometheus 里查一条 `DCGM_FI_DEV_XID_ERRORS` 看有没有 `pod=` / `namespace=`。如果有，Step 2 简单；如果没有，我要读 kubelet PodResources API，多 1 小时。

### Step 3: 第一个检测器 —— 单节点硬件故障（1 小时）

- [ ] `pkg/detector/hw_fault.go`：遍历窗口内 error.hw，查拓扑找受影响作业
- [ ] 手工构造测试数据：node-a gpu-3 有 XID 48 + PyTorchJob train-1 的 rank 5 在 gpu-3 上
- [ ] 输出：`ArkIncident{scene: hardware_fault_impact, rootCause: "...", affectedJobs: [train-1], affectedRanks: [5]}`

**验收**：单测通过 + 手工验证输出的 JSON 可读。

### Step 4: CRD + ark-hub 骨架（2 小时）

- [ ] `api/v1alpha1/arkincident_types.go`：kubebuilder 生成 CRD
- [ ] `cmd/ark-hub/main.go`：启动 topology watch + 定时跑 detector + 写 CRD
- [ ] 测试：`kubectl apply -f deploy/crd.yaml && go run cmd/ark-hub/main.go`，能在本地跑起来不报错

**验收**：hub 能启动，能 watch PyTorchJob，能查 Prometheus（mock 数据），能写出 ArkIncident CRD 到 K8s。

### Step 5: 上真实集群验证（半天）

- [ ] 部署到你的 10.118.10.1 集群
- [ ] 观察 1 天，看 ArkIncident 里出现的 scene 是不是真实故障
- [ ] **关键验收**：有没有误报？有没有漏报？rootCause 对不对？

这一步是 Phase 1 的全部目标 —— 用真实数据验证归因引擎准不准。如果准确率 < 80%，回 Step 3 调检测器；如果 >= 90%，Phase 1 成功，可以谈 Phase 2（自动处理）。

---

## 我需要你提供的信息（按优先级）

### P0（Step 2 之前必需）

1. **一个真实 PyTorchJob 的完整 YAML**（`kubectl get pytorchjob <name> -oyaml`），包含 `.status.replicaStatuses`。我要看 rank 信息怎么编码的。
2. **Prometheus 里 DCGM 指标的 label**：查一条 `DCGM_FI_DEV_XID_ERRORS`，贴给我完整输出（包括所有 label）。我要确认有没有 `pod=` / `namespace=`。
3. **昇腾 npu-exporter 的指标名和 label**：同上，查一条 NPU 相关的错误指标，贴完整输出。

### P1（Step 3 之前需要）

4. **昇腾故障码的含义**：你去翻华为文档或 `npu-smi info -l` 的输出，列出常见故障码（类似 XID）及其严重程度。格式：`故障码 | 含义 | 是否可纠正 | 影响范围（单卡/节点）`。我按这个填 `ascendFaultTable`。

### P2（Step 5 之前需要）

5. **Prometheus 地址和认证方式**（ark-hub 要查它）
6. **有没有已部署的 Alertmanager**？如果有，地址和认证方式（要往里写 annotation）

---

## 风险和不确定性

| 风险 | 概率 | 缓解 |
|---|---|---|
| dcgm-exporter 指标没有 pod 标签 | 中 | 读 kubelet PodResources API，多 1-2 小时 |
| npu-exporter 指标格式和 DCGM 差异大 | 中 | 你提供示例后我适配，0.5 小时 |
| PyTorchJob 的 rank 信息不在 `.status` 里 | 低 | 从 pod label `pytorch.org/replica-index` 拿，已是标准 |
| Prometheus 查询权限不够 | 低 | 需要你配 ServiceAccount |
| 昇腾故障码文档不全 | 高 | **这个你得兜底**，我只能占位 |

---

## 和之前实现的对比

| | 之前（Rust 2228 行） | 现在（Go ~800 行） |
|---|---|---|
| 采集 | 自研 eBPF + NVML FFI（全占位） | 用 dcgm-exporter + npu-exporter |
| 规则引擎 | 通用回溯求解器 365 行 | 5 个专用检测器 500 行 |
| 拓扑 | 826 行图 + TTL + DFS | 300 行内存索引 |
| 执行 | 有（但全是 TODO）| Phase 1 不做 |
| 测试 | fixture 框架但规则未转 | 直接单测 + 真实集群验证 |
| 可运行性 | 删了 Rust 后不可运行 | Step 4 完成即可运行 |

**最大区别**：之前是"写了很多但跑不起来"，现在是"每一步都能跑 + 能在真实集群验证"。

---

## 下一步行动

你告诉我：

**A. 方案认可，我开始写 Step 1（Event 模型）** → 你同时准备 P0 的三个信息  
**B. 方案有问题，具体哪里？** → 我调整  
**C. 暂停，你要先自己在集群上验证一些前提** → 比如 dcgm-exporter 有没有、指标格式是什么  

我建议 **A**，因为 Step 1 不依赖你的环境，我可以先把类型和 XID 表整理干净（把 8 个文件合并成 3 个），你并行去集群上拿 P0 信息。等你信息到了，我再接 Step 2。

这样最省 token —— 不会再有"写了 2000 行发现方向错了"的浪费。
