# 论文索引

Odin 的每一层设计都能追到某篇论文的某个机制。这份索引是那个映射表——改架构之前先在这里找到依据，别凭印象。

八篇的共同主线只有一句：**先用便宜信号发现问题，再用昂贵的信号确认**。差别在信号从哪来、漏斗怎么收窄、确认之后动不动手。

论文 PDF 不入库（`docs/papers/*.pdf` 在 `.gitignore` 里），仓库只保存这份索引；需要原文按表中的编号自行获取。

## 按论文

| 文件（本地） | 论文 | 机构 | 来源 | 对 Odin 的意义 |
|---|---|---|---|---|
| `argus.pdf` | ARGUS: Production-Scale Tracing and Performance Diagnosis for over 10,000-GPU Clusters | 腾讯 | [arXiv:2606.20374](https://arxiv.org/abs/2606.20374) | 三层观测分解（CPU 栈 / 框架语义 / kernel）+ L1–L5 漏斗。**已落地**：并行组路由（`pkg/topology/parallelism.go`）、CDF 重建与 W1 距离（`pkg/detector/kernel_cdf.go`、`kernel_anomaly.go`）。**未落地**：L1 迭代时间序列、L4/L5 按需深挖 |
| `falcon.pdf` | FALCON: Pinpointing and Mitigating Stragglers for Large-Scale Hybrid-Parallel Training | HKUST + 阿里 | — | Tracking → Profiling → **Validation** 三阶段；处置 S1–S4（忽略 / 调 micro-batch / 调拓扑 / ckpt-restart）用 ski-rental 决定何时升级。**未落地**：验证层与处置层——这是最大的一块空白 |
| `byterobust.pdf` | Robust LLM Training Infrastructure at ByteDance | 字节 Seed + 港大 | — | 主动检查 + **分层停机检查（分组定位坏机）** + **数据驱动防过度驱逐**。Odin 的 `Incident` 应接这套：先验证，再动手，动作结果回写 |
| `flare.pdf` | FLARE: Anomaly Diagnostics for Divergent LLM Training in GPU Clusters of Thousand-Plus Scale | SJTU / NUS / 蚂蚁 | — | 可插拔的轻量 tracing daemon + 宏指标抓 fail-slow、微指标抓 regression。对应 Odin 的 L0 成本分级 |
| `l4.pdf` | L4: Diagnosing Large-scale LLM Training Failures via Automated Log Analysis | 港中文 + 华为云 | — | 日志：预处理 → **跨作业过滤** → 空间/时间模式比对。`pkg/logsrc` 只做到了单作业内的模式匹配，缺跨作业基线 |
| `llmprism.pdf` | LLMPrism: Black-box Performance Diagnosis for Production LLM Training Platforms | 港中文 + 华为云 | — | **完全不插桩**：从通信模式推断哪些 GPU 组慢。Odin 目前默认「有插桩」，这是缺的兜底路径 |
| `whatif-stragglers.pdf` | Understanding Stragglers in Large Model Training Using What-if Analysis | NYU + 字节 | [arXiv:2505.05713](https://arxiv.org/abs/2505.05713) | 用模拟器区分「设备真的慢」和「结构不均衡」（stage 划分、序列长度、Python GC）。这是 peer 比较类检测器最主要的误判来源 |
| `xtrace.pdf` | Xtrace: High-Fidelity GPU Intra-Kernel Tracing via Binary-Level Instruction Splicing | NUS + Meta | — | 内核内 tracing 的保真度上限。参考用，不打算落地 |

## 按层索引

Odin 的分层和论文的关系，写作时按这张表找引用：

| 层 | 主要依据 | Odin 现状 |
|---|---|---|
| L0 采集（成本分级） | ARGUS §4、FLARE §4、LLMPrism §IV | 四路 source 全固定频率，无分级、无按需深挖 |
| L1 发现（时间序列） | ARGUS §6.1（抖动 vs 阶跃回归、变点检测）、FALCON §4.2 | **缺**：检测器都工作在事件上，没有时间序列对象 |
| L2 归因（跨 rank） | ARGUS §6.1–6.2（并行组路由、CV/z-score、CDF+W1）、FALCON §4.3、What-if §5 | 已落地 |
| L3 验证 | FALCON §4 Validation、ByteRobust §4.2 分组停机检查 | **缺**：检测即结论，Incident 没有可信度来源 |
| L4 事故身份 | ——（论文都只做到「定位」，没有「一个故障一个对象」） | 已落地，且是 Odin 相对这些论文的增量 |
| L5 处置 | FALCON §5（S1–S4 + 成本模型）、ByteRobust §5 防过度驱逐 | **缺**：`RemediationRequest` 只有 CRD，没有策略 |

## 一条判断

不要因为读了这些就去补 L0/L1 的观测能力：那一层有 ARGUS、华佗、FLARE、LLMPrism 十篇论文在卷，投入产出比最差。Odin 的位置在 **L3–L5**——把任何观测系统的输出接进来，验证成可信的事故，再分级处置。八篇里没有一篇在做「看见之后怎么算账」。

## 版权

论文 PDF 是第三方作品，仅作内部参考，**不进仓库**：`.gitignore` 忽略了 `docs/papers/*.pdf`，公开仓库里只有这份索引。需要原文时按上表的 arXiv 编号或标题自行获取。
