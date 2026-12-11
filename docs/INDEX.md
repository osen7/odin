# Odin 文档索引（当前版本）

只保留可直接用于当前版本部署、运行、排障的文档。

## 入门与使用

- [主 README](../README.md) - 项目概览与常用命令
- [quickstart.md](quickstart.md) - 最小可用运行路径（单机/集群/eBPF）
- [快速开始（兼容）](../QUICKSTART.md) - 旧版快速开始
- [Kubernetes 部署](../deploy/README.md) - 生产部署与权限说明
- [COMPATIBILITY_MATRIX.md](COMPATIBILITY_MATRIX.md) - 版本兼容矩阵

## 架构与实现

- [ARCHITECTURE.md](ARCHITECTURE.md) - 系统架构与数据流
- [IMPLEMENTATION.md](IMPLEMENTATION.md) - 底层实现细节：每个决定背后的反例
- [CALIBRATION.md](CALIBRATION.md) - 阈值与判据的实测依据
- [ARCH_AUDIT.md](ARCH_AUDIT.md) - 架构与冗余审计：死包、重复实现、过时资产
- [PLATFORM_STACK.md](PLATFORM_STACK.md) - 平台技术栈：verl/sglang/tokenflow/uni-agent 怎么组装
- [FRAMEWORK_FORMATS.md](FRAMEWORK_FORMATS.md) - 各训练框架的真实日志格式与证据
- [TRAINING_SHAPES.md](TRAINING_SHAPES.md) - 24 种训练形态的健康指标签名与误报风险
- [CONFIG.md](CONFIG.md) - 集群约定配置：换集群要改哪几行
- [WORKSPACE_ARCHITECTURE.md](WORKSPACE_ARCHITECTURE.md) - workspace 边界与职责
- [RULES_ENGINE.md](RULES_ENGINE.md) - 规则格式与匹配机制
- [SIGNALS.md](SIGNALS.md) - Signal Layer 设计与条件写法
- [INCIDENT_CATALOG.md](INCIDENT_CATALOG.md) - AI Infra 事故 taxonomy 与 seed scenes
- [EBPF_NETWORK_PROBE.md](EBPF_NETWORK_PROBE.md) - eBPF 网络探针说明
- [EVENT_PROTOCOL.md](EVENT_PROTOCOL.md) - agent↔hub 事件协议与版本策略
- [API_SCHEMAS.md](API_SCHEMAS.md) - Hub HTTP API JSON 字段契约
- [METRICS.md](METRICS.md) - 作业指标端点 `GET /api/v1/jobs` 的字段、单位与 null 语义
- [PERFORMANCE.md](PERFORMANCE.md) - 性能基线与压测入口

## 生态与维护

- [探针示例](../examples/README.md) - 示例探针与 mock 数据
- [eBPF 网络探针](EBPF_NETWORK_PROBE.md) - 内核级网络观测
- [贡献指南](../CONTRIBUTING.md)
- [安全策略](../SECURITY.md)
- [发布指南](../RELEASE.md)
- [论文索引](papers/README.md) - 设计取舍的来源（ARGUS / FALCON / ByteRobust…）
