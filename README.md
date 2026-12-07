# Odin

**看见、判定、处置 —— AI 训练集群的自愈控制面**

> Argus had a hundred eyes and never moved. Odin gave one away, then acted.
> 百眼巨人有一百只眼睛，一动不动；奥丁舍掉一只，换来判断，然后动手。

Odin 监控异构 AI 集群（NVIDIA / 昇腾），把集群里说不出口的降级变成**有身份的事故对象**：
一个故障一个 Incident，跨 tick 不重复、不丢，能追到它是从哪一步开始坏的。

## 和 ARGUS / 华佗 的分工

它们都在**观测层**：ARGUS 做常开 tracing 与 kernel 级定位，华佗做 eBPF 内核观测。Odin 不重做这一层，
它接在这层之后——把观测收敛成事故，再（未来）动手。你不需要在旁边二选一。

## 它做什么

| 环节 | 现状 | 在哪 |
|---|---|---|
| **看** | 已实现 | Hub 抓 DCGM、node-exporter、cAdvisor；每个节点上的 `odin-agent` 读只有本地能读的东西：`/sys` 的 RDMA 端口状态、`/proc` 的训练进程 |
| **判** | 已实现 | `pkg/detector`：一组按故障形态硬编码的检测器，按并行组（DP/TP/PP/EP）做 peer-median 比较，而不是集群级平均 |
| **记** | 已实现 | `pkg/incident`：`Scene{ID, Subject}` 折算成跨时间稳定的 Key，同一个坏 GPU 在 30 秒后、3 小时后仍是同一个 Incident |
| **处置** | **未实现** | `Incident` / `RemediationRequest` 两个 CRD 与样例已定义，控制器还没写，目前不会自动打污点或驱逐 |

agent 只读：打开内核生成的文件，不 ioctl、不 ptrace、不重置设备、没有写路径。诊断不该扰动被测对象。

## 架构

```
                 ┌──────────── odin-hub (一个 Deployment) ────────────┐
   DCGM ────────▶│                                                    │
   node-exporter ▶│  source ──▶ event ──▶ detector ──▶ incident ──▶ K8s │──▶ Incident CRD
   cAdvisor ────▶│                                    (tracker)       │
                 └───────────────────▲────────────────────────────────┘
                                     │ 每 15s 抓一次 :9101/events
                    ┌────────────────┴───────────────┐
                    │ odin-agent (每节点 DaemonSet)   │
                    │ /sys 的 RDMA 端口 · /proc 的进程 │  只读
                    └────────────────────────────────┘
```

Hub 是唯一有状态的地方：拓扑索引（device→pod→workload→rank）定期重建，检测器每 30 秒跑一次，
写出的 Incident 走 API server，所以 `kubectl get incidents` 就是最基础的人可读输出。

## 快速开始

```bash
# 构建
go build -o odin-agent ./cmd/odin-agent
go build -o odin-hub   ./cmd/odin-hub

# 节点侧（DaemonSet 里也是这么跑的；-sys-root 指向挂进来的宿主根）
sudo ./odin-agent -listen :9101 -interval 15s -sys-root /host

# 控制面（集群外用 kubeconfig；集群内不需要）
./odin-hub -kubeconfig ~/.kube/config

# 事故对象
kubectl get incidents -A
kubectl describe incident <name>
```

最小可跑路径和排障步骤见 [docs/quickstart.md](docs/quickstart.md)。

## 部署

```bash
# kustomize
kubectl apply -k deploy/

# 或 Helm
helm install odin charts/odin-infra -n odin-system --create-namespace
```

Hub 需要 `nodes/proxy` 权限（cAdvisor 走 API server 代理），RBAC 在 `deploy/rbac.yaml`。
详细说明见 [deploy/README.md](deploy/README.md)。

## 检测规则

Go 版的检测器在 `pkg/detector` 里是**硬编码**的：每个故障形态一个 Detector，不读 YAML。
`rules/` 下的 28 份规则（core / hardware / interconnect / network / runtime / scheduler / storage / cluster 八个包）
和它们的 fixtures 是 Rust 版本留下的声明式规则包——CI 会校验它的结构与配套 fixture（`scripts/check-rules-change.sh`），
但**运行时的 hub 不会加载它们**。接线是待办，不是已完成。

规则格式见 [docs/RULES_ENGINE.md](docs/RULES_ENGINE.md)，事故分类见 [docs/INCIDENT_CATALOG.md](docs/INCIDENT_CATALOG.md)。

## 仓库结构

```
api/v1alpha1/     Incident、RemediationRequest 的 Go 类型（group odin.io）
cmd/odin-agent/   节点侧：读 /sys、/proc，服务 :9101/events
cmd/odin-hub/     控制面：抓取、拓扑、检测、写 Incident
pkg/detector/     各故障形态的检测器
pkg/incident/     事故身份与生命周期（Key、Tracker）
pkg/source/       DCGM / node-exporter / cAdvisor / agent 四类数据源
pkg/topology/     device → pod → workload → rank 索引与并行组路由
deploy/           kustomize、CRD、RBAC、Dockerfile
charts/           Helm chart
rules/            声明式检测规则与 fixtures
docs/             设计文档（部分仍是 Rust 版，见各文顶部说明）
```

## 开发

```bash
make build    # go build ./...
make vet      # go vet ./...
make test     # go test ./...
make check    # 三个一起，提交前跑这个
```

Go 1.24+。CI 在 `.github/workflows/ci.yml`：build + vet + test、规则改动门禁、文档链接与索引检查。

## 状态与已知缺口

这是一个还没发布的项目，缺口写在明处：

- **没有 metrics 端点**：hub 目前不监听 HTTP，Prometheus 抓不到它；agent 只暴露 `/events` 和 `/healthz`。
- **处置没有控制器**：`RemediationRequest` CRD 只有样例，`kubectl apply` 它不会发生任何事。
- **`examples/*.py` 是 Rust 版 agent 的探针**，Go agent 不用它们，见 [examples/README.md](examples/README.md) 顶部的说明。
- **部分文档仍是 Rust 版描述**（ARCHITECTURE、WORKSPACE_ARCHITECTURE 等），已在文首标注，待重写。

## 文档

- [文档索引](docs/INDEX.md)
- [最小可跑路径](docs/quickstart.md)
- [事故目录](docs/INCIDENT_CATALOG.md) · [规则引擎](docs/RULES_ENGINE.md) · [事件协议](docs/EVENT_PROTOCOL.md)
- [Kubernetes 部署](deploy/README.md) · [Helm chart](charts/odin-infra/README.md)
- [贡献指南](CONTRIBUTING.md) · [安全策略](SECURITY.md) · [发布流程](RELEASE.md)
