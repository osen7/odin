# 最小可跑路径

三条路，从最短的开始。前两条不需要部署任何东西到集群里。

## 前置

- Go 1.24+（`go version`）
- `kubectl` 且能访问一个集群（第三条路才需要）
- 节点侧需要 Linux：agent 读的是 `/sys` 和 `/proc`

## A. 先看 agent 吐出什么（不需要集群）

agent 是只读的，可以放心在任意一个节点上直接跑：

```bash
go run ./cmd/odin-agent -sys-root / -listen :9101

# 另开一个终端
curl -s localhost:9101/events | head -c 500
curl -s localhost:9101/healthz
```

`/events` 返回的是 `{"node": ..., "read_at": ..., "reads": N, "count": M, "events": [...]}`。
没有 RDMA 网卡、没有训练进程的机器上 `count` 为 0 是正常的——它只报它看得见的东西。

想在没有 GPU 的机器上验证解析逻辑，用 `cmd/test-agent` 或直接跑 `go test ./pkg/source/`。

## B. 本地跑 hub，对着一个真集群

```bash
go run ./cmd/odin-hub -kubeconfig ~/.kube/config
```

它每一轮做三件事：重建 topology、跑检测器、把 Incident 写回 API server。日志里能看到每个 scraper 的结果。

第一次跑最常见的三个失败：

| 现象 | 原因 |
|---|---|
| `create cAdvisor source: ... needs RBAC: get on nodes/proxy` | 你的 kubeconfig 没有 `nodes/proxy` 权限，加 `-cadvisor-via-proxy=false` 先跳过这一路 |
| `agent` 那一路每台节点都 fetch error | 节点上没有 agent，或者 hub 到节点 `:9101` 不通；在集群外跑 hub 时这是预期现象 |
| DCGM 全 0 | dcgm-exporter 不在 `kube-system`，用 `-dcgm-namespace` / `-dcgm-app` / `-dcgm-port` 指过去 |

```bash
kubectl get incidents -A
```

有 Incident 就说明 看→判→记 三段都通了。没有的话先看 hub 日志里 `dcgm`/`node-exporter` 两路有没有拿到事件，
再确认 `-detect-interval`（默认 30s）和 `-topo-interval`（默认 5m）的节奏。

## C. 部署到集群

```bash
kubectl apply -k deploy/
kubectl -n odin-system get pods
kubectl get incidents -A
```

或者 Helm：

```bash
helm install odin charts/odin-infra -n odin-system --create-namespace
```

镜像默认是 `odin/odin-agent:latest` 和 `odin/odin-hub:latest`，本地构建：

```bash
docker build -f deploy/Dockerfile.agent -t odin/odin-agent:latest .
docker build -f deploy/Dockerfile.hub   -t odin/odin-hub:latest   .
```

## 排障

- **CRD 没装上**：`kubectl get crd incidents.odin.io`。没有的话 `kubectl apply -f deploy/crd-incident.yaml`。
- **Incident 字段被裁掉**：API server 会静默丢它不认识的字段。CRD 的 schema 必须和 `api/v1alpha1` 的 json tag 对齐，
  改结构体时要同步改 `deploy/crd-incident.yaml`（`make manifests` 能生成一份用来 diff，需要 controller-gen）。
- **同一个故障反复产生 Incident**：说明 Scene 的 `Subject` 没设对。身份是 `(ID, Subject)` 对，见 `pkg/incident/tracker.go` 的 `KeyOf`。
