# 快速开始

最短路径只有三行：

```bash
go build -o odin-agent ./cmd/odin-agent
go build -o odin-hub   ./cmd/odin-hub
kubectl apply -k deploy/
```

完整的三条路径（agent 单跑 / 本地 hub 对着集群 / 部署到集群）以及排障表，见
[docs/quickstart.md](docs/quickstart.md)。
