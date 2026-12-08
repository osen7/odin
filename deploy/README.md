# Odin Kubernetes 部署指南

本目录包含将 `Odin` 部署到 Kubernetes 集群的完整配置。

## 🚀 快速部署

### 前置要求

1. Kubernetes 集群（版本 >= 1.20）
2. `kubectl` 已配置并可以访问集群
3. `odin-hub` 和 `odin` 的 Docker 镜像已构建并推送到镜像仓库

### 一键部署

```bash
# 使用 kustomize 部署（推荐）
kubectl apply -k deploy/

# 或手动部署各个组件
kubectl apply -f deploy/namespace.yaml
kubectl apply -f deploy/hub-deployment.yaml
kubectl apply -f deploy/agent-daemonset.yaml
```

### 验证部署

```bash
# 检查 Hub 状态
kubectl get deployment -n odin-system odin-hub
kubectl get svc -n odin-system odin-hub

# 检查 Agent 状态（应该在每个节点上运行）
kubectl get daemonset -n odin-system odin-agent
kubectl get pods -n odin-system -l app=odin-agent

# 查看 Hub 日志
kubectl logs -n odin-system -l app=odin-hub --tail=50

# 查看 Agent 日志（选择任意一个节点）
kubectl logs -n odin-system -l app=odin-agent --tail=50
```

## 📋 组件说明

### RBAC 配置（最小权限）

**重要**: Hub 需要 Kubernetes API 权限才能执行节点隔离和 Pod 驱逐操作。

- **ServiceAccount**: `odin-hub-sa`（在 `odin-system` 命名空间）
- **ClusterRole**: `odin-hub-controller`
  - 必需（只读+节点操作）：`nodes` 的 `get/list/patch`（查询状态、打污点）
  - 必需（故障定位）：`pods` 的 `get/list`（查询受影响 Pod）
  - 仅在启用自动隔离/驱逐时需要：`pods/eviction` 的 `create`、`pods` 的 `delete`
- **ClusterRoleBinding**: 将 ServiceAccount 绑定到 ClusterRole

如果你的环境只允许“观察和告警”，不做自动驱逐，可将 `pods/eviction:create` 和 `pods:delete` 去掉。

### Hub Deployment

- **服务类型**: ClusterIP（集群内部访问）
- **ServiceAccount**: `odin-hub-sa`（用于 K8s API 调用）
- **端口**:
  - `8080`: WebSocket（Agent 连接）
  - `8081`: HTTP API（CLI 查询）
- **资源限制**: 256Mi-512Mi 内存，100m-500m CPU
- **健康检查**: HTTP GET `/api/v1/ps`
- **K8s 控制器**: 默认启用（通过 `--enable-k8s-controller` 参数）
- **动作执行门禁**: 默认强制 dry-run。仅当显式增加 `--allow-execute` 参数时，`/api/v1/diagnose?execute=true` 才会真正下发动作
- **Operator 模式**: 支持 CRD `RemediationRequest` 声明式处置（`--enable-operator`）

### Operator（CRD 驱动）

已内置 CRD：

- `remediationrequests.odin.io/v1alpha1`

用途：平台或 SRE 可通过提交 CR 的方式触发节点处置（taint/evict），由 Hub 控制器循环自动 reconcile。

常用命令：

```bash
# 部署 CRD（kustomize 已包含）
kubectl apply -f deploy/crd-remediation-request.yaml

# 提交一个 dry-run 示例请求
kubectl apply -f deploy/operator-remediation-sample.yaml

# 观察状态流转（Pending -> Running -> Succeeded/Failed）
kubectl get remediationrequests -n odin-system
kubectl get remediationrequests sample-node-remediation -n odin-system -o yaml
```

### Agent DaemonSet

- **运行模式**: 每个节点一个 Pod
- **职责**: 只采集必须在节点本地读取的数据——`/sys` 里的 RDMA 端口状态与计数器、
  `/proc` 里训练进程的状态。Hub 能通过网络抓到的（DCGM、node-exporter、cAdvisor）
  都留在 Hub,不进 agent。
- **数据流向**: agent 在 `:9101/events` 上提供事件,由 **Hub 主动抓取**,
  agent 不向 Hub 推送。与 node-exporter、dcgm-exporter 同一套路。
- **权限要求**（按实测收紧,不是按"数据面大概需要什么"估的）:
  - `hostPID: true` - 否则容器只看得见自己的进程
  - `hostNetwork: true` - Hub 按节点 IP + 固定端口抓取
  - 不需要 `privileged`,不需要 `SYS_ADMIN`/`NET_ADMIN`/`BPF`,不以 root 运行
    （`runAsUser: 65534`,`capabilities.drop: [ALL]`）。agent 读的那些文件在
    目标机器上都是 `r--r--r--`,已用 uid 65534 实测可读。
- **只读**: 代码路径里没有 ioctl、没有 ptrace、没有设备 reset、没有写操作;
  `/sys` 和 `/proc` 以 `readOnly` 挂载作为内核层面的兜底。
- **资源限制**: 64Mi-128Mi 内存，20m-100m CPU

## 🔧 配置自定义

### 修改采集与抓取间隔

agent 不需要配 Hub 地址——是 Hub 来抓它。两边各有一个间隔：

```yaml
# agent-daemonset.yaml：agent 多久读一次 /sys 和 /proc
args:
  - "-interval=15s"
```

```yaml
# hub-deployment.yaml：Hub 多久抓一次、多久跑一遍检测
args:
  - "-agent-port=9101"      # 与 agent 的 -listen 端口一致
  - "-detect-interval=30s"
```

改 agent 端口时两处要一起改，否则 Hub 会抓到一个没人监听的端口。

改完重新应用：`kubectl apply -k deploy/`

### 镜像配置

编辑 `kustomization.yaml`，取消注释 `images` 部分并修改镜像地址：

```yaml
images:
  - name: odin-hub
    newName: registry.example.com/odin-hub
    newTag: v1.0.0
  - name: odin
    newName: registry.example.com/odin
    newTag: v1.0.0
```

## 🐳 构建 Docker 镜像

### Hub 镜像

```bash
# 从仓库根目录构建（Dockerfile 里的 COPY 是相对根目录的）
docker build -t odin-hub:latest -f deploy/Dockerfile.hub .
```

运行阶段是 `distroless/static`，不是 `scratch`：Hub 要用 HTTPS 连
kube-apiserver，需要一套 CA 证书。

### Agent 镜像

```bash
# 从仓库根目录构建（Dockerfile 里的 COPY 是相对根目录的）
docker build -t odin-agent:latest -f deploy/Dockerfile.agent .
```

运行阶段是 `scratch`：agent 读的全是内核生成的文件，一个 shell、一个包管理器
对它都没有用处，而每一个都是以 `hostPID` 跑在每台 GPU 节点上的进程的额外攻击面。

## 📊 使用示例

### 通过 Port-Forward 访问 Hub API

```bash
# 转发 HTTP API 端口
kubectl port-forward -n odin-system svc/odin-hub 8081:8081

# 在另一个终端使用 CLI
odin cluster ps --hub http://localhost:8081
odin cluster why job-1234 --hub http://localhost:8081
```

### 直接看某个节点的 agent 在报什么

`kubectl exec` 对 agent 没用——镜像是 `scratch`，里面没有 shell。agent 用
`hostNetwork`，所以在节点上直接 curl 它的端口即可：

```bash
# 在节点上（agent 走 hostNetwork，端口就在宿主机上）
curl -s http://127.0.0.1:9101/events | jq '.count, .reads, .read_at'
curl -s http://127.0.0.1:9101/healthz

# 按事件类型看分布，确认两个源都在出数
curl -s http://127.0.0.1:9101/events | jq '[.events[].event_type] | group_by(.) | map({(.[0]): length}) | add'
```

`count: 0` 不等于故障：一台没有 RDMA 硬件、也没在跑训练的节点报 0 条是对的。
要区分"安静"和"坏了"，看 `reads` 有没有在涨、`read_at` 是否还在推进。

## ⚠️ 安全注意事项

1. **特权模式**: Agent 需要特权模式以访问内核资源，请确保：
   - 使用 Pod Security Policy 或 Pod Security Standards 限制
   - 仅在受信任的节点上运行
   - 定期更新镜像以修复安全漏洞

2. **网络隔离**: Hub 使用 ClusterIP，默认只能在集群内部访问。如需外部访问：
   - 使用 Ingress 或 LoadBalancer
   - 配置 TLS/HTTPS
   - 使用 NetworkPolicy 限制访问

3. **资源限制**: 已设置合理的资源限制，可根据实际负载调整
4. **默认干跑**: 建议保持 Hub 不带 `--allow-execute` 运行，在灰度验证稳定后再按变更流程开启执行能力

## 🔍 故障排查

### Hub 无法启动

```bash
# 查看事件
kubectl describe pod -n odin-system -l app=odin-hub

# 查看日志
kubectl logs -n odin-system -l app=odin-hub
```

### Hub 抓不到 agent

方向别搞反：是 Hub 去抓 agent，不是 agent 连 Hub。所以先看 Hub 日志里的分项计数：

```bash
kubectl logs -n odin-system -l app=odin-hub --tail=50 | grep Scraped
# Scraped 4821 events total (dcgm=3600 node-exporter=1181 agent=40 cadvisor=0)
```

`agent=0` 而集群有 121 个节点，说明抓取失败而不是节点安静，日志里会跟一行
`agent scrape: ...`。常见原因按概率排：

```bash
# 1. agent 没起来
kubectl get ds -n odin-system odin-agent
kubectl get pods -n odin-system -l app=odin-agent -o wide | grep -v Running

# 2. 端口不一致：agent 的 -listen 和 Hub 的 -agent-port 必须是同一个
kubectl get ds -n odin-system odin-agent -o jsonpath='{.spec.template.spec.containers[0].args}'; echo
kubectl get deploy -n odin-system odin-hub -o jsonpath='{.spec.template.spec.containers[0].args}'; echo

# 3. Hub 到节点 IP 的 9101 不通（NetworkPolicy / 安全组）
#    agent 走 hostNetwork，Hub 用的是 Node 对象上的 IP
kubectl get nodes -o custom-columns=NAME:.metadata.name,IP:.status.addresses[0].address
```

### Agent 只看得见自己的进程

`process.state` 事件为 0 而节点上确实在跑训练，先确认 `hostPID: true` 还在。
不需要 `privileged`：agent 读的 `/proc/<pid>/{stat,status,cgroup}` 都是
`r--r--r--`，uid 65534 实测可读。

另一种情况是 agent 读到了进程但按 cgroup 过滤掉了——这是刻意的，只有
容器内的 pod 进程在范围内，节点上其他用户的 python 进程不算。

## 📚 相关文档

- [项目 README](../README.md)
- [架构文档](../docs/WORKSPACE_ARCHITECTURE.md)
- [快速开始](../QUICKSTART.md)

## 训练日志通路（默认关闭）

Hub 除了抓 DCGM / node-exporter / agent，还可以从 Elasticsearch 读训练日志，
由此产出 `step_duration_ms` 和 `rl.*` / `perf.*` / `pipe.*` / `seq.*` 指标，
喂给步时长和 RL 健康检测器。这条通路**默认关闭**，不配 `-es-url` 时 Hub 启动
正常、只少这一类输入。

打开需要三样：

```bash
# 1. 凭据只走环境变量，不进 flag（flag 会出现在 ps 和 pod spec 里）
kubectl -n odin-system create secret generic odin-es \
  --from-literal=user='<只读账号>' \
  --from-literal=password='<密码>'

# 2. 在 hub-deployment.yaml 里取消 -es-url / -es-index / -log-window /
#    -log-max-docs 和 env 段的注释

# 3. 重新 apply
kubectl apply -k deploy/
```

窗口怎么定：`-log-window` 是每个作业每轮读多久的日志。检测器是**无状态**的，
每轮重新读一个窗口，所以窗口必须覆盖足够多的采样点——`StepTimeDetector`
至少需要 8 个 step，而生产 RL 作业 2–5 分钟才一步，默认 10 分钟往往不够。
按作业节奏调到 30–60 分钟；ES 侧的开销随窗口线性增长。

看这条通路是否在跑：

```bash
kubectl -n odin-system logs deploy/odin-hub | grep training-log
# 期望：training-log: N active job(s), K sid(s), E event(s), F query failure(s)
```

`F` 不为 0 通常是 ES 认证失败或 sid 在该窗口里没有日志；两种情况都只影响这条
通路，DCGM 和 agent 不受影响。
