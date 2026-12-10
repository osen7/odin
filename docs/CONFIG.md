# 集群配置：换一个集群要动哪几行

Odin 的 Hub 需要知道一些**只存在于人脑和运维约定里**的东西：作业身份用哪个标签、节点池叫什么、DCGM 在哪、UFM/ES 的地址是什么。这些不是故障判据，也不该编译进二进制。它们集中在一个 YAML 里，只挂在 Hub 上。

**Agent 不读这份配置。** `odin-agent` 的 `-listen/-interval/-sys-root/-vm-url` 保持不变：agent 描述的是"这一台机器"，不是"这个集群"。

## 优先级

```
内置默认值  ->  配置文件 (-config，默认 /etc/odin/hub.yaml)  ->  命令行 flag（仅覆盖，供调试）
```

- 没有配置文件：用默认值启动，日志里有一行 `not found; using built-in defaults`。**这不是错误**。
- 文件存在但字段拼错：启动失败，错误里带字段名。静默忽略一个拼错的约定，比不配更危险。
- flag 只有**显式传入**才覆盖；不传时配置文件说了算。

## 换集群：先改这三行

大多数新集群只需要动这里。其余项在默认值适用时可以整段删掉。

```yaml
cluster:
  sidLabels: ["ky-sid", "sid"]   # ① 本集群作业身份标签，按优先级排
  poolLabel: reserved            # ② 节点上表示池名的标签“键”
  poolRoles:                     # ③ 池名关键字 -> debug/train/service
    cog1: debug

sources:
  es:
    url: "http://172.28.52.11:9200"   # ④ 没有就删掉整段（训练日志通路关闭）
  ufm:                                # ⑤ 没有 InfiniBand 就删掉整段
    - name: compute
      fabric: compute
      hosts: ["10.0.0.10", "10.0.0.11"]
      enabled: true
```

DCGM 若不是上游默认安装（`kube-system` / `app=nvidia-dcgm-exporter` / `9400`），再改 `sources.dcgm` 三行。

## 什么进了配置，为什么

| 配置项 | 默认值 | 为什么不能原生发现 | 换集群时 |
|---|---|---|---|
| `cluster.sidLabels` | `["ky-sid", "sid"]` | 标签键是平台起的名字；对象只带值，不带"这是作业身份"的语义 | 改成新平台的键，顺序=优先级 |
| `cluster.poolLabel` | `reserved` | 节点标签键同样是约定；值（池名）在对象上，键不在 | 改成新集群的节点标签键 |
| `cluster.poolRoles` | `{}`（不分类） | 池名到用途的映射没有任何原生对象记录 | 按池名关键字填 `debug/train/service`；不填就不产出角色事实 |
| `sources.dcgm.namespace` | `kube-system` | exporter 是普通 DaemonSet，装在哪由部署决定 | 改成实际命名空间 |
| `sources.dcgm.appLabel` | `nvidia-dcgm-exporter` | 同上，`app` 标签值由 chart/部署决定 | 改成实际标签值 |
| `sources.dcgm.port` | `9400` | hostPort 是部署参数，不是 API 对象上的发现项 | 改成实际端口 |
| `sources.ufm[]` | `[]`（关闭） | UFM 是集群外的设备管理器，K8s 里没有它的地址 | 填 hosts（master 在前）；没有 UFM 就删掉 |
| `sources.es.url` | `""`（关闭） | Elasticsearch 在集群外，地址无法从 K8s 推出 | 填 URL；不启用日志通路就留空 |
| `sources.es.index` | `prod-training-job-log-v2-1-*` | 索引名是日志平台的约定 | 改成新集群的索引模式 |
| `sources.es.window` | `10m` | 这是**取数窗口**，不是判定阈值：决定每轮拉多少数据 | 日志延迟大就调大，例如 `30m` |

`poolRoles` 的匹配规则：池名**包含**关键字即命中（大小写不敏感），多个命中取最长关键字，同样长按字典序。例如 `xjdlp3-cog1-cogllm-h200-reserved` 命中 `cog1` → `debug`。命中的角色会作为 `node.pool_role` 事实和 `node.pool` 一起发布，供需要按池语义区分的消费者读取（现有检测器仍用 `node.training_pods` 判断节点上有没有作业在跑，不依赖池名）。不配角色就只有 `node.pool`，事件流与以前完全一致。

## 什么故意没进配置

| 没进配置的东西 | 原生来源 | 理由 |
|---|---|---|
| 节点名 | `topology.Index.NodeIDs()` | API server 就是权威，配置一份副本只会和它对不上 |
| 作业类型 / 归属 | `ownerReferences`（PyTorchJob、RayJob、RayCluster） | 对象自己说了，按名字前缀猜是另一套会过时的约定 |
| Pod 角色（master/worker/head） | 框架自己的标签（`training.kubeflow.org/replica-type`、`ray.io/node-type`） | 同上是原生字段 |
| 判定阈值（2%、10 轮、25%…） | `pkg/detector` 常量 | 产品决策，不是集群属性；一旦可配，每个部署都是不同产品 |
| Agent 的 `-listen/-interval/-sys-root/-vm-url` | agent 自己的 flag | agent 零集群配置是设计，不是遗漏 |
| UFM / ES 的账号密码 | Secret → 环境变量 | 配置会进 ConfigMap、`kubectl get -o yaml`、备份和 Git。文件里写 `user/password` 会被当未知字段拒绝启动 |
| Hub/agent 端口、抓取间隔 | 部署参数 | 属于"这次部署怎么接线"，不是"这个集群叫什么" |

阈值不在这里的另一个原因：`docs/CALIBRATION.md` 记录的阈值需要按实测数据整体校准，单独把某个数挪进 ConfigMap 只会制造"看起来可调、其实没有依据"的旋钮。

## 部署

- `deploy/configmap.yaml` 是一份带注释的完整示例，挂到 `/etc/odin/hub.yaml`。
- `deploy/hub-deployment.yaml` 传 `-config=/etc/odin/hub.yaml`，并把 ConfigMap 以 `optional: true` 挂进 `/etc/odin`：ConfigMap 被删掉时 Hub 仍能用默认值启动。
- Secret（`odin-ufm`、`odin-es`）由部署方创建，Deployment 只引用键名。Secret 不存在时对应数据源保持关闭，Hub 不会因此起不来。
- Hub 只在启动时读配置；改完 ConfigMap 需要滚动重启 Deployment。

## 以后接 Apollo

`pkg/config` 已经留好接口，不需要动任何调用方：

```go
type Loader interface {
    Load() (Config, error)
    Name() string
}
```

`FileLoader` 是第一个实现。接 Apollo 时新增 `ApolloLoader`：

1. 从 Apollo 取回同一份 YAML 文本（namespace/appId/cluster 由部署参数给）。
2. 调用 `config.Decode(strings.NewReader(text))` —— 和文件加载共用默认值、`KnownFields` 严格校验和 `Validate`，不要另写一套解析。
3. `Name()` 返回能定位来源的字符串，例如 `apollo:odin/hub.yaml`。
4. 在 `cmd/odin-hub` 里按启动参数选择 Loader；`config.Load` 之后的 flag 覆盖逻辑不变，优先级仍是"默认值 → Loader → flag"。
5. Apollo 自身的访问凭据同样走环境变量/Secret，不进这份 YAML。

热更新不在当前范围内：配置只在启动时读一次，改 Apollo 后需要重启（或后续在 Loader 之上加显式的 reload 路径，而不是让每个组件自己轮询）。
