# odin-infra Helm Chart

部署组件：

- `odin-hub`（Deployment + Service）
- `odin-agent`（DaemonSet）
- Hub RBAC（ServiceAccount/ClusterRole/ClusterRoleBinding，可选）

快速验证：

```bash
helm lint charts/odin-infra
helm template odin charts/odin-infra --namespace odin-system >/tmp/odin.yaml
```
