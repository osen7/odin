# Release Guide

## Versioning

- Workspace version is defined in root `Cargo.toml`.
- Keep crate versions aligned unless there is a strong reason to split.

## Pre-release Checklist

1. `gofmt -l cmd pkg api`（应无输出）
2. `go vet ./...`
3. `go test ./...`
4. `bash scripts/check-doc-links.sh && bash scripts/check-doc-index.sh`
4. `helm lint charts/odin-infra`
5. `helm template odin charts/odin-infra --namespace odin-system`

## Release Artifacts

- `odin` binary
- `odin-hub` binary
- Helm chart package: `charts/odin-infra`
- Rules bundle: `rules/*.yaml`

## Tagging

```bash
git tag v0.1.0
git push origin v0.1.0
```
