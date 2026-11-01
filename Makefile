.PHONY: build test vet fmt check manifests docker-agent docker-hub deploy-dryrun

# controller-gen 固定版本:CRD schema 由它从 Go 类型生成,换版本可能
# 改变生成结果,而生成结果是要提交进仓库的。
CONTROLLER_GEN_VERSION ?= v0.16.5
CONTROLLER_GEN ?= $(shell go env GOPATH)/bin/controller-gen

IMAGE_REGISTRY ?= ark
IMAGE_TAG      ?= latest

build:
	go build ./...

test:
	go test ./...

vet:
	go vet ./...

fmt:
	gofmt -w cmd pkg api

# 提交前跑这个。顺序是刻意的:编译不过就没必要看测试。
check: build vet test

$(CONTROLLER_GEN):
	GOPROXY=$${GOPROXY:-https://goproxy.cn} \
	go install sigs.k8s.io/controller-tools/cmd/controller-gen@$(CONTROLLER_GEN_VERSION)

# 重新生成 CRD schema 并与仓库里的版本对比。
#
# deploy/crd-ark-incident.yaml 目前是手写的,因为这个环境装不上
# controller-gen(拉依赖要十几分钟还没完)。手写的 schema 会和 Go 结构体
# 静默漂移,漂移的表现是 API server 丢掉它不认识的字段——不报错,数据直接
# 不见。所以在能装上工具的机器上跑这个目标,把 diff 看一遍。
#
# 手写那份已经在真集群上验过两层:CRD 自身通过服务端校验,Hub 的 typed
# client 产出的实例也创建成功。但那证明的是"现在对得上",不是"以后不会漂"。
manifests: $(CONTROLLER_GEN)
	$(CONTROLLER_GEN) crd paths=./api/... output:crd:dir=/tmp/ark-crds
	@diff -u deploy/crd-ark-incident.yaml /tmp/ark-crds/ark.io_arkincidents.yaml \
		&& echo "CRD 与 Go 类型一致" \
		|| echo "CRD 已漂移,用生成结果替换 deploy/crd-ark-incident.yaml"

docker-agent:
	docker build -t $(IMAGE_REGISTRY)-agent:$(IMAGE_TAG) -f deploy/Dockerfile.agent .

docker-hub:
	docker build -t $(IMAGE_REGISTRY)-hub:$(IMAGE_TAG) -f deploy/Dockerfile.hub .

# 对真集群做服务端校验,不创建任何对象。比 client-side 校验强:schema、
# 准入控制、字段裁剪都会真的跑一遍。
deploy-dryrun:
	kubectl apply -k deploy/ --dry-run=server
