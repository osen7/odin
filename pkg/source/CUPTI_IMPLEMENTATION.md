# CUPTI Kernel Tracing Implementation

## 概述

为 Odin 实现了 CUPTI Activity API 集成，用于采集 GPU kernel 执行信息。当前实现包含完整的 Go 侧接口和数据结构，C++/cgo 部分标记为 TODO，需要后续实现。

## 实现的内容

### 1. Event 类型（pkg/event/event.go）

新增 `KindGPUKernel` 事件类型：

```go
KindGPUKernel Kind = "gpu.kernel"
```

用于表示单个 GPU kernel 的执行信息。对应 ARGUS 论文 §4.3 GPU 层。

### 2. CUPTI Kernel Source（pkg/source/cupti_kernel.go）

#### 核心结构

**CUPTIKernelSource**
- 主要的数据源结构，负责从 CUPTI 读取 kernel traces 并转换为 Event
- 包含优雅降级：CUPTI 不可用时自动禁用，不影响其他 source

**CUPTIBackend 接口**
```go
type CUPTIBackend interface {
    Initialize() error
    Collect() ([]KernelTrace, error)
    Close() error
}
```

这个接口是关键设计：
- **可测试性**：Go 侧逻辑可以用 FakeCUPTIBackend 测试，无需真实 GPU
- **清晰边界**：C/Go 边界在这里，cgo 复杂性被隔离
- **可替换**：未来可以支持不同的 profiling backend（AMD ROCm, Intel Level Zero）

**KernelTrace 结构**
```go
type KernelTrace struct {
    Name     string  // kernel 名称
    DeviceID uint32  // GPU 设备号 (0-7)
    StreamID uint32  // CUDA stream ID
    Start    uint64  // 开始时间（纳秒）
    End      uint64  // 结束时间（纳秒）
    CorrelationID uint32  // 关联 ID（future use）
    PID      uint32  // 启动该 kernel 的进程
}
```

这是 C/Go 数据交换的边界结构，设计原则：
- 扁平结构，易于在 cgo 间传递
- 只包含必要信息，避免过度设计
- 时间用纳秒表示（CUPTI 原生单位），转换推迟到 Event 层

#### 三个工程优化（ARGUS Appendix A）

实现框架已就位，具体优化需要在 C++ 层实现：

1. **选择性注入**
   - 通过 `/proc/<pid>/cgroup` 识别训练进程
   - 只对训练进程启用 CUPTI tracing
   - 避免浪费资源 trace 系统服务

2. **预分配缓冲区**
   - 在 C++ 层预分配固定大小的 ring buffer
   - 避免 CUPTI 回调中的动态内存分配
   - 防止内存碎片和 OOM

3. **背压控制**
   - 当缓冲区达到 80% 时，丢弃新记录
   - 宁可丢失部分 trace，也不阻塞训练
   - 采样视图已足够诊断

### 3. Agent 集成（cmd/odin-agent/main.go）

在 `collection` 结构中添加了 `cuptiKernel` source：

```go
type collection struct {
    node        string
    rdma        *source.RDMASource
    proc        *source.ProcSource
    trainingLog *source.TrainingLogSource
    cuptiKernel *source.CUPTIKernelSource  // 新增
    // ...
}
```

在 `refresh()` 中调用采集：

```go
func (c *collection) refresh() {
    events := append(c.rdma.Collect(), c.proc.Collect()...)
    events = append(events, c.trainingLog.Collect()...)
    events = append(events, c.cuptiKernel.Collect()...)  // 新增
    // ...
}
```

### 4. 测试（pkg/source/cupti_kernel_test.go）

包含完整的单元测试：
- ✅ 正常采集流程
- ✅ Backend 错误处理
- ✅ CUPTI 不可用时的降级行为
- ✅ 空缓冲区处理
- ✅ Duration 计算

使用 `FakeCUPTIBackend` 进行测试，无需真实 GPU。

## 未实现的部分（TODO）

### C++/cgo 实现

需要创建 `pkg/source/cupti_kernel_cgo.c` 和对应的头文件，实现：

```c
// 初始化 CUPTI 订阅
int cupti_init(void);

// 采集 kernel traces，写入预分配的 buffer
// 返回实际写入的 trace 数量
int cupti_collect(KernelTrace* buffer, int max_count);

// 关闭 CUPTI 订阅
void cupti_close(void);
```

关键点：
1. **Activity API 订阅**
   ```c
   cuptiActivityEnable(CUPTI_ACTIVITY_KIND_KERNEL);
   cuptiActivityRegisterCallbacks(bufferRequested, bufferCompleted);
   ```

2. **Buffer 管理**
   - 预分配 ring buffer（建议 10MB，可配置）
   - 在 `bufferRequested` 回调中返回预分配的 buffer
   - 在 `bufferCompleted` 回调中解析 activity records

3. **选择性注入**
   - 读取 `/proc/<pid>/cgroup`，查找 `kubepods` 路径
   - 只对训练 pod（通过 label 或 namespace 识别）启用
   - 使用 `cuptiEnableCallback()` 的 context 参数过滤

4. **背压控制**
   - 维护 buffer 使用率计数器
   - 超过阈值时，设置标志位，`bufferCompleted` 中丢弃记录
   - 记录丢弃数量，周期性 emit 为 metric

### Event 字段扩展

当前 `event.Event` 不包含 `StreamID` 和 `CorrelationID` 字段。需要：

1. 在 `event.Event` 中添加可选字段：
   ```go
   StreamID      uint32 `json:"stream_id,omitempty"`
   CorrelationID uint32 `json:"correlation_id,omitempty"`
   ```

2. 或者使用通用的 `Metadata map[string]interface{}`，但这会失去类型安全。

### 配置支持

硬编码的参数应该可配置：
- Buffer 大小
- 背压阈值
- 是否启用选择性注入
- 训练进程识别规则（cgroup pattern）

建议通过环境变量或配置文件：
```go
CUPTI_BUFFER_SIZE=10485760  // 10MB
CUPTI_BACKPRESSURE_THRESHOLD=0.8
CUPTI_FILTER_TRAINING_ONLY=true
```

## 设计原则（Linus 风格）

### 1. 好品味：消除特殊情况

- CUPTI 不可用不是错误，是正常状态 → 优雅降级，enabled=false
- Backend 接口统一真实/测试路径 → 无需 `if testing {...}` 分支
- Buffer 空不是特殊情况 → 返回 nil，与其他 source 一致

### 2. 数据结构先行

"Bad programmers worry about the code. Good programmers worry about data structures."

- `KernelTrace` 是 C/Go 边界的清晰数据契约
- `CUPTIBackend` 接口隔离复杂性，Go 侧只处理 []KernelTrace
- Event 转换在一个地方（`traceToEvent`），不分散

### 3. 实用主义

- 不实现不需要的功能：CorrelationID 留到真正需要时再加
- 不过度优化：buffer size 硬编码 OK，配置系统可以后加
- 解决真实问题：看到"step 94 慢"时，需要知道是哪个 kernel

### 4. 向后兼容

- 新增 Kind，不改动现有 Event 结构
- Agent 新增 source，不影响现有 source
- CUPTI 失败时，其他 source 正常工作

## 使用示例

### Agent 侧（自动）

Agent 启动后自动采集，无需配置：

```bash
# 正常情况：有 GPU 且 CUPTI 可用
2024-11-02 10:00:00 INFO cupti: initialized, tracing enabled

# 降级情况：无 GPU 或 CUPTI 不可用
2024-11-02 10:00:00 WARN cupti: CUPTI backend not implemented yet, tracing disabled
```

### Hub 侧（事件消费）

Hub 收到的 Event：

```json
{
  "ts": 1730563200000,
  "event_type": "gpu.kernel",
  "source": "cupti",
  "entity_id": "gpu-3",
  "node_id": "node-a",
  "metric": "nccl_allreduce_ring_ll_sum_f32",
  "value": {"kind": "numeric", "numeric": 12.5},
  "pid": 123456
}
```

字段含义：
- `entity_id`: GPU 设备（detector 用这个找慢的 GPU）
- `metric`: Kernel 名称（说明具体哪个操作慢）
- `value`: Duration 毫秒（量化"慢"的程度）
- `pid`: 进程号（关联到具体的训练 job）

### Detector 使用

```go
// 示例：找到同一时间窗口内，某个 kernel 在不同 GPU 上的耗时
func detectKernelStraggler(events []*event.Event) {
    kernelDurations := make(map[string]map[string]float64) // kernel -> gpu -> duration
    
    for _, e := range events {
        if e.Kind != event.KindGPUKernel {
            continue
        }
        if kernelDurations[e.Metric] == nil {
            kernelDurations[e.Metric] = make(map[string]float64)
        }
        kernelDurations[e.Metric][e.EntityID] = e.Value.Numeric
    }
    
    // 对每个 kernel，比较不同 GPU 的耗时
    for kernel, gpuTimes := range kernelDurations {
        max := findMax(gpuTimes)
        avg := average(gpuTimes)
        if max > avg * 1.5 {  // 慢 50% 以上
            fmt.Printf("Straggler detected: %s on %s (%.2fms vs avg %.2fms)\n",
                kernel, findMaxGPU(gpuTimes), max, avg)
        }
    }
}
```

## 性能考虑

### 开销估算（基于 ARGUS 论文）

- CUPTI Activity API：< 5% GPU 利用率影响
- Memory：10MB buffer per node（8 nodes = 80MB）
- Network：假设 1000 kernels/sec，每个 event ~200 bytes → 200KB/s/node

### 优化点

1. **批量传输**：Hub 按批次拉取，而非实时推送
2. **采样**：背压控制天然实现了采样，慢时保留最关键的 traces
3. **过滤**：只 trace 训练进程，过滤掉 99% 的无关 kernel

## 参考资料

- ARGUS 论文 §4.3 "Kernel Activity"
- ARGUS Appendix A "CUPTI Engineering Optimizations"
- NVIDIA CUPTI 文档：https://docs.nvidia.com/cupti/
- CUPTI Samples：`/usr/local/cuda/extras/CUPTI/samples/activity_trace_async`

## 下一步

1. **优先级 P0**：实现 C++/cgo 层，让 CUPTI 真正工作
2. **优先级 P1**：在测试集群验证（有真实 GPU 和训练负载）
3. **优先级 P2**：添加配置支持和监控指标（dropped traces count）
4. **优先级 P3**：扩展 Event 支持 StreamID/CorrelationID（如需要）

## 文件清单

```
pkg/event/event.go                    # 新增 KindGPUKernel
pkg/source/cupti_kernel.go            # CUPTI source 实现（Go 部分）
pkg/source/cupti_kernel_test.go       # 单元测试
pkg/source/cupti_kernel_cgo.c         # TODO: C++ 实现
pkg/source/cupti_kernel_cgo.h         # TODO: C++ 头文件
cmd/odin-agent/main.go                 # 集成到 agent
```
