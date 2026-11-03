package main

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/NVIDIA/go-dcgm/pkg/dcgm"
)

// 简化的指标结构（不依赖外部包）
type Metrics struct {
	Timestamp   time.Time     `json:"timestamp"`
	NodeID      string        `json:"node_id"`
	GPUMetrics  []GPUMetrics  `json:"gpu_metrics"`
	SystemLogs  []LogEntry    `json:"system_logs"`
}

type GPUMetrics struct {
	DeviceID string      `json:"device_id"`
	PCIBusID string      `json:"pci_bus_id"`
	DCGM     DCGMMetrics `json:"dcgm"`
	RDMA     *RDMAMetrics `json:"rdma,omitempty"`
}

type DCGMMetrics struct {
	SMUtilization     float64 `json:"sm_utilization"`
	MemoryUtilization float64 `json:"memory_utilization"`
	TemperatureGPU    float64 `json:"temperature_gpu"`
	PowerUsageWatts   float64 `json:"power_usage_watts"`
	MemoryUsedMB      uint64  `json:"memory_used_mb"`
}

type RDMAMetrics struct {
	DeviceName      string  `json:"device_name"`
	TxBytesPerSec   float64 `json:"tx_bytes_per_sec"`
	RxBytesPerSec   float64 `json:"rx_bytes_per_sec"`
	TxPacketsPerSec float64 `json:"tx_packets_per_sec"`
	RxPacketsPerSec float64 `json:"rx_packets_per_sec"`
}

type LogEntry struct {
	Timestamp    time.Time `json:"timestamp"`
	Source       string    `json:"source"`
	Level        string    `json:"level"`
	Message      string    `json:"message"`
	IsGPURelated bool      `json:"is_gpu_related,omitempty"`
	GPUDeviceID  string    `json:"gpu_device_id,omitempty"`
	ErrorType    string    `json:"error_type,omitempty"`
}

type Agent struct {
	nodeID          string
	hostname        string
	collectInterval time.Duration

	// RDMA state protected by mu
	mu               sync.Mutex
	lastRDMACounters map[string]RDMACounters
	lastRDMATime     time.Time
}

type RDMACounters struct {
	TxBytes   uint64
	RxBytes   uint64
	TxPackets uint64
	RxPackets uint64
}

func main() {
	if len(os.Args) < 2 {
		fmt.Println("Usage: ark-agent <command>")
		fmt.Println("Commands:")
		fmt.Println("  run                 - Run agent continuously")
		fmt.Println("  collect-once        - Collect metrics once and print JSON")
		fmt.Println("  collect-once-pretty - Collect metrics once and print formatted")
		os.Exit(1)
	}

	hostname, _ := os.Hostname()
	agent := &Agent{
		nodeID:          hostname,
		hostname:        hostname,
		collectInterval: 10 * time.Second,
		lastRDMACounters: make(map[string]RDMACounters),
		lastRDMATime:    time.Now(),
	}

	command := os.Args[1]

	switch command {
	case "run":
		agent.Run(context.Background())
	case "collect-once":
		metrics := agent.CollectOnce(context.Background())
		data, _ := json.Marshal(metrics)
		fmt.Println(string(data))
	case "collect-once-pretty":
		metrics := agent.CollectOnce(context.Background())
		agent.PrintMetrics(metrics)
	default:
		fmt.Printf("Unknown command: %s\n", command)
		os.Exit(1)
	}
}

func (a *Agent) Run(ctx context.Context) {
	log.Printf("Ark Agent started on node %s", a.nodeID)
	log.Printf("Collect interval: %s", a.collectInterval)

	ticker := time.NewTicker(a.collectInterval)
	defer ticker.Stop()

	// 信号处理
	sigChan := make(chan os.Signal, 1)
	signal.Notify(sigChan, syscall.SIGINT, syscall.SIGTERM)

	for {
		select {
		case <-ctx.Done():
			log.Println("Agent stopped by context")
			return

		case <-sigChan:
			log.Println("Agent stopped by signal")
			return

		case <-ticker.C:
			metrics := a.CollectOnce(ctx)
			a.PrintMetrics(metrics)
		}
	}
}

func (a *Agent) CollectOnce(ctx context.Context) Metrics {
	metrics := Metrics{
		Timestamp: time.Now(),
		NodeID:    a.nodeID,
	}

	// 1. 采集DCGM
	gpuMetrics := a.collectDCGM(ctx)
	metrics.GPUMetrics = gpuMetrics

	// 2. 采集RDMA
	rdmaMetrics := a.collectRDMA(ctx)

	// 3. 关联RDMA到GPU（简化：平均分配）
	if len(rdmaMetrics) > 0 && len(gpuMetrics) > 0 {
		rdmaIdx := 0
		rdmaList := make([]*RDMAMetrics, 0, len(rdmaMetrics))
		for _, v := range rdmaMetrics {
			rdmaList = append(rdmaList, v)
		}

		for i := range metrics.GPUMetrics {
			if rdmaIdx < len(rdmaList) {
				metrics.GPUMetrics[i].RDMA = rdmaList[rdmaIdx]
				rdmaIdx++
			}
		}
	}

	// 4. 采集dmesg日志
	logs := a.collectDmesg(ctx)
	metrics.SystemLogs = logs

	return metrics
}

func (a *Agent) collectDCGM(ctx context.Context) []GPUMetrics {
	// 初始化DCGM
	cleanup, err := dcgm.Init(dcgm.Embedded)
	if err != nil {
		log.Printf("DCGM init failed: %v", err)
		return nil
	}
	defer cleanup()

	// 获取GPU数量
	count, err := dcgm.GetAllDeviceCount()
	if err != nil {
		log.Printf("Get device count failed: %v", err)
		return nil
	}

	// 创建组
	gpuGroup, err := dcgm.CreateGroup("ark-agent-group")
	if err != nil {
		log.Printf("Create group failed: %v", err)
		return nil
	}
	defer dcgm.DestroyGroup(gpuGroup)

	// 添加所有GPU到组
	for i := uint(0); i < count; i++ {
		err = dcgm.AddEntityToGroup(gpuGroup, dcgm.FE_GPU, i)
		if err != nil {
			log.Printf("Add GPU %d to group failed: %v", i, err)
		}
	}

	// 定义要采集的字段
	fields := []dcgm.Short{
		dcgm.DCGM_FI_DEV_GPU_TEMP,        // 150: GPU温度
		dcgm.DCGM_FI_DEV_POWER_USAGE,     // 155: 功耗
		dcgm.DCGM_FI_DEV_GPU_UTIL,        // 203: SM利用率
		dcgm.DCGM_FI_DEV_MEM_COPY_UTIL,   // 204: 内存利用率
		dcgm.DCGM_FI_DEV_FB_USED,         // 251: 显存使用
	}

	fieldGroup, err := dcgm.FieldGroupCreate("ark-agent-fields", fields)
	if err != nil {
		log.Printf("Create field group failed: %v", err)
		return nil
	}
	defer dcgm.FieldGroupDestroy(fieldGroup)

	// Watch字段 - v1.4601.1 API: WatchFields(gpuID uint, fieldsGroup FieldHandle, groupName string) (GroupHandle, error)
	// 为每个GPU单独watch
	for i := uint(0); i < count; i++ {
		_, err := dcgm.WatchFields(i, fieldGroup, fmt.Sprintf("ark-watch-%d", i))
		if err != nil {
			log.Printf("Watch fields for GPU %d failed: %v", i, err)
		}
	}

	// 等待一小段时间让指标采集
	time.Sleep(100 * time.Millisecond)

	// 更新所有字段 - v1.4601.1 API: UpdateAllFields() error
	err = dcgm.UpdateAllFields()
	if err != nil {
		log.Printf("Update fields failed: %v", err)
		return nil
	}

	var result []GPUMetrics

	// 获取每个GPU的指标
	for i := uint(0); i < count; i++ {
		values, err := dcgm.GetLatestValuesForFields(i, fields)
		if err != nil {
			log.Printf("Get values for GPU %d failed: %v", i, err)
			continue
		}

		gpuMetric := GPUMetrics{
			DeviceID: fmt.Sprintf("GPU-%d", i),
		}

		// 获取Bus ID
		deviceInfo, err := dcgm.GetDeviceInfo(i)
		if err == nil {
			gpuMetric.PCIBusID = deviceInfo.PCI.BusID
		}

		// 解析字段值
		for _, val := range values {
			if val.Status != dcgm.DCGM_ST_OK {
				continue
			}

			switch val.FieldID {
			case dcgm.DCGM_FI_DEV_GPU_TEMP:
				gpuMetric.DCGM.TemperatureGPU = float64(val.Int64())
			case dcgm.DCGM_FI_DEV_POWER_USAGE:
				gpuMetric.DCGM.PowerUsageWatts = val.Float64() / 1000.0 // mW转W
			case dcgm.DCGM_FI_DEV_GPU_UTIL:
				gpuMetric.DCGM.SMUtilization = float64(val.Int64())
			case dcgm.DCGM_FI_DEV_MEM_COPY_UTIL:
				gpuMetric.DCGM.MemoryUtilization = float64(val.Int64())
			case dcgm.DCGM_FI_DEV_FB_USED:
				gpuMetric.DCGM.MemoryUsedMB = uint64(val.Int64())
			}
		}

		result = append(result, gpuMetric)
	}

	return result
}

func (a *Agent) getGPUMemory(gpuID string) uint64 {
	cmd := exec.Command("nvidia-smi", "--id="+gpuID, "--query-gpu=memory.used", "--format=csv,noheader,nounits")
	output, err := cmd.Output()
	if err != nil {
		return 0
	}
	mem, _ := strconv.ParseUint(strings.TrimSpace(string(output)), 10, 64)
	return mem
}

func (a *Agent) getGPUBusID(gpuID string) string {
	cmd := exec.Command("nvidia-smi", "--id="+gpuID, "--query-gpu=pci.bus_id", "--format=csv,noheader")
	output, err := cmd.Output()
	if err != nil {
		return ""
	}
	return strings.TrimSpace(string(output))
}

func (a *Agent) collectRDMA(ctx context.Context) map[string]*RDMAMetrics {
	now := time.Now()

	a.mu.Lock()
	delta := now.Sub(a.lastRDMATime).Seconds()
	lastTime := a.lastRDMATime
	a.mu.Unlock()

	// On first collection or clock adjustment, update baseline and return empty
	if delta <= 0 || lastTime.IsZero() {
		entries, err := os.ReadDir("/sys/class/infiniband")
		if err != nil {
			return nil
		}

		a.mu.Lock()
		for _, entry := range entries {
			if !strings.HasPrefix(entry.Name(), "mlx5_") || strings.Contains(entry.Name(), "bond") {
				continue
			}
			countersPath := filepath.Join("/sys/class/infiniband", entry.Name(), "ports/1/counters")
			a.lastRDMACounters[entry.Name()] = RDMACounters{
				TxBytes:   readCounter(countersPath, "port_xmit_data") * 4,
				RxBytes:   readCounter(countersPath, "port_rcv_data") * 4,
				TxPackets: readCounter(countersPath, "port_xmit_packets"),
				RxPackets: readCounter(countersPath, "port_rcv_packets"),
			}
		}
		a.lastRDMATime = now
		a.mu.Unlock()

		return nil // Return nil on first collection
	}

	entries, err := os.ReadDir("/sys/class/infiniband")
	if err != nil {
		return nil
	}

	result := make(map[string]*RDMAMetrics)

	for _, entry := range entries {
		if !strings.HasPrefix(entry.Name(), "mlx5_") || strings.Contains(entry.Name(), "bond") {
			continue
		}

		countersPath := filepath.Join("/sys/class/infiniband", entry.Name(), "ports/1/counters")

		current := RDMACounters{
			TxBytes:   readCounter(countersPath, "port_xmit_data") * 4,
			RxBytes:   readCounter(countersPath, "port_rcv_data") * 4,
			TxPackets: readCounter(countersPath, "port_xmit_packets"),
			RxPackets: readCounter(countersPath, "port_rcv_packets"),
		}

		a.mu.Lock()
		if last, exists := a.lastRDMACounters[entry.Name()]; exists {
			result[entry.Name()] = &RDMAMetrics{
				DeviceName:      entry.Name(),
				TxBytesPerSec:   float64(current.TxBytes-last.TxBytes) / delta,
				RxBytesPerSec:   float64(current.RxBytes-last.RxBytes) / delta,
				TxPacketsPerSec: float64(current.TxPackets-last.TxPackets) / delta,
				RxPacketsPerSec: float64(current.RxPackets-last.RxPackets) / delta,
			}
		}

		a.lastRDMACounters[entry.Name()] = current
		a.mu.Unlock()
	}

	a.mu.Lock()
	a.lastRDMATime = now
	a.mu.Unlock()

	return result
}

func (a *Agent) collectDmesg(ctx context.Context) []LogEntry {
	cmd := exec.CommandContext(ctx, "dmesg", "-T", "--level=err,warn")
	output, err := cmd.Output()
	if err != nil {
		return nil
	}

	var logs []LogEntry
	lines := strings.Split(string(output), "\n")

	// 只取最近50条GPU相关的
	count := 0
	for i := len(lines) - 1; i >= 0 && count < 50; i-- {
		line := lines[i]
		if line == "" {
			continue
		}

		lower := strings.ToLower(line)
		isGPU := strings.Contains(lower, "nvidia") || strings.Contains(lower, "gpu") ||
			strings.Contains(lower, "xid") || strings.Contains(lower, "nvlink")

		if !isGPU {
			continue
		}

		logs = append(logs, LogEntry{
			Timestamp:    time.Now(), // 简化：实际应解析时间戳
			Source:       "dmesg",
			Level:        "error",
			Message:      line,
			IsGPURelated: true,
		})
		count++
	}

	return logs
}

func (a *Agent) PrintMetrics(m Metrics) {
	fmt.Println("\n=== Ark Agent Metrics ===")
	fmt.Printf("Time: %s\n", m.Timestamp.Format(time.RFC3339))
	fmt.Printf("Node: %s\n\n", m.NodeID)

	fmt.Printf("GPUs: %d\n", len(m.GPUMetrics))
	for _, gpu := range m.GPUMetrics {
		fmt.Printf("\n%s (%s):\n", gpu.DeviceID, gpu.PCIBusID)
		fmt.Printf("  SM Util:     %.1f%%\n", gpu.DCGM.SMUtilization)
		fmt.Printf("  Memory Util: %.1f%%\n", gpu.DCGM.MemoryUtilization)
		fmt.Printf("  Memory Used: %d MB\n", gpu.DCGM.MemoryUsedMB)
		fmt.Printf("  Temperature: %.0f°C\n", gpu.DCGM.TemperatureGPU)
		fmt.Printf("  Power:       %.0f W\n", gpu.DCGM.PowerUsageWatts)

		if gpu.RDMA != nil {
			fmt.Printf("  RDMA %s:\n", gpu.RDMA.DeviceName)
			fmt.Printf("    Tx: %.2f MB/s, %.0f pps\n",
				gpu.RDMA.TxBytesPerSec/1024/1024, gpu.RDMA.TxPacketsPerSec)
			fmt.Printf("    Rx: %.2f MB/s, %.0f pps\n",
				gpu.RDMA.RxBytesPerSec/1024/1024, gpu.RDMA.RxPacketsPerSec)
		}
	}

	if len(m.SystemLogs) > 0 {
		fmt.Printf("\nRecent GPU Errors: %d\n", len(m.SystemLogs))
		for i, log := range m.SystemLogs {
			if i >= 3 {
				break
			}
			fmt.Printf("  [%s] %s\n", log.Source, log.Message[:min(80, len(log.Message))])
		}
	}

	fmt.Println()
}

func readCounter(dir, name string) uint64 {
	path := filepath.Join(dir, name)
	data, err := os.ReadFile(path)
	if err != nil {
		return 0
	}
	val, _ := strconv.ParseUint(strings.TrimSpace(string(data)), 10, 64)
	return val
}

func min(a, b int) int {
	if a < b {
		return a
	}
	return b
}
