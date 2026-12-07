package main

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

func main() {
	fmt.Println("=== Testing Odin Agent Collectors (Simplified) ===")
	fmt.Printf("Hostname: %s\n", getHostname())
	fmt.Printf("Time: %s\n\n", time.Now().Format(time.RFC3339))

	ctx := context.Background()

	// 1. Test RDMA
	fmt.Println("1. Testing RDMA Collector...")
	testRDMA(ctx)

	// 2. Test dmesg
	fmt.Println("\n2. Testing Dmesg Collector...")
	testDmesg(ctx)

	// 3. Test NCCL
	fmt.Println("\n3. Testing NCCL Collector...")
	testNCCL(ctx)

	// 4. Test DCGM (via command)
	fmt.Println("\n4. Testing DCGM (via dcgmi)...")
	testDCGMCommand(ctx)

	fmt.Println("\n=== Test Complete ===")
}

func testRDMA(ctx context.Context) {
	if _, err := os.Stat("/sys/class/infiniband"); os.IsNotExist(err) {
		fmt.Println("  ✗ No RDMA devices found")
		return
	}

	entries, err := os.ReadDir("/sys/class/infiniband")
	if err != nil {
		fmt.Printf("  ✗ Read infiniband dir failed: %v\n", err)
		return
	}

	count := 0
	for _, entry := range entries {
		if strings.HasPrefix(entry.Name(), "mlx5_") && !strings.Contains(entry.Name(), "bond") {
			count++
		}
	}

	fmt.Printf("  ✓ Found %d RDMA devices\n", count)

	// 测试读取计数器
	for _, entry := range entries {
		if !strings.HasPrefix(entry.Name(), "mlx5_") || strings.Contains(entry.Name(), "bond") {
			continue
		}

		countersPath := filepath.Join("/sys/class/infiniband", entry.Name(), "ports/1/counters")
		txData := readCounter(countersPath, "port_xmit_data")
		rxData := readCounter(countersPath, "port_rcv_data")
		txPkts := readCounter(countersPath, "port_xmit_packets")
		rxPkts := readCounter(countersPath, "port_rcv_packets")

		fmt.Printf("  ✓ %s:\n", entry.Name())
		fmt.Printf("    Tx: %d bytes (%d MB), %d packets\n", txData*4, txData*4/1024/1024, txPkts)
		fmt.Printf("    Rx: %d bytes (%d MB), %d packets\n", rxData*4, rxData*4/1024/1024, rxPkts)

		if count > 0 {
			break // 只显示第一个
		}
	}
}

func testDmesg(ctx context.Context) {
	// 使用dmesg命令
	cmd := exec.CommandContext(ctx, "dmesg", "-T", "--level=err,warn")
	output, err := cmd.Output()
	if err != nil {
		fmt.Printf("  ✗ dmesg command failed: %v\n", err)
		return
	}

	lines := strings.Split(string(output), "\n")
	gpuErrors := 0
	var recentErrors []string

	for _, line := range lines {
		lower := strings.ToLower(line)
		if strings.Contains(lower, "nvidia") || strings.Contains(lower, "gpu") ||
			strings.Contains(lower, "xid") || strings.Contains(lower, "nvlink") {
			gpuErrors++
			if len(recentErrors) < 5 {
				recentErrors = append(recentErrors, line)
			}
		}
	}

	fmt.Printf("  ✓ Found %d GPU-related log entries\n", gpuErrors)

	if len(recentErrors) > 0 {
		fmt.Println("  Recent errors:")
		for _, err := range recentErrors {
			fmt.Printf("    %s\n", err)
		}
	}
}

func testNCCL(ctx context.Context) {
	// 使用nvidia-smi查找GPU进程
	cmd := exec.CommandContext(ctx, "nvidia-smi", "--query-compute-apps=pid,used_memory,gpu_bus_id", "--format=csv,noheader")
	output, err := cmd.Output()
	if err != nil {
		fmt.Printf("  ✗ nvidia-smi failed: %v\n", err)
		return
	}

	lines := strings.Split(strings.TrimSpace(string(output)), "\n")
	processCount := 0

	for _, line := range lines {
		if line == "" {
			continue
		}
		processCount++

		parts := strings.Split(line, ",")
		if len(parts) < 3 {
			continue
		}

		pid := strings.TrimSpace(parts[0])
		mem := strings.TrimSpace(parts[1])
		busID := strings.TrimSpace(parts[2])

		fmt.Printf("  ✓ Found GPU process: PID=%s, Memory=%s MB, GPU=%s\n", pid, mem, busID)

		// 尝试读取环境变量
		if pidInt, err := strconv.Atoi(pid); err == nil {
			envPath := filepath.Join("/proc", pid, "environ")
			envData, err := os.ReadFile(envPath)
			if err == nil {
				envStr := string(envData)
				rank := extractEnv(envStr, "RANK")
				worldSize := extractEnv(envStr, "WORLD_SIZE")
				localRank := extractEnv(envStr, "LOCAL_RANK")

				if rank != "N/A" || worldSize != "N/A" {
					fmt.Printf("    NCCL: RANK=%s, WORLD_SIZE=%s, LOCAL_RANK=%s\n", rank, worldSize, localRank)
				}
			}
			_ = pidInt
		}

		if processCount >= 3 {
			break
		}
	}

	if processCount == 0 {
		fmt.Println("  ✗ No GPU processes found")
	} else {
		fmt.Printf("  ✓ Total: %d GPU processes\n", processCount)
	}
}

func testDCGMCommand(ctx context.Context) {
	// 测试dcgmi是否可用
	cmd := exec.CommandContext(ctx, "dcgmi", "discovery", "-l")
	output, err := cmd.Output()
	if err != nil {
		fmt.Printf("  ✗ dcgmi not available: %v\n", err)
		return
	}

	lines := strings.Split(string(output), "\n")
	for _, line := range lines {
		if strings.Contains(line, "GPUs found") {
			fmt.Printf("  ✓ %s\n", line)
			break
		}
	}

	// 测试采集指标
	cmd = exec.CommandContext(ctx, "dcgmi", "dmon", "-e", "150,155,203,204", "-c", "1")
	output, err = cmd.Output()
	if err != nil {
		fmt.Printf("  ✗ dcgmi dmon failed: %v\n", err)
		return
	}

	fmt.Println("  ✓ DCGM metrics sample:")
	lines = strings.Split(string(output), "\n")
	for i, line := range lines {
		if i < 5 {
			fmt.Printf("    %s\n", line)
		}
	}
}

func getHostname() string {
	hostname, _ := os.Hostname()
	return hostname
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

func extractEnv(envStr, key string) string {
	for _, kv := range strings.Split(envStr, "\x00") {
		parts := strings.SplitN(kv, "=", 2)
		if len(parts) == 2 && parts[0] == key {
			return parts[1]
		}
	}
	return "N/A"
}
