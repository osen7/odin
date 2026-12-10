// Package topology builds an in-memory index of device→pod→workload relationships.
//
// Design principles (KISS):
// - Works with any workload type (PyTorchJob, Ray, StatefulSet, custom operators)
// - Rank info is optional: has it → rank-level attribution, missing → pod-level
// - No persistence: rebuild from K8s API on startup (seconds), watch for updates
package topology

import (
	"fmt"
	"sort"
	"strings"
	"sync"
)

// Index is an in-memory map of cluster topology for fault attribution.
type Index struct {
	mu sync.RWMutex

	// device → pod: "gpu-3@node-a" → PodKey{ns, name}
	deviceToPod map[string]PodKey

	// pod → workload: PodKey → WorkloadInfo
	podToWorkload map[PodKey]WorkloadInfo

	// pod → devices: PodKey → ["gpu-0@node-a", "gpu-1@node-a"]
	podDevices map[PodKey][]string

	// node → devices: "node-a" → ["gpu-0", "gpu-1", ...]
	nodeDevices map[string][]string

	// Optional: pod → rank (empty if not available)
	podRank map[PodKey]int

	// pod → placement: which node, how many devices. Known from the K8s API
	// alone, unlike the specific device indices.
	podPlacement map[PodKey]Placement

	// pod UID → pod: "a1b2c3d4-..." → PodKey{ns, name}
	//
	// This is the entry point for anything that saw a process rather than a
	// pod. A node-local source reading /proc finds a UID in the cgroup path
	// and nothing else; the names, namespaces and ranks all live here, filled
	// from the K8s API, so the UID is what turns one into the other.
	uidToPod map[string]PodKey

	// workload → labels/annotations: for extracting parallelism config.
	// Key is WorkloadInfo.String() for uniqueness.
	workloadLabels      map[string]map[string]string
	workloadAnnotations map[string]map[string]string
}

// Placement is what the K8s API can tell us about a pod's accelerators: where
// it runs and how many it holds — not which physical devices it was given.
type Placement struct {
	NodeID      string
	DeviceCount int
}

// PodKey uniquely identifies a pod.
type PodKey struct {
	Namespace string
	Name      string
}

func (k PodKey) String() string {
	return k.Namespace + "/" + k.Name
}

// WorkloadInfo describes the owner of a pod (PyTorchJob, Ray, Job, etc).
type WorkloadInfo struct {
	Kind      string // "PyTorchJob" / "RayCluster" / "Job" / "StatefulSet"
	Name      string
	Namespace string
}

func (w WorkloadInfo) String() string {
	return w.Kind + "/" + w.Namespace + "/" + w.Name
}

// NewIndex creates an empty topology index.
func NewIndex() *Index {
	return &Index{
		deviceToPod:         make(map[string]PodKey),
		podToWorkload:       make(map[PodKey]WorkloadInfo),
		podDevices:          make(map[PodKey][]string),
		nodeDevices:         make(map[string][]string),
		podRank:             make(map[PodKey]int),
		podPlacement:        make(map[PodKey]Placement),
		uidToPod:            make(map[string]PodKey),
		workloadLabels:      make(map[string]map[string]string),
		workloadAnnotations: make(map[string]map[string]string),
	}
}

// SetPodPlacement records which node a pod runs on and how many accelerators
// it holds. Call SetDevicePod separately once real allocation data is available.
func (idx *Index) SetPodPlacement(pod PodKey, nodeID string, deviceCount int) {
	idx.mu.Lock()
	defer idx.mu.Unlock()
	idx.podPlacement[pod] = Placement{NodeID: nodeID, DeviceCount: deviceCount}
}

// SetPodUID records a pod's UID so a process can be traced back to it.
func (idx *Index) SetPodUID(uid string, pod PodKey) {
	if uid == "" {
		return
	}
	idx.mu.Lock()
	defer idx.mu.Unlock()
	idx.uidToPod[uid] = pod
}

// GetPodByUID resolves the UID found in a cgroup path to a pod.
//
// The systemd cgroup driver rewrites the UID's dashes as underscores in the
// path, so a caller holding a raw cgroup segment will not match an API UID
// verbatim. Both spellings are tried here rather than at every call site: the
// mapping is one of this index's facts, not its callers' problem.
func (idx *Index) GetPodByUID(uid string) (PodKey, bool) {
	idx.mu.RLock()
	defer idx.mu.RUnlock()
	if pod, ok := idx.uidToPod[uid]; ok {
		return pod, true
	}
	pod, ok := idx.uidToPod[strings.ReplaceAll(uid, "_", "-")]
	return pod, ok
}

// GetPlacement returns a pod's node and device count.
func (idx *Index) GetPlacement(pod PodKey) (Placement, bool) {
	idx.mu.RLock()
	defer idx.mu.RUnlock()
	p, ok := idx.podPlacement[pod]
	return p, ok
}

// PodsOnNode returns every indexed pod placed on the given node.
func (idx *Index) PodsOnNode(nodeID string) []PodKey {
	idx.mu.RLock()
	defer idx.mu.RUnlock()
	var out []PodKey
	for pod, p := range idx.podPlacement {
		if p.NodeID == nodeID {
			out = append(out, pod)
		}
	}
	return out
}

// PodOnNode returns the single accelerator pod on a node.
//
// This cluster schedules one pod per node, holding all eight GPUs, which makes
// node → pod a function and not a search. That is what lets a node-level
// reading be attributed at all: node-exporter and a /proc or sysfs source
// report a node, never a pod, so without this invariant a memory or RDMA
// figure could only ever be blamed on "something on node-a".
//
// The second return is false when the node holds no indexed pod, and also when
// it holds more than one. More than one is not an error — a node really can be
// shared — but it means this node's readings cannot be attributed to a single
// pod, and silently picking one of them would name an innocent rank. Callers
// that can handle several should use PodsOnNode instead.
func (idx *Index) PodOnNode(nodeID string) (PodKey, bool) {
	pods := idx.PodsOnNode(nodeID)
	if len(pods) != 1 {
		return PodKey{}, false
	}
	return pods[0], true
}

// SetDevicePod maps a device to its owning pod.
// deviceID format: "gpu-3@node-a" or "npu-1@node-b"
func (idx *Index) SetDevicePod(deviceID string, pod PodKey) {
	idx.mu.Lock()
	defer idx.mu.Unlock()
	idx.deviceToPod[deviceID] = pod
	idx.podDevices[pod] = append(idx.podDevices[pod], deviceID)
}

// SetPodWorkload maps a pod to its owner workload (from ownerReferences).
func (idx *Index) SetPodWorkload(pod PodKey, workload WorkloadInfo) {
	idx.mu.Lock()
	defer idx.mu.Unlock()
	idx.podToWorkload[pod] = workload
}

// SetWorkloadLabels stores labels for a workload (for parallelism extraction).
func (idx *Index) SetWorkloadLabels(workload WorkloadInfo, labels map[string]string) {
	idx.mu.Lock()
	defer idx.mu.Unlock()
	idx.workloadLabels[workload.String()] = labels
}

// SetWorkloadAnnotations stores annotations for a workload (for parallelism extraction).
func (idx *Index) SetWorkloadAnnotations(workload WorkloadInfo, annotations map[string]string) {
	idx.mu.Lock()
	defer idx.mu.Unlock()
	idx.workloadAnnotations[workload.String()] = annotations
}

// GetWorkloadLabels retrieves labels for a workload.
func (idx *Index) GetWorkloadLabels(workload WorkloadInfo) (map[string]string, bool) {
	idx.mu.RLock()
	defer idx.mu.RUnlock()
	labels, ok := idx.workloadLabels[workload.String()]
	return labels, ok
}

// GetWorkloadAnnotations retrieves annotations for a workload.
func (idx *Index) GetWorkloadAnnotations(workload WorkloadInfo) (map[string]string, bool) {
	idx.mu.RLock()
	defer idx.mu.RUnlock()
	annotations, ok := idx.workloadAnnotations[workload.String()]
	return annotations, ok
}

// SetPodRank records rank info for a pod (optional).
func (idx *Index) SetPodRank(pod PodKey, rank int) {
	idx.mu.Lock()
	defer idx.mu.Unlock()
	idx.podRank[pod] = rank
}

// SetNodeDevices records all devices on a node.
func (idx *Index) SetNodeDevices(nodeID string, devices []string) {
	idx.mu.Lock()
	defer idx.mu.Unlock()
	idx.nodeDevices[nodeID] = devices
}

// GetPodByDevice returns the pod owning a device.
func (idx *Index) GetPodByDevice(deviceID string) (PodKey, bool) {
	idx.mu.RLock()
	defer idx.mu.RUnlock()
	pod, ok := idx.deviceToPod[deviceID]
	return pod, ok
}

// GetWorkloadByPod returns the workload owning a pod.
func (idx *Index) GetWorkloadByPod(pod PodKey) (WorkloadInfo, bool) {
	idx.mu.RLock()
	defer idx.mu.RUnlock()
	wl, ok := idx.podToWorkload[pod]
	return wl, ok
}

// GetWorkloadByDevice returns the workload owning a device (device→pod→workload).
func (idx *Index) GetWorkloadByDevice(deviceID string) (WorkloadInfo, bool) {
	pod, ok := idx.GetPodByDevice(deviceID)
	if !ok {
		return WorkloadInfo{}, false
	}
	return idx.GetWorkloadByPod(pod)
}

// GetRank returns the rank of a pod, or -1 if not set.
func (idx *Index) GetRank(pod PodKey) int {
	idx.mu.RLock()
	defer idx.mu.RUnlock()
	if rank, ok := idx.podRank[pod]; ok {
		return rank
	}
	return -1
}

// GetDevicesByNode returns all devices on a node.
func (idx *Index) GetDevicesByNode(nodeID string) []string {
	idx.mu.RLock()
	defer idx.mu.RUnlock()
	return idx.nodeDevices[nodeID]
}

// GetDevicesByPod returns all devices assigned to a pod.
func (idx *Index) GetDevicesByPod(pod PodKey) []string {
	idx.mu.RLock()
	defer idx.mu.RUnlock()
	return idx.podDevices[pod]
}

// Attribution bundles full context for a device fault.
type Attribution struct {
	DeviceID string
	NodeID   string
	Pod      PodKey
	Workload WorkloadInfo
	Rank     int // -1 if not available
}

// Attribute builds full context for a device fault.
func (idx *Index) Attribute(deviceID, nodeID string) (*Attribution, error) {
	pod, ok := idx.GetPodByDevice(deviceID)
	if !ok {
		// No device→pod mapping. That is the normal case, not the exception:
		// deviceToPod is filled from exporter metric labels, so it covers only
		// devices some exporter has already labelled with a pod — and the
		// K8s API never provides it, because it says how many accelerators a
		// pod requested and never which indices it got.
		//
		// With one pod per node the node is enough. A device fault on node-a
		// belongs to node-a's pod because there is only one, so a fault with
		// no device label still reaches a rank instead of stopping at a
		// hostname.
		pod, ok = idx.PodOnNode(nodeID)
	}
	if !ok {
		return &Attribution{DeviceID: deviceID, NodeID: nodeID, Rank: -1}, nil
	}
	workload, _ := idx.GetWorkloadByPod(pod) // ok if missing
	rank := idx.GetRank(pod)
	return &Attribution{
		DeviceID: deviceID,
		NodeID:   nodeID,
		Pod:      pod,
		Workload: workload,
		Rank:     rank,
	}, nil
}

// Stats returns index statistics for monitoring.
func (idx *Index) Stats() map[string]int {
	idx.mu.RLock()
	defer idx.mu.RUnlock()
	return map[string]int{
		// devices counts only mappings we actually know, which stays 0 until an
		// allocation-aware source fills them in.
		"devices":    len(idx.deviceToPod),
		"placements": len(idx.podPlacement),
		"pods":       len(idx.podToWorkload),
		"workloads":  countUnique(idx.podToWorkload),
		"ranks":      len(idx.podRank),
	}
}

func countUnique(m map[PodKey]WorkloadInfo) int {
	seen := make(map[string]struct{})
	for _, wl := range m {
		seen[wl.String()] = struct{}{}
	}
	return len(seen)
}

// Clear resets the index (for rebuild).
func (idx *Index) Clear() {
	idx.mu.Lock()
	defer idx.mu.Unlock()
	idx.deviceToPod = make(map[string]PodKey)
	idx.podToWorkload = make(map[PodKey]WorkloadInfo)
	idx.podDevices = make(map[PodKey][]string)
	idx.nodeDevices = make(map[string][]string)
	idx.podRank = make(map[PodKey]int)
	idx.podPlacement = make(map[PodKey]Placement)
	idx.uidToPod = make(map[string]PodKey)
	idx.workloadLabels = make(map[string]map[string]string)
	idx.workloadAnnotations = make(map[string]map[string]string)
}

// RemovePod clears all mappings for a deleted pod.
func (idx *Index) RemovePod(pod PodKey) {
	idx.mu.Lock()
	defer idx.mu.Unlock()

	// Remove device→pod mappings
	for _, deviceID := range idx.podDevices[pod] {
		delete(idx.deviceToPod, deviceID)
	}

	delete(idx.podDevices, pod)
	delete(idx.podToWorkload, pod)
	delete(idx.podRank, pod)
	delete(idx.podPlacement, pod)

	for uid, p := range idx.uidToPod {
		if p == pod {
			delete(idx.uidToPod, uid)
		}
	}
}

// DeviceID constructs a globally unique device identifier.
// Format: "gpu-3@node-a" or "npu-1@node-b"
func DeviceID(deviceIndex int, nodeID, deviceType string) string {
	return fmt.Sprintf("%s-%d@%s", deviceType, deviceIndex, nodeID)
}

// NodeIDs lists the nodes the index has placement for.
//
// Added for a consumer that needs to recognise a host name in free text -- the
// fabric manager names hosts in its alarms -- and matching against the names the
// cluster has is portable in a way a name pattern is not.
func (idx *Index) NodeIDs() []string {
	if idx == nil {
		return nil
	}
	idx.mu.RLock()
	defer idx.mu.RUnlock()
	seen := make(map[string]struct{}, len(idx.podDevices))
	for _, devs := range idx.podDevices {
		for _, dev := range devs {
			// Device keys are "<device>@<node>"; the node is what a fabric
			// manager names in its alarms.
			if at := strings.LastIndex(dev, "@"); at >= 0 && at+1 < len(dev) {
				seen[dev[at+1:]] = struct{}{}
			}
		}
	}
	out := make([]string, 0, len(seen))
	for n := range seen {
		out = append(out, n)
	}
	sort.Strings(out)
	return out
}
