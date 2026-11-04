package scheduling

import (
	"context"
	"fmt"
	"sync"
	"time"

	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/watch"
	"k8s.io/client-go/kubernetes"

	"github.com/osen7/ark-infra/pkg/storage"
	"github.com/osen7/ark-infra/pkg/types"
)

// Collector watches Pods and Events, and persists scheduling-layer evidence.
type Collector struct {
	client  kubernetes.Interface
	storage storage.Storage

	// podSID caches namespace/name -> sid for pods we have seen. Scheduler
	// Events are attached to Pods, not to the owning CRD, so without this map
	// every FailedScheduling message — the primary evidence for why a job never
	// started — would be unattributable and dropped.
	mu     sync.RWMutex
	podSID map[string]string
}

func NewCollector(client kubernetes.Interface, store storage.Storage) *Collector {
	return &Collector{
		client:  client,
		storage: store,
		podSID:  make(map[string]string),
	}
}

// rememberPod records a pod's sid so Events referencing it can be attributed.
func (c *Collector) rememberPod(pod *corev1.Pod, sid string) {
	key := pod.Namespace + "/" + pod.Name
	c.mu.Lock()
	c.podSID[key] = sid
	c.mu.Unlock()
}

// forgetPod drops a deleted pod from the cache to bound memory growth.
func (c *Collector) forgetPod(pod *corev1.Pod) {
	key := pod.Namespace + "/" + pod.Name
	c.mu.Lock()
	delete(c.podSID, key)
	c.mu.Unlock()
}

// lookupPodSID resolves a pod reference to its sid, consulting the API server
// if the pod was not seen by the watcher yet.
func (c *Collector) lookupPodSID(ctx context.Context, namespace, name string) string {
	key := namespace + "/" + name
	c.mu.RLock()
	sid, ok := c.podSID[key]
	c.mu.RUnlock()
	if ok {
		return sid
	}

	// Cache miss: an Event can arrive before the Pod watch delivers the pod.
	pod, err := c.client.CoreV1().Pods(namespace).Get(ctx, name, metav1.GetOptions{})
	if err != nil {
		return ""
	}
	sid = extractSID(pod)
	if sid != "" {
		c.rememberPod(pod, sid)
	}
	return sid
}

// Run starts watchers for Pods and Events. It blocks until ctx is canceled.
func (c *Collector) Run(ctx context.Context) error {
	podWatch, err := c.client.CoreV1().Pods("").Watch(ctx, metav1.ListOptions{
		ResourceVersion: "0",
		TimeoutSeconds:  ptr(int64(600)),
	})
	if err != nil {
		return fmt.Errorf("watch pods: %w", err)
	}
	defer podWatch.Stop()

	eventWatch, err := c.client.CoreV1().Events("").Watch(ctx, metav1.ListOptions{
		ResourceVersion: "0",
		TimeoutSeconds:  ptr(int64(600)),
	})
	if err != nil {
		return fmt.Errorf("watch events: %w", err)
	}
	defer eventWatch.Stop()

	for {
		select {
		case <-ctx.Done():
			return ctx.Err()

		case ev, ok := <-podWatch.ResultChan():
			if !ok {
				return fmt.Errorf("pod watch closed unexpectedly")
			}
			if ev.Type == watch.Error {
				continue
			}
			pod, ok := ev.Object.(*corev1.Pod)
			if !ok {
				continue
			}
			if ev.Type == watch.Deleted {
				c.forgetPod(pod)
			} else {
				c.processPod(ctx, pod)
			}

		case ev, ok := <-eventWatch.ResultChan():
			if !ok {
				return fmt.Errorf("event watch closed unexpectedly")
			}
			if ev.Type == watch.Error {
				continue
			}
			event, ok := ev.Object.(*corev1.Event)
			if !ok {
				continue
			}
			c.processEvent(ctx, event)
		}
	}
}

// processPod extracts scheduling state from pod conditions and phase.
func (c *Collector) processPod(ctx context.Context, pod *corev1.Pod) {
	sid := extractSID(pod)
	if sid == "" {
		return
	}
	// Record the mapping so scheduler Events on this pod can be attributed.
	c.rememberPod(pod, sid)

	now := time.Now()

	// Pending longer than threshold warrants an event.
	if pod.Status.Phase == corev1.PodPending {
		createTime := pod.CreationTimestamp.Time
		pendingDuration := now.Sub(createTime)
		pendingMinutes := pendingDuration.Minutes()

		if pendingMinutes >= 10 {
			ev := &types.Event{
				ID:        fmt.Sprintf("pod-pending-%s-%d", pod.UID, now.Unix()),
				Timestamp: now,
				Layer:     types.LayerScheduling,
				Severity:  SeverityForPending(pendingMinutes),
				SID:       sid,
				Type:      "pod_pending",
				Details: map[string]interface{}{
					"pod_name":         pod.Name,
					"namespace":        pod.Namespace,
					"pending_minutes":  pendingMinutes,
					"node_name":        pod.Spec.NodeName,
					"scheduled":        pod.Spec.NodeName != "",
				},
			}
			c.storage.AppendEvent(ctx, ev)
		}
	}

	// PodScheduled=False with a message explaining why.
	for _, cond := range pod.Status.Conditions {
		if cond.Type == corev1.PodScheduled && cond.Status == corev1.ConditionFalse {
			// Use pod UID + condition type as stable ID (not LastTransitionTime)
			// to avoid duplicates when condition flips False→True→False
			ev := &types.Event{
				ID:        fmt.Sprintf("pod-unschedulable-%s", pod.UID),
				Timestamp: cond.LastTransitionTime.Time,
				Layer:     types.LayerScheduling,
				Severity:  types.SeverityWarning,
				SID:       sid,
				Type:      "pod_unschedulable",
				Details: map[string]interface{}{
					"pod_name":           pod.Name,
					"namespace":          pod.Namespace,
					"reason":             cond.Reason,
					"message":            cond.Message,
					"last_transition_ts": cond.LastTransitionTime.Unix(),
				},
			}
			c.storage.AppendEvent(ctx, ev)
		}
	}
}

// processEvent persists scheduling-related Kubernetes Events with parsed structure.
func (c *Collector) processEvent(ctx context.Context, event *corev1.Event) {
	if !IsSchedulingEventReason(event.Reason) {
		return
	}

	sid := extractSIDFromInvolvedObject(event.InvolvedObject)
	if sid == "" {
		return
	}

	parsed := ParseSchedulingMessage(event.Message)
	severity := types.SeverityWarning
	if event.Type == corev1.EventTypeWarning {
		severity = types.SeverityWarning
	}
	if parsed.Reason == types.SchedGangNotReady {
		severity = types.SeverityCritical
	}

	ev := &types.Event{
		ID:        fmt.Sprintf("k8s-event-%s-%d", event.UID, event.LastTimestamp.Unix()),
		Timestamp: event.LastTimestamp.Time,
		Layer:     types.LayerScheduling,
		Severity:  severity,
		SID:       sid,
		Type:      string(parsed.Reason),
		Details: map[string]interface{}{
			"reason":            event.Reason,
			"message":           event.Message,
			"count":             event.Count,
			"gang_size":         parsed.GangSize,
			"gang_scheduled":    parsed.GangScheduled,
			"nodes_mismatch":    parsed.NodesMismatch,
			"nodes_no_resource": parsed.NodesNoResource,
		},
	}

	c.storage.AppendEvent(ctx, ev)
}

// extractSID reads the job ID from pod labels. Your cluster uses the
// Volcano podgroup annotation as the primary key.
func extractSID(pod *corev1.Pod) string {
	if pg, ok := pod.Annotations["scheduling.k8s.io/group-name"]; ok {
		return pg
	}
	if pg, ok := pod.Labels["volcano.sh/podgroup-name"]; ok {
		return pg
	}
	// Fallback: training-operator job labels
	if job, ok := pod.Labels["training.kubeflow.org/job-name"]; ok {
		return job
	}
	return ""
}

func extractSIDFromInvolvedObject(obj corev1.ObjectReference) string {
	// Events on pods carry the pod name; we'd need to map pod→job. For now
	// we only handle Events directly on the job or podgroup objects.
	if obj.Kind == "PodGroup" {
		return obj.Name
	}
	if obj.Kind == "Pod" {
		// TODO: This synchronous lookup in the hot path is expensive.
		// Should use the cached podSID map, but processEvent doesn't have access.
		return ""
	}
	return ""
}

func ptr[T any](v T) *T {
	return &v
}
