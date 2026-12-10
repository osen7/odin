package jobs

import (
	"context"
	"strings"
	"sync"

	"github.com/osen7/odin/pkg/config"
	"github.com/osen7/odin/pkg/logsrc"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"sigs.k8s.io/controller-runtime/pkg/client"
)

// Job is a discovered training job.
type Job struct {
	Framework Framework
	Kind      string // "PyTorchJob" / "RayJob" / "RayCluster"
	Name      string
	Namespace string
	// UID lets pods be matched to this job without relying on names.
	UID string
	// Phase is the framework's own reported state, empty if unset.
	Phase string
	// SID is this cluster's job identity, shared by every object of one
	// submission — the RayJob, its RayCluster, and all their pods. It is what
	// identifies a unit of work here, because the CRD name does not: one
	// submission produces several named objects.
	SID  string
	Pods []Pod
}

// Pod is one pod belonging to a job, with everything needed to read its logs
// and correlate its metrics.
type Pod struct {
	Name      string
	Namespace string
	NodeName  string
	Role      Role
	// Rank is the replica index, or -1 when the framework does not publish one.
	Rank int
	// GPUCount is the accelerators the pod requested.
	GPUCount int
	// Targets are per-container log read targets, ready for logsrc.
	Targets []logsrc.Target
}

// Discoverer lists training jobs and resolves their pods.
type Discoverer struct {
	client client.Client
	// cfg supplies the label vocabulary. It is the caller's Config, not a
	// package default: the sid label is a cluster convention, and a library
	// that invents one would silently disagree with the hub that configured
	// it.
	cfg config.Config
	// gvkOK caches which candidate GVKs this API server actually serves, so a
	// cluster missing RayJob does not pay for a failed list every cycle.
	mu    sync.RWMutex
	gvkOK map[string]bool
}

// NewDiscoverer creates a Discoverer. With no Config it uses config.Default(),
// which keeps tests and tools that do not load a profile working unchanged.
func NewDiscoverer(c client.Client, cfgs ...config.Config) *Discoverer {
	cfg := config.Default()
	if len(cfgs) > 0 {
		cfg = cfgs[0]
	}
	return &Discoverer{client: c, cfg: cfg, gvkOK: map[string]bool{}}
}

// List returns all training jobs of the given frameworks across all namespaces.
//
// Unsupported CRDs are skipped rather than failing the call: a cluster with
// PyTorch but no Ray should still report its PyTorch jobs.
func (d *Discoverer) List(ctx context.Context, frameworks ...Framework) ([]Job, error) {
	if len(frameworks) == 0 {
		frameworks = []Framework{FrameworkPyTorch, FrameworkRay}
	}

	var jobs []Job
	for _, fw := range frameworks {
		for _, gvk := range gvkCandidates[fw] {
			key := gvk.String()

			d.mu.RLock()
			ok, tried := d.gvkOK[key]
			d.mu.RUnlock()

			if tried && !ok {
				continue
			}

			list := &unstructured.UnstructuredList{}
			list.SetGroupVersionKind(gvk.GroupVersion().WithKind(gvk.Kind + "List"))

			if err := d.client.List(ctx, list); err != nil {
				// No such CRD, or no permission: remember and move on.
				if apierrors.IsNotFound(err) || isNoMatch(err) || apierrors.IsForbidden(err) {
					d.mu.Lock()
					d.gvkOK[key] = false
					d.mu.Unlock()
					continue
				}
				return nil, err
			}

			d.mu.Lock()
			d.gvkOK[key] = true
			d.mu.Unlock()

			for i := range list.Items {
				if ownedByAJob(&list.Items[i]) {
					continue
				}
				jobs = append(jobs, toJob(&list.Items[i], fw, gvk.Kind, d.cfg))
			}
		}
	}
	return dedupeBySID(jobs), nil
}

// dedupeBySID collapses objects that describe the same unit of work.
//
// A RayJob creates a RayCluster, and both appear in a plain list. Ownership
// would be the obvious way to tell them apart, and ownedByAJob does exactly
// that — but on this cluster it fires for nothing, because all 15 RayClusters
// carry no ownerReferences. KubeRay here links them through
// RayJob.status.rayClusterName, a name rather than a UID, and through the sid
// label that every object of one submission shares.
//
// So sid is the identity and Kind is the tiebreak: within one sid the
// lowest-ranked Kind wins, which keeps the RayJob the user submitted over the
// RayCluster that implements it. Both are kept when they have no sid, since
// then there is nothing to prove they are related.
//
// Order is preserved so the output does not depend on map iteration.
func dedupeBySID(jobs []Job) []Job {
	best := make(map[string]int, len(jobs))
	for i := range jobs {
		sid := jobs[i].SID
		if sid == "" {
			continue
		}
		prev, seen := best[sid]
		if !seen || rankOfKind(jobs[i].Kind) < rankOfKind(jobs[prev].Kind) {
			best[sid] = i
		}
	}

	out := make([]Job, 0, len(jobs))
	for i := range jobs {
		if sid := jobs[i].SID; sid != "" && best[sid] != i {
			continue
		}
		out = append(out, jobs[i])
	}
	return out
}

// ownedByAJob reports whether this object is some other job's implementation
// detail rather than a job in its own right.
//
// A RayJob creates a RayCluster, which creates the pods. Listing both means
// one unit of work appears twice, and worse, the pods attach to whichever UID
// the owner walk happens to reach first — the RayCluster, every time, because
// it is the pods' direct owner. The RayJob is then reported with zero pods.
//
// A RayCluster a user submitted directly has no owning job and is kept: it
// really is the unit of work. So the test is ownership, not Kind.
func ownedByAJob(obj *unstructured.Unstructured) bool {
	for _, o := range obj.GetOwnerReferences() {
		if _, isJob := ownerKinds[o.Kind]; isJob {
			return true
		}
	}
	return false
}

// toJob converts an unstructured CRD object into a Job.
func toJob(obj *unstructured.Unstructured, fw Framework, kind string, cfg config.Config) Job {
	return Job{
		Framework: fw,
		Kind:      kind,
		Name:      obj.GetName(),
		Namespace: obj.GetNamespace(),
		UID:       string(obj.GetUID()),
		Phase:     extractPhase(obj),
		SID:       cfg.SID(obj.GetLabels()),
	}
}

// extractPhase reads the framework's own status field. PyTorchJob and RayJob
// disagree on where this lives, so several locations are tried.
func extractPhase(obj *unstructured.Unstructured) string {
	for _, p := range [][]string{
		{"status", "phase"},               // this cluster's PyTorchJob v1alpha1
		{"status", "state"},               // PyTorchJob variant
		{"status", "jobStatus"},           // RayJob
		{"status", "jobDeploymentStatus"}, // RayJob deployment state
	} {
		if v, found, err := unstructured.NestedString(obj.Object, p...); err == nil && found && v != "" {
			return v
		}
	}
	return ""
}

// AttachPods fills in the Pods field for each job by listing pods once and
// matching them through their owner chain.
//
// Matching is by owner UID, never by name, so jobs with arbitrary naming
// schemes resolve correctly.
func (d *Discoverer) AttachPods(ctx context.Context, jobs []Job) error {
	if len(jobs) == 0 {
		return nil
	}

	byUID := make(map[string]int, len(jobs))
	bySID := make(map[string]int, len(jobs))
	namespaces := map[string]struct{}{}
	for i := range jobs {
		byUID[jobs[i].UID] = i
		if jobs[i].SID != "" {
			bySID[jobs[i].SID] = i
		}
		namespaces[jobs[i].Namespace] = struct{}{}
	}

	// Pods in a namespace may be owned by an intermediate object (a RayCluster
	// owned by a RayJob), so build a child→parent map as we go.
	for ns := range namespaces {
		podList := &corev1.PodList{}
		if err := d.client.List(ctx, podList, client.InNamespace(ns)); err != nil {
			return err
		}

		for i := range podList.Items {
			pod := &podList.Items[i]
			idx, ok := d.resolveJobIndex(ctx, pod, byUID)
			if !ok {
				// The owner walk fails for the pods of an object that was
				// deduped away: this cluster's Ray pods are owned by a
				// RayCluster, and the RayCluster is not in byUID because its
				// RayJob represents the same submission. The sid they both
				// carry is what reconnects them.
				idx, ok = bySID[d.cfg.SID(pod.Labels)]
			}
			if !ok {
				continue
			}
			jobs[idx].Pods = append(jobs[idx].Pods, toPod(pod))
		}
	}
	return nil
}

// resolveJobIndex walks a pod's owner references to find the owning job.
//
// Ray inserts a RayCluster between RayJob and pod, so one hop is not always
// enough. The walk is depth-limited because owner chains are shallow by
// construction and a cycle would otherwise hang the loop.
func (d *Discoverer) resolveJobIndex(ctx context.Context, pod *corev1.Pod, byUID map[string]int) (int, bool) {
	var queue []ownerRef
	for _, o := range pod.OwnerReferences {
		queue = append(queue, ownerRef{o.Kind, o.Name, string(o.UID)})
	}

	for depth := 0; depth < 4 && len(queue) > 0; depth++ {
		var next []ownerRef
		for _, r := range queue {
			if idx, ok := byUID[r.uid]; ok {
				return idx, true
			}
			// Only follow owners that could lead to a training job.
			if _, relevant := ownerKinds[r.kind]; !relevant {
				continue
			}
			parents, err := d.ownersOf(ctx, pod.Namespace, r)
			if err != nil {
				continue
			}
			next = append(next, parents...)
		}
		queue = next
	}
	return 0, false
}

// ownerRef is a minimal owner reference used while walking the chain.
type ownerRef struct {
	kind, name, uid string
}

// ownersOf fetches an intermediate object and returns its owner references.
func (d *Discoverer) ownersOf(ctx context.Context, ns string, r ownerRef) ([]ownerRef, error) {
	var found *unstructured.Unstructured
	for fw := range gvkCandidates {
		for _, gvk := range gvkCandidates[fw] {
			if gvk.Kind != r.kind {
				continue
			}
			obj := &unstructured.Unstructured{}
			obj.SetGroupVersionKind(gvk)
			if err := d.client.Get(ctx, client.ObjectKey{Namespace: ns, Name: r.name}, obj); err == nil {
				found = obj
				break
			}
		}
		if found != nil {
			break
		}
	}
	if found == nil {
		return nil, nil
	}

	var out []ownerRef
	for _, o := range found.GetOwnerReferences() {
		out = append(out, ownerRef{o.Kind, o.Name, string(o.UID)})
	}
	return out, nil
}

// toPod converts a corev1.Pod into a Pod with log targets resolved.
func toPod(pod *corev1.Pod) Pod {
	p := Pod{
		Name:      pod.Name,
		Namespace: pod.Namespace,
		NodeName:  pod.Spec.NodeName,
		Role:      podRole(pod),
		Rank:      podRank(pod),
		GPUCount:  gpuCount(pod),
	}

	idByName := map[string]string{}
	for _, cs := range pod.Status.ContainerStatuses {
		idByName[cs.Name] = trimContainerID(cs.ContainerID)
	}

	for i := range pod.Spec.Containers {
		c := &pod.Spec.Containers[i]
		p.Targets = append(p.Targets, logsrc.Target{
			Namespace:     pod.Namespace,
			Pod:           pod.Name,
			Container:     c.Name,
			NodeName:      pod.Spec.NodeName,
			ContainerID:   idByName[c.Name],
			RedirectPaths: logsrc.ParseRedirects(c.Command, c.Args),
		})
	}
	return p
}

// trimContainerID strips the runtime scheme prefix, e.g.
// "containerd://abc123" becomes "abc123", which is the form used in the
// kubelet's log path.
func trimContainerID(id string) string {
	if i := strings.Index(id, "://"); i >= 0 {
		return id[i+3:]
	}
	return id
}
