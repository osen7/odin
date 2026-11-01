// Package jobs discovers training jobs and their pods from Kubernetes.
//
// Jobs are found by listing the CRDs themselves, and their pods by matching
// owner references up the chain. Nothing keys off pod or job name prefixes, so
// any naming scheme works.
package jobs

import (
	"k8s.io/apimachinery/pkg/runtime/schema"
)

// Framework is a supported training framework.
type Framework string

const (
	FrameworkPyTorch Framework = "pytorch"
	FrameworkRay     Framework = "ray"
)

// Role is a pod's function within a job. Phase detection differs by role: a
// PyTorch master and a Ray head do coordination work with a very different
// metric signature from workers doing the actual compute.
type Role string

const (
	RoleMaster  Role = "master"  // PyTorchJob Master
	RoleWorker  Role = "worker"  // PyTorchJob Worker, RayCluster worker
	RoleHead    Role = "head"    // RayCluster head
	RoleSubmit  Role = "submit"  // RayJob submitter
	RoleUnknown Role = "unknown"
)

// gvkCandidates lists the GroupVersionKinds to try for each framework.
//
// Multiple entries per framework are intentional: Kubeflow's PyTorchJob moved
// between API versions across releases, and this cluster serves v1alpha1 while
// upstream docs describe v1. Listing candidates and using whichever the API
// server accepts avoids pinning to one vendor's version.
var gvkCandidates = map[Framework][]schema.GroupVersionKind{
	FrameworkPyTorch: {
		{Group: "kubeflow.org", Version: "v1", Kind: "PyTorchJob"},
		{Group: "kubeflow.org", Version: "v1alpha1", Kind: "PyTorchJob"},
		{Group: "kubeflow.org", Version: "v1beta1", Kind: "PyTorchJob"},
	},
	FrameworkRay: {
		{Group: "ray.io", Version: "v1", Kind: "RayJob"},
		{Group: "ray.io", Version: "v1alpha1", Kind: "RayJob"},
		{Group: "ray.io", Version: "v1", Kind: "RayCluster"},
		{Group: "ray.io", Version: "v1alpha1", Kind: "RayCluster"},
	},
}

// ownerKinds are the Kinds that can transitively own a training pod. A Ray
// worker pod is owned by a RayCluster, which may itself be owned by a RayJob,
// so resolution walks more than one level.
var ownerKinds = map[string]Framework{
	"PyTorchJob": FrameworkPyTorch,
	"RayJob":     FrameworkRay,
	"RayCluster": FrameworkRay,
}

// kindRank orders the Kinds that can describe the same unit of work, lowest
// first. It is how a duplicate pair is resolved: a RayJob and the RayCluster it
// created are one job, and the RayJob is the one a user submitted.
//
// Verified on the live cluster 2026-11-01: this cluster's 15 RayClusters carry
// no ownerReferences at all, so ownership cannot tell the pair apart. What ties
// them together is the sid label, which every object of one submission shares.
// A Kind absent from this table ranks last.
var kindRank = map[string]int{
	"PyTorchJob": 0,
	"RayJob":     0,
	"RayCluster": 1,
}

func rankOfKind(kind string) int {
	if r, ok := kindRank[kind]; ok {
		return r
	}
	return len(kindRank)
}

// sidLabels are the keys carrying this cluster's job identity, which spans
// every object of one submission: the RayJob, its RayCluster, and all their
// pods. Both spellings exist and agree.
var sidLabels = []string{"sid", "ky-sid"}

// roleLabels maps pod labels to roles, in priority order. Each framework
// publishes its own label; several are checked because versions differ.
var roleLabels = []string{
	"training.kubeflow.org/replica-type", // Kubeflow v1: Master/Worker
	"replica-type",                       // older Kubeflow
	"ray.io/node-type",                   // KubeRay: head/worker
	"ray.io/group",                       // KubeRay group name
}

// normalizeRole maps a framework-specific label value onto a Role.
func normalizeRole(v string) Role {
	switch {
	case v == "":
		return RoleUnknown
	case equalFold(v, "master"):
		return RoleMaster
	case equalFold(v, "worker"):
		return RoleWorker
	case equalFold(v, "head"):
		return RoleHead
	default:
		// KubeRay group names are user-defined; treat anything containing
		// "head" as head, otherwise assume worker.
		if containsFold(v, "head") {
			return RoleHead
		}
		if containsFold(v, "worker") {
			return RoleWorker
		}
		return RoleUnknown
	}
}
