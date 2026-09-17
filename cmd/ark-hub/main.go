// ark-hub: the Ark fault attribution engine.
//
// Phase 1 mode: observe only, no automatic remediation.
// - Build topology from K8s API (pod/node/workload)
// - Run detectors on recent events (TODO: query Prometheus)
// - Write ArkIncident CRD for each scene
package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"time"

	"github.com/osen7/ark-infra/api/v1alpha1"
	"github.com/osen7/ark-infra/pkg/detector"
	"github.com/osen7/ark-infra/pkg/event"
	"github.com/osen7/ark-infra/pkg/topology"

	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	clientgoscheme "k8s.io/client-go/kubernetes/scheme"
	"k8s.io/client-go/rest"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
)

var (
	detectInterval = flag.Duration("detect-interval", 30*time.Second, "How often to run detectors")
	topoInterval   = flag.Duration("topo-interval", 5*time.Minute, "How often to rebuild topology")
)

func main() {
	flag.Parse()

	ctx := context.Background()
	if err := run(ctx); err != nil {
		log.Fatalf("ark-hub: %v", err)
	}
}

func run(ctx context.Context) error {
	// Setup K8s client
	config, err := ctrl.GetConfig()
	if err != nil {
		return fmt.Errorf("get kubeconfig: %w", err)
	}

	scheme := runtime.NewScheme()
	if err := clientgoscheme.AddToScheme(scheme); err != nil {
		return fmt.Errorf("add client-go scheme: %w", err)
	}
	if err := v1alpha1.AddToScheme(scheme); err != nil {
		return fmt.Errorf("add ark scheme: %w", err)
	}

	k8s, err := client.New(config, client.Options{Scheme: scheme})
	if err != nil {
		return fmt.Errorf("create client: %w", err)
	}

	// Build topology
	log.Println("Building topology from K8s API...")
	k8sClient, err := newK8sClientset(config)
	if err != nil {
		return fmt.Errorf("create k8s clientset: %w", err)
	}
	topoBuilder := topology.NewBuilder(k8sClient)
	topo, err := topoBuilder.Build(ctx)
	if err != nil {
		return fmt.Errorf("build topology: %w", err)
	}
	log.Printf("Topology built: %+v", topo.Stats())

	// Register detectors
	detectors := []detector.Detector{
		&detector.HWFaultDetector{},
		&detector.ECCBurstDetector{},
	}

	// Periodic detection loop
	topoTicker := time.NewTicker(*topoInterval)
	detectTicker := time.NewTicker(*detectInterval)
	defer topoTicker.Stop()
	defer detectTicker.Stop()

	log.Printf("Starting detection loop (interval=%s)", *detectInterval)

	for {
		select {
		case <-ctx.Done():
			return ctx.Err()

		case <-topoTicker.C:
			log.Println("Rebuilding topology...")
			topo, err = topoBuilder.Build(ctx)
			if err != nil {
				log.Printf("topology rebuild failed: %v", err)
			} else {
				log.Printf("Topology rebuilt: %+v", topo.Stats())
			}

		case <-detectTicker.C:
			if err := runDetection(ctx, k8s, detectors, topo); err != nil {
				log.Printf("detection failed: %v", err)
			}
		}
	}
}

func runDetection(ctx context.Context, k8s client.Client, detectors []detector.Detector, topo *topology.Index) error {
	// TODO Step 5: Query Prometheus for recent events
	// For now: mock empty events to verify hub runs
	events := []*event.Event{}

	var allScenes []*detector.Scene
	for _, det := range detectors {
		scenes := det.Detect(events, topo)
		allScenes = append(allScenes, scenes...)
	}

	if len(allScenes) == 0 {
		return nil // no incidents
	}

	log.Printf("Detected %d scenes", len(allScenes))

	// Write ArkIncident CRD for each scene
	for _, scene := range allScenes {
		incident := sceneToIncident(scene)
		if err := k8s.Create(ctx, incident); err != nil {
			log.Printf("create incident %s: %v", incident.Name, err)
			continue
		}
		log.Printf("Created incident: %s (%s)", incident.Name, scene.ID)
	}

	return nil
}

func sceneToIncident(scene *detector.Scene) *v1alpha1.ArkIncident {
	incident := &v1alpha1.ArkIncident{
		ObjectMeta: metav1.ObjectMeta{
			GenerateName: fmt.Sprintf("ark-%s-", scene.ID),
			Namespace:    "default", // TODO: smarter namespace selection
		},
		Spec: v1alpha1.ArkIncidentSpec{
			Scene:         scene.ID,
			Severity:      string(scene.Severity),
			RootCause:     scene.RootCause,
			Detail:        scene.Detail,
			FirstTS:       scene.FirstTS,
			LastTS:        scene.LastTS,
			Nodes:         scene.Nodes,
			EvidenceCount: len(scene.Events),
		},
	}

	// Convert workloads
	for _, wl := range scene.Workloads {
		incident.Spec.Workloads = append(incident.Spec.Workloads, v1alpha1.WorkloadRef{
			Kind:      wl.Kind,
			Name:      wl.Name,
			Namespace: wl.Namespace,
		})
	}

	// Convert pods
	for _, pod := range scene.Pods {
		incident.Spec.Pods = append(incident.Spec.Pods, v1alpha1.PodRef{
			Name:      pod.Name,
			Namespace: pod.Namespace,
		})
	}

	incident.Spec.Ranks = scene.Ranks

	// Extract unique event kinds for summary
	kinds := make(map[string]struct{})
	for _, e := range scene.Events {
		kinds[string(e.Kind)] = struct{}{}
	}
	for k := range kinds {
		incident.Spec.EvidenceKinds = append(incident.Spec.EvidenceKinds, k)
	}

	return incident
}

// newK8sClientset creates a kubernetes.Interface for topology builder.
func newK8sClientset(config *rest.Config) (client.Client, error) {
	scheme := runtime.NewScheme()
	if err := clientgoscheme.AddToScheme(scheme); err != nil {
		return nil, err
	}
	return client.New(config, client.Options{Scheme: scheme})
}
