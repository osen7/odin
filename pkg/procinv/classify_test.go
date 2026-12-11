package procinv

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/osen7/odin/pkg/hostjob"
)

// testCtrID is a real docker container id, as the cgroup writes it.
const testCtrID = "189dc898d9212b21f51ead48df65cc64ececee89c0c0895502b606555c957a61"

// TestParseCgroup pins the kubelet's two cgroup drivers, the host layout and
// the plain-container scopes, because everything the job and container classes
// promise rests on this parse. The pod fixtures are the same shapes
// pkg/rankinfo's tests use, so the two parsers are held to one answer.
func TestParseCgroup(t *testing.T) {
	tests := []struct {
		name        string
		raw         string
		podUID      string
		inKubepods  bool
		containerID string
		uid         int
	}{
		{
			name:       "systemd v2 pod",
			raw:        "0::/kubepods.slice/kubepods-burstable.slice/kubepods-burstable-pod" + testPodUIDSystemd + ".slice/cri-containerd-deadbeef.scope\n",
			podUID:     testPodUID,
			inKubepods: true,
			uid:        -1,
		},
		{
			name:       "cgroupfs v1 pod",
			raw:        "11:devices:/kubepods/burstable/pod" + testPodUID + "/" + testCtrID + "\n",
			podUID:     testPodUID,
			inKubepods: true,
			// A pod's container scope is the pod's business; its id must not
			// be read as a plain container.
			uid: -1,
		},
		{
			name:       "guaranteed qos",
			raw:        "0::/kubepods.slice/kubepods-guaranteed.slice/kubepods-guaranteed-pod" + testPodUIDSystemd + ".slice/x.scope\n",
			podUID:     testPodUID,
			inKubepods: true,
			uid:        -1,
		},
		{
			// A static pod's UID is 32 hex digits with no canonical dashes to
			// restore, so it is published as written.
			name:       "static pod",
			raw:        "0::/kubepods.slice/kubepods-pod0123456789abcdef0123456789abcdef.slice/x.scope\n",
			podUID:     "0123456789abcdef0123456789abcdef",
			inKubepods: true,
			uid:        -1,
		},
		{
			name: "user session",
			raw:  "0::/user.slice/user-20091.slice/session-500925.scope\n",
			uid:  20091,
		},
		{
			// kubepods without a pod UID must still be recognised as kubepods:
			// it is what stops the process being reclassified as a host process.
			name:       "kubepods without a pod segment",
			raw:        "0::/kubepods.slice/kubepods-burstable.slice/cri-containerd-deadbeef.scope\n",
			inKubepods: true,
			uid:        -1,
		},
		{
			name:        "docker container",
			raw:         "0::/system.slice/docker-" + testCtrID + ".scope\n",
			containerID: testCtrID,
			uid:         -1,
		},
		{
			// conmon is the container's monitor process and belongs to the same
			// container, so it must not become a container of its own.
			name:        "crio conmon scope",
			raw:         "0::/system.slice/crio-conmon-" + testCtrID + ".scope\n",
			containerID: testCtrID,
			uid:         -1,
		},
		{
			name:        "crio container",
			raw:         "0::/system.slice/crio-" + testCtrID + ".scope\n",
			containerID: testCtrID,
			uid:         -1,
		},
		{
			name:        "podman libpod container",
			raw:         "0::/machine.slice/libpod-" + testCtrID + ".scope\n",
			containerID: testCtrID,
			uid:         -1,
		},
		{
			name:        "containerd task",
			raw:         "0::/system.slice/containerd-" + testCtrID + ".scope\n",
			containerID: testCtrID,
			uid:         -1,
		},
		{
			// The cgroupfs driver names the runtime's directory instead of a
			// systemd scope.
			name:        "cgroupfs docker",
			raw:         "11:devices:/docker/" + testCtrID + "\n",
			containerID: testCtrID,
			uid:         -1,
		},
		{
			// The runtime's own daemon is not a container: it has no id.
			name: "docker daemon",
			raw:  "0::/system.slice/docker.service\n",
			uid:  -1,
		},
		{
			name: "containerd daemon",
			raw:  "0::/system.slice/containerd.service\n",
			uid:  -1,
		},
		{
			name:       "system slice",
			raw:        "0::/system.slice/ssh.service\n",
			uid:        -1,
			inKubepods: false,
		},
		{
			name: "v1 multi-controller",
			raw: "1:name=systemd:/user.slice/user-10010.slice/session-1.scope\n" +
				"11:devices:/user.slice/user-10010.slice/session-1.scope\n",
			uid: 10010,
		},
		{
			// "my-user-10010" is not a user slice and must not name one.
			name: "user slice lookalike",
			raw:  "0::/user.slice/my-user-10010-extra.scope\n",
			uid:  -1,
		},
		{
			name: "empty",
			raw:  "",
			uid:  -1,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got := parseCgroup([]byte(tc.raw))
			if got.podUID != tc.podUID {
				t.Errorf("podUID = %q, want %q", got.podUID, tc.podUID)
			}
			if got.inKubepods != tc.inKubepods {
				t.Errorf("inKubepods = %v, want %v", got.inKubepods, tc.inKubepods)
			}
			if got.containerID != tc.containerID {
				t.Errorf("containerID = %q, want %q", got.containerID, tc.containerID)
			}
			if got.uid != tc.uid {
				t.Errorf("uid = %d, want %d", got.uid, tc.uid)
			}
		})
	}
}

// TestClassifyRules walks the priority order directly, including the cases where
// two rules would give different answers.
func TestClassifyRules(t *testing.T) {
	podCg := cgroupInfo{podUID: testPodUID, inKubepods: true, uid: -1}
	podlessCg := cgroupInfo{inKubepods: true, uid: -1}
	hostCg := cgroupInfo{uid: testUserUID}

	containerCg := cgroupInfo{containerID: testCtrID}
	bothCg := cgroupInfo{podUID: testPodUID, inKubepods: true, containerID: testCtrID, uid: -1}

	tests := []struct {
		name   string
		env    []string
		args   []string
		uid    int
		uidOK  bool
		cg     cgroupInfo
		class  string
		entity string
	}{
		{
			// The pod UID outranks the rank: a pod's process is the pod's,
			// whatever its launcher exported.
			name:   "pod beats rank",
			env:    []string{"RANK=3"},
			uid:    10004,
			uidOK:  true,
			cg:     podCg,
			class:  ClassJob,
			entity: "pod:" + testPodUID,
		},
		{
			// A container's root is not the node's root: a docker-run model
			// server must be a host workload, not a system process.
			name:   "container beats root",
			uid:    0,
			uidOK:  true,
			cg:     containerCg,
			class:  ClassHost,
			entity: "container:" + testCtrID,
		},
		{
			// ...and the container id names the workload whatever the account.
			name:   "container with a user uid",
			uid:    testUserUID,
			uidOK:  true,
			cg:     containerCg,
			class:  ClassHost,
			entity: "container:" + testCtrID,
		},
		{
			// A pod outranks a container: a k8s pod's processes are the pod's.
			name:   "pod beats container",
			uid:    0,
			uidOK:  true,
			cg:     bothCg,
			class:  ClassJob,
			entity: "pod:" + testPodUID,
		},
		{
			// A ranked process in a container is still a job.
			name:   "rank beats container",
			env:    []string{"RANK=0"},
			args:   []string{"python", "/opt/train.py"},
			uid:    0,
			uidOK:  true,
			cg:     containerCg,
			class:  ClassJob,
			entity: "host:0:/opt/train.py",
		},
		{
			// A root-owned torchrun is a job, not a system process: that is why
			// the rank rule comes before the account rule.
			name:   "rank beats root",
			env:    []string{"RANK=0"},
			args:   []string{"python", "/opt/train.py"},
			uid:    0,
			uidOK:  true,
			cg:     hostCg,
			class:  ClassJob,
			entity: "host:0:/opt/train.py",
		},
		{
			name:   "scheduler id",
			env:    []string{"SLURM_JOB_ID=12345"},
			args:   []string{"python", "/opt/train.py"},
			uid:    testUserUID,
			uidOK:  true,
			cg:     hostCg,
			class:  ClassJob,
			entity: "slurm:12345",
		},
		{
			// An unparsable scheduler id is absent, not repaired: the process
			// falls through to the account rules.
			name:  "invalid scheduler id",
			env:   []string{"RAY_JOB_ID=not an id"},
			args:  []string{"bash"},
			uid:   testUserUID,
			uidOK: true,
			cg:    hostCg,
			class: ClassHost,
		},
		{
			name:   "host script",
			args:   []string{"python", "/home/u/run.py"},
			uid:    testUserUID,
			uidOK:  true,
			cg:     hostCg,
			class:  ClassHost,
			entity: "host:20091:/home/u/run.py",
		},
		{
			name:  "root",
			uid:   0,
			uidOK: true,
			cg:    hostCg,
			class: ClassSystem,
		},
		{
			name:  "reserved account uid",
			uid:   999,
			uidOK: true,
			cg:    hostCg,
			class: ClassSystem,
		},
		{
			// 1000 is the first non-system uid.
			name:  "first host uid",
			uid:   1000,
			uidOK: true,
			cg:    hostCg,
			class: ClassHost,
		},
		{
			// In kubepods with no pod UID: the cluster started it, so it is not
			// a user's host process, and without a pod there is no job either.
			name:  "kubepods without pod uid",
			uid:   testUserUID,
			uidOK: true,
			cg:    podlessCg,
			class: ClassUnidentified,
		},
		{
			// ...but a root process there is still the system.
			name:  "kubepods root without pod uid",
			uid:   0,
			uidOK: true,
			cg:    podlessCg,
			class: ClassSystem,
		},
		{
			name:  "unknown uid",
			uid:   -1,
			uidOK: false,
			cg:    hostCg,
			class: ClassUnidentified,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			if tc.env != nil {
				writeFile(t, filepath.Join(dir, "environ"),
					[]byte(strings.Join(tc.env, "\x00")+"\x00"))
			}
			if tc.args != nil {
				writeFile(t, filepath.Join(dir, "cmdline"),
					[]byte(strings.Join(tc.args, "\x00")+"\x00"))
			}
			class, entity, denied := classify(newReader(), dir, tc.uid, tc.uidOK, tc.cg)
			if class != tc.class {
				t.Errorf("class = %q, want %q", class, tc.class)
			}
			if entity != tc.entity {
				t.Errorf("entity = %q, want %q", entity, tc.entity)
			}
			if denied {
				t.Error("envDenied = true for a readable process")
			}
		})
	}
}

// TestHostEntity covers the identities pkg/hostjob can derive and the coarser
// chain that names the processes it cannot.
func TestHostEntity(t *testing.T) {
	tests := []struct {
		name  string
		args  []string
		cwd   string // symlink target; empty means no cwd
		exe   string // symlink target; empty means no exe
		sched hostjob.Scheduler
		want  string
	}{
		{
			// hostjob's own rules win over the coarse chain: a script path is
			// precise and stable, a directory is neither.
			name: "entry script beats the working directory",
			args: []string{"bash", "/shared/train/cog8/alice/launch.sh", "arg"},
			cwd:  "/shared/train/cog8/alice",
			want: "host:20091:/shared/train/cog8/alice/launch.sh",
		},
		{
			// A relative script is resolved against the process's cwd.
			name: "relative script",
			args: []string{"python", "code/train.py"},
			cwd:  "/shared/train/cog8/alice",
			want: "host:20091:/shared/train/cog8/alice/code/train.py",
		},
		{
			// --runtime names the run root and outranks the .py argument.
			name: "runtime directory",
			args: []string{"python", "train.py", "--runtime", "/shared/train/cog8/alice/x2"},
			want: "host:20091:/shared/train/cog8/alice/x2",
		},
		{
			name:  "scheduler needs no command line",
			sched: hostjob.Scheduler{Kind: "ray", ID: "02000000"},
			want:  "ray:02000000",
		},
		{
			// The coarse chain: a bare shell in a directory is that user's work
			// in that directory.
			name: "working directory",
			args: []string{"python", "-u", "-"},
			cwd:  "/shared/train/pretraininfra/bob",
			want: "host:20091:/shared/train/pretraininfra/bob",
		},
		{
			// A Python -m names the module when there is no working directory
			// to use.
			name: "python module",
			args: []string{"python", "-B", "-m", "scripts_my.visual_agent"},
			exe:  "/usr/bin/python3.12",
			want: "host:20091:scripts_my.visual_agent",
		},
		{
			// The -m flag is a module only to Python: a git commit message is
			// not an identity, so the executable name is the answer here.
			name: "not a python -m",
			args: []string{"git", "commit", "-m", "fix the thing"},
			exe:  "/usr/bin/git",
			want: "host:20091:git",
		},
		{
			// "/" would merge every daemon and container started from the root.
			name: "root directory is not a run root",
			args: []string{"node", "/usr/local/bin/dsh"},
			cwd:  "/",
			exe:  "/usr/bin/node",
			want: "host:20091:node",
		},
		{
			// The kernel reports a removed working directory with a suffix that
			// is not part of the path.
			name: "deleted working directory",
			args: []string{"sleep", "100"},
			cwd:  "/tmp/gone (deleted)",
			exe:  "/usr/bin/sleep",
			want: "host:20091:sleep",
		},
		{
			// A zombie outside a container has nothing to name.
			name: "nothing to name",
			want: "",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			if tc.args != nil {
				writeFile(t, filepath.Join(dir, "cmdline"),
					[]byte(strings.Join(tc.args, "\x00")+"\x00"))
			}
			if tc.cwd != "" {
				if err := os.Symlink(tc.cwd, filepath.Join(dir, "cwd")); err != nil {
					t.Fatal(err)
				}
			}
			if tc.exe != "" {
				if err := os.Symlink(tc.exe, filepath.Join(dir, "exe")); err != nil {
					t.Fatal(err)
				}
			}
			if got := hostEntity(newReader(), dir, testUserUID, tc.sched); got != tc.want {
				t.Errorf("entity = %q, want %q", got, tc.want)
			}
		})
	}
}

// TestReadEnvFacts pins the two things the environment decides: that RANK is a
// presence flag, and that exactly one scheduler id is chosen, narrowest first.
func TestReadEnvFacts(t *testing.T) {
	tests := []struct {
		name  string
		env   []string
		rank  bool
		sched hostjob.Scheduler
	}{
		{
			name: "rank with a value",
			env:  []string{"PATH=/usr/bin", "RANK=3"},
			rank: true,
		},
		{
			// A launcher that exported RANK without a number still ran the
			// process as part of a job, so presence is the signal.
			name: "rank with an empty value",
			env:  []string{"RANK="},
			rank: true,
		},
		{
			name:  "ray wins over slurm",
			env:   []string{"SLURM_JOB_ID=12345", "RAY_JOB_ID=02000000"},
			sched: hostjob.Scheduler{Kind: "ray", ID: "02000000"},
		},
		{
			// A malformed id must not hide a usable one behind it.
			name:  "invalid ray falls through to slurm",
			env:   []string{"RAY_JOB_ID=not an id", "SLURM_JOB_ID=12345"},
			sched: hostjob.Scheduler{Kind: "slurm", ID: "12345"},
		},
		{
			name: "pbs",
			env:  []string{"PBS_JOBID=12345.pbs01"},
			sched: hostjob.Scheduler{
				Kind: "pbs", ID: "12345.pbs01",
			},
		},
		{
			name: "lsf",
			env:  []string{"LSB_JOBID=9876"},
			sched: hostjob.Scheduler{
				Kind: "lsf", ID: "9876",
			},
		},
		{
			// RANK=3 does not match a key called RANKX.
			name: "lookalike key",
			env:  []string{"RANKX=3", "MY_RANK=2"},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			dir := t.TempDir()
			writeFile(t, filepath.Join(dir, "environ"),
				[]byte(strings.Join(tc.env, "\x00")+"\x00"))
			got, denied := readEnvFacts(newReader(), dir)
			if denied {
				t.Fatal("denied = true for a readable environment")
			}
			if got.rank != tc.rank {
				t.Errorf("rank = %v, want %v", got.rank, tc.rank)
			}
			if got.sched != tc.sched {
				t.Errorf("sched = %+v, want %+v", got.sched, tc.sched)
			}
		})
	}
}

// TestNormalizePodUID: only the canonical systemd spelling is rewritten, and a
// malformed segment is not repaired into something that looks authoritative.
func TestNormalizePodUID(t *testing.T) {
	tests := []struct{ in, want string }{
		{testPodUIDSystemd, testPodUID},
		{testPodUID, testPodUID},
		{"0123456789abcdef0123456789abcdef", "0123456789abcdef0123456789abcdef"},
		{"short", "short"},
		{"3f2a1b4c-5d6e-7f80-9a1b-2c3d4e5f6a7", "3f2a1b4c-5d6e-7f80-9a1b-2c3d4e5f6a7"},
	}
	for _, tc := range tests {
		if got := normalizePodUID([]byte(tc.in)); got != tc.want {
			t.Errorf("normalizePodUID(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
}
