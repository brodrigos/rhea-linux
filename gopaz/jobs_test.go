package main

import (
	"os"
	"path/filepath"
	"slices"
	"testing"
)

func TestDedupePath(t *testing.T) {
	dir := t.TempDir()
	base := "11月18日 (3)"
	suffix := "_apo8"
	got := dedupePath(dir, base, suffix, "mp4")
	want := filepath.Join(dir, "11月18日 (3)_apo8.mp4")
	if got != want {
		t.Fatalf("dedupePath = %q, want %q", got, want)
	}
	if err := os.WriteFile(got, nil, 0o644); err != nil {
		t.Fatal(err)
	}
	got = dedupePath(dir, base, suffix, "mp4")
	want = filepath.Join(dir, "11月18日 (3)(1)_apo8.mp4")
	if got != want {
		t.Fatalf("dedupePath first collision = %q, want %q", got, want)
	}
	if err := os.WriteFile(got, nil, 0o644); err != nil {
		t.Fatal(err)
	}
	got = dedupePath(dir, base, suffix, "mp4")
	want = filepath.Join(dir, "11月18日 (3)(2)_apo8.mp4")
	if got != want {
		t.Fatalf("dedupePath second collision = %q, want %q", got, want)
	}
	got = dedupePath(dir, "clip", "", "mkv")
	want = filepath.Join(dir, "clip.mkv")
	if got != want {
		t.Fatalf("dedupePath custom = %q, want %q", got, want)
	}
}

func TestOutputTags(t *testing.T) {
	cases := []struct {
		key  string
		want string
	}{
		{"apollo", "apo8"},
		{"aion", "aion1"},
		{"chronos-fast", "chf3"},
		{"proteus", "prob4"},
		{"gaia", "ghq5"},
		{"gaia-cg", "gcg5"},
	}
	for _, c := range cases {
		m := ModelRegistry()[c.key]
		if m == nil {
			t.Fatalf("model %s missing", c.key)
		}
		if got := m.Short + m.Version; got != c.want {
			t.Errorf("%s tag = %q, want %q", c.key, got, c.want)
		}
	}
}

func TestPreviewSeconds(t *testing.T) {
	t.Setenv("GOPAZ_CONFIG", filepath.Join(t.TempDir(), "config.json"))
	if got := previewSeconds(&jobRequest{}); got != 2 {
		t.Fatalf("default previewSeconds = %v, want 2", got)
	}
	for _, seconds := range []float64{2, 10, 20, 30} {
		if got := previewSeconds(&jobRequest{PreviewDuration: seconds}); got != seconds {
			t.Fatalf("request previewSeconds(%v) = %v", seconds, got)
		}
	}
	saveAppState(AppState{Model: "proteus", PreviewDuration: 30})
	if got := previewSeconds(&jobRequest{}); got != 30 {
		t.Fatalf("config previewSeconds = %v, want 30", got)
	}
	if got := previewSeconds(&jobRequest{PreviewDuration: 10}); got != 10 {
		t.Fatalf("request must override config: got %v, want 10", got)
	}
}

func TestBuildJobArgsFPS(t *testing.T) {
	m := ModelRegistry()["proteus"]
	e, err := GetEncoder("h264-main-sw")
	if err != nil {
		t.Fatal(err)
	}
	plan := &jobPlan{Mode: "enhance", Model: m, Encoder: e}
	req := defaultJobRequest()
	req.Params = map[string]float64{}
	req.FPS = 90
	args := buildJobArgs(&req, plan)
	i := slices.Index(args, "--fps")
	if i < 0 || i+1 >= len(args) || args[i+1] != "90" {
		t.Fatalf("args missing --fps 90: %v", args)
	}
	req.FPS = 0
	args = buildJobArgs(&req, plan)
	if slices.Contains(args, "--fps") {
		t.Fatalf("args unexpectedly contain --fps: %v", args)
	}
}

// TestBuildJobArgsAutoProvider checks that GUI jobs use the auto provider by
// default and pass it to the CLI.
func TestBuildJobArgsAutoProvider(t *testing.T) {
	m := ModelRegistry()["rhea"]
	e, err := GetEncoder("h264-main-sw")
	if err != nil {
		t.Fatal(err)
	}
	plan := &jobPlan{Mode: "enhance", Model: m, Encoder: e}
	req := defaultJobRequest()
	if req.Provider != "auto" {
		t.Fatalf("default job provider = %q", req.Provider)
	}
	req.Params = map[string]float64{}
	args := buildJobArgs(&req, plan)
	i := slices.Index(args, "--provider")
	if i < 0 || i+1 >= len(args) || args[i+1] != "auto" {
		t.Fatalf("args missing --provider auto: %v", args)
	}
}

func TestBuildJobArgsRheaRecoverOriginalDetail(t *testing.T) {
	m := ModelRegistry()["rhea"]
	e, err := GetEncoder("h264-main-sw")
	if err != nil {
		t.Fatal(err)
	}
	plan := &jobPlan{Mode: "enhance", Model: m, Encoder: e}
	req := defaultJobRequest()
	req.Model = "rhea"
	req.Encoder = e.ID
	req.Container = "mp4"
	req.Params = map[string]float64{RecoverOriginalDetailKey: 20}
	args := buildJobArgs(&req, plan)
	i := slices.Index(args, "--"+RecoverOriginalDetailKey)
	if i < 0 || i+1 >= len(args) || args[i+1] != "20" {
		t.Fatalf("args missing --%s 20: %v", RecoverOriginalDetailKey, args)
	}
}

func TestBuildJobArgsVMAF(t *testing.T) {
	m := ModelRegistry()["proteus"]
	e, err := GetEncoder("av1-svt-10bit")
	if err != nil {
		t.Fatal(err)
	}
	plan := &jobPlan{Mode: "enhance", Model: m, Encoder: e}
	req := defaultJobRequest()
	req.Params = map[string]float64{}
	req.Encoder = e.ID
	req.VMAFTarget = 96.5
	req.AV1Preset = 6
	args := buildJobArgs(&req, plan)
	i := slices.Index(args, "--vmaf-target")
	if i < 0 || i+1 >= len(args) || args[i+1] != "96.5" {
		t.Fatalf("args missing --vmaf-target 96.5: %v", args)
	}
	i = slices.Index(args, "--av1-preset")
	if i < 0 || i+1 >= len(args) || args[i+1] != "6" {
		t.Fatalf("args missing --av1-preset 6: %v", args)
	}
	sw, err := GetEncoder("h264-main-sw")
	if err != nil {
		t.Fatal(err)
	}
	plan.Encoder = sw
	args = buildJobArgs(&req, plan)
	if slices.Contains(args, "--vmaf-target") || slices.Contains(args, "--av1-preset") {
		t.Fatalf("h264 args unexpectedly contain AV1 flags: %v", args)
	}
}

func TestResolveOutputAV1Settings(t *testing.T) {
	dir := t.TempDir()
	input := filepath.Join(dir, "in.mp4")
	if err := os.WriteFile(input, []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	base := func() jobRequest {
		req := defaultJobRequest()
		req.Input = input
		req.Model = "proteus"
		req.Encoder = "av1-svt-10bit"
		req.Container = "mkv"
		return req
	}
	req := base()
	req.VMAFTarget = 0
	req.AV1Preset = 0
	if _, err := resolveOutput(&req); err != nil {
		t.Fatalf("defaults rejected: %v", err)
	}
	if req.VMAFTarget != defaultVMAFTarget || req.AV1Preset != defaultAV1Preset {
		t.Fatalf("defaults not applied: target=%v preset=%d", req.VMAFTarget, req.AV1Preset)
	}
	for name, mutate := range map[string]func(*jobRequest){
		"target low":  func(r *jobRequest) { r.VMAFTarget = 49 },
		"target high": func(r *jobRequest) { r.VMAFTarget = 101 },
		"bad preset":  func(r *jobRequest) { r.AV1Preset = 5 },
		"av1 cbr":     func(r *jobRequest) { r.RateControl = "cbr"; r.Bitrate = 10 },
	} {
		bad := base()
		mutate(&bad)
		if _, err := resolveOutput(&bad); err == nil {
			t.Fatalf("%s: expected error", name)
		}
	}
	ok := base()
	ok.VMAFTarget = 97
	ok.AV1Preset = 4
	plan, err := resolveOutput(&ok)
	if err != nil || plan.Encoder.ID != "av1-svt-10bit" {
		t.Fatalf("explicit settings rejected: %v", err)
	}
}

func TestResetPreviewCache(t *testing.T) {
	root := t.TempDir()
	t.Setenv("GOPAZ_CACHE_DIR", root)
	dir := previewCacheDir()
	if want := filepath.Join(root, "preview"); dir != want {
		t.Fatalf("previewCacheDir = %q, want %q", dir, want)
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "preview.mp4"), []byte("stale"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := resetPreviewCache(); err != nil {
		t.Fatalf("resetPreviewCache: %v", err)
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	if len(entries) != 0 {
		t.Fatalf("preview cache still has %d entries", len(entries))
	}
}
