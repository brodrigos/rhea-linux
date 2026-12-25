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
