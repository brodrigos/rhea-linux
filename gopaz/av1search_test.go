package main

import (
	"errors"
	"fmt"
	"math"
	"os"
	"strings"
	"testing"
)

func TestAV1SampleWindows(t *testing.T) {
	check := func(name string, ws []av1SampleWindow, total, baseStart int) {
		t.Helper()
		for i, w := range ws {
			if w.Start > w.End {
				t.Fatalf("%s: window %d invalid %+v", name, i, w)
			}
			if w.Start < baseStart || w.End >= baseStart+total {
				t.Fatalf("%s: window %d %+v outside [%d,%d]", name, i, w, baseStart, baseStart+total-1)
			}
			if i > 0 && w.Start <= ws[i-1].End {
				t.Fatalf("%s: window %d overlaps previous: %+v", name, i, ws)
			}
		}
	}
	ws := av1SampleWindows(0, 900, 1, 30)
	if len(ws) != 3 {
		t.Fatalf("900 frames at 30 fps: got %d windows: %+v", len(ws), ws)
	}
	for i, w := range ws {
		if w.End-w.Start+1 != 150 {
			t.Fatalf("window %d length = %d, want 150: %+v", i, w.End-w.Start+1, ws)
		}
	}
	check("900", ws, 900, 0)

	// Defaults: 0 fps means 30 fps.
	if got := av1SampleWindows(0, 900, 1, 0); len(got) != 3 || got[0] != ws[0] || got[2] != ws[2] {
		t.Fatalf("0 fps windows = %+v, want %+v", got, ws)
	}
	// Base start shifts the windows into the job range.
	shifted := av1SampleWindows(1000, 900, 1, 30)
	if len(shifted) != 3 || shifted[0].Start != 1075 || shifted[2].End != 1824 {
		t.Fatalf("shifted windows = %+v", shifted)
	}
	check("shifted", shifted, 900, 1000)

	// Short input: one sample covers the whole range.
	if got := av1SampleWindows(5, 100, 1, 30); len(got) != 1 || got[0] != (av1SampleWindow{Start: 5, End: 104}) {
		t.Fatalf("short windows = %+v", got)
	}
	// Exactly two sample spans.
	if got := av1SampleWindows(0, 300, 1, 30); len(got) != 2 || got[0].Start != 0 || got[1].End != 299 {
		t.Fatalf("300 frames windows = %+v", got)
	}
	// Slow motion reduces the source span for about 5 output seconds.
	interp := av1SampleWindows(0, 450, 2, 30)
	if len(interp) != 3 {
		t.Fatalf("interp windows = %+v", interp)
	}
	for i, w := range interp {
		if w.End-w.Start+1 != 75 {
			t.Fatalf("interp window %d length = %d, want 75", i, w.End-w.Start+1)
		}
	}
	check("interp", interp, 450, 0)
	if got := av1SampleWindows(0, 0, 1, 30); got != nil {
		t.Fatalf("zero total windows = %+v", got)
	}
}

func TestAV1SearchSettings(t *testing.T) {
	target, preset, err := av1SearchSettings(EncodeOptions{})
	if err != nil || target != 95 || preset != 8 {
		t.Fatalf("defaults = %v %v %v", target, preset, err)
	}
	target, preset, err = av1SearchSettings(EncodeOptions{VMAFTarget: 97.5, AV1Preset: 4})
	if err != nil || target != 97.5 || preset != 4 {
		t.Fatalf("explicit = %v %v %v", target, preset, err)
	}
	for _, bad := range []EncodeOptions{
		{VMAFTarget: 49}, {VMAFTarget: 101}, {VMAFTarget: math.NaN()},
		{AV1Preset: 5}, {AV1Preset: -8},
	} {
		if _, _, err := av1SearchSettings(bad); err == nil {
			t.Fatalf("%+v: expected error", bad)
		}
	}
	for _, preset := range []int{4, 6, 8} {
		if _, p, err := av1SearchSettings(EncodeOptions{AV1Preset: preset}); err != nil || p != preset {
			t.Fatalf("preset %d rejected: %v", preset, err)
		}
	}
}

func TestEncoderUsesAV1Search(t *testing.T) {
	if !encoderUsesAV1Search(EncodeOptions{EncoderID: "av1-svt-10bit"}) {
		t.Fatal("av1-svt-10bit with default rate control must use the VMAF search")
	}
	if encoderUsesAV1Search(EncodeOptions{EncoderID: "av1-svt-10bit", RateControl: "cbr"}) {
		t.Fatal("non-CQ rate control must not use the VMAF search")
	}
	if encoderUsesAV1Search(EncodeOptions{EncoderID: "h264-main-sw"}) {
		t.Fatal("h264-main-sw must not use the VMAF search")
	}
	if encoderUsesAV1Search(EncodeOptions{EncoderID: "nope"}) {
		t.Fatal("unknown encoder must not use the VMAF search")
	}
}

func TestSearchAV1CRF(t *testing.T) {
	linear := func(crf int) (float64, error) { return 100 - 0.5*float64(crf), nil }
	cases := []struct {
		name      string
		target    float64
		eval      func(int) (float64, error)
		wantCRF   int
		wantVMAF  float64
		wantReach bool
	}{
		{"exact target", 95, linear, 10, 95, true},
		{"floors to whole crf", 96.9, linear, 6, 97, true},
		{"top of range", 95, func(c int) (float64, error) { return 99 - 0.05*float64(c), nil }, 63, 95.85, true},
		{"unreachable", 95, func(c int) (float64, error) { return 50 - 0.1*float64(c), nil }, av1MinCRF, 49.9, false},
		{"flat curve", 95, func(c int) (float64, error) { return 100, nil }, 63, 100, true},
		{"crf zero is never chosen", 100, func(c int) (float64, error) { return 100 - float64(c), nil }, av1MinCRF, 99, false},
		// Only the lowest integer CRF meets the target; a fractional grid
		// would have skipped CRF 1 and reported the target as unreachable.
		{"only crf one reaches", 95, func(c int) (float64, error) {
			if c == 1 {
				return 99, nil
			}
			return 90, nil
		}, 1, 99, true},
	}
	for _, tc := range cases {
		crf, vmaf, reached, err := searchAV1CRF(tc.target, tc.eval)
		if err != nil {
			t.Fatalf("%s: %v", tc.name, err)
		}
		if crf != tc.wantCRF || math.Abs(vmaf-tc.wantVMAF) > 1e-9 || reached != tc.wantReach {
			t.Fatalf("%s: got crf=%v vmaf=%v reached=%v, want %v %v %v", tc.name, crf, vmaf, reached, tc.wantCRF, tc.wantVMAF, tc.wantReach)
		}
	}
	crf, vmaf, reached, err := searchAV1CRF(95, func(c int) (float64, error) { return 100 - 4*math.Sqrt(float64(c)), nil })
	if err != nil || !reached || crf != 1 || math.Abs(vmaf-(100-4*math.Sqrt(1))) > 1e-9 {
		t.Fatalf("sqrt curve: crf=%v vmaf=%v reached=%v err=%v", crf, vmaf, reached, err)
	}
	boom := errors.New("boom")
	if _, _, _, err := searchAV1CRF(95, func(int) (float64, error) { return 0, boom }); !errors.Is(err, boom) {
		t.Fatalf("want boom, got %v", err)
	}
	for _, bad := range []float64{150, -1, math.NaN()} {
		if _, _, _, err := searchAV1CRF(95, func(int) (float64, error) { return bad, nil }); err == nil {
			t.Fatalf("score %v: expected error", bad)
		}
	}
}

func TestFindAV1CRF(t *testing.T) {
	root := t.TempDir()
	windows := []av1SampleWindow{{Start: 0, End: 149}, {Start: 200, End: 299}}
	made := map[string]av1SampleWindow{}
	candidates := map[string]int{}
	evalCalls := 0
	deps := av1SearchDeps{
		TempRoot: root,
		MakeSample: func(w av1SampleWindow, outPath string) error {
			made[outPath] = w
			return os.WriteFile(outPath, []byte("lossless"), 0o644)
		},
		EncodeCandidate: func(crf int, srcPath, dstPath string) error {
			candidates[dstPath] = crf
			return os.WriteFile(dstPath, []byte("av1"), 0o644)
		},
		EvalVMAF: func(refPath, distPath string) (float64, error) {
			evalCalls++
			crf, ok := candidates[distPath]
			if !ok {
				return 0, fmt.Errorf("candidate %s was not encoded", distPath)
			}
			base := 100 - 0.5*float64(crf)
			if strings.HasSuffix(refPath, "sample-2.mkv") {
				return base - 10, nil
			}
			return base, nil
		},
	}
	crf, vmaf, reached, err := findAV1CRF(deps, "av1-svt-10bit", 95, 8, windows)
	if err != nil {
		t.Fatal(err)
	}
	// Weighted mean of sample 1 (150 frames, base) and sample 2 (100 frames,
	// base-10) is base-4, so target 95 needs base 99 at CRF 2.
	if !reached || crf != 2 || math.Abs(vmaf-95) > 1e-9 {
		t.Fatalf("findAV1CRF = crf %v vmaf %v reached %v", crf, vmaf, reached)
	}
	if len(made) != 2 || evalCalls == 0 {
		t.Fatalf("samples=%d evalCalls=%d", len(made), evalCalls)
	}
	for p, w := range made {
		switch {
		case strings.HasSuffix(p, "sample-1.mkv"):
			if w != windows[0] {
				t.Fatalf("sample 1 window = %+v, want %+v", w, windows[0])
			}
		case strings.HasSuffix(p, "sample-2.mkv"):
			if w != windows[1] {
				t.Fatalf("sample 2 window = %+v, want %+v", w, windows[1])
			}
		default:
			t.Fatalf("unexpected sample path %s", p)
		}
	}
	for p := range candidates {
		if _, err := os.Stat(p); !os.IsNotExist(err) {
			t.Fatalf("candidate not removed: %s", p)
		}
	}
	if entries, err := os.ReadDir(root); err != nil || len(entries) != 0 {
		t.Fatalf("temp folder not cleaned: %v %v", entries, err)
	}

	depsErr := deps
	depsErr.MakeSample = func(w av1SampleWindow, outPath string) error { return errors.New("render failed") }
	if _, _, _, err := findAV1CRF(depsErr, "av1-svt-10bit", 95, 8, windows); err == nil || !strings.Contains(err.Error(), "AV1 sample 1 failed") {
		t.Fatalf("make sample error = %v", err)
	}
	depsEmpty := deps
	depsEmpty.MakeSample = func(w av1SampleWindow, outPath string) error { return nil }
	if _, _, _, err := findAV1CRF(depsEmpty, "av1-svt-10bit", 95, 8, windows); err == nil || !strings.Contains(err.Error(), "is empty") {
		t.Fatalf("empty sample error = %v", err)
	}
	depsEval := deps
	depsEval.EvalVMAF = func(refPath, distPath string) (float64, error) { return 0, errors.New("vmaf broke") }
	if _, _, _, err := findAV1CRF(depsEval, "av1-svt-10bit", 95, 8, windows); err == nil || !strings.Contains(err.Error(), "vmaf broke") {
		t.Fatalf("eval error = %v", err)
	}
	if entries, err := os.ReadDir(root); err != nil || len(entries) != 0 {
		t.Fatalf("temp folder not cleaned after errors: %v %v", entries, err)
	}
	if _, _, _, err := findAV1CRF(av1SearchDeps{TempRoot: root}, "av1-svt-10bit", 95, 8, windows); err == nil {
		t.Fatal("expected nil MakeSample error")
	}
}

func TestSearchAV1ForJobValidation(t *testing.T) {
	calls := 0
	mk := func(av1SampleWindow, string) error { calls++; return nil }
	if _, err := searchAV1ForJob(EncodeOptions{EncoderID: "av1-svt-10bit", VMAFTarget: 101}, "ffmpeg", 640, 360, 0, 300, 1, 30, t.TempDir(), mk); err == nil {
		t.Fatal("expected target error")
	}
	if _, err := searchAV1ForJob(EncodeOptions{EncoderID: "av1-svt-10bit", AV1Preset: 5}, "ffmpeg", 640, 360, 0, 300, 1, 30, t.TempDir(), mk); err == nil {
		t.Fatal("expected preset error")
	}
	if _, err := searchAV1ForJob(EncodeOptions{EncoderID: "av1-svt-10bit"}, "ffmpeg", 640, 360, 0, 0, 1, 30, t.TempDir(), mk); err == nil {
		t.Fatal("expected frame count error")
	}
	if calls != 0 {
		t.Fatalf("makeSample called %d times on validation errors", calls)
	}
}

func TestVMAFModelFor(t *testing.T) {
	for _, tc := range []struct {
		w, h int
		want string
	}{
		{640, 360, "vmaf_v0.6.1"},
		{1920, 1080, "vmaf_v0.6.1"},
		{2560, 1440, "vmaf_v0.6.1"},
		{3840, 2160, "vmaf_4k_v0.6.1"},
		{4096, 2160, "vmaf_4k_v0.6.1"},
		{2160, 3840, "vmaf_4k_v0.6.1"},
	} {
		if got := vmafModelFor(tc.w, tc.h); got != tc.want {
			t.Fatalf("vmafModelFor(%d,%d) = %q, want %q", tc.w, tc.h, got, tc.want)
		}
	}
}

func TestVMAFScoreRegex(t *testing.T) {
	m := vmafScoreRe.FindStringSubmatch("[Parsed_libvmaf_0 @ 0x7fdb94004040] VMAF score: 95.123456")
	if m == nil || m[1] != "95.123456" {
		t.Fatalf("regex match = %v", m)
	}
	if vmafScoreRe.MatchString("VMAF score: not a number") {
		t.Fatal("regex matched a non-numeric score")
	}
}

func TestFilterSvtLog(t *testing.T) {
	got := filterSvtLog("Svt[info]: banner\n[libsvtav1 @ 0x1] real error\nSvtMalloc[info]: leak\n")
	if got != "[libsvtav1 @ 0x1] real error" {
		t.Fatalf("filterSvtLog = %q", got)
	}
}
