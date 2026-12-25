package main

import (
	"math"
	"slices"
	"strconv"
	"testing"
)

// TestSoftwareEncoderArgs checks the libx264 fallback encoder used by previews.
func TestSoftwareEncoderArgs(t *testing.T) {
	e, err := GetEncoder("h264-main-sw")
	if err != nil {
		t.Fatal(err)
	}
	if e.HasCQP || e.RateControl {
		t.Fatalf("software encoder should not advertise NVENC rate control")
	}
	args, err := BuildArgs(EncodeOptions{EncoderID: e.ID, Quality: "High", RateControl: "cq"})
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Contains(args, "libx264") {
		t.Fatalf("args missing libx264: %v", args)
	}
	if slices.Contains(args, "h264_nvenc") {
		t.Fatalf("args unexpectedly contain h264_nvenc: %v", args)
	}
}

// TestBuildArgsFPS checks the output frame rate filter argument.
func TestBuildArgsFPS(t *testing.T) {
	for _, tc := range []struct {
		fps  float64
		want string
	}{
		{60, "fps=60"},
		{90, "fps=90"},
		{120, "fps=120"},
		{59.94, "fps=59.94"},
	} {
		args, err := BuildArgs(EncodeOptions{EncoderID: "h264-main-sw", Quality: "High", FPS: tc.fps})
		if err != nil {
			t.Fatalf("fps %v: %v", tc.fps, err)
		}
		i := slices.Index(args, "-vf")
		if i < 0 || i+1 >= len(args) || args[i+1] != tc.want {
			t.Fatalf("fps %v: args missing -vf %s: %v", tc.fps, tc.want, args)
		}
	}
	args, err := BuildArgs(EncodeOptions{EncoderID: "h264-main-sw", Quality: "High"})
	if err != nil {
		t.Fatal(err)
	}
	if slices.Contains(args, "-vf") {
		t.Fatalf("default args unexpectedly contain -vf: %v", args)
	}
	for _, bad := range []float64{-1, 0.5, math.NaN(), math.Inf(1), 241} {
		if _, err := BuildArgs(EncodeOptions{EncoderID: "h264-main-sw", Quality: "High", FPS: bad}); err == nil {
			t.Fatalf("fps %v: expected error", bad)
		}
	}
}

// TestDefaultEncoderFallback checks the software fallback when probing fails.
func TestDefaultEncoderFallback(t *testing.T) {
	if got := defaultEncoder(""); got != "h264-main-sw" {
		t.Fatalf("defaultEncoder fallback = %q", got)
	}
}

// TestAV1SVTEncoderArgs checks the SVT-AV1 10-bit encoder and its CQ args.
func TestAV1SVTEncoderArgs(t *testing.T) {
	e, err := GetEncoder("av1-svt-10bit")
	if err != nil {
		t.Fatal(err)
	}
	if !e.AutoVMAF || e.HasCQP || e.RateControl {
		t.Fatalf("av1-svt-10bit flags = %+v", e)
	}
	for _, ext := range []string{"mkv", "webm", "mp4"} {
		if !slices.Contains(e.Extensions, ext) {
			t.Fatalf("av1-svt-10bit missing extension %s: %v", ext, e.Extensions)
		}
	}
	if !slices.Contains(EncoderIDs(), "av1-svt-10bit") {
		t.Fatalf("EncoderIDs missing av1-svt-10bit: %v", EncoderIDs())
	}
	args, err := BuildArgs(EncodeOptions{EncoderID: e.ID, RateControl: "cq", AV1CRF: 23})
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range [][]string{
		{"-c:v", "libsvtav1"}, {"-pix_fmt", "yuv420p10le"},
		{"-preset", "8"}, {"-crf", "23"},
		{"-color_primaries", "bt709"}, {"-colorspace", "bt709"},
	} {
		i := slices.Index(args, want[0])
		if i < 0 || i+1 >= len(args) || args[i+1] != want[1] {
			t.Fatalf("args missing %v: %v", want, args)
		}
	}
	for _, preset := range []int{4, 6, 8} {
		args, err = BuildArgs(EncodeOptions{EncoderID: e.ID, RateControl: "cq", AV1CRF: 1, AV1Preset: preset})
		if err != nil {
			t.Fatalf("preset %d: %v", preset, err)
		}
		i := slices.Index(args, "-preset")
		if i < 0 || args[i+1] != strconv.Itoa(preset) {
			t.Fatalf("preset %d args = %v", preset, args)
		}
		if i := slices.Index(args, "-crf"); i < 0 || args[i+1] != "1" {
			t.Fatalf("crf 1 args = %v", args)
		}
	}
	if _, err := BuildArgs(EncodeOptions{EncoderID: e.ID, RateControl: "cq", AV1CRF: 30, AV1Preset: 5}); err == nil {
		t.Fatal("expected invalid preset error")
	}
	// CRF 0 is unset in libsvtav1, so 0 and negatives are rejected.
	for _, bad := range []int{-1, 0, 64} {
		if _, err := BuildArgs(EncodeOptions{EncoderID: e.ID, RateControl: "cq", AV1CRF: bad}); err == nil {
			t.Fatalf("crf %d: expected error", bad)
		}
	}
	for _, rc := range []string{"cbr", "vbr"} {
		if _, err := BuildArgs(EncodeOptions{EncoderID: e.ID, RateControl: rc, Bitrate: 10, AV1CRF: 30}); err == nil {
			t.Fatalf("%s: expected error", rc)
		}
	}
}
