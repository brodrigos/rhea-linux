package main

import (
	"math"
	"slices"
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
