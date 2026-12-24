package main

import (
	"math"
	"testing"
)

// TestResizeLanczos checks output dimensions and that flat color survives.
func TestResizeLanczos(t *testing.T) {
	f := NewFrame(64, 48)
	for i := range f.Data {
		f.Data[i] = 0.25
	}
	out := f.ResizeLanczos(16, 12)
	if out.W != 16 || out.H != 12 || len(out.Data) != 16*12*3 {
		t.Fatalf("size = %dx%d (%d values), want 16x12", out.W, out.H, len(out.Data))
	}
	for i, v := range out.Data {
		if math.Abs(float64(v)-0.25) > 1e-4 {
			t.Fatalf("flat resize value[%d] = %v, want 0.25", i, v)
		}
	}
	up := f.ResizeLanczos(128, 96)
	if up.W != 128 || up.H != 96 {
		t.Fatalf("upscale size = %dx%d, want 128x96", up.W, up.H)
	}
}

// TestResolveOutputSize checks scale-derived and custom output sizes.
func TestResolveOutputSize(t *testing.T) {
	cases := []struct {
		name          string
		fw, fh, scale int
		w, h          int
		wantW, wantH  int
		wantErr       bool
	}{
		{"scale1", 320, 240, 1, 0, 0, 320, 240, false},
		{"scale2", 320, 240, 2, 0, 0, 640, 480, false},
		{"scale4", 320, 240, 4, 0, 0, 1280, 960, false},
		{"exact", 320, 240, 4, 1920, 1080, 1920, 1080, false},
		{"width only", 320, 240, 4, 1600, 0, 1600, 1200, false},
		{"height only", 320, 240, 4, 0, 900, 1200, 900, false},
		{"odd width", 320, 240, 4, 1921, 0, 0, 0, true},
		{"negative", 320, 240, 4, -2, 0, 0, 0, true},
		{"bad scale", 320, 240, 0, 0, 0, 0, 0, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			w, h, err := resolveOutputSize(tc.fw, tc.fh, tc.scale, tc.w, tc.h)
			if tc.wantErr {
				if err == nil {
					t.Fatalf("expected error, got %dx%d", w, h)
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if w != tc.wantW || h != tc.wantH {
				t.Fatalf("size = %dx%d, want %dx%d", w, h, tc.wantW, tc.wantH)
			}
		})
	}
}
