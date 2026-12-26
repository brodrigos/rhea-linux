package main

import (
	"math"
	"testing"
)

func TestDuplicateThreshold(t *testing.T) {
	cases := []struct {
		sensitivity int
		want        float64
	}{
		{-10, 0},
		{0, 0},
		{60, 0.00012},
		{100, 0.0002},
	}
	for _, c := range cases {
		got := duplicateThreshold(c.sensitivity)
		if math.Abs(got-c.want) > 1e-12 {
			t.Fatalf("duplicateThreshold(%d) = %v, want %v", c.sensitivity, got, c.want)
		}
	}
}

// TestFillTileRowsTimestep checks the [th, tw, 7] timestep input layout:
// frame A (RGB), frame B (RGB) and the time t.
func TestFillTileRowsTimestep(t *testing.T) {
	a := NewFrame(2, 2)
	b := NewFrame(2, 2)
	for i := range 4 {
		a.Data[i*3], a.Data[i*3+1], a.Data[i*3+2] = float32(i)/10, float32(i)/10+0.1, float32(i)/10+0.2
		b.Data[i*3], b.Data[i*3+1], b.Data[i*3+2] = 1-float32(i)/10, 1-float32(i)/10-0.1, 1-float32(i)/10-0.2
	}
	buf := make([]float32, 4*7)
	fillTileRowsTimestep(buf, a, b, []tilePos{{0, 0}}, 2, 2, 0.5)
	for i := range 4 {
		p := buf[i*7 : i*7+7]
		for c := range 3 {
			if p[c] != a.Data[i*3+c] || p[3+c] != b.Data[i*3+c] {
				t.Fatalf("pixel %d channel %d = A %v B %v", i, c, p[c], p[3+c])
			}
		}
		if p[6] != 0.5 {
			t.Fatalf("pixel %d t = %v, want 0.5", i, p[6])
		}
	}
	// A tile that starts past the frame replicates the edge pixel.
	buf = make([]float32, 4*7)
	fillTileRowsTimestep(buf, a, b, []tilePos{{1, 1}}, 2, 2, 0.25)
	if buf[0] != a.Data[9] || buf[3] != b.Data[9] || buf[6] != 0.25 {
		t.Fatalf("clamped pixel = %v", buf[:7])
	}
}

// TestInterpOutputElems checks the output element count of subframe models and
// timestep models.
func TestInterpOutputElems(t *testing.T) {
	chf := ModelRegistry()["chronos-fast"]
	if got := interpOutputElems(chf, 2, 480, 384); got != 2*480*384*3 {
		t.Fatalf("chronos-fast output elems = %d, want %d", got, 2*480*384*3)
	}
	apo := ModelRegistry()["apollo"]
	if got := interpOutputElems(apo, 2, 480, 384); got != 2*480*384*8*3 {
		t.Fatalf("apollo output elems = %d, want %d", got, 2*480*384*8*3)
	}
}
