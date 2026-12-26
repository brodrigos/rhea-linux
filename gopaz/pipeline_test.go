package main

import "testing"

// TestCombinedOutputSize checks the frame size and padding canvas of the
// one-pass pipeline.
func TestCombinedOutputSize(t *testing.T) {
	cases := []struct {
		fw, fh, w, h int
		outW, outH   int
		padW, padH   int
	}{
		// 4:3 input into a 16:9 canvas: fit height and pad the sides.
		{630, 480, 1920, 1080, 1418, 1080, 1920, 1080},
		// Only a height set: keep the aspect, no padding.
		{630, 480, 0, 1080, 1418, 1080, 0, 0},
		// Matching aspect: frame fills the canvas.
		{630, 480, 1260, 960, 1260, 960, 1260, 960},
		// No size set: input size.
		{630, 480, 0, 0, 630, 480, 0, 0},
	}
	for _, c := range cases {
		ow, oh, pw, ph, err := combinedOutputSize(c.fw, c.fh, c.w, c.h)
		if err != nil {
			t.Fatalf("combinedOutputSize(%d,%d,%d,%d): %v", c.fw, c.fh, c.w, c.h, err)
		}
		if ow != c.outW || oh != c.outH || pw != c.padW || ph != c.padH {
			t.Fatalf("combinedOutputSize(%d,%d,%d,%d) = %dx%d pad %dx%d, want %dx%d pad %dx%d",
				c.fw, c.fh, c.w, c.h, ow, oh, pw, ph, c.outW, c.outH, c.padW, c.padH)
		}
	}
	if _, _, _, _, err := combinedOutputSize(630, 480, 1921, 1080); err == nil {
		t.Fatal("odd canvas size must fail")
	}
}
