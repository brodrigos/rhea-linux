package main

import "testing"

// TestChooseTileTopaz covers tile choices verified against real run logs.
func TestChooseTileTopaz(t *testing.T) {
	enhance := [][2]int{
		{288, 288}, {352, 256}, {480, 384}, {384, 480}, {384, 576},
		{416, 576}, {576, 448}, {672, 384}, {672, 576},
	}
	apollo := [][2]int{
		{288, 288}, {352, 256}, {480, 384}, {384, 480}, {384, 576},
		{416, 576}, {672, 384}, {576, 448}, {672, 576},
		{704, 1152}, {1056, 1088}, {1344, 1152},
	}
	cases := []struct {
		name    string
		cands   [][2]int
		fw, fh  int
		overlap int
		wantW   int
		wantH   int
	}{
		{"prob-720p", enhance, 1280, 720, 48, 672, 384},
		{"prob-1080p", enhance, 1920, 1080, 48, 672, 576},
		{"prob-4k", enhance, 3840, 2160, 48, 672, 576},
		{"apo-1080p", apollo, 1920, 1080, 48, 1056, 1088},
		{"apo-4k", apollo, 3840, 2160, 48, 1344, 1152},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			w, h := chooseTile(tc.cands, tc.fw, tc.fh, tc.overlap, TilePenalty)
			if w != tc.wantW || h != tc.wantH {
				t.Fatalf("chooseTile = %dx%d, want %dx%d", w, h, tc.wantW, tc.wantH)
			}
		})
	}
}

// TestDuplicateRatio checks the Topaz-style significant-change pixel ratio.
func TestDuplicateRatio(t *testing.T) {
	const w, h = 100, 100
	base := NewFrame(w, h)
	for i := range base.Data {
		base.Data[i] = 0.5
	}
	if got := DuplicateRatio(base, base); got != 0 {
		t.Fatalf("identical ratio = %v, want 0", got)
	}
	global := NewFrame(w, h)
	for i := range global.Data {
		global.Data[i] = 0.5 + 20.0/255.0
	}
	if got := DuplicateRatio(base, global); got != 1 {
		t.Fatalf("global +20 ratio = %v, want 1", got)
	}
	small := NewFrame(w, h)
	for i := range small.Data {
		small.Data[i] = 0.5 + 5.0/255.0
	}
	if got := DuplicateRatio(base, small); got != 0 {
		t.Fatalf("global +5 ratio = %v, want 0", got)
	}
	block := base.Clone()
	for y := range 10 {
		for x := range 40 {
			i := (y*w + x) * 3
			block.Data[i], block.Data[i+1], block.Data[i+2] = 1, 1, 1
		}
	}
	if got := DuplicateRatio(base, block); got < 0.039 || got > 0.041 {
		t.Fatalf("4%% block ratio = %v, want 0.04", got)
	}
	if got := DuplicateRatio(base, NewFrame(10, 10)); got != 1 {
		t.Fatalf("size mismatch ratio = %v, want 1", got)
	}
}

// TestExtractTileReference compares the optimized tile copy with clamped pixel
// replication, including tiles that extend beyond the frame edges.
func TestExtractTileReference(t *testing.T) {
	f := NewFrame(17, 13)
	for i := range f.Data {
		f.Data[i] = float32(i%97) / 97
	}
	cases := []struct{ x, y, tw, th int }{
		{0, 0, 8, 6}, {5, 3, 10, 7}, {-3, -2, 9, 8}, {12, 9, 10, 8},
	}
	for _, c := range cases {
		got := f.ExtractTile(c.x, c.y, c.tw, c.th)
		for j := range c.th {
			sy := clampInt(c.y+j, 0, f.H-1)
			for i := range c.tw {
				sx := clampInt(c.x+i, 0, f.W-1)
				for ch := range 3 {
					want := f.Data[(sy*f.W+sx)*3+ch]
					if have := got.Data[(j*c.tw+i)*3+ch]; have != want {
						t.Fatalf("tile %+v pixel (%d,%d) ch %d = %v, want %v", c, i, j, ch, have, want)
					}
				}
			}
		}
	}
}

// TestAddWeightedTileReference compares the parallel accumulation with the
// scalar reference, including coordinates that clip at the canvas edges.
func TestAddWeightedTileReference(t *testing.T) {
	canvas := NewFrame(23, 19)
	for i := range canvas.Data {
		canvas.Data[i] = float32(i%13) / 13
	}
	tile := NewFrame(11, 9)
	for i := range tile.Data {
		tile.Data[i] = float32(i%17) / 17
	}
	weight := make([]float32, 11*9)
	for i := range weight {
		weight[i] = float32(i%7) / 7
	}
	for _, off := range [][2]int{{2, 3}, {-4, 5}, {15, 12}} {
		ox, oy := off[0], off[1]
		got := canvas.Clone()
		want := canvas.Clone()
		for j := 0; j < tile.H; j++ {
			dy := oy + j
			if dy < 0 || dy >= want.H {
				continue
			}
			for i := 0; i < tile.W; i++ {
				dx := ox + i
				if dx < 0 || dx >= want.W {
					continue
				}
				w := weight[j*tile.W+i]
				ti := (j*tile.W + i) * 3
				ci := (dy*want.W + dx) * 3
				want.Data[ci] += tile.Data[ti] * w
				want.Data[ci+1] += tile.Data[ti+1] * w
				want.Data[ci+2] += tile.Data[ti+2] * w
			}
		}
		addWeightedTile(got, tile, weight, ox, oy)
		for i := range want.Data {
			if got.Data[i] != want.Data[i] {
				t.Fatalf("offset %v value %d = %v, want %v", off, i, got.Data[i], want.Data[i])
			}
		}
	}
}
