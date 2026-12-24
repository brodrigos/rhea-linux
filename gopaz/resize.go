package main

import "math"

// resampleTap is one source sample and its normalized weight.
type resampleTap struct {
	idx int
	w   float32
}

// lanczos3 is the Lanczos kernel with a=3.
func lanczos3(x float64) float64 {
	x = math.Abs(x)
	if x < 1e-9 {
		return 1
	}
	if x >= 3 {
		return 0
	}
	px := math.Pi * x
	return 3 * math.Sin(px) * math.Sin(px/3) / (px * px)
}

// buildResampleTaps precomputes the source taps for every destination index.
// Downscaling stretches the kernel by the scale factor so it also acts as an
// anti-aliasing filter.
func buildResampleTaps(srcN, dstN int) [][]resampleTap {
	scale := float64(srcN) / float64(dstN)
	filterScale := math.Max(1, scale)
	support := 3 * filterScale
	taps := make([][]resampleTap, dstN)
	for i := range dstN {
		center := (float64(i)+0.5)*scale - 0.5
		left := int(math.Ceil(center - support))
		right := int(math.Floor(center + support))
		row := make([]resampleTap, 0, right-left+1)
		sum := 0.0
		for j := left; j <= right; j++ {
			w := lanczos3((float64(j) - center) / filterScale)
			if w == 0 {
				continue
			}
			row = append(row, resampleTap{idx: clampInt(j, 0, srcN-1), w: float32(w)})
			sum += w
		}
		if sum != 0 {
			inv := float32(1 / sum)
			for k := range row {
				row[k].w *= inv
			}
		}
		taps[i] = row
	}
	return taps
}

// ResizeLanczos scales the frame to nw x nh with a separable Lanczos-3 filter
// and clamps the result to [0,1].
func (f *Frame) ResizeLanczos(nw, nh int) *Frame {
	if nw <= 0 || nh <= 0 {
		return NewFrame(max(nw, 1), max(nh, 1))
	}
	if nw == f.W && nh == f.H {
		return f.Clone()
	}
	xt := buildResampleTaps(f.W, nw)
	yt := buildResampleTaps(f.H, nh)
	tmp := make([]float32, nw*f.H*3)
	parallelRows(f.H, func(s, e int) {
		for y := s; y < e; y++ {
			srcRow := f.Data[y*f.W*3 : (y+1)*f.W*3]
			dstRow := tmp[y*nw*3 : (y+1)*nw*3]
			for x, row := range xt {
				var r, g, b float32
				for _, t := range row {
					si := t.idx * 3
					r += srcRow[si] * t.w
					g += srcRow[si+1] * t.w
					b += srcRow[si+2] * t.w
				}
				di := x * 3
				dstRow[di] = r
				dstRow[di+1] = g
				dstRow[di+2] = b
			}
		}
	})
	out := NewFrame(nw, nh)
	parallelRows(nh, func(s, e int) {
		for y := s; y < e; y++ {
			dstRow := out.Data[y*nw*3 : (y+1)*nw*3]
			for _, t := range yt[y] {
				srcRow := tmp[t.idx*nw*3 : (t.idx+1)*nw*3]
				w := t.w
				for i := range dstRow {
					dstRow[i] += srcRow[i] * w
				}
			}
			for i, v := range dstRow {
				if v < 0 {
					dstRow[i] = 0
				} else if v > 1 {
					dstRow[i] = 1
				}
			}
		}
	})
	return out
}
