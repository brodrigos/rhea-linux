package main

// enhancePlan describes the tiling, blend weights, and normalization map of an
// enhancement model.
type enhancePlan struct {
	fw, fh       int
	tw, th       int
	scale        int
	outW, outH   int
	tileW, tileH int
	ramp         int
	pos          []tilePos
	weight       []float32
	inv          []float32
}

// newEnhancePlan computes the tile grid and precomputed weights for an
// enhancement model.
func newEnhancePlan(fw, fh, tw, th, scale, overlap int) *enhancePlan {
	tileW, tileH := tw*scale, th*scale
	ramp := min(overlap*scale, tileW/4, tileH/4)
	p := &enhancePlan{
		fw: fw, fh: fh, tw: tw, th: th, scale: scale,
		outW: fw * scale, outH: fh * scale, tileW: tileW, tileH: tileH, ramp: ramp,
	}
	stepX := tw - overlap
	stepY := th - overlap
	if stepX <= 0 {
		stepX = tw
	}
	if stepY <= 0 {
		stepY = th
	}
	for y := 0; ; {
		for x := 0; ; {
			p.pos = append(p.pos, tilePos{x: x, y: y})
			if x+tw >= fw {
				break
			}
			x += stepX
		}
		if y+th >= fh {
			break
		}
		y += stepY
	}
	p.weight = make([]float32, tileW*tileH)
	for j := range tileH {
		for i := range tileW {
			p.weight[j*tileW+i] = rampWeight(i, j, tileW, tileH, ramp)
		}
	}
	p.inv = make([]float32, p.outW*p.outH)
	for _, tp := range p.pos {
		for j := range tileH {
			dy := tp.y*scale + j
			if dy >= p.outH {
				break
			}
			for i := range tileW {
				dx := tp.x*scale + i
				if dx >= p.outW {
					break
				}
				p.inv[dy*p.outW+dx] += p.weight[j*tileW+i]
			}
		}
	}
	for i, v := range p.inv {
		if v > 0 {
			p.inv[i] = 1 / v
		} else {
			p.inv[i] = 1
		}
	}
	return p
}

// addWeightedTile accumulates an output tile into the canvas with precomputed weights.
func addWeightedTile(canvas, tile *Frame, weight []float32, ox, oy int) {
	addWeightedTileF32(canvas, tile.Data, tile.W, tile.H, weight, ox, oy)
}

// addWeightedTileF32 accumulates a float32 tile into the canvas with
// precomputed weights.
func addWeightedTileF32(canvas *Frame, tile []float32, tileW, tileH int, weight []float32, ox, oy int) {
	x0 := max(0, -ox)
	x1 := min(tileW, canvas.W-ox)
	y0 := max(0, -oy)
	y1 := min(tileH, canvas.H-oy)
	if x0 >= x1 || y0 >= y1 {
		return
	}
	width := x1 - x0
	parallelRows(y1-y0, func(s, e int) {
		for jj := s; jj < e; jj++ {
			j := y0 + jj
			dy := oy + j
			wi := j*tileW + x0
			ti := (j*tileW + x0) * 3
			ci := (dy*canvas.W + ox + x0) * 3
			for k := 0; k < width; k++ {
				w := weight[wi+k]
				canvas.Data[ci] += tile[ti] * w
				canvas.Data[ci+1] += tile[ti+1] * w
				canvas.Data[ci+2] += tile[ti+2] * w
				ti += 3
				ci += 3
			}
		}
	})
}

// addWeightedTileF16 accumulates a float16 tile into the canvas, converting
// each value to float32 as it blends with the precomputed weights.
func addWeightedTileF16(canvas *Frame, tile []uint16, tileW, tileH int, weight []float32, ox, oy int) {
	x0 := max(0, -ox)
	x1 := min(tileW, canvas.W-ox)
	y0 := max(0, -oy)
	y1 := min(tileH, canvas.H-oy)
	if x0 >= x1 || y0 >= y1 {
		return
	}
	width := x1 - x0
	parallelRows(y1-y0, func(s, e int) {
		for jj := s; jj < e; jj++ {
			j := y0 + jj
			dy := oy + j
			wi := j*tileW + x0
			ti := (j*tileW + x0) * 3
			ci := (dy*canvas.W + ox + x0) * 3
			for k := 0; k < width; k++ {
				w := weight[wi+k]
				canvas.Data[ci] += f16tof32(tile[ti]) * w
				canvas.Data[ci+1] += f16tof32(tile[ti+1]) * w
				canvas.Data[ci+2] += f16tof32(tile[ti+2]) * w
				ti += 3
				ci += 3
			}
		}
	})
}

// normalizeCanvasInv normalizes the canvas with precomputed inverse weights.
func normalizeCanvasInv(canvas *Frame, inv []float32) {
	parallelRows(canvas.H, func(s, e int) {
		for p := s * canvas.W; p < e*canvas.W; p++ {
			w := inv[p]
			if w <= 0 {
				w = 1
			}
			i := p * 3
			canvas.Data[i] *= w
			canvas.Data[i+1] *= w
			canvas.Data[i+2] *= w
		}
	})
}
