package main

import "testing"

const (
	benchEnhanceW = 1920
	benchEnhanceH = 1080
)

func benchFrameFilled(w, h, seed int) *Frame {
	f := NewFrame(w, h)
	for i := range f.Data {
		f.Data[i] = float32((i*31+seed*97)%1024) / 1024
	}
	return f
}

// rheaBenchRunner builds the minimal Runner state needed by the enhancement
// CPU pipeline benchmark: Rhea input metadata and tile plan, no ORT session.
func rheaBenchRunner(fw, fh int, workers int) (*Runner, *enhancePlan) {
	m := ModelRegistry()["rhea"]
	overlap := m.BlockOverlapOrDefault()
	tw, th := chooseTile(m.TileHW, fw, fh, overlap, TilePenalty)
	plan := newEnhancePlan(fw, fh, tw, th, 4, overlap)
	inputs := []IOInfo{
		{Name: "lr_prev", Type: Float16, Dim: []int64{1, int64(th), int64(tw), 3}},
		{Name: "lr_curr", Type: Float16, Dim: []int64{1, int64(th), int64(tw), 3}},
		{Name: "lr_next", Type: Float16, Dim: []int64{1, int64(th), int64(tw), 3}},
		{Name: "params", Type: Float16, Dim: []int64{1, 6, 1, 1}},
		{Name: "hr_prev", Type: Float16, Dim: []int64{1, int64(th * 4), int64(tw * 4), 3}},
	}
	r := &Runner{
		cfg:        UpscaleConfig{Model: m, Scale: 4},
		inputs:     inputs,
		outputs:    []IOInfo{{Name: "out", Type: Float16}},
		tileW:      tw,
		tileH:      th,
		modelScale: 4,
		enhPlan:    plan,
		workers:    min(workers, len(plan.pos)),
		paramVec:   []float64{0.1, 0.5, 0.5, 0.5, 0.5, 0.5},
	}
	return r, plan
}

// benchEnhanceFrame measures the per-frame Go-side work of the enhancement
// pipeline for a 1920x1080 Rhea job: tile extraction and conversion, blending,
// normalization, keepColor and RGB24 output, plus the resize for 1x/2x.
func benchEnhanceFrame(b *testing.B, outW, outH int, keepColor bool) {
	r, plan := rheaBenchRunner(benchEnhanceW, benchEnhanceH, 2)
	window := []*Frame{
		benchFrameFilled(benchEnhanceW, benchEnhanceH, 1),
		benchFrameFilled(benchEnhanceW, benchEnhanceH, 2),
		benchFrameFilled(benchEnhanceW, benchEnhanceH, 3),
	}
	center := window[1]
	r.prevHR = benchFrameFilled(plan.outW, plan.outH, 4)
	pipe := newEnhancePipeline(r, outW, outH)
	outTile := make([]uint16, plan.tileW*plan.tileH*3)
	for i := range outTile {
		outTile[i] = f32tof16(float32((i*7+13)%1000) / 1000)
	}
	exec := func(inputs []enhanceInput, _ *Session) (tileOutput, error) {
		return tileOutput{rawView: rawView{f16: outTile}}, nil
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		raw, err := pipe.processFrame(window, exec)
		if err != nil {
			b.Fatal(err)
		}
		rgb := pipe.finishFrame(center, raw, keepColor)
		pipe.rgbPool.put(rgb)
		r.SetPrevOutput(raw)
	}
}

func BenchmarkEnhanceGlue4x1080p(b *testing.B) {
	benchEnhanceFrame(b, benchEnhanceW*4, benchEnhanceH*4, true)
}

func BenchmarkEnhanceGlue1x1080p(b *testing.B) {
	benchEnhanceFrame(b, benchEnhanceW, benchEnhanceH, true)
}

func BenchmarkEnhanceGlue4x1080pNoKeepColor(b *testing.B) {
	benchEnhanceFrame(b, benchEnhanceW*4, benchEnhanceH*4, false)
}
