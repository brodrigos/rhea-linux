package main

import (
	"bytes"
	"errors"
	"math"
	"slices"
	"sync"
	"testing"
)

func testFramePattern(w, h, seed int) *Frame {
	f := NewFrame(w, h)
	for i := range f.Data {
		f.Data[i] = float32((i*37+seed*101)%977) / 976
	}
	return f
}

// rheaTestRunner builds a Runner with Rhea-like inputs for the CPU pipeline
// tests. It needs no ORT runtime because only the CPU glue is exercised.
func rheaTestRunner(tw, th, scale int, f16 bool) *Runner {
	m := ModelRegistry()["rhea"]
	et := Float16
	if !f16 {
		et = Float
	}
	inputs := []IOInfo{
		{Name: "lr_prev", Type: et}, {Name: "lr_curr", Type: et}, {Name: "lr_next", Type: et},
		{Name: "params", Type: et}, {Name: "hr_prev", Type: et},
	}
	outputs := []IOInfo{{Name: "out", Type: et}}
	return &Runner{
		cfg:            UpscaleConfig{Model: m, Scale: scale},
		inputs:         inputs,
		outputs:        outputs,
		tileW:          tw,
		tileH:          th,
		modelScale:     scale,
		paramVec:       []float64{0.25, 0.5, 0.75, -0.5, 0.1, 0.9},
		sceneThreshold: DefaultSceneChangeThreshold,
	}
}

// referenceEnhanceInputs builds the model inputs for one tile with the original
// allocating helpers, independently of prepareEnhanceTile.
func referenceEnhanceInputs(r *Runner, window []*Frame, prevHR *Frame, x, y, ox, oy, scale int) []enhanceInput {
	center := r.cfg.Model.CenterIdx
	tileAt := func(i int) *Frame {
		if i < 0 {
			i = 0
		}
		if i >= len(window) {
			i = len(window) - 1
		}
		return window[i]
	}
	inputs := make([]enhanceInput, 0, 6)
	addFrame := func(name string, f *Frame) {
		dims := []int64{1, int64(f.H), int64(f.W), 3}
		if r.inputType(name) == Float16 {
			h := f32SliceToF16(f.Data)
			inputs = append(inputs, enhanceInput{name: name, dims: dims, elemType: Float16, ptr: ptrOfU16(h), n: len(h), ref: h})
			return
		}
		inputs = append(inputs, enhanceInput{name: name, dims: dims, elemType: Float, ptr: ptrOf(f.Data), n: len(f.Data), ref: f})
	}
	addTile := func(name string, f *Frame) {
		addFrame(name, f.ExtractTile(x, y, r.tileW, r.tileH))
	}
	addValues := func(name string, vals []float32, dims []int64) {
		if r.inputType(name) == Float16 {
			h := f32SliceToF16(vals)
			inputs = append(inputs, enhanceInput{name: name, dims: dims, elemType: Float16, ptr: ptrOfU16(h), n: len(h), ref: h})
			return
		}
		inputs = append(inputs, enhanceInput{name: name, dims: dims, elemType: Float, ptr: ptrOf(vals), n: len(vals), ref: vals})
	}
	addTile("lr_prev", tileAt(center-1))
	addTile("lr_curr", tileAt(center))
	addTile("lr_next", tileAt(center+1))
	params := make([]float32, len(r.paramVec))
	for i, v := range r.paramVec {
		params[i] = float32(v)
	}
	addValues("params", params, []int64{1, int64(len(params)), 1, 1})
	if prevHR == nil {
		addFrame("hr_prev", NewFrame(r.tileW*scale, r.tileH*scale))
	} else {
		addFrame("hr_prev", prevHR.ExtractTile(ox, oy, r.tileW*scale, r.tileH*scale))
	}
	if r.HasInput("scene_change_threshold") {
		addValues("scene_change_threshold", []float32{float32(r.sceneThreshold)}, []int64{1, 1, 1, 1})
	}
	return inputs
}

func compareEnhanceInputs(t *testing.T, got, want []enhanceInput) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("inputs = %d, want %d", len(got), len(want))
	}
	for i := range want {
		if got[i].name != want[i].name || got[i].elemType != want[i].elemType || got[i].n != want[i].n || !slices.Equal(got[i].dims, want[i].dims) {
			t.Fatalf("input %d = %s %v type %d n %d, want %s %v type %d n %d",
				i, got[i].name, got[i].dims, got[i].elemType, got[i].n,
				want[i].name, want[i].dims, want[i].elemType, want[i].n)
		}
		if got[i].elemType == Float16 {
			g := unsafeSliceU16(got[i].ptr, got[i].n)
			w := unsafeSliceU16(want[i].ptr, want[i].n)
			if !slices.Equal(g, w) {
				t.Fatalf("input %s fp16 values differ", got[i].name)
			}
			continue
		}
		g := unsafeSlice32(got[i].ptr, got[i].n)
		w := unsafeSlice32(want[i].ptr, want[i].n)
		for k := range w {
			if math.Float32bits(g[k]) != math.Float32bits(w[k]) {
				t.Fatalf("input %s value %d = %v, want %v", got[i].name, k, g[k], w[k])
			}
		}
	}
}

func TestPrepareEnhanceTileMatchesReference(t *testing.T) {
	const fw, fh, tw, th, scale = 37, 29, 20, 16, 4
	tiles := [][2]int{{0, 0}, {17, 13}, {-5, -3}, {30, 22}}
	for _, f16 := range []bool{true, false} {
		r := rheaTestRunner(tw, th, scale, f16)
		r.prevHR = testFramePattern(fw*scale, fh*scale, 9)
		window := []*Frame{testFramePattern(fw, fh, 1), testFramePattern(fw, fh, 2), testFramePattern(fw, fh, 3)}
		sc := &tileScratch{}
		for _, tp := range tiles {
			x, y := tp[0], tp[1]
			ox, oy := x*scale, y*scale
			got, err := r.prepareEnhanceTile(window, x, y, ox, oy, scale, sc)
			if err != nil {
				t.Fatalf("f16=%v tile %v: %v", f16, tp, err)
			}
			want := referenceEnhanceInputs(r, window, r.prevHR, x, y, ox, oy, scale)
			compareEnhanceInputs(t, got, want)
		}
		// Reusing the same scratch for a different frame set must not leak data.
		other := []*Frame{testFramePattern(fw, fh, 4), testFramePattern(fw, fh, 5), testFramePattern(fw, fh, 6)}
		got, err := r.prepareEnhanceTile(other, 3, 2, 3*scale, 2*scale, scale, sc)
		if err != nil {
			t.Fatalf("f16=%v second window: %v", f16, err)
		}
		want := referenceEnhanceInputs(r, other, r.prevHR, 3, 2, 3*scale, 2*scale, scale)
		compareEnhanceInputs(t, got, want)
		// A nil prevHR must produce a zero hr_prev tile.
		r.prevHR = nil
		got, err = r.prepareEnhanceTile(window, 0, 0, 0, 0, scale, sc)
		if err != nil {
			t.Fatalf("f16=%v nil prev: %v", f16, err)
		}
		want = referenceEnhanceInputs(r, window, nil, 0, 0, 0, 0, scale)
		compareEnhanceInputs(t, got, want)
	}
}

func TestBlendTileOutputMatchesReference(t *testing.T) {
	const cw, ch, tw, th = 35, 23, 12, 9
	canvas := testFramePattern(cw, ch, 7)
	weight := make([]float32, tw*th)
	for i := range weight {
		weight[i] = float32(i%11+1) / 12
	}
	f32 := make([]float32, tw*th*3)
	f16 := make([]uint16, tw*th*3)
	for i := range f32 {
		f32[i] = float32(i%53-10) / 17 // includes negative and > 1 values
		f16[i] = f32tof16(f32[i])
	}
	for _, off := range [][2]int{{2, 3}, {-4, 5}, {30, 20}} {
		ox, oy := off[0], off[1]
		for _, useF16 := range []bool{false, true} {
			got := canvas.Clone()
			want := canvas.Clone()
			var view rawView
			if useF16 {
				view = rawView{f16: f16}
			} else {
				view = rawView{f32: f32}
			}
			refView := rawView{f16: append([]uint16(nil), f16...), f32: append([]float32(nil), f32...)}
			if useF16 {
				refView.f32 = nil
			} else {
				refView.f16 = nil
			}
			blendTileOutput(got, view, tw, th, weight, ox, oy)
			addWeightedTile(want, rawViewToFrame(refView, tw, th), weight, ox, oy)
			for i := range want.Data {
				if math.Float32bits(got.Data[i]) != math.Float32bits(want.Data[i]) {
					t.Fatalf("offset %v f16=%v value %d = %v, want %v", off, useF16, i, got.Data[i], want.Data[i])
				}
			}
		}
	}
}

// TestBlendOriginalDetailInto checks the recover-original-detail byte blend.
func TestBlendOriginalDetailInto(t *testing.T) {
	orig := NewFrame(1, 1)
	orig.Data[0], orig.Data[1], orig.Data[2] = 0, 1, 128.0/255.0
	out := []byte{100, 0, 200}
	blendOriginalDetailInto(out, orig, 0.2)
	if want := []byte{80, 51, 186}; !bytes.Equal(out, want) {
		t.Fatalf("blend 0.2 = %v, want %v", out, want)
	}
	out = []byte{10, 20, 30}
	blendOriginalDetailInto(out, orig, 0)
	if want := []byte{10, 20, 30}; !bytes.Equal(out, want) {
		t.Fatalf("blend 0 = %v, want %v", out, want)
	}
	blendOriginalDetailInto(out, orig, 1)
	if want := []byte{0, 255, 128}; !bytes.Equal(out, want) {
		t.Fatalf("blend 1 = %v, want %v", out, want)
	}
	blendOriginalDetailInto(out, orig, 2)
	if want := []byte{0, 255, 128}; !bytes.Equal(out, want) {
		t.Fatalf("blend >1 = %v, want %v", out, want)
	}
}

// TestFinishFrameRecoverOriginalDetail checks that the pipeline mixes the
// input frame into the enhanced output only when the Rhea control is set.
func TestFinishFrameRecoverOriginalDetail(t *testing.T) {
	const w, h = 16, 12
	center := testFramePattern(w, h, 3)
	raw := testFramePattern(w, h, 7)
	levels := map[float64]float64{0: 0, 20: 0.2, 100: 1}
	for percent, weight := range levels {
		r := rheaTestRunner(w, h, 1, true)
		r.enhPlan = newEnhancePlan(w, h, w, h, 1, 0)
		if percent > 0 {
			r.cfg.Params = map[string]float64{RecoverOriginalDetailKey: percent}
		}
		pipe := newEnhancePipeline(r, w, h)
		if pipe.detail != weight {
			t.Fatalf("%v%%: detail weight = %v, want %v", percent, pipe.detail, weight)
		}
		got := pipe.finishFrame(center, raw, false)
		want := append([]byte(nil), raw.ToRGB24()...)
		if weight > 0 {
			blendOriginalDetailInto(want, center, weight)
		}
		if !bytes.Equal(got, want) {
			t.Fatalf("%v%%: output bytes differ from expected blend", percent)
		}
	}
	if got := recoverOriginalDetailWeight(ModelRegistry()["proteus"], map[string]float64{RecoverOriginalDetailKey: 20}); got != 0 {
		t.Fatalf("proteus weight = %v, want 0", got)
	}
}

// TestEnhancePipelineMultiWorker checks that two workers produce the same
// output as one worker when tiles do not overlap, covering concurrent scratch
// use and the pipeline under the race detector.
func TestEnhancePipelineMultiWorker(t *testing.T) {
	const fw, fh, tw, th, scale = 32, 24, 16, 12, 4
	plan := newEnhancePlan(fw, fh, tw, th, scale, 0)
	if len(plan.pos) < 2 {
		t.Fatalf("plan has %d tiles, want at least 2", len(plan.pos))
	}
	window := []*Frame{testFramePattern(fw, fh, 21), testFramePattern(fw, fh, 22), testFramePattern(fw, fh, 23)}
	initialPrev := testFramePattern(plan.outW, plan.outH, 24)
	exec := fakeEnhanceExecutor(tw, th, scale)
	run := func(workers int) (*Frame, []byte) {
		r := rheaTestRunner(tw, th, scale, true)
		r.enhPlan = plan
		r.workers = workers
		r.prevHR = initialPrev
		pipe := newEnhancePipeline(r, plan.outW, plan.outH)
		raw, err := pipe.processFrame(window, exec)
		if err != nil {
			t.Fatal(err)
		}
		rgb := pipe.finishFrame(window[1], raw, false)
		return raw.Clone(), append([]byte(nil), rgb...)
	}
	refRaw, refRGB := run(1)
	gotRaw, gotRGB := run(2)
	for i := range refRaw.Data {
		if math.Float32bits(gotRaw.Data[i]) != math.Float32bits(refRaw.Data[i]) {
			t.Fatalf("multi-worker canvas value %d = %v, want %v", i, gotRaw.Data[i], refRaw.Data[i])
		}
	}
	if !bytes.Equal(gotRGB, refRGB) {
		t.Fatal("multi-worker RGB output differs from single worker")
	}
}

// TestSessionForWorker checks the worker-to-session mapping: one session per
// worker when the pool has one session per worker, shared sessions otherwise.
func TestSessionForWorker(t *testing.T) {
	r := &Runner{sess: &Session{ptr: 1}, pool: []*Session{{ptr: 1}, {ptr: 2}}}
	if got := r.sessionForWorker(0); got != r.pool[0] {
		t.Fatalf("worker 0 got session %p, want pool[0]", got)
	}
	if got := r.sessionForWorker(1); got != r.pool[1] {
		t.Fatalf("worker 1 got session %p, want pool[1]", got)
	}
	if got := r.sessionForWorker(2); got != r.pool[0] {
		t.Fatalf("worker 2 got session %p, want pool[0]", got)
	}
	shared := &Runner{sess: &Session{ptr: 3}}
	if got := shared.sessionForWorker(1); got != shared.sess {
		t.Fatalf("worker without a pool got session %p, want the main session", got)
	}
}

// TestEnhancePipelinePoolPerWorker checks that two workers run on two
// distinct sessions from the pool and never on the same session at once.
func TestEnhancePipelinePoolPerWorker(t *testing.T) {
	const fw, fh, tw, th, scale = 32, 24, 16, 12, 4
	plan := newEnhancePlan(fw, fh, tw, th, scale, 0)
	if len(plan.pos) < 2 {
		t.Fatalf("plan has %d tiles, want at least 2", len(plan.pos))
	}
	window := []*Frame{testFramePattern(fw, fh, 31), testFramePattern(fw, fh, 32)}
	r := rheaTestRunner(tw, th, scale, true)
	r.pool = []*Session{{ptr: 1}, {ptr: 2}}
	r.sess = r.pool[0]
	r.enhPlan = plan
	r.workers = 2
	pipe := newEnhancePipeline(r, plan.outW, plan.outH)
	base := fakeEnhanceExecutor(tw, th, scale)
	var mu sync.Mutex
	active := map[*Session]bool{}
	used := map[*Session]int{}
	exec := func(inputs []enhanceInput, sess *Session) (tileOutput, error) {
		mu.Lock()
		if active[sess] {
			mu.Unlock()
			return tileOutput{}, errors.New("session used by two workers at once")
		}
		active[sess] = true
		used[sess]++
		mu.Unlock()
		out, err := base(inputs, sess)
		mu.Lock()
		active[sess] = false
		mu.Unlock()
		return out, err
	}
	if _, err := pipe.processFrame(window, exec); err != nil {
		t.Fatal(err)
	}
	if used[r.pool[0]] == 0 || used[r.pool[1]] == 0 {
		t.Fatalf("workers did not use both sessions: %v", used)
	}
}

// fakeEnhanceExecutor produces a deterministic fp16 output tile derived from
// every input bit, so a mismatch in extracted or converted inputs changes the
// output.
func fakeEnhanceExecutor(tw, th, scale int) enhanceTileExecutor {
	return func(inputs []enhanceInput, _ *Session) (tileOutput, error) {
		var acc uint32 = 2166136261
		for _, in := range inputs {
			if in.elemType == Float16 {
				for _, v := range unsafeSliceU16(in.ptr, in.n) {
					acc = acc*1664525 + 1013904223 + uint32(v)
				}
				continue
			}
			for _, v := range unsafeSlice32(in.ptr, in.n) {
				acc = acc*1664525 + 1013904223 + math.Float32bits(v)
			}
		}
		out := make([]uint16, tw*scale*th*scale*3)
		for i := range out {
			acc = acc*1664525 + 1013904223
			out[i] = f32tof16(float32(acc>>16&0x3ff) / 1024)
		}
		return tileOutput{rawView: rawView{f16: out}}, nil
	}
}

// TestEnhancePipelineMatchesReference compares the pipeline output against a
// reference implementation built from the original allocating helpers.
func TestEnhancePipelineMatchesReference(t *testing.T) {
	const fw, fh, tw, th, overlap, scale = 24, 16, 16, 12, 4, 4
	plan := newEnhancePlan(fw, fh, tw, th, scale, overlap)
	for _, f16 := range []bool{true, false} {
		for _, keepColor := range []bool{true, false} {
			for _, resize := range []bool{false, true} {
				name := "f32"
				if f16 {
					name = "f16"
				}
				if keepColor {
					name += "-kcolor"
				}
				if resize {
					name += "-resize"
				}
				t.Run(name, func(t *testing.T) {
					outW, outH := plan.outW, plan.outH
					if resize {
						outW, outH = plan.outW/2, plan.outH/2
					}
					src := []*Frame{
						testFramePattern(fw, fh, 11), testFramePattern(fw, fh, 12),
						testFramePattern(fw, fh, 13), testFramePattern(fw, fh, 14),
					}
					initialPrev := testFramePattern(plan.outW, plan.outH, 15)
					exec := fakeEnhanceExecutor(tw, th, scale)
					frames := [][]*Frame{
						{src[0], src[1], src[2]},
						{src[1], src[2], src[3]},
					}

					// Pipeline.
					r := rheaTestRunner(tw, th, scale, f16)
					r.enhPlan = plan
					r.workers = 1
					r.prevHR = initialPrev
					pipe := newEnhancePipeline(r, outW, outH)
					var pipeRaws []*Frame
					var pipeRGB [][]byte
					for _, window := range frames {
						raw, err := pipe.processFrame(window, exec)
						if err != nil {
							t.Fatal(err)
						}
						rgb := pipe.finishFrame(window[1], raw, keepColor)
						pipeRaws = append(pipeRaws, raw.Clone())
						pipeRGB = append(pipeRGB, append([]byte(nil), rgb...))
						r.SetPrevOutput(raw)
					}

					// Reference with the original helpers, one worker, tile order.
					refPrev := initialPrev
					for fi, window := range frames {
						canvas := NewFrame(plan.outW, plan.outH)
						for _, tp := range plan.pos {
							inputs := referenceEnhanceInputs(r, window, refPrev, tp.x, tp.y, tp.x*scale, tp.y*scale, scale)
							out, err := exec(inputs, r.sess)
							if err != nil {
								t.Fatal(err)
							}
							tile := rawViewToFrame(out.rawView, plan.tileW, plan.tileH)
							addWeightedTile(canvas, tile, plan.weight, tp.x*scale, tp.y*scale)
						}
						normalizeCanvasInv(canvas, plan.inv)
						out := canvas
						if canvas.W != outW || canvas.H != outH {
							out = canvas.ResizeLanczos(outW, outH)
						}
						if keepColor {
							if out == canvas {
								out = canvas.Clone()
							}
							ColorTransferLab(window[1], out)
						}
						refRGB := out.ToRGB24()
						for i := range canvas.Data {
							if math.Float32bits(pipeRaws[fi].Data[i]) != math.Float32bits(canvas.Data[i]) {
								t.Fatalf("frame %d raw value %d = %v, want %v", fi, i, pipeRaws[fi].Data[i], canvas.Data[i])
							}
						}
						if !bytes.Equal(pipeRGB[fi], refRGB) {
							t.Fatalf("frame %d RGB output differs from reference", fi)
						}
						refPrev = canvas
					}
				})
			}
		}
	}
}
