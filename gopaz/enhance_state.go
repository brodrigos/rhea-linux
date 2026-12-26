package main

import (
	"sync"
	"unsafe"
)

// enhanceInput describes one model input tensor backed by CPU memory.
type enhanceInput struct {
	name     string
	dims     []int64
	elemType int
	ptr      unsafe.Pointer
	n        int
	ref      any
}

// tileOutput is the result of one enhancement tile inference. release must be
// called after the tile has been blended into the canvas.
type tileOutput struct {
	rawView
	release func()
}

// enhanceTileExecutor runs the model for one prepared tile. sess is the
// session assigned to the calling worker.
type enhanceTileExecutor func(inputs []enhanceInput, sess *Session) (tileOutput, error)

// tileScratch holds reusable buffers for one enhancement worker slot. Each
// slot is indexed by the input position in the runner's input list, so the
// same memory is reused for the same input on every tile.
type tileScratch struct {
	f16  [][]uint16
	f32  []*Frame
	vals [][]float32
	dims [][]int64
}

// f16Buffer returns the reusable fp16 buffer for slot with exactly n elements.
func (s *tileScratch) f16Buffer(slot, n int) []uint16 {
	for len(s.f16) <= slot {
		s.f16 = append(s.f16, nil)
	}
	if cap(s.f16[slot]) < n {
		s.f16[slot] = make([]uint16, n)
	}
	return s.f16[slot][:n]
}

// frameBuffer returns the reusable frame for slot with dimensions w x h.
func (s *tileScratch) frameBuffer(slot, w, h int) *Frame {
	for len(s.f32) <= slot {
		s.f32 = append(s.f32, nil)
	}
	f := s.f32[slot]
	if f == nil || f.W != w || f.H != h {
		f = NewFrame(w, h)
		s.f32[slot] = f
	}
	return f
}

// f32Buffer returns the reusable float32 buffer for a small value input slot.
func (s *tileScratch) f32Buffer(slot, n int) []float32 {
	for len(s.vals) <= slot {
		s.vals = append(s.vals, nil)
	}
	if cap(s.vals[slot]) < n {
		s.vals[slot] = make([]float32, n)
	}
	return s.vals[slot][:n]
}

// dimsFor returns a reusable tensor shape slice for slot filled with d.
func (s *tileScratch) dimsFor(slot int, d ...int64) []int64 {
	for len(s.dims) <= slot {
		s.dims = append(s.dims, nil)
	}
	if len(s.dims[slot]) != len(d) {
		s.dims[slot] = make([]int64, len(d))
	}
	copy(s.dims[slot], d)
	return s.dims[slot]
}

// rgbBufferPool recycles RGB24 output buffers between the main loop and the
// frame writer goroutine. The writer returns a buffer after ffmpeg has
// consumed it. get never blocks: it allocates when the pool is empty.
type rgbBufferPool struct {
	ch chan []byte
}

// newRGBBufferPool creates a pool that keeps up to n buffers.
func newRGBBufferPool(n int) *rgbBufferPool {
	return &rgbBufferPool{ch: make(chan []byte, n)}
}

// get returns a buffer of at least size bytes.
func (p *rgbBufferPool) get(size int) []byte {
	select {
	case b := <-p.ch:
		if cap(b) >= size {
			return b[:size]
		}
		return make([]byte, size)
	default:
		return make([]byte, size)
	}
}

// put returns a buffer to the pool, dropping it when the pool is full.
func (p *rgbBufferPool) put(b []byte) {
	if p == nil || cap(b) == 0 {
		return
	}
	select {
	case p.ch <- b[:cap(b)]:
	default:
	}
}

// enhancePipeline holds the reusable buffers and helpers of the per-frame CPU
// pipeline for one enhancement job.
type enhancePipeline struct {
	r          *Runner
	p          *enhancePlan
	outW, outH int
	rgbPool    *rgbBufferPool

	canvases [2]*Frame
	next     int

	workers []*tileScratch

	outFrame *Frame
	rs       *resampler

	// detail is the recover-original-detail blend weight in [0,1].
	detail    float64
	origFrame *Frame
	origRS    *resampler
}

// newEnhancePipeline creates the per-job pipeline state for an output size.
func newEnhancePipeline(r *Runner, outW, outH int) *enhancePipeline {
	var detail float64
	if r != nil && r.cfg.Model != nil {
		detail = recoverOriginalDetailWeight(r.cfg.Model, r.cfg.Params)
	}
	return &enhancePipeline{
		r: r, p: r.enhPlan, outW: outW, outH: outH,
		rgbPool: newRGBBufferPool(2), detail: detail,
	}
}

// recoverOriginalDetailWeight returns the 0..1 share of the original frame
// mixed into the enhanced output; 0 disables the blend.
func recoverOriginalDetailWeight(m *Model, params map[string]float64) float64 {
	if m == nil || !m.HasParam(RecoverOriginalDetailKey) {
		return 0
	}
	return clampFloat(params[RecoverOriginalDetailKey]/100.0, 0, 1)
}

// ensureWorkerScratch makes sure persistent scratch sets exist for nw workers.
// It must run on the frame loop goroutine before the workers start, so each
// worker only reads its own slot.
func (e *enhancePipeline) ensureWorkerScratch(nw int) {
	for len(e.workers) < nw {
		e.workers = append(e.workers, &tileScratch{})
	}
}

// nextCanvas returns the output canvas to fill for the next frame. Two
// canvases alternate because the previous frame output serves as hr_prev for
// the next frame: one canvas holds prevHR while the other is filled. The
// prevHR canvas is never returned, even if the caller skipped SetPrevOutput.
func (e *enhancePipeline) nextCanvas() *Frame {
	idx := e.next
	if e.canvases[idx] != nil && e.canvases[idx] == e.r.prevHR {
		idx ^= 1
	}
	f := e.canvases[idx]
	if f == nil || f.W != e.p.outW || f.H != e.p.outH {
		f = NewFrame(e.p.outW, e.p.outH)
		e.canvases[idx] = f
	}
	e.next = idx ^ 1
	zeroFrame(f)
	return f
}

// execTile runs the model for one prepared tile on sess using the job's
// output scale.
func (e *enhancePipeline) execTile(inputs []enhanceInput, sess *Session) (tileOutput, error) {
	return e.r.execEnhanceTileOn(sess, inputs, e.p.scale)
}

// processFrame runs the tile loop for one frame using exec for each tile and
// returns the normalized canvas.
func (e *enhancePipeline) processFrame(window []*Frame, exec enhanceTileExecutor) (*Frame, error) {
	r := e.r
	p := e.p
	canvas := e.nextCanvas()
	nw := min(r.workers, len(p.pos))
	if nw <= 0 {
		return canvas, nil
	}
	tasks := make(chan tilePos)
	var wg sync.WaitGroup
	var mergeMu sync.Mutex
	var errMu sync.Mutex
	var firstErr error
	setErr := func(err error) {
		errMu.Lock()
		if firstErr == nil {
			firstErr = err
		}
		errMu.Unlock()
	}
	e.ensureWorkerScratch(nw)
	for wi := range nw {
		wg.Go(func() {
			sc := e.workers[wi]
			sess := r.sessionForWorker(wi)
			for tp := range tasks {
				inputs, err := r.prepareEnhanceTile(window, tp.x, tp.y, tp.x*p.scale, tp.y*p.scale, p.scale, sc)
				if err != nil {
					setErr(err)
					continue
				}
				out, err := exec(inputs, sess)
				if err != nil {
					setErr(err)
					continue
				}
				mergeMu.Lock()
				blendTileOutput(canvas, out.rawView, p.tileW, p.tileH, p.weight, tp.x*p.scale, tp.y*p.scale)
				mergeMu.Unlock()
				if out.release != nil {
					out.release()
				}
			}
		})
	}
	for _, tp := range p.pos {
		tasks <- tp
	}
	close(tasks)
	wg.Wait()
	if firstErr != nil {
		return nil, firstErr
	}
	normalizeCanvasInv(canvas, p.inv)
	return canvas, nil
}

// finishFrame converts a processed frame into RGB24 output bytes, applying the
// optional Lanczos resize and keepColor correction in one pass. The returned
// bytes are handed to the frame writer, which returns the buffer to the pool.
func (e *enhancePipeline) finishFrame(center, rawFrame *Frame, keepColor bool) []byte {
	out := e.rgbPool.get(e.outW * e.outH * 3)
	frame := rawFrame
	if rawFrame.W != e.outW || rawFrame.H != e.outH {
		frame = e.resizeFrame(rawFrame)
	}
	if keepColor {
		LabToRGBInto(out, center, frame)
	} else {
		frame.ToRGB24Into(out)
	}
	if e.detail > 0 && center != nil {
		e.blendOriginal(out, center)
	}
	return out
}

// blendOriginal mixes the configured share of the upscaled input frame into
// the enhanced RGB24 output. The resampler and destination frame are reused
// across frames.
func (e *enhancePipeline) blendOriginal(out []byte, center *Frame) {
	if e.origFrame == nil || e.origFrame.W != e.outW || e.origFrame.H != e.outH {
		e.origFrame = NewFrame(e.outW, e.outH)
	}
	if e.origRS == nil || e.origRS.srcW != center.W || e.origRS.srcH != center.H || e.origRS.dstW != e.outW || e.origRS.dstH != e.outH {
		e.origRS = newResampler(center.W, center.H, e.outW, e.outH)
	}
	e.origRS.resizeInto(e.origFrame, center)
	blendOriginalDetailInto(out, e.origFrame, e.detail)
}

// blendOriginalDetailInto mixes weight of orig into the RGB24 bytes out:
// out = round((1-weight)*out + weight*orig). orig has the output size and
// values in [0,1]; weight is clamped to [0,1].
func blendOriginalDetailInto(out []byte, orig *Frame, weight float64) {
	if orig == nil || orig.W <= 0 || orig.H <= 0 || weight <= 0 {
		return
	}
	w := float32(weight)
	if w > 1 {
		w = 1
	}
	keep := 1 - w
	rowBytes := orig.W * 3
	parallelRows(orig.H, func(s, e int) {
		for y := s; y < e; y++ {
			base := y * rowBytes
			if base+rowBytes > len(out) {
				break
			}
			for x := 0; x < rowBytes; x++ {
				i := base + x
				v := keep*float32(out[i]) + w*float32(toByte(orig.Data[i]))
				out[i] = byte(v + 0.5)
			}
		}
	})
}

// resizeFrame scales rawFrame to the pipeline output size using cached taps
// and a reused destination frame.
func (e *enhancePipeline) resizeFrame(rawFrame *Frame) *Frame {
	if e.outFrame == nil || e.outFrame.W != e.outW || e.outFrame.H != e.outH {
		e.outFrame = NewFrame(e.outW, e.outH)
	}
	if e.rs == nil || e.rs.srcW != rawFrame.W || e.rs.srcH != rawFrame.H || e.rs.dstW != e.outW || e.rs.dstH != e.outH {
		e.rs = newResampler(rawFrame.W, rawFrame.H, e.outW, e.outH)
	}
	e.rs.resizeInto(e.outFrame, rawFrame)
	return e.outFrame
}

// blendTileOutput accumulates one model output tile into the canvas directly
// from the output view, without an intermediate float32 frame.
func blendTileOutput(canvas *Frame, view rawView, w, h int, weight []float32, ox, oy int) {
	if view.f32 != nil {
		addWeightedTileF32(canvas, view.f32, w, h, weight, ox, oy)
		return
	}
	addWeightedTileF16(canvas, view.f16, w, h, weight, ox, oy)
}

// rawViewToFrame converts a model output view into a new float32 frame.
func rawViewToFrame(view rawView, w, h int) *Frame {
	n := w * h * 3
	f := &Frame{W: w, H: h, Data: make([]float32, n)}
	if view.f32 != nil {
		copy(f.Data, view.f32)
		return f
	}
	parallelRows(n, func(s, e int) {
		for i := s; i < e; i++ {
			f.Data[i] = f16tof32(view.f16[i])
		}
	})
	return f
}
