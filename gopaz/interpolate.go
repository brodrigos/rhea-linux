package main

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sync"
	"time"
)

// InterpJob describes one interpolation or slowdown task.
type InterpJob struct {
	Input, Output   string
	Ffmpeg, Ffprobe string
	ModelDir        string
	Model           *Model
	Factor          int
	// RDT is the raw duplicate threshold; a negative value uses Sensitivity.
	RDT float64
	// Sensitivity is the Topaz 0-100 control, mapped to rdt as Sensitivity/500000.
	Sensitivity int
	// Instances is the number of concurrent sessions; 0 means auto.
	Instances int
	// Workers is the number of parallel workers; 0 means auto.
	Workers int
	// VramGB caps GPU memory per session in GB.
	VramGB float64
	// DeviceVRAMGB is the Aion tile budget in GB; 0 means auto.
	DeviceVRAMGB         float64
	GPU                  int
	Threads              int
	Overlap              int
	Provider             Provider
	VideoDevice          string
	Device               string
	StartFrame, EndFrame int
	Encode               EncodeOptions
	AudioMode            string
	AudioBitrate         int
	// Enhance, when set, runs an enhancement model (for example Rhea) on
	// every output frame in the same pass, before encoding. Width and Height
	// of that job define the final canvas; the frame keeps the input aspect
	// ratio and is centered in a black canvas when both are set.
	Enhance *UpscaleJob
}

const duplicateSensitivityScale = 500000

// duplicateThreshold maps the 0-100 sensitivity control to a changed-pixel ratio.
func duplicateThreshold(sensitivity int) float64 {
	if sensitivity <= 0 {
		return 0
	}
	return float64(sensitivity) / duplicateSensitivityScale
}

// av1SampleJob returns a copy of the job that renders one lossless AV1 search
// sample (same model, factor and frame rate, no audio) to out.
func (job InterpJob) av1SampleJob(out string, w av1SampleWindow) InterpJob {
	sample := job
	sample.Output = out
	sample.StartFrame, sample.EndFrame = w.Start, w.End
	sample.AudioMode = "none"
	sample.AudioBitrate = 0
	sample.Encode = av1SampleEncodeOptions(job.Encode, job.Ffmpeg)
	return sample
}

// RunInterpolate runs the interpolation pipeline.
func RunInterpolate(job InterpJob) error {
	startAll := time.Now()
	info, err := ProbeVideo(job.Ffprobe, job.Input)
	if err != nil {
		return err
	}
	fw, fh := info.Width, info.Height
	if fw <= 0 || fh <= 0 {
		return fmt.Errorf("cannot determine input resolution")
	}
	fr := ResolveFrameRange(job.StartFrame, job.EndFrame, info.Frames)
	rangeSpecified := job.StartFrame >= 0 || job.EndFrame >= 0
	total := max(info.Frames, 0)
	if rangeSpecified {
		if fr.Count > 0 {
			total = fr.Count
		} else if info.Frames > 0 {
			return fmt.Errorf("frame range is invalid or exceeds video length")
		} else if job.StartFrame >= 0 && job.EndFrame >= 0 {
			return fmt.Errorf("invalid frame range")
		}
	}
	if total <= 0 {
		return fmt.Errorf("cannot determine input frames because the container has no nb_frames; use --end")
	}
	n := job.Factor
	if n < 2 {
		return fmt.Errorf("slow motion factor must be at least 2")
	}
	Infof("Input %dx%d, %.3f fps, %d frames, %dx slow motion", fw, fh, info.FPS, total, n)
	if job.Encode.FPS > 0 {
		Infof("Output frame rate: %.3f fps", job.Encode.FPS)
	}
	if rangeSpecified {
		Infof("Frame range %d-%d, %d frames", fr.Start, fr.End, total)
	}
	audioStart, audioDuration := sourceAudioTrim(info, fr, total, rangeSpecified)
	if err := os.MkdirAll(filepath.Dir(job.Output), 0o755); err != nil {
		return fmt.Errorf("failed to create output folder: %w", err)
	}
	if encoderUsesAV1Search(job.Encode) {
		baseStart := 0
		if fr.Start >= 0 {
			baseStart = fr.Start
		}
		crf, err := searchAV1ForJob(job.Encode, job.Ffmpeg, fw, fh, baseStart, total, n, info.FPS, filepath.Dir(job.Output), func(w av1SampleWindow, out string) error {
			return RunInterpolate(job.av1SampleJob(out, w))
		})
		if err != nil {
			return err
		}
		job.Encode.AV1CRF = crf
	}

	cfg := UpscaleConfig{
		Model: job.Model, ModelDir: job.ModelDir, Scale: 1,
		FW: fw, FH: fh, Params: map[string]float64{}, Overlap: job.Overlap, Instances: job.Instances, VramGB: job.VramGB,
		DeviceVRAMGB: job.DeviceVRAMGB, GPU: job.GPU, Threads: job.Threads, Workers: job.Workers,
		Provider: job.Provider, Device: job.Device,
	}
	r, err := LoadRunner(cfg)
	if err != nil {
		return err
	}
	defer func() {
		if r != nil {
			r.Close()
		}
	}()
	plan := r.plan
	if plan == nil {
		return fmt.Errorf("failed to create interpolation plan")
	}
	subdiv := r.cfg.Model.OutFrames
	Infof("%s", interpBanner(plan, job.Model, len(r.pool), r.workers))

	if job.GPU != -1 {
		switch r.cfg.Provider {
		case ProviderCUDA:
			if err := probeInterp(r); err != nil {
				Warnf("CUDA probe failed (%v), falling back to CPU", err)
				r.Close()
				r = nil
				cfg.GPU = -1
				cfg.Instances = 1
				cfg.Workers = 1
				r, err = LoadRunner(cfg)
				if err != nil {
					return err
				}
				plan = r.plan
				subdiv = r.cfg.Model.OutFrames
				Infof("CPU mode using tile %dx%d, %d tiles/batch %d", plan.tw, plan.th, len(plan.pos), plan.batch)
			} else {
				r.ResetInferTiming()
			}
		case ProviderTensorRT:
			if err := warmupInterp(r); err != nil {
				return err
			}
			r.ResetInferTiming()
		}
	}

	var enh *Runner
	outW, outH, padW, padH := fw, fh, 0, 0
	if job.Enhance != nil {
		if job.Enhance.Model == nil || job.Enhance.Model.Kind != KindEnhance {
			return fmt.Errorf("the one-pass pipeline needs an enhancement model")
		}
		if outW, outH, padW, padH, err = combinedOutputSize(fw, fh, job.Enhance.Width, job.Enhance.Height); err != nil {
			return err
		}
		ecfg := job.Enhance.runnerConfig(fw, fh)
		ecfg.Provider = r.cfg.Provider
		ecfg.Device = r.cfg.Device
		ecfg.GPU = job.GPU
		ecfg.Threads = job.Threads
		ecfg.Workers = job.Workers
		enh, err = LoadRunner(ecfg)
		if err != nil {
			return err
		}
		defer func() {
			if enh != nil {
				enh.Close()
			}
		}()
		eth, etw := enh.TileSize()
		if padW > 0 && padH > 0 && (padW != outW || padH != outH) {
			Infof("Enhance model %s, tile %dx%d, frame %dx%d padded to %dx%d, workers %d", job.Enhance.Model.Display, etw, eth, outW, outH, padW, padH, enh.workers)
		} else {
			Infof("Enhance model %s, tile %dx%d, output %dx%d, workers %d", job.Enhance.Model.Display, etw, eth, outW, outH, enh.workers)
		}
		if job.GPU != -1 {
			switch enh.cfg.Provider {
			case ProviderCUDA:
				if err := probeEnhance(enh); err != nil {
					return fmt.Errorf("CUDA probe failed (%v)", err)
				}
			case ProviderTensorRT:
				if err := warmupEnhance(enh); err != nil {
					return err
				}
			}
		}
	}

	dec, err := NewVideoDecoder(job.Ffmpeg, DecoderOptions{
		Path: job.Input, Width: fw, Height: fh, FPS: info.FPS, StartTime: info.StartTime,
		StartFrame: fr.Start, EndFrame: fr.End, HWAccel: job.VideoDevice, VFR: info.VFR,
	})
	if err != nil {
		return err
	}
	defer dec.Close()
	reader := startFrameReader(dec, fw, fh, total)
	defer reader.Stop()

	outFPS := info.FPS
	if enh != nil {
		// The combined pipeline raises the output frame rate instead of
		// slowing the video down.
		outFPS = info.FPS * float64(n)
		if job.Encode.FPS > 0 {
			outFPS = job.Encode.FPS
		}
	}
	// The encoder writes the padded canvas when one is set.
	encW, encH := outW, outH
	if padW > 0 && padH > 0 {
		encW, encH = padW, padH
	}
	if err := ValidateEncoderSize(job.Encode.EncoderID, encW, encH); err != nil {
		return err
	}
	encOpt := job.Encode
	encOpt.Ffmpeg = job.Ffmpeg
	if enh != nil {
		// The output frames already carry the target frame rate.
		encOpt.FPS = 0
	}
	encArgs, err := BuildArgs(encOpt)
	if err != nil {
		return err
	}
	tmpVideo := TempVideoPath(job.Output)
	enc, err := NewVideoEncoder(job.Ffmpeg, tmpVideo, encW, encH, outFPS, encArgs)
	if err != nil {
		return err
	}

	cache := make(map[int]*Frame)
	nextRead, eofAt := 0, -1
	var lastF *Frame
	ensure := func(idx int) {
		if idx > total-1 {
			idx = total - 1
		}
		for nextRead <= idx {
			if eofAt >= 0 && nextRead >= eofAt {
				cache[nextRead] = lastF
				nextRead++
				continue
			}
			f, ok := reader.Next()
			if !ok {
				eofAt = nextRead
				cache[nextRead] = lastF
				nextRead++
				continue
			}
			cache[nextRead] = f
			lastF = f
			nextRead++
		}
	}
	frameAt := func(idx int) *Frame {
		if idx < 0 {
			idx = 0
		}
		ensure(idx)
		if f, ok := cache[idx]; ok && f != nil {
			return f
		}
		if lastF != nil {
			return lastF
		}
		return NewFrame(fw, fh)
	}

	rdt := job.RDT
	if rdt < 0 {
		rdt = duplicateThreshold(job.Sensitivity)
	}
	if rdt < 0 {
		rdt = 0
	}
	if rdt > 0 {
		Infof("Duplicate frame threshold rdt=%.6f", rdt)
	}
	workers := make([]*interpWorker, r.workers)
	for i := range workers {
		si := i % len(r.pool)
		var bot *Session
		if si < len(r.bottomPool) {
			bot = r.bottomPool[si]
		}
		workers[i] = newInterpWorker(r, r.pool[si], bot, plan)
	}
	outCount := (total-1)*n + 1
	frameIdx := 0
	writer := startFrameWriter(enc)
	var sink *enhanceSink
	if enh != nil {
		sink, err = newEnhanceSink(enh, outW, outH, writer, job.Enhance.KColor && job.Enhance.Model.KeepColor, padW, padH)
		if err != nil {
			writer.Close()
			enc.Close()
			os.Remove(tmpVideo)
			return err
		}
	}
	fail := func(err error) error {
		if sink != nil {
			sink.stop()
		}
		writer.Close()
		enc.Close()
		os.Remove(tmpVideo)
		return err
	}
	writeOrig := func(f *Frame) error {
		if sink != nil {
			if err := sink.push(f); err != nil {
				return err
			}
		} else {
			writer.Write(f)
		}
		frameIdx++
		return nil
	}
	dupFrames := 0
	if err := writeOrig(frameAt(0)); err != nil {
		return fail(err)
	}
	for u0 := 0; u0 < total-1; {
		u1 := u0 + 1
		if rdt > 0 {
			for u1 < total-1 && DuplicateRatio(frameAt(u1-1), frameAt(u1)) < rdt {
				u1++
			}
		}
		gap := u1 - u0
		if gap > 1 {
			dupFrames += gap - 1
		}
		window := []*Frame{frameAt(u0 - 1), frameAt(u0), frameAt(u1), frameAt(u1 + 1)}
		span := gap * n
		unique, order := plan.subFrames(span, subdiv)
		canvases, err := processInterpInterval(r, workers, window, unique, plan)
		if err != nil {
			return fail(err)
		}
		for _, oi := range order {
			if sink != nil {
				normalizeCanvasInv(canvases[oi], plan.inv)
				if err := sink.push(canvases[oi]); err != nil {
					return fail(err)
				}
			} else {
				writer.WriteNorm(canvases[oi], plan.inv)
			}
			frameIdx++
			if frameIdx%20 == 0 {
				Progress("Interpolating", frameIdx, outCount)
			}
		}
		if err := writeOrig(frameAt(u1)); err != nil {
			return fail(err)
		}
		for idx := range cache {
			if idx < u0 {
				delete(cache, idx)
			}
		}
		if frameIdx%20 == 0 {
			Progress("Interpolating", frameIdx, outCount)
		}
		u0 = u1
	}
	if sink != nil {
		if err := sink.flush(); err != nil {
			return fail(err)
		}
	}
	ProgressDone()
	if dec.Frames() == 0 {
		if sink != nil {
			sink.stop()
		}
		writer.Close()
		enc.Close()
		os.Remove(tmpVideo)
		return fmt.Errorf("decoder produced no frames; try another video engine or software decoding; ffmpeg: %s", dec.Stderr())
	}
	if err := writer.Close(); err != nil {
		enc.Close()
		if se := enc.Stderr(); se != "" {
			return fmt.Errorf("failed to write encoder: %w; ffmpeg: %s%s", err, se, encoderHint(se))
		}
		return err
	}
	if err := reader.Err(); err != nil {
		dec.Close()
		enc.Close()
		os.Remove(tmpVideo)
		if se := dec.Stderr(); se != "" {
			return fmt.Errorf("decode failed: %w; ffmpeg: %s", err, se)
		}
		return fmt.Errorf("decode failed: %w", err)
	}
	wall := time.Since(startAll).Seconds()
	Infof("Timing: total %.1fs, inference %.1fs (%.0f%%), other %.1fs", wall, float64(r.inferNanos)/1e9, float64(r.inferNanos)/1e9/wall*100, wall-float64(r.inferNanos)/1e9)
	if r.bottomNanos > 0 {
		Debugf("Inference detail: bottom %.1fs, main %.1fs, merge %.1fs", float64(r.bottomNanos)/1e9, float64(r.mainNanos)/1e9, float64(r.mergeNanos)/1e9)
	}
	if dupFrames > 0 {
		Infof("Replaced %d duplicate frames (rdt=%.6f)", dupFrames, rdt)
	}
	if err := enc.Close(); err != nil {
		os.Remove(tmpVideo)
		return fmt.Errorf("encoder finalization failed: %w", err)
	}
	audioSpeed := 1.0 / float64(n)
	if enh != nil {
		audioSpeed = 1
	}
	if err := MuxAudio(job.Ffmpeg, tmpVideo, job.Input, job.Output, job.AudioMode, job.AudioBitrate, audioSpeed, audioStart, audioDuration); err != nil {
		os.Remove(tmpVideo)
		return err
	}
	os.Remove(tmpVideo)
	reportFPS := outFPS
	reportFrames := frameIdx
	if job.Encode.FPS > 0 && outFPS > 0 {
		reportFPS = job.Encode.FPS
		reportFrames = int(math.Round(float64(frameIdx) / outFPS * job.Encode.FPS))
	}
	Successf("Done: %s (%d frames, %.3f fps)", job.Output, reportFrames, reportFPS)
	return nil
}

// interpBanner formats the tile and subframe summary of an interpolation run.
func interpBanner(plan *interpPlan, m *Model, sessions, workers int) string {
	step := "subframes per inference"
	if m.Timestep {
		step = "timestep steps"
	}
	return fmt.Sprintf("Using tile %dx%d, %d tiles/batch %d, model %s, %d %s, sessions %d, workers %d",
		plan.tw, plan.th, len(plan.pos), plan.batch, m.Display, m.OutFrames, step, sessions, workers)
}

// interpOutputElems returns the number of float elements in one inference
// output for the given tile count.
func interpOutputElems(m *Model, tiles, th, tw int) int {
	n := tiles * th * tw * 3
	if !m.Timestep {
		n *= m.OutFrames
	}
	return n
}

// hasNaNView reports whether an interpolation output view has a NaN value.
func hasNaNView(v rawView) bool {
	if v.f32 != nil {
		return hasNaN(v.f32)
	}
	return hasNaNF16(v.f16)
}

// probeInterp checks CUDA inference on a small input and rejects NaN output.
func probeInterp(r *Runner) error {
	plan := r.plan
	if plan == nil {
		return nil
	}
	tiles := plan.pos
	if r.cfg.Model.SingleFile != "" {
		plan = newInterpPlan(128, 128, 128, 128, plan.ramp, 1)
		tiles = plan.pos
	} else if len(tiles) > 1 {
		tiles = tiles[:1]
	}
	win := []*Frame{NewFrame(1, 1), NewFrame(1, 1), NewFrame(1, 1), NewFrame(1, 1)}
	var bot *Session
	if len(r.bottomPool) > 0 {
		bot = r.bottomPool[0]
	}
	w := newInterpWorker(r, r.pool[0], bot, plan)
	out, err := w.exec(win, tiles, 0.5)
	if err != nil {
		return err
	}
	defer out.Destroy()
	n := interpOutputElems(r.cfg.Model, len(tiles), plan.th, plan.tw)
	view, err := r.outputView(out, n)
	if err != nil {
		return err
	}
	if hasNaNView(view) {
		return fmt.Errorf("inference output contains NaN")
	}
	return nil
}

// warmupInterp runs one real tile through TensorRT to build its engine.
func warmupInterp(r *Runner) error {
	plan := r.plan
	if plan == nil || len(plan.pos) == 0 {
		return nil
	}
	nTiles := min(plan.batch, len(plan.pos))
	if nTiles < 1 {
		nTiles = len(plan.pos)
	}
	tiles := plan.pos[:nTiles]
	win := []*Frame{NewFrame(1, 1), NewFrame(1, 1), NewFrame(1, 1), NewFrame(1, 1)}
	var bot *Session
	if len(r.bottomPool) > 0 {
		bot = r.bottomPool[0]
	}
	w := newInterpWorker(r, r.pool[0], bot, plan)
	if r.trtCached {
		Infof("Warming up TensorRT engine for tile %dx%d", plan.tw, plan.th)
	} else {
		Infof("Warming up TensorRT engine for tile %dx%d; the first run may take several minutes", plan.tw, plan.th)
		Phase("compile")
		defer Phase("")
	}
	start := time.Now()
	out, err := w.exec(win, tiles, 0.5)
	if err != nil {
		return fmt.Errorf("TensorRT warmup failed: %w", err)
	}
	defer out.Destroy()
	n := interpOutputElems(r.cfg.Model, len(tiles), plan.th, plan.tw)
	view, err := r.outputView(out, n)
	if err != nil {
		return err
	}
	if hasNaNView(view) {
		return fmt.Errorf("TensorRT warmup output contains NaN")
	}
	Infof("TensorRT engine ready in %.1fs", time.Since(start).Seconds())
	return nil
}

// processInterpInterval runs the interpolation of one slowdown interval and
// returns the canvas of every needed subframe. A subframe model returns every
// subframe of the interval from one inference. A timestep model runs one
// inference per needed subframe k, with t=(k+1)/OutFrames, and returns that
// one frame.
func processInterpInterval(r *Runner, workers []*interpWorker, window []*Frame, unique []int, plan *interpPlan) ([]*Frame, error) {
	m := r.cfg.Model
	canvases := make([]*Frame, len(unique))
	for i := range canvases {
		canvases[i] = NewFrame(plan.fw, plan.fh)
	}
	if len(unique) == 0 || len(plan.pos) == 0 || len(workers) == 0 {
		return canvases, nil
	}
	batches := make([][]tilePos, 0, (len(plan.pos)+plan.batch-1)/plan.batch)
	for s := 0; s < len(plan.pos); s += plan.batch {
		batches = append(batches, plan.pos[s:min(s+plan.batch, len(plan.pos))])
	}
	type stepJob struct {
		ui    int // -1 for a subframe model: one inference covers every canvas
		tiles []tilePos
	}
	type mergeJob struct {
		out   *Tensor
		view  rawView
		tiles []tilePos
		ui    int
	}
	var jobs []stepJob
	if m.Timestep {
		for ui := range unique {
			for _, b := range batches {
				jobs = append(jobs, stepJob{ui: ui, tiles: b})
			}
		}
	} else {
		for _, b := range batches {
			jobs = append(jobs, stepJob{ui: -1, tiles: b})
		}
	}
	nw := min(len(workers), len(jobs))
	stepCh := make(chan stepJob)
	mergeCh := make(chan mergeJob, 1)
	var wg sync.WaitGroup
	var mergeWg sync.WaitGroup
	var errMu sync.Mutex
	var firstErr error
	setErr := func(err error) {
		errMu.Lock()
		if firstErr == nil {
			firstErr = err
		}
		errMu.Unlock()
	}
	stride := m.OutFrames * 3
	if m.Timestep {
		stride = 3
	}
	mergeWg.Go(func() {
		for job := range mergeCh {
			start := time.Now()
			if job.ui < 0 {
				var mg sync.WaitGroup
				for ui := range canvases {
					mg.Go(func() {
						mergeSubframe(canvases[ui], job.view, job.tiles, unique[ui], stride, plan)
					})
				}
				mg.Wait()
			} else {
				mergeSubframe(canvases[job.ui], job.view, job.tiles, 0, stride, plan)
			}
			r.addMerge(time.Since(start).Nanoseconds())
			job.out.Destroy()
		}
	})
	for i := range nw {
		w := workers[i]
		wg.Go(func() {
			for job := range stepCh {
				var out *Tensor
				var err error
				if m.Timestep {
					out, err = w.runTimestep(window, job.tiles, float32(unique[job.ui]+1)/float32(m.OutFrames))
				} else {
					out, err = w.run(window, job.tiles)
				}
				if err != nil {
					setErr(err)
					continue
				}
				view, err := r.outputView(out, interpOutputElems(m, len(job.tiles), plan.th, plan.tw))
				if err != nil {
					out.Destroy()
					setErr(err)
					continue
				}
				mergeCh <- mergeJob{out: out, view: view, tiles: job.tiles, ui: job.ui}
			}
		})
	}
	for _, j := range jobs {
		stepCh <- j
	}
	close(stepCh)
	wg.Wait()
	close(mergeCh)
	mergeWg.Wait()
	return canvases, firstErr
}
