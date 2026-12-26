package main

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unsafe"
)

// DefaultSceneChangeThreshold is the scene change threshold that Topaz passes to the model.
const DefaultSceneChangeThreshold = 6.5

// UpscaleConfig is the full configuration for upscaling and restoration.
type UpscaleConfig struct {
	Model *Model
	// ModelDir is the directory containing the .tz files.
	ModelDir string
	// Scale is the upscale factor: 1, 2, or 4.
	Scale int
	// FW and FH are the input frame dimensions.
	FW, FH int
	// Params holds GUI-space parameter values in the range -100..100.
	Params map[string]float64
	// Overlap is the block overlap in input space; 0 uses the model default.
	Overlap int
	// SceneThreshold is the scene change threshold; 0 uses the default 6.5.
	SceneThreshold float64
	// Auto enables per-frame parameter estimation with the prap model.
	Auto bool
	// GPU is -2 for auto, -1 for CPU, or a device index.
	GPU     int
	Threads int
	// Instances is the number of interpolation sessions; 0 means auto, which is
	// one shared session.
	Instances int
	// Workers is the number of parallel workers; 0 means auto.
	Workers int
	// VramGB caps GPU memory per session in GB; 0 means auto.
	VramGB float64
	// DeviceVRAMGB is the Aion tile budget in GB; 0 uses the default cap.
	DeviceVRAMGB float64
	Provider     Provider
	Device       string
}

// Runner holds a loaded model session and its tile plan.
type Runner struct {
	cfg            UpscaleConfig
	sess           *Session
	inputs         []IOInfo
	outputs        []IOInfo
	tileH, tileW   int
	paramVec       []float64
	autoSess       *Session
	sceneThreshold float64
	overlap        int
	// prevHR is the previous frame output at the model's native resolution.
	prevHR *Frame
	// modelScale is the scale factor of the loaded model weights.
	modelScale int
	// pool holds concurrent sessions. sess is pool[0]; interpolation pairs each
	// instance with bottomPool[i].
	pool          []*Session
	bottomPool    []*Session
	plan          *interpPlan
	enhPlan       *enhancePlan
	bottomOutType int
	// inferNanos accumulates inference time in nanoseconds for diagnostics.
	inferNanos int64
	// bottomNanos and mainNanos split interpolation inference time.
	bottomNanos int64
	mainNanos   int64
	mergeNanos  int64
	workers     int
	// trtCached reports whether TensorRT engine cache files exist for this model.
	trtCached bool
}

// outputName returns the tensor name of the model's first output.
func (r *Runner) outputName() string {
	if len(r.outputs) > 0 {
		return r.outputs[0].Name
	}
	return "out"
}

// SetPrevOutput stores the current frame output for the next frame's hr_prev.
func (r *Runner) SetPrevOutput(f *Frame) { r.prevHR = f }

// ResetTemporal initializes the temporal state from a bilinear upscale of the current frame.
func (r *Runner) ResetTemporal(base *Frame) {
	r.prevHR = base
}

// HasInput reports whether the model declares the named input.
func (r *Runner) HasInput(name string) bool {
	for _, in := range r.inputs {
		if in.Name == name {
			return true
		}
	}
	return false
}

// Overlap returns the block overlap in use.
func (r *Runner) Overlap() int { return r.overlap }

// BatchLimit returns the maximum tile batch size for an interpolation model.
// A fixed batch of 1 on the first input caps the batch at one tile.
func (r *Runner) BatchLimit() int {
	if len(r.inputs) > 0 && len(r.inputs[0].Dim) > 0 && r.inputs[0].Dim[0] == 1 {
		return 1
	}
	return 4
}

// LoadRunner unpacks and loads the model, then reads its IO metadata. When the
// provider is auto and it resolved to TensorRT but the TensorRT session fails,
// it retries once with CUDA.
func LoadRunner(cfg UpscaleConfig) (*Runner, error) {
	r, err := loadRunner(cfg, "")
	if err == nil || cfg.GPU == -1 {
		return r, err
	}
	switch strings.ToLower(strings.TrimSpace(string(cfg.Provider))) {
	case "", "auto":
		if autoProvider() == ProviderTensorRT {
			Warnf("TensorRT failed (%v); falling back to CUDA", err)
			cuda, cudaErr := loadRunner(cfg, ProviderCUDA)
			if cudaErr == nil {
				return cuda, nil
			}
			return nil, fmt.Errorf("tensorrt: %v; cuda fallback: %w", err, cudaErr)
		}
	}
	return nil, err
}

// loadRunner creates the sessions with the resolved or forced provider.
func loadRunner(cfg UpscaleConfig, forced Provider) (*Runner, error) {
	m := cfg.Model
	nativeScale := m.NativeScaleFor(cfg.Scale)
	provider := forced
	var err error
	if provider == "" {
		provider, err = normalizeProvider(string(cfg.Provider))
		if err != nil {
			return nil, err
		}
	}
	if cfg.GPU == -1 {
		provider = ProviderCPU
	}
	cfg.Provider = provider
	device := strings.TrimSpace(cfg.Device)
	if provider == ProviderOpenVINO {
		device, err = openVINODevice(device)
		if err != nil {
			return nil, err
		}
		if strings.EqualFold(device, "NPU") && m.NPUUnsupported {
			return nil, fmt.Errorf("Aion is not supported on the OpenVINO NPU; use GPU.0 instead")
		}
	}
	cfg.Device = device
	gpuID := cfg.GPU
	if device != "" && (providerNeedsCUDA(provider) || provider == ProviderDML) {
		gpuID, err = deviceIndex(device)
		if err != nil {
			return nil, err
		}
	}
	nWorkers := cfg.Workers
	if providerSingleThreaded(provider) && !providerSessionPerWorker(provider, m.Kind) {
		nWorkers = 1
	} else if nWorkers <= 0 {
		nWorkers = providerDefaultWorkers(provider, m.Kind, device)
		if nWorkers <= 0 {
			freeGB := 0.0
			if gpuID != -1 {
				freeGB = detectFreeVRAMGB(gpuID)
			}
			nWorkers = autoWorkerCount(m.Kind, freeGB)
			if nWorkers == 1 && freeGB > 0 {
				Warnf("Only %.1f GB VRAM free on GPU %d; using 1 worker. Close other GPU applications for full speed.", freeGB, gpuID)
			}
		}
	}
	if nWorkers < 1 {
		nWorkers = 1
	}
	if nWorkers > 8 {
		nWorkers = 8
	}
	if providerSessionPerWorker(provider, m.Kind) && nWorkers > 3 {
		// Each TensorRT enhancement worker needs its own session and engine.
		Warnf("TensorRT enhancement uses one session per worker; limiting workers to 3")
		nWorkers = 3
	}
	nInst := cfg.Instances
	if nInst <= 0 {
		nInst = 1
	}
	if m.Kind == KindEnhance || providerSingleThreaded(provider) {
		nInst = 1
	}
	if nInst < 1 {
		nInst = 1
	}
	if nInst > 3 {
		nInst = 3
	}
	if providerSessionPerWorker(provider, m.Kind) {
		// TensorRT sessions cannot be shared: one session per worker.
		nInst = nWorkers
	}
	overlap := cfg.Overlap
	if overlap <= 0 {
		overlap = m.BlockOverlapOrDefault()
	}
	candidates := m.Tiles(nativeScale)
	var tw, th int
	if m.SingleFile != "" {
		tw, th = chooseAionTile(cfg.FW, cfg.FH, overlap, cfg.DeviceVRAMGB)
	} else {
		if provider == ProviderOpenVINO && strings.EqualFold(device, "NPU") {
			capped := npuTiles(candidates)
			if len(capped) == 0 {
				return nil, fmt.Errorf("model %s has no tile size supported by the OpenVINO NPU", m.Key)
			}
			if len(capped) < len(candidates) {
				Infof("NPU limits tile size to 576x672 for the VPUX compiler")
				candidates = capped
			}
		}
		tw, th = chooseTile(candidates, cfg.FW, cfg.FH, overlap, TilePenalty)
	}
	modelPath, err := m.TZPath(cfg.ModelDir, tw, th, nativeScale)
	if err != nil {
		return nil, err
	}
	raw, err := readModel(modelPath)
	if err != nil {
		return nil, err
	}
	if patched, changed, perr := PatchReduceMeanFp32(raw); perr == nil && changed {
		Debugf("inserted fp32 accumulation patch for fp16 ReduceMean")
		raw = patched
	}
	if m.Kind == KindEnhance && providerNeedsCUDA(provider) {
		if patched, changed, perr := PatchGridSampleFp32(raw); perr == nil && changed {
			Debugf("moved fp16 GridSample to fp32 so the CUDA provider can run it")
			raw = patched
		}
	}
	if m.Kind == KindInterp {
		if patched, changed, perr := PatchOutputFp16(raw); perr == nil && changed {
			Debugf("converted model output to fp16")
			raw = patched
		}
	}

	var bottomData []byte
	var bottomPath string
	if bp, _ := m.BottomTZPath(cfg.ModelDir); bp != "" {
		bottomPath = bp
		bottomData, err = readModel(bp)
		if err != nil {
			return nil, fmt.Errorf("failed to prepare bottom model: %w", err)
		}
		if patched, changed, perr := PatchReduceMeanFp32(bottomData); perr == nil && changed {
			bottomData = patched
		}
	}

	if err := initORT(provider); err != nil {
		return nil, err
	}

	so := DefaultSessionOptions()
	so.Provider = provider
	so.Device = device
	so.CUDA = providerNeedsCUDA(provider)
	if providerNeedsCUDA(provider) {
		if err := applyCUDNNAlgoFromEnv(&so); err != nil {
			return nil, err
		}
		so.ProviderOpts = map[string]string{"prefer_nhwc": "1"}
		if m.Kind == KindInterp {
			so.ProviderOpts["use_tf32"] = "1"
		}
	}
	if provider == ProviderTensorRT {
		cacheDir := filepath.Join(cacheRoot(), "tensorrt")
		if err := os.MkdirAll(cacheDir, 0o755); err == nil {
			so.TRTCacheDir = cacheDir
		}
		so.TRTCachePrefix = trtCachePrefix(modelPath)
	}
	if provider == ProviderOpenVINO {
		cacheDir := filepath.Join(cacheRoot(), "openvino")
		if err := os.MkdirAll(cacheDir, 0o755); err == nil {
			so.OVCacheDir = cacheDir
		}
	}
	if provider == ProviderDML {
		so.DMLDeviceID = max(gpuID, 0)
	}
	if providerNeedsCUDA(provider) {
		if cfg.VramGB > 0 {
			so.GPUMemLimit = uint64(cfg.VramGB * 1024 * 1024 * 1024)
		} else if m.Kind == KindInterp {
			baseGB := clampFloat(float64(tw*th)/700000, 3.0, 10.0)
			perSess := (nWorkers + nInst - 1) / nInst
			autoGB := baseGB * float64(perSess) / 2
			if autoGB < 2.0 {
				autoGB = 2.0
			}
			so.GPUMemLimit = uint64(autoGB * 1024 * 1024 * 1024)
		} else if m.Kind == KindEnhance {
			autoGB := clampFloat(float64(tw*th*nativeScale*nativeScale)/600000, 4.0, 12.0)
			so.GPUMemLimit = uint64(autoGB * 1024 * 1024 * 1024)
		}
		if gpuID >= 0 {
			so.CUDADeviceID = gpuID
		}
	}
	if cfg.Threads > 0 {
		so.IntraOpThreads = cfg.Threads
	}
	if m.Key == "aion" && provider == ProviderOpenVINO {
		so.FreeDims = aionFreeDims(tw, th, true)
	}
	trtCached := provider == ProviderTensorRT && trtEngineCached(modelPath)
	if trtCached && bottomPath != "" {
		trtCached = trtEngineCached(bottomPath)
	}
	if provider == ProviderOpenVINO || (provider == ProviderTensorRT && !trtCached) {
		Phase("compile")
		defer Phase("")
	}
	sessionStart := time.Now()
	if provider == ProviderOpenVINO {
		if strings.EqualFold(device, "NPU") {
			Infof("Compiling OpenVINO model for NPU; the first run per model and shape may take several minutes")
		} else {
			Infof("Preparing OpenVINO model for %s (compiling if not cached)", device)
		}
	}
	if provider == ProviderTensorRT {
		if trtCached {
			Infof("Preparing TensorRT engine for %s", trtCachePrefix(modelPath))
		} else {
			Infof("Preparing TensorRT engine for %s; the first run per tile shape may take several minutes", trtCachePrefix(modelPath))
		}
	}
	env, err := NewEnv()
	if err != nil {
		return nil, err
	}
	var autoSess *Session
	if cfg.Auto && m.AutoFile != "" {
		autoPath, aerr := modelPathNamed(cfg.ModelDir, m.Dir, m.AutoFile)
		if aerr != nil {
			return nil, fmt.Errorf("auto parameters: %w", aerr)
		}
		rawAuto, aerr := readModel(autoPath)
		if aerr != nil {
			return nil, fmt.Errorf("auto parameters: %w", aerr)
		}
		// The auto-parameter model must run on the same provider as the main
		// session; DefaultSessionOptions hardcodes CUDA, which fails on CPU.
		autoSO := DefaultSessionOptions()
		autoSO.Provider = provider
		autoSO.Device = device
		autoSO.CUDA = providerNeedsCUDA(provider)
		autoSO.IntraOpThreads = so.IntraOpThreads
		autoSO.DMLDeviceID = so.DMLDeviceID
		autoSO.TRTCacheDir = so.TRTCacheDir
		autoSO.OVCacheDir = so.OVCacheDir
		if providerNeedsCUDA(provider) {
			autoSO.ProviderOpts = so.ProviderOpts
			autoSO.GPUMemLimit = so.GPUMemLimit
		}
		poolAuto, aerr := createSessions(env, rawAuto, autoSO, 1)
		if aerr != nil {
			return nil, fmt.Errorf("auto parameters: %w", aerr)
		}
		autoSess = poolAuto[0]
		Infof("Auto parameter model ready: %s", filepath.Base(autoPath))
	}
	botSO := so
	if bottomPath != "" {
		botSO.TRTCachePrefix = trtCachePrefix(bottomPath)
	}
	if m.Key == "aion" && provider == ProviderOpenVINO {
		botSO.FreeDims = aionFreeDims(tw, th, false)
	}
	mainCh := make(chan poolResult, 1)
	go func() {
		p, e := createSessions(env, raw, so, nInst)
		mainCh <- poolResult{pool: p, err: e}
	}()
	var botCh chan poolResult
	if bottomData != nil {
		botCh = make(chan poolResult, 1)
		go func() {
			p, e := createSessions(env, bottomData, botSO, nInst)
			botCh <- poolResult{pool: p, err: e}
		}()
	}
	mr := <-mainCh
	if mr.err != nil {
		if botCh != nil {
			br := <-botCh
			for _, s := range br.pool {
				s.Destroy()
			}
		}
		return nil, mr.err
	}
	pool := mr.pool
	sess := pool[0]
	var bpool []*Session
	if botCh != nil {
		br := <-botCh
		if br.err != nil {
			for _, s := range pool {
				s.Destroy()
			}
			return nil, fmt.Errorf("failed to load bottom model: %w", br.err)
		}
		bpool = br.pool
	}
	if provider == ProviderOpenVINO {
		if msg := cpuFallbackMessage(); msg != "" {
			for _, s := range pool {
				s.Destroy()
			}
			for _, s := range bpool {
				s.Destroy()
			}
			return nil, fmt.Errorf("OpenVINO failed to compile for %s and fell back to CPU; stopped instead of running on CPU, use another device or provider (%s)", device, msg)
		}
		Infof("OpenVINO model ready in %.1fs", time.Since(sessionStart).Seconds())
	}
	if provider == ProviderTensorRT {
		Infof("TensorRT session ready in %.1fs", time.Since(sessionStart).Seconds())
	}
	Phase("")
	inputs, err := sess.Inputs()
	if err != nil {
		for _, s := range pool {
			s.Destroy()
		}
		for _, s := range bpool {
			s.Destroy()
		}
		return nil, err
	}
	outputs, err := sess.Outputs()
	if err != nil {
		for _, s := range pool {
			s.Destroy()
		}
		for _, s := range bpool {
			s.Destroy()
		}
		return nil, err
	}
	sceneThreshold := cfg.SceneThreshold
	if sceneThreshold <= 0 {
		sceneThreshold = DefaultSceneChangeThreshold
	}
	nParams := tensorParamSlots(m)
	r := &Runner{cfg: cfg, sess: sess, tileH: th, tileW: tw, inputs: inputs, outputs: outputs, paramVec: make([]float64, nParams), autoSess: autoSess, sceneThreshold: sceneThreshold, overlap: overlap, modelScale: nativeScale, pool: pool, bottomPool: bpool, workers: nWorkers, trtCached: trtCached}
	if len(bpool) > 0 {
		r.bottomOutType = Float
		if bo, err := bpool[0].Outputs(); err == nil && len(bo) > 0 {
			r.bottomOutType = bo[0].Type
		}
	}

	for _, p := range m.Params {
		if p.Tensor < 0 {
			continue
		}
		v := cfg.Params[p.Key]
		r.paramVec[p.Tensor] = clampFloat(v/100.0, p.Min, p.Max)
	}
	if m.Kind == KindInterp {
		r.plan = newInterpPlan(cfg.FW, cfg.FH, tw, th, overlap, r.BatchLimit())
	}
	if m.Kind == KindEnhance {
		r.enhPlan = newEnhancePlan(cfg.FW, cfg.FH, tw, th, nativeScale, overlap)
	}
	return r, nil
}

type poolResult struct {
	pool []*Session
	err  error
}

// applyCUDNNAlgoFromEnv selects the cuDNN convolution algorithm from
// GOPAZ_CUDNN_ALGO, which accepts exhaustive, heuristic, or default.
func applyCUDNNAlgoFromEnv(so *SessionOptions) error {
	switch strings.ToLower(strings.TrimSpace(os.Getenv("GOPAZ_CUDNN_ALGO"))) {
	case "", "exhaustive":
		so.CUDNNAlgo = 0
	case "heuristic":
		so.CUDNNAlgo = 1
	case "default":
		so.CUDNNAlgo = 2
	default:
		return fmt.Errorf("GOPAZ_CUDNN_ALGO must be exhaustive, heuristic, or default")
	}
	return nil
}

// readModel reads a prepared .onnx file or unpacks a .tz file.
func readModel(path string) ([]byte, error) {
	Debugf("model file: %s", path)
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("failed to read model: %w", err)
	}
	if strings.HasSuffix(strings.ToLower(path), ".onnx") {
		return b, nil
	}
	raw, err := Extract(b, Password)
	if err != nil {
		return nil, fmt.Errorf("failed to unpack model: %w", err)
	}
	return raw, nil
}

// createSessions creates n identically configured sessions concurrently.
// TensorRT sessions are created one at a time: the first session may build
// the engine and save it to the cache, and the next sessions load that engine
// instead of building a second engine in parallel.
func createSessions(env *Env, modelData []byte, so SessionOptions, n int) ([]*Session, error) {
	out := make([]*Session, n)
	errs := make([]error, n)
	if so.Provider == ProviderTensorRT {
		for i := range n {
			out[i], errs[i] = NewSessionFromBytes(env, modelData, so)
			if errs[i] != nil {
				break
			}
		}
	} else {
		var wg sync.WaitGroup
		for i := range n {
			wg.Add(1)
			go func(i int) {
				defer wg.Done()
				out[i], errs[i] = NewSessionFromBytes(env, modelData, so)
			}(i)
		}
		wg.Wait()
	}
	for _, err := range errs {
		if err != nil {
			for _, s := range out {
				if s != nil {
					s.Destroy()
				}
			}
			return nil, err
		}
	}
	return out, nil
}

// Close releases every session.
func (r *Runner) Close() {
	for _, s := range r.pool {
		s.Destroy()
	}
	r.pool = nil
	r.sess = nil
	for _, s := range r.bottomPool {
		s.Destroy()
	}
	r.bottomPool = nil
}

// TileSize returns the tile size in input space.
func (r *Runner) TileSize() (int, int) { return r.tileH, r.tileW }

// NativeScale returns the scale factor of the loaded model weights.
func (r *Runner) NativeScale() int { return r.modelScale }

// ProcessTile runs enhancement inference on one input tile and returns the
// upscaled tile. ox and oy are the tile coordinates on the output canvas.
func (r *Runner) ProcessTile(tiles []*Frame, scale, ox, oy int) (*Frame, error) {
	if r.cfg.Model.Kind != KindEnhance {
		return nil, fmt.Errorf("ProcessTile does not support this model kind")
	}
	if scale <= 0 {
		scale = r.NativeScale()
	}
	inputs, err := r.prepareEnhanceTile(tiles, 0, 0, ox, oy, scale, nil)
	if err != nil {
		return nil, err
	}
	out, err := r.execEnhanceTile(inputs, scale)
	if err != nil {
		return nil, err
	}
	defer out.release()
	return rawViewToFrame(out.rawView, r.tileW*scale, r.tileH*scale), nil
}

// inputType returns the element type of the named input, defaulting to float32.
func (r *Runner) inputType(name string) int {
	for _, in := range r.inputs {
		if in.Name == name {
			return in.Type
		}
	}
	return Float
}

// outputType returns the element type of the first output.
func (r *Runner) outputType() int {
	if len(r.outputs) > 0 {
		return r.outputs[0].Type
	}
	return Float
}

// prepareEnhanceTile extracts and converts the CPU input buffers for one
// enhancement tile and returns the model inputs in tensor order. window holds
// the temporal frames; x, y is the tile position in input space and ox, oy is
// the position of hr_prev in the previous output frame. scale is the model's
// native output scale. sc, when non-nil, holds reusable worker buffers and the
// returned inputs reference them directly; the caller must consume them before
// the next call with the same sc.
func (r *Runner) prepareEnhanceTile(window []*Frame, x, y, ox, oy, scale int, sc *tileScratch) ([]enhanceInput, error) {
	m := r.cfg.Model
	if sc == nil {
		sc = &tileScratch{}
	}
	inputs := make([]enhanceInput, 0, 6)
	slot := 0
	add := func(name string, dims []int64, elemType int, ptr unsafe.Pointer, n int, ref any) {
		inputs = append(inputs, enhanceInput{name: name, dims: dims, elemType: elemType, ptr: ptr, n: n, ref: ref})
		slot++
	}
	// addTile extracts the tile at x, y from a full input frame, converting
	// it to fp16 straight from the source when the model declares that type.
	addTile := func(name string, f *Frame) {
		tw, th := r.tileW, r.tileH
		dims := sc.dimsFor(slot, 1, int64(th), int64(tw), 3)
		if r.inputType(name) == Float16 {
			buf := sc.f16Buffer(slot, tw*th*3)
			fillTileF16(buf, f, x, y, tw, th)
			add(name, dims, Float16, ptrOfU16(buf), len(buf), buf)
			return
		}
		dst := sc.frameBuffer(slot, tw, th)
		f.ExtractTileInto(dst, x, y)
		add(name, dims, Float, ptrOf(dst.Data), len(dst.Data), dst)
	}
	addValues := func(name string, vals []float32, d ...int64) {
		dims := sc.dimsFor(slot, d...)
		if r.inputType(name) == Float16 {
			buf := sc.f16Buffer(slot, len(vals))
			f32SliceToF16Into(buf, vals)
			add(name, dims, Float16, ptrOfU16(buf), len(buf), buf)
			return
		}
		buf := sc.f32Buffer(slot, len(vals))
		copy(buf, vals)
		add(name, dims, Float, ptrOf(buf), len(buf), buf)
	}

	switch m.Key {
	case "gaia", "gaia-cg":
		if len(window) < m.Temporal {
			return nil, fmt.Errorf("%s requires %d temporal frames", m.Key, m.Temporal)
		}
		for j := 0; j < m.Temporal; j++ {
			addTile(fmt.Sprintf("VideoSR_Unet/inputFrame%d:0", j), window[j])
		}
	default:
		center := m.CenterIdx
		tileAt := func(i int) *Frame {
			if i < 0 {
				i = 0
			}
			if i >= len(window) {
				i = len(window) - 1
			}
			return window[i]
		}
		if r.HasInput("lr_prev") {
			addTile("lr_prev", tileAt(center-1))
		}
		if r.HasInput("lr_curr") {
			addTile("lr_curr", tileAt(center))
		}
		if r.HasInput("lr_next") {
			addTile("lr_next", tileAt(center+1))
		}
		if r.HasInput("params") {
			dims := sc.dimsFor(slot, 1, int64(len(r.paramVec)), 1, 1)
			if r.inputType("params") == Float16 {
				buf := sc.f16Buffer(slot, len(r.paramVec))
				for i, v := range r.paramVec {
					buf[i] = f32tof16(float32(v))
				}
				add("params", dims, Float16, ptrOfU16(buf), len(buf), buf)
			} else {
				buf := sc.f32Buffer(slot, len(r.paramVec))
				for i, v := range r.paramVec {
					buf[i] = float32(v)
				}
				add("params", dims, Float, ptrOf(buf), len(buf), buf)
			}
		}
		if r.HasInput("hr_prev") {
			hw, hh := r.tileW*scale, r.tileH*scale
			dims := sc.dimsFor(slot, 1, int64(hh), int64(hw), 3)
			if r.inputType("hr_prev") == Float16 {
				buf := sc.f16Buffer(slot, hw*hh*3)
				if r.prevHR == nil {
					clear(buf)
				} else {
					fillTileF16(buf, r.prevHR, ox, oy, hw, hh)
				}
				add("hr_prev", dims, Float16, ptrOfU16(buf), len(buf), buf)
			} else {
				dst := sc.frameBuffer(slot, hw, hh)
				if r.prevHR == nil {
					clear(dst.Data)
				} else {
					r.prevHR.ExtractTileInto(dst, ox, oy)
				}
				add("hr_prev", dims, Float, ptrOf(dst.Data), len(dst.Data), dst)
			}
		}
		if r.HasInput("scene_change_threshold") {
			addValues("scene_change_threshold", []float32{float32(r.sceneThreshold)}, 1, 1, 1, 1)
		}
	}
	if len(inputs) == 0 {
		return nil, fmt.Errorf("failed to build enhancement inputs for model %s", m.Key)
	}
	return inputs, nil
}

// execEnhanceTile runs the loaded model on the prepared inputs with the main
// session and returns a view of the output tile. The caller must call release
// after using the view.
func (r *Runner) execEnhanceTile(inputs []enhanceInput, scale int) (tileOutput, error) {
	return r.execEnhanceTileOn(r.sess, inputs, scale)
}

// execEnhanceTileOn runs one enhancement tile on sess.
func (r *Runner) execEnhanceTileOn(sess *Session, inputs []enhanceInput, scale int) (tileOutput, error) {
	names := make([]string, len(inputs))
	tensors := make([]*Tensor, len(inputs))
	defer func() {
		for _, t := range tensors {
			if t != nil {
				t.Destroy()
			}
		}
	}()
	for i, in := range inputs {
		t, err := NewTensorRef(in.dims, in.elemType, in.ptr, in.n, in.ref)
		if err != nil {
			return tileOutput{}, err
		}
		names[i] = in.name
		tensors[i] = t
	}
	t0 := time.Now()
	outs, err := sess.Run(names, tensors, []string{r.outputName()})
	r.addInfer(time.Since(t0).Nanoseconds())
	if err != nil {
		return tileOutput{}, err
	}
	out := outs[0]
	w, h := r.tileW*scale, r.tileH*scale
	view, err := r.outputView(out, w*h*3)
	if err != nil {
		out.Destroy()
		return tileOutput{}, err
	}
	return tileOutput{rawView: view, release: out.Destroy}, nil
}

// sessionForWorker returns the session that serves worker i. TensorRT
// enhancement has one session per worker; other providers share sessions.
func (r *Runner) sessionForWorker(i int) *Session {
	if len(r.pool) == 0 {
		return r.sess
	}
	return r.pool[i%len(r.pool)]
}

// addInfer accumulates inference nanoseconds atomically.
func (r *Runner) addInfer(ns int64) {
	atomic.AddInt64(&r.inferNanos, ns)
}

// addBottomInfer accumulates bottom-model inference nanoseconds.
func (r *Runner) addBottomInfer(ns int64) {
	atomic.AddInt64(&r.inferNanos, ns)
	atomic.AddInt64(&r.bottomNanos, ns)
}

// addMainInfer accumulates main-model inference nanoseconds.
func (r *Runner) addMainInfer(ns int64) {
	atomic.AddInt64(&r.inferNanos, ns)
	atomic.AddInt64(&r.mainNanos, ns)
}

// addMerge accumulates batch merge nanoseconds.
func (r *Runner) addMerge(ns int64) {
	atomic.AddInt64(&r.mergeNanos, ns)
}

// ResetInferTiming clears accumulated inference time after a warmup.
func (r *Runner) ResetInferTiming() {
	atomic.StoreInt64(&r.inferNanos, 0)
	atomic.StoreInt64(&r.bottomNanos, 0)
	atomic.StoreInt64(&r.mainNanos, 0)
	atomic.StoreInt64(&r.mergeNanos, 0)
}

// autoParams updates the parameter vector with the prap model for a frame pair.
func (r *Runner) autoParams(prev, curr *Frame) error {
	if r.autoSess == nil {
		return nil
	}
	w, h := prev.W, prev.H
	step := 1
	if s := max(w, h); s > 384 {
		step = (s + 383) / 384
	}
	ow := (w + step - 1) / step
	oh := (h + step - 1) / step
	in := make([]float32, ow*oh*6)
	k := 0
	for y := range oh {
		sy := min(y*step, h-1)
		for x := range ow {
			sx := min(x*step, w-1)
			o := (sy*w + sx) * 3
			in[k] = prev.Data[o]
			in[k+1] = prev.Data[o+1]
			in[k+2] = prev.Data[o+2]
			in[k+3] = curr.Data[o]
			in[k+4] = curr.Data[o+1]
			in[k+5] = curr.Data[o+2]
			k += 6
		}
	}
	ins, err := r.autoSess.Inputs()
	if err != nil {
		return err
	}
	outs, err := r.autoSess.Outputs()
	if err != nil {
		return err
	}
	if len(ins) == 0 || len(outs) == 0 {
		return fmt.Errorf("auto model has no inputs or outputs")
	}
	t, err := NewTensor([]int64{1, int64(oh), int64(ow), 6}, Float, ptrOf(in), len(in))
	if err != nil {
		return err
	}
	res, err := r.autoSess.Run([]string{ins[0].Name}, []*Tensor{t}, []string{outs[0].Name})
	if err != nil {
		return err
	}
	defer res[0].Destroy()
	vals, err := tensorFloatsView(res[0], 6, outs[0].Type)
	if err != nil {
		return err
	}
	// Clamp each predicted value into the model's declared range for that
	// parameter slot; the auto model outputs values in [-1, 1] for all six.
	for _, p := range r.cfg.Model.Params {
		if p.Tensor < 0 || p.Tensor >= len(r.paramVec) || p.Tensor >= len(vals) {
			continue
		}
		r.paramVec[p.Tensor] = clampFloat(float64(vals[p.Tensor]), p.Min, p.Max)
	}
	return nil
}

// cacheRoot returns the provider cache directory next to the executable.
// GOPAZ_CACHE_DIR overrides the location; unwritable executable directories
// fall back to the per-user cache directory.
func cacheRoot() string {
	if dir := strings.TrimSpace(os.Getenv("GOPAZ_CACHE_DIR")); dir != "" {
		return dir
	}
	if exe, err := os.Executable(); err == nil {
		dir := filepath.Join(filepath.Dir(exe), "cache")
		if err := os.MkdirAll(dir, 0o755); err == nil {
			return dir
		}
	}
	dir, err := os.UserCacheDir()
	if err != nil {
		dir = os.TempDir()
	}
	return filepath.Join(dir, "Gopaz")
}

// trtCachePrefix derives a stable per-model engine cache prefix.
func trtCachePrefix(path string) string {
	base := filepath.Base(path)
	return strings.TrimSuffix(base, filepath.Ext(base))
}

// trtEngineCached reports whether a non-empty TensorRT engine cache file
// exists for the model path.
func trtEngineCached(modelPath string) bool {
	prefix := trtCachePrefix(modelPath) + "_"
	entries, err := os.ReadDir(filepath.Join(cacheRoot(), "tensorrt"))
	if err != nil {
		return false
	}
	for _, e := range entries {
		name := e.Name()
		if !strings.HasPrefix(name, prefix) || !strings.HasSuffix(name, ".engine") {
			continue
		}
		if info, ierr := e.Info(); ierr == nil && info.Size() > 0 {
			return true
		}
	}
	return false
}

// aionFreeDims returns the fixed Aion dimensions for the current tile.
func aionFreeDims(tw, th int, withIn8x bool) map[string]int64 {
	dims := map[string]int64{
		"bsize":   1,
		"fheight": int64(th),
		"fwidth":  int64(tw),
	}
	if withIn8x {
		dims["fheight2"] = int64(th / 4)
		dims["fwidth2"] = int64(tw / 4)
	}
	return dims
}
