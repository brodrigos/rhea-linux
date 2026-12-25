package main

import (
	"bytes"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"strconv"
	"strings"
)

const (
	// defaultVMAFTarget is the VMAF score the AV1 CRF search aims for.
	defaultVMAFTarget = 95.0
	// defaultAV1Preset is the SVT-AV1 preset used when none is selected.
	defaultAV1Preset = 8
	// av1MinCRF and av1MaxCRF bound the SVT-AV1 CRF search. ffmpeg's
	// libsvtav1 treats CRF 0 (and fractions rounded to 0) as unset and falls
	// back to the encoder default, so the lowest explicit value is 1.
	av1MinCRF = 1
	av1MaxCRF = 63
	// av1SearchSamples is the number of lossless samples rendered per search.
	av1SearchSamples = 3
	// av1SearchSeconds is the target output length of each lossless sample.
	av1SearchSeconds = 5.0
	// av1LosslessEncoder renders the processed frames used as VMAF reference.
	av1LosslessEncoder = "ffv1-10bit-420"
	av1SampleDirPrefix = ".gopaz-av1-"
)

var vmafScoreRe = regexp.MustCompile(`VMAF score:\s*([0-9]+(?:\.[0-9]+)?)`)

// encoderUsesAV1Search reports whether the options select an encoder that
// needs the VMAF-targeted CRF search (SVT-AV1 in CQ mode).
func encoderUsesAV1Search(opt EncodeOptions) bool {
	e, err := GetEncoder(opt.EncoderID)
	if err != nil {
		return false
	}
	rc := opt.RateControl
	if rc == "" {
		rc = "cq"
	}
	return e.AutoVMAF && rc == "cq"
}

// av1SearchSettings validates the VMAF target and SVT-AV1 preset and fills
// their defaults: target 95 and preset 8.
func av1SearchSettings(opt EncodeOptions) (target float64, preset int, err error) {
	target = opt.VMAFTarget
	if target == 0 {
		target = defaultVMAFTarget
	}
	if math.IsNaN(target) || target < 50 || target > 100 {
		return 0, 0, fmt.Errorf("VMAF target must be between 50 and 100, got %g", opt.VMAFTarget)
	}
	preset = opt.AV1Preset
	if preset == 0 {
		preset = defaultAV1Preset
	}
	switch preset {
	case 4, 6, 8:
	default:
		return 0, 0, fmt.Errorf("AV1 preset must be 4, 6 or 8, got %d", opt.AV1Preset)
	}
	return target, preset, nil
}

// av1SampleWindow is an inclusive source frame range for one lossless sample.
type av1SampleWindow struct {
	Start, End int
}

// av1SampleEncodeOptions holds the lossless encoder settings used to render
// the processed frames for one AV1 search sample: same output frame rate as
// the job and no audio.
func av1SampleEncodeOptions(job EncodeOptions, ffmpeg string) EncodeOptions {
	return EncodeOptions{
		EncoderID: av1LosslessEncoder, RateControl: "cq",
		FPS: job.FPS, Ffmpeg: ffmpeg,
	}
}

// av1SampleWindows plans up to av1SearchSamples windows of about
// av1SearchSeconds output seconds each inside total source frames. factor is
// the interpolation slow-motion factor (1 for enhancement), so the sample
// length in source frames shrinks as the factor grows.
func av1SampleWindows(baseStart, total, factor int, fps float64) []av1SampleWindow {
	if total <= 0 {
		return nil
	}
	if factor < 1 {
		factor = 1
	}
	if fps <= 0 {
		fps = 30
	}
	srcSpan := int(math.Round(av1SearchSeconds * fps / float64(factor)))
	if srcSpan < 1 {
		srcSpan = 1
	}
	if srcSpan >= total {
		return []av1SampleWindow{{Start: baseStart, End: baseStart + total - 1}}
	}
	count := av1SearchSamples
	if n := total / srcSpan; n < count {
		count = n
	}
	if count < 1 {
		count = 1
	}
	windows := make([]av1SampleWindow, 0, count)
	for i := 0; i < count; i++ {
		center := (float64(i) + 0.5) * float64(total) / float64(count)
		start := int(math.Round(center - float64(srcSpan)/2))
		if start < 0 {
			start = 0
		}
		if start > total-srcSpan {
			start = total - srcSpan
		}
		w := av1SampleWindow{Start: baseStart + start, End: baseStart + start + srcSpan - 1}
		if len(windows) > 0 && w.Start <= windows[len(windows)-1].End {
			continue
		}
		windows = append(windows, w)
	}
	return windows
}

// av1SearchDeps holds the steps of the AV1 CRF search. Production callers set
// Ffmpeg, TempRoot, Width, Height and MakeSample; tests replace the function
// fields.
type av1SearchDeps struct {
	Ffmpeg        string
	TempRoot      string
	Width, Height int
	// MakeSample renders one lossless processed sample to outPath.
	MakeSample func(w av1SampleWindow, outPath string) error
	// EncodeCandidate encodes srcPath to dstPath at the candidate CRF.
	EncodeCandidate func(crf int, srcPath, dstPath string) error
	// EvalVMAF compares the encoded candidate (distPath) with the reference.
	EvalVMAF func(refPath, distPath string) (float64, error)
}

// av1Sample is one lossless processed clip with its output frame weight.
type av1Sample struct {
	Path   string
	Frames int
}

// searchAV1ForJob validates the VMAF settings, plans and renders the samples
// and returns the SVT-AV1 CRF for the target. makeSample renders one lossless
// processed sample (final resolution and frame rate, no audio) to outPath.
func searchAV1ForJob(enc EncodeOptions, ffmpeg string, outW, outH, baseStart, total, factor int, fps float64, tempRoot string, makeSample func(av1SampleWindow, string) error) (int, error) {
	target, preset, err := av1SearchSettings(enc)
	if err != nil {
		return 0, err
	}
	if total <= 0 {
		return 0, fmt.Errorf("AV1 VMAF search needs the input frame count; set --end or pick another encoder")
	}
	windows := av1SampleWindows(baseStart, total, factor, fps)
	if len(windows) == 0 {
		return 0, fmt.Errorf("AV1 VMAF search found no frames to sample")
	}
	crf, vmaf, reached, err := findAV1CRF(av1SearchDeps{
		Ffmpeg: ffmpeg, TempRoot: tempRoot, Width: outW, Height: outH, MakeSample: makeSample,
	}, enc.EncoderID, target, preset, windows)
	if err != nil {
		return 0, err
	}
	if !reached {
		Warnf("AV1 VMAF search: CRF %d reaches VMAF %.2f, below target %.2f; using CRF %d", crf, vmaf, target, crf)
	} else {
		Infof("AV1 VMAF search: CRF %d reaches VMAF %.2f at preset %d (target %.2f)", crf, vmaf, preset, target)
	}
	return crf, nil
}

// findAV1CRF renders the lossless samples in a temporary folder under
// TempRoot, then picks the highest CRF whose sample VMAF meets target. When
// even the lowest CRF misses the target it returns that CRF, its score and
// reached=false.
func findAV1CRF(deps av1SearchDeps, encID string, target float64, preset int, windows []av1SampleWindow) (crf int, vmaf float64, reached bool, err error) {
	if deps.MakeSample == nil {
		return 0, 0, false, fmt.Errorf("AV1 VMAF search needs a sample renderer")
	}
	if err := os.MkdirAll(deps.TempRoot, 0o755); err != nil {
		return 0, 0, false, fmt.Errorf("failed to create AV1 sample folder: %w", err)
	}
	tmp, err := os.MkdirTemp(deps.TempRoot, av1SampleDirPrefix)
	if err != nil {
		return 0, 0, false, fmt.Errorf("failed to create AV1 sample folder: %w", err)
	}
	defer os.RemoveAll(tmp)

	if deps.EncodeCandidate == nil {
		deps.EncodeCandidate = func(c int, src, dst string) error {
			return encodeAV1Candidate(deps.Ffmpeg, encID, preset, c, src, dst)
		}
	}
	if deps.EvalVMAF == nil {
		model := vmafModelFor(deps.Width, deps.Height)
		deps.EvalVMAF = func(ref, dist string) (float64, error) {
			return evalSampleVMAF(deps.Ffmpeg, ref, dist, model)
		}
	}

	samples := make([]av1Sample, 0, len(windows))
	for i, w := range windows {
		ref := filepath.Join(tmp, fmt.Sprintf("sample-%d.mkv", i+1))
		Infof("AV1 VMAF search: rendering lossless sample %d/%d (frames %d-%d)", i+1, len(windows), w.Start, w.End)
		if err := deps.MakeSample(w, ref); err != nil {
			return 0, 0, false, fmt.Errorf("AV1 sample %d failed: %w", i+1, err)
		}
		st, statErr := os.Stat(ref)
		if statErr != nil || st.Size() == 0 {
			return 0, 0, false, fmt.Errorf("AV1 sample %d is empty", i+1)
		}
		frames := w.End - w.Start + 1
		if frames < 1 {
			frames = 1
		}
		samples = append(samples, av1Sample{Path: ref, Frames: frames})
	}

	eval := func(candidate int) (float64, error) {
		var sum float64
		var weight int
		for i, s := range samples {
			dist := filepath.Join(tmp, fmt.Sprintf("candidate-%d.mkv", i+1))
			if err := deps.EncodeCandidate(candidate, s.Path, dist); err != nil {
				return 0, fmt.Errorf("AV1 sample %d encode failed at CRF %d: %w", i+1, candidate, err)
			}
			v, err := deps.EvalVMAF(s.Path, dist)
			os.Remove(dist)
			if err != nil {
				return 0, fmt.Errorf("AV1 sample %d: %w", i+1, err)
			}
			sum += v * float64(s.Frames)
			weight += s.Frames
		}
		if weight == 0 {
			return 0, fmt.Errorf("AV1 search has no sample frames")
		}
		avg := sum / float64(weight)
		Infof("AV1 VMAF search: CRF %d, VMAF %.2f", candidate, avg)
		return avg, nil
	}
	return searchAV1CRF(target, eval)
}

// searchAV1CRF returns the highest integer CRF in 1..63 whose VMAF meets
// target, assuming VMAF does not increase with CRF. When even CRF 1 misses
// the target, it returns 1, the CRF 1 score and reached=false.
func searchAV1CRF(target float64, eval func(crf int) (float64, error)) (crf int, vmaf float64, reached bool, err error) {
	cache := make(map[int]float64)
	evalCached := func(c int) (float64, error) {
		if v, ok := cache[c]; ok {
			return v, nil
		}
		v, err := eval(c)
		if err != nil {
			return 0, err
		}
		if math.IsNaN(v) || v < 0 || v > 100 {
			return 0, fmt.Errorf("VMAF returned an invalid score %g", v)
		}
		cache[c] = v
		return v, nil
	}
	lo, hi := av1MinCRF, av1MaxCRF
	best := 0
	bestV := 0.0
	for lo <= hi {
		mid := (lo + hi) / 2
		v, err := evalCached(mid)
		if err != nil {
			return 0, 0, false, err
		}
		if v >= target {
			best, bestV = mid, v
			lo = mid + 1
		} else {
			hi = mid - 1
		}
	}
	if best == 0 {
		v, err := evalCached(av1MinCRF)
		if err != nil {
			return 0, 0, false, err
		}
		return av1MinCRF, v, false, nil
	}
	return best, bestV, true, nil
}

// encodeAV1Candidate encodes one lossless sample at the candidate CRF with
// the same arguments as the final AV1 encode.
func encodeAV1Candidate(ffmpeg, encID string, preset, crf int, src, dst string) error {
	args, err := BuildArgs(EncodeOptions{
		EncoderID: encID, RateControl: "cq", AV1CRF: crf, AV1Preset: preset,
	})
	if err != nil {
		return err
	}
	full := append([]string{"-hide_banner", "-nostdin", "-loglevel", "error", "-y", "-i", src}, args...)
	full = append(full, dst)
	out, err := exec.Command(ffmpeg, full...).CombinedOutput()
	if err != nil {
		msg := filterSvtLog(string(out))
		if len(msg) > 800 {
			msg = msg[len(msg)-800:]
		}
		return fmt.Errorf("ffmpeg: %w: %s", err, msg)
	}
	return nil
}

// filterSvtLog drops the SVT-AV1 info banners ffmpeg cannot silence.
func filterSvtLog(s string) string {
	var keep []string
	for _, line := range strings.Split(s, "\n") {
		if strings.HasPrefix(line, "Svt") {
			continue
		}
		keep = append(keep, line)
	}
	return strings.TrimSpace(strings.Join(keep, "\n"))
}

// vmafModelFor picks the built-in libvmaf model for the output size.
func vmafModelFor(w, h int) string {
	if w >= 3840 || h >= 2160 {
		return "vmaf_4k_v0.6.1"
	}
	return "vmaf_v0.6.1"
}

// evalSampleVMAF returns the mean VMAF score of dist against ref using the
// ffmpeg libvmaf filter and its built-in model.
func evalSampleVMAF(ffmpeg, ref, dist, model string) (float64, error) {
	threads := runtime.NumCPU()
	if threads < 1 {
		threads = 1
	}
	filter := fmt.Sprintf("[0:v][1:v]libvmaf=model=version=%s:n_threads=%d", model, threads)
	cmd := exec.Command(ffmpeg, "-hide_banner", "-nostdin", "-loglevel", "info",
		"-i", dist, "-i", ref, "-lavfi", filter,
		"-an", "-sn", "-dn", "-f", "null", "-")
	var out bytes.Buffer
	cmd.Stdout = &out
	cmd.Stderr = &out
	err := cmd.Run()
	text := out.String()
	if err != nil {
		if strings.Contains(text, "No such filter: 'libvmaf'") || strings.Contains(text, "Filter not found") {
			return 0, fmt.Errorf("ffmpeg lacks the libvmaf filter, needed for the AV1 VMAF search; use an ffmpeg build with libvmaf")
		}
		msg := filterSvtLog(text)
		if len(msg) > 800 {
			msg = msg[len(msg)-800:]
		}
		return 0, fmt.Errorf("ffmpeg VMAF failed: %w: %s", err, msg)
	}
	m := vmafScoreRe.FindStringSubmatch(text)
	if m == nil {
		return 0, fmt.Errorf("ffmpeg VMAF output has no VMAF score")
	}
	score, err := strconv.ParseFloat(m[1], 64)
	if err != nil {
		return 0, fmt.Errorf("invalid VMAF score %q: %w", m[1], err)
	}
	return score, nil
}
