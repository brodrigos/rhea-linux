package main

import (
	"os/exec"
	"strings"
	"sync"
)

// ffmpegopts probes version-sensitive ffmpeg option spellings once per
// binary and caches the results. Two renames matter:
//
//   - `-vsync 0` was removed in ffmpeg 9; `-fps_mode passthrough` (5.0+) is
//     the equivalent.
//   - NVENC options were renamed from underscores to hyphens in ffmpeg 8
//     (`-spatial_aq` → `-spatial-aq`); older builds only accept the
//     underscore spelling, so the option list is probed per encoder.

var (
	ffmpegOptMu    sync.Mutex
	ffmpegOptFps   = map[string]bool{}   // ffmpeg path -> -fps_mode accepted
	ffmpegOptEnc   = map[string]string{} // ffmpeg path + encoder -> encoder help text
	ffmpegOptProbe = map[string]string{} // ffmpeg path + " " + option -> accepted spelling
)

// lookupFfmpeg resolves the ffmpeg binary to probe, falling back to PATH.
func lookupFfmpeg(path string) string {
	if strings.TrimSpace(path) != "" {
		return path
	}
	if p, err := exec.LookPath("ffmpeg"); err == nil {
		return p
	}
	return ""
}

// ffmpegProbe runs a command and reports whether it exited successfully.
func ffmpegProbe(bin string, args ...string) bool {
	cmd := exec.Command(bin, args...)
	cmd.Stdout = nil
	cmd.Stderr = nil
	return cmd.Run() == nil
}

// ffmpegFPSArgs returns the frame-rate pass-through arguments for the
// decoder: -fps_mode passthrough on modern ffmpeg, -vsync 0 on older builds.
func ffmpegFPSArgs(ffmpeg string) []string {
	bin := lookupFfmpeg(ffmpeg)
	if bin == "" {
		return []string{"-vsync", "0"}
	}
	ffmpegOptMu.Lock()
	cached, ok := ffmpegOptFps[bin]
	ffmpegOptMu.Unlock()
	if !ok {
		key := bin + " fps"
		ffmpegOptMu.Lock()
		cached = ffmpegOptProbe[key] == "fps_mode"
		ffmpegOptFps[bin] = cached
		ffmpegOptMu.Unlock()
		if !cached {
			// Probe: prefer -fps_mode, fall back to -vsync.
			base := []string{"-hide_banner", "-loglevel", "error", "-nostdin",
				"-f", "lavfi", "-i", "color=black:s=16x16"}
			if ffmpegProbe(bin, append(base, "-fps_mode", "passthrough", "-frames:v", "1", "-f", "null", "-")...) {
				cached = true
			}
			ffmpegOptMu.Lock()
			ffmpegOptFps[bin] = cached
			ffmpegOptMu.Unlock()
		}
	}
	if cached {
		return []string{"-fps_mode", "passthrough"}
	}
	return []string{"-vsync", "0"}
}

// encoderHelp returns the cached `-h encoder=X` help text for one encoder.
func encoderHelp(ffmpeg, encoder string) string {
	bin := lookupFfmpeg(ffmpeg)
	if bin == "" {
		return ""
	}
	key := bin + " " + encoder
	ffmpegOptMu.Lock()
	defer ffmpegOptMu.Unlock()
	if help, ok := ffmpegOptEnc[key]; ok {
		return help
	}
	out, _ := exec.Command(bin, "-hide_banner", "-h", "encoder="+encoder).Output()
	help := string(out)
	ffmpegOptEnc[key] = help
	return help
}

// nvencAQFlag returns the accepted spelling of the spatial AQ option for an
// encoder, e.g. "-spatial-aq" on ffmpeg 8+ and "-spatial_aq" on older builds.
// When the encoder help cannot be probed the legacy underscore form is used.
func nvencAQFlag(ffmpeg, encoder string) string {
	bin := lookupFfmpeg(ffmpeg)
	key := bin + " " + encoder + " spatial_aq"
	ffmpegOptMu.Lock()
	cached, ok := ffmpegOptProbe[key]
	ffmpegOptMu.Unlock()
	if ok {
		if cached == "" {
			return "-spatial_aq"
		}
		return cached
	}
	help := encoderHelp(ffmpeg, encoder)
	flag := ""
	switch {
	case strings.Contains(help, "-spatial-aq"):
		flag = "-spatial-aq"
	case strings.Contains(help, "-spatial_aq"):
		flag = "-spatial_aq"
	}
	ffmpegOptMu.Lock()
	ffmpegOptProbe[key] = flag
	ffmpegOptMu.Unlock()
	if flag == "" {
		return "-spatial_aq"
	}
	return flag
}