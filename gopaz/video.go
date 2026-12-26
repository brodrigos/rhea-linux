package main

import (
	"bufio"
	"bytes"
	"fmt"
	"io"
	"math"
	"os/exec"
	"strconv"
	"strings"
	"sync"
)

// VideoInfo holds the basic video information reported by ffprobe.
type VideoInfo struct {
	// Width and Height are the display dimensions after applying rotation metadata.
	Width    int
	Height   int
	FPS      float64
	Frames   int
	Duration float64
	HasAudio bool
	// StartTime is the first video timestamp in seconds. Containers such as
	// Matroska can start above zero (for example after an audio delay).
	StartTime float64
	// VFR is true when the average frame rate differs from r_frame_rate, so
	// frame indices cannot be mapped reliably to timestamps.
	VFR bool
	// Rotation is the rotation metadata in degrees.
	Rotation int
}

// ProbeVideo reads video information with ffprobe. Width and Height reflect the
// display orientation, which is also the orientation ffmpeg decodes by default.
// A container without nb_frames (many Matroska files) gets a packet count; that
// second probe reads the whole file, so it only runs in that case.
func ProbeVideo(ffprobe, path string) (*VideoInfo, error) {
	cmd := exec.Command(ffprobe, "-v", "error",
		"-select_streams", "v:0",
		"-show_entries", "stream=width,height,r_frame_rate,avg_frame_rate,nb_frames,duration,start_time:stream_side_data=rotation:format=duration",
		"-of", "default=noprint_wrappers=1", path)
	out, err := cmd.Output()
	if err != nil {
		return nil, fmt.Errorf("ffprobe failed: %w", err)
	}
	info := &VideoInfo{FPS: 30}
	avgFPS := 0.0
	for _, line := range splitLines(string(out)) {
		switch {
		case hasPrefix(line, "width="):
			info.Width, _ = strconv.Atoi(line[6:])
		case hasPrefix(line, "height="):
			info.Height, _ = strconv.Atoi(line[7:])
		case hasPrefix(line, "r_frame_rate="):
			num, den := parseRate(line[13:])
			if den > 0 {
				info.FPS = float64(num) / float64(den)
			}
		case hasPrefix(line, "avg_frame_rate="):
			num, den := parseRate(line[15:])
			if den > 0 {
				avgFPS = float64(num) / float64(den)
			}
		case hasPrefix(line, "nb_frames="):
			info.Frames, _ = strconv.Atoi(line[10:])
		case hasPrefix(line, "duration="):
			info.Duration, _ = strconv.ParseFloat(line[9:], 64)
		case hasPrefix(line, "start_time="):
			if v, err := strconv.ParseFloat(line[11:], 64); err == nil {
				info.StartTime = v
			}
		case hasPrefix(line, "rotation="):
			info.Rotation, _ = strconv.Atoi(line[9:])
		}
	}
	if avgFPS > 0 && info.FPS > 0 && math.Abs(avgFPS-info.FPS) > info.FPS*0.01 {
		info.VFR = true
	}
	// nb_frames is missing in many Matroska files. Count the packets in that
	// case: the container duration can include a longer audio track and
	// overestimate the video frames.
	if info.Frames <= 0 {
		if n := countVideoPackets(ffprobe, path); n > 0 {
			info.Frames = n
		}
	}
	if info.Frames <= 0 && info.Duration > 0 && info.FPS > 0 {
		info.Frames = int(math.Round(info.Duration * info.FPS))
	}
	acmd := exec.Command(ffprobe, "-v", "error", "-select_streams", "a",
		"-show_entries", "stream=codec_type", "-of", "csv=p=0", path)
	if aout, err := acmd.Output(); err == nil && len(trimSpace(string(aout))) > 0 {
		info.HasAudio = true
	}
	info.Width, info.Height = orientedSize(info.Width, info.Height, info.Rotation)
	return info, nil
}

// countVideoPackets counts the video packets of a container that has no
// nb_frames. It reads the file, so it is only used as a fallback.
func countVideoPackets(ffprobe, path string) int {
	out, err := exec.Command(ffprobe, "-v", "error", "-select_streams", "v:0", "-count_packets",
		"-show_entries", "stream=nb_read_packets", "-of", "default=noprint_wrappers=1", path).Output()
	if err != nil {
		return 0
	}
	for _, line := range splitLines(string(out)) {
		if hasPrefix(line, "nb_read_packets=") {
			if n, err := strconv.Atoi(line[16:]); err == nil {
				return n
			}
		}
	}
	return 0
}

// orientedSize swaps width and height for quarter-turn rotations so the result
// matches the frames ffmpeg produces after autorotation.
func orientedSize(w, h, rotation int) (int, int) {
	if rotation%180 != 0 {
		return h, w
	}
	return w, h
}

// VideoDecoder reads raw RGB24 frames sequentially from an ffmpeg pipe.
type VideoDecoder struct {
	cmd       *exec.Cmd
	stdout    *bufio.Reader
	stderr    bytes.Buffer
	closeOnce sync.Once
	frames    int
}

// DecoderOptions configures the ffmpeg raw-frame decoder.
type DecoderOptions struct {
	Path       string
	Width      int
	Height     int
	FPS        float64
	StartTime  float64
	StartFrame int
	EndFrame   int
	HWAccel    string
	// VFR forces frame-index selection instead of timestamp seeking.
	VFR bool
}

// NewVideoDecoder starts ffmpeg and streams rawvideo rgb24 to a stdout pipe.
// A StartFrame or EndFrame of -1 leaves that end unbounded. For constant frame
// rate video, StartFrame uses a fast input seek instead of decoding and
// discarding every earlier frame; EndFrame stops the decoder after the last
// requested frame.
func NewVideoDecoder(ffmpeg string, opts DecoderOptions) (*VideoDecoder, error) {
	path, w, h := opts.Path, opts.Width, opts.Height
	fps, startTime := opts.FPS, opts.StartTime
	startFrame, endFrame := opts.StartFrame, opts.EndFrame
	base := fmt.Sprintf("scale=%d:%d:flags=bicubic", w, h)
	filter := base
	selecting := false
	seek := startFrame >= 0 && fps > 0 && !opts.VFR
	if !seek {
		switch {
		case startFrame >= 0 && endFrame >= 0:
			filter = fmt.Sprintf("select='between(n\\,%d\\,%d)',%s", startFrame, endFrame, base)
			selecting = true
		case startFrame >= 0:
			filter = fmt.Sprintf("select='gte(n\\,%d)',%s", startFrame, base)
			selecting = true
		case endFrame >= 0:
			filter = fmt.Sprintf("select='lte(n\\,%d)',%s", endFrame, base)
			selecting = true
		}
	}
	args := []string{"-hide_banner", "-loglevel", "error", "-nostdin", "-y"}
	hw := strings.ToLower(strings.TrimSpace(opts.HWAccel))
	switch hw {
	case "cuda":
		args = append(args, "-hwaccel", "cuda")
	case "qsv":
		args = append(args, "-hwaccel", "qsv")
	}
	if seek && startFrame > 0 {
		// Seek slightly before the target frame so timestamp rounding cannot
		// skip it. The input timeline starts at the stream start time.
		t := startTime + (float64(startFrame)-0.25)/fps
		if t < 0 {
			t = 0
		}
		args = append(args, "-ss", strconv.FormatFloat(t, 'f', 6, 64))
	}
	if hw == "cuda" || hw == "qsv" {
		filter = "hwdownload,format=nv12," + filter
	}
	args = append(args,
		"-i", path,
		"-vf", filter)
	if endFrame >= 0 {
		first := max(startFrame, 0)
		if endFrame >= first {
			args = append(args, "-frames:v", strconv.Itoa(endFrame-first+1))
		}
	}
	if selecting {
		args = append(args, ffmpegFPSArgs(ffmpeg)...)
	}
	args = append(args, "-f", "rawvideo", "-pix_fmt", "rgb24", "-")
	cmd := exec.Command(ffmpeg, args...)
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return nil, err
	}
	d := &VideoDecoder{cmd: cmd}
	cmd.Stderr = &d.stderr
	if err := cmd.Start(); err != nil {
		if msg := d.Stderr(); msg != "" {
			return nil, fmt.Errorf("failed to start ffmpeg decoder: %w; ffmpeg: %s", err, msg)
		}
		return nil, fmt.Errorf("failed to start ffmpeg decoder: %w", err)
	}
	d.stdout = bufio.NewReaderSize(stdout, 1<<20)
	return d, nil
}

// ReadFrame reads one frame into buf, which must hold at least w*h*3 bytes.
// It returns io.EOF at the end of the stream.
func (d *VideoDecoder) ReadFrame(buf []byte) error {
	_, err := io.ReadFull(d.stdout, buf)
	if err == io.ErrUnexpectedEOF || err == io.EOF {
		return io.EOF
	}
	if err == nil {
		d.frames++
	}
	return err
}

// Frames returns the number of frames decoded so far.
func (d *VideoDecoder) Frames() int {
	return d.frames
}

// Close terminates the decoder process.
func (d *VideoDecoder) Close() {
	d.closeOnce.Do(func() {
		if d.cmd.Process != nil {
			d.cmd.Process.Kill()
		}
		d.cmd.Wait()
	})
}

// Stderr returns ffmpeg diagnostics captured during decoding.
func (d *VideoDecoder) Stderr() string {
	return strings.TrimSpace(d.stderr.String())
}

// VideoEncoder encodes raw RGB24 frames into a video file.
type VideoEncoder struct {
	cmd    *exec.Cmd
	stdin  io.WriteCloser
	stderr *bytes.Buffer
}

// NewVideoEncoder starts ffmpeg and reads rawvideo rgb24 from stdin.
// extra holds encoding arguments appended before the output path.
func NewVideoEncoder(ffmpeg, outPath string, w, h int, fps float64, extra []string) (*VideoEncoder, error) {
	args := []string{"-hide_banner", "-loglevel", "error", "-nostdin", "-y",
		"-f", "rawvideo", "-pix_fmt", "rgb24", "-s", fmt.Sprintf("%dx%d", w, h),
		"-framerate", strconv.FormatFloat(fps, 'f', 6, 64), "-i", "-"}
	args = append(args, extra...)
	args = append(args, outPath)
	cmd := exec.Command(ffmpeg, args...)
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return nil, err
	}
	cmd.Stdout = nil
	var se bytes.Buffer
	cmd.Stderr = &se
	if err := cmd.Start(); err != nil {
		return nil, fmt.Errorf("failed to start ffmpeg encoder: %w", err)
	}
	return &VideoEncoder{cmd: cmd, stdin: stdin, stderr: &se}, nil
}

// WriteFrame writes one frame.
func (e *VideoEncoder) WriteFrame(buf []byte) error {
	_, err := e.stdin.Write(buf)
	return err
}

// Stderr returns the captured ffmpeg standard error output.
func (e *VideoEncoder) Stderr() string {
	return strings.TrimSpace(e.stderr.String())
}

// Close finishes encoding and waits for ffmpeg to exit.
func (e *VideoEncoder) Close() error {
	e.stdin.Close()
	if err := e.cmd.Wait(); err != nil {
		return fmt.Errorf("ffmpeg encoding failed: %w, stderr: %s", err, strings.TrimSpace(e.stderr.String()))
	}
	return nil
}

// parseRate parses a frame rate such as "30000/1001".
func parseRate(s string) (int, int) {
	slash := -1
	for i := 0; i < len(s); i++ {
		if s[i] == '/' {
			slash = i
			break
		}
	}
	if slash < 0 {
		v, _ := strconv.Atoi(trimSpace(s))
		return v, 1
	}
	num, _ := strconv.Atoi(trimSpace(s[:slash]))
	den, _ := strconv.Atoi(trimSpace(s[slash+1:]))
	return num, den
}

func splitLines(s string) []string {
	var out []string
	start := 0
	for i := 0; i < len(s); i++ {
		if s[i] == '\n' {
			line := trimSpace(s[start:i])
			if line != "" {
				out = append(out, line)
			}
			start = i + 1
		}
	}
	if start < len(s) {
		if line := trimSpace(s[start:]); line != "" {
			out = append(out, line)
		}
	}
	return out
}

func hasPrefix(s, p string) bool {
	return len(s) >= len(p) && s[:len(p)] == p
}

func trimSpace(s string) string {
	i, j := 0, len(s)
	for i < j && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n') {
		i++
	}
	for j > i && (s[j-1] == ' ' || s[j-1] == '\t' || s[j-1] == '\r' || s[j-1] == '\n') {
		j--
	}
	return s[i:j]
}
