package main

import (
	"bytes"
	"os/exec"
	"path/filepath"
	"testing"
)

// TestOrientedSize checks that quarter-turn rotations swap display dimensions.
func TestOrientedSize(t *testing.T) {
	cases := []struct {
		rotation int
		w, h     int
	}{
		{0, 1920, 1080},
		{90, 1080, 1920},
		{180, 1920, 1080},
		{270, 1080, 1920},
		{-90, 1080, 1920},
		{360, 1920, 1080},
		{450, 1080, 1920},
	}
	for _, c := range cases {
		w, h := orientedSize(1920, 1080, c.rotation)
		if w != c.w || h != c.h {
			t.Fatalf("orientedSize(1920, 1080, %d) = %dx%d, want %dx%d", c.rotation, w, h, c.w, c.h)
		}
	}
}

// TestProbeVideoFrameCount checks that a video shorter than the container (a
// longer audio track) reports the real video frame count, not duration*fps.
func TestProbeVideoFrameCount(t *testing.T) {
	ffmpeg, err := exec.LookPath("ffmpeg")
	if err != nil {
		t.Skip("ffmpeg not found")
	}
	ffprobe, err := exec.LookPath("ffprobe")
	if err != nil {
		t.Skip("ffprobe not found")
	}
	path := filepath.Join(t.TempDir(), "short-video.mkv")
	cmd := exec.Command(ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
		"-f", "lavfi", "-i", "testsrc=size=64x64:rate=10:duration=1.2",
		"-f", "lavfi", "-i", "anullsrc=r=8000:cl=mono",
		"-t", "2", "-c:v", "ffv1", "-c:a", "pcm_s16le", path)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("ffmpeg: %v: %s", err, out)
	}
	info, err := ProbeVideo(ffprobe, path)
	if err != nil {
		t.Fatal(err)
	}
	if info.Frames != 12 {
		t.Fatalf("frames = %d, want 12 (container duration %.2fs)", info.Frames, info.Duration)
	}
}

// TestVideoDecoderStderr checks that ffmpeg diagnostics reach the error path.
func TestVideoDecoderStderr(t *testing.T) {
	ffmpeg, err := exec.LookPath("ffmpeg")
	if err != nil {
		t.Skip("ffmpeg not found")
	}
	d, err := NewVideoDecoder(ffmpeg, DecoderOptions{
		Path: filepath.Join(t.TempDir(), "missing.mp4"), Width: 64, Height: 64, FPS: 30,
		StartFrame: -1, EndFrame: -1, HWAccel: "sw",
	})
	if err != nil {
		t.Fatalf("start decoder: %v", err)
	}
	_ = d.ReadFrame(make([]byte, 64*64*3))
	d.Close()
	if d.Stderr() == "" {
		t.Fatal("expected ffmpeg stderr to be captured")
	}
}

// TestVideoDecoderRangeSeek checks that timestamp seeking returns the same
// frames as decoding from the start.
func TestVideoDecoderRangeSeek(t *testing.T) {
	ffmpeg, err := exec.LookPath("ffmpeg")
	if err != nil {
		t.Skip("ffmpeg not found")
	}
	path := filepath.Join(t.TempDir(), "range.mkv")
	cmd := exec.Command(ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
		"-f", "lavfi", "-i", "testsrc2=s=64x64:r=30:d=2",
		"-c:v", "libx264", "-pix_fmt", "yuv420p", "-g", "15", path)
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Skipf("ffmpeg cannot encode test video: %v (%s)", err, out)
	}
	read := func(start, end int) [][]byte {
		d, err := NewVideoDecoder(ffmpeg, DecoderOptions{
			Path: path, Width: 64, Height: 64, FPS: 30,
			StartFrame: start, EndFrame: end, HWAccel: "sw",
		})
		if err != nil {
			t.Fatal(err)
		}
		defer d.Close()
		buf := make([]byte, 64*64*3)
		var frames [][]byte
		for {
			if err := d.ReadFrame(buf); err != nil {
				break
			}
			frames = append(frames, append([]byte(nil), buf...))
		}
		return frames
	}
	all := read(-1, -1)
	if len(all) != 60 {
		t.Fatalf("full decode = %d frames, want 60", len(all))
	}
	for _, r := range [][2]int{{25, 29}, {0, 2}, {58, 59}} {
		got := read(r[0], r[1])
		want := all[r[0] : r[1]+1]
		if len(got) != len(want) {
			t.Fatalf("range %v = %d frames, want %d", r, len(got), len(want))
		}
		for i := range got {
			if !bytes.Equal(got[i], want[i]) {
				t.Fatalf("range %v frame %d differs", r, i)
			}
		}
	}
	if n := len(read(40, -1)); n != 20 {
		t.Fatalf("start-only = %d frames, want 20", n)
	}
	if n := len(read(-1, 4)); n != 5 {
		t.Fatalf("end-only = %d frames, want 5", n)
	}
}
