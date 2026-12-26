package main

import (
	"fmt"
	"math"
	"sync"
)

// combinedOutputSize returns the enhanced frame size and the padded canvas
// size for the one-pass pipeline. When both canvas sides are set, the frame
// keeps the input aspect ratio and is centered in a black canvas, like the
// Topaz scale+pad chain.
func combinedOutputSize(fw, fh, width, height int) (outW, outH, padW, padH int, err error) {
	if width > 0 && height > 0 {
		if width%2 != 0 || height%2 != 0 {
			return 0, 0, 0, 0, fmt.Errorf("output width and height must be even")
		}
		scale := math.Min(float64(width)/float64(fw), float64(height)/float64(fh))
		outW = evenRound(float64(fw) * scale)
		outH = evenRound(float64(fh) * scale)
		if outW > width {
			outW = width &^ 1
		}
		if outH > height {
			outH = height &^ 1
		}
		return outW, outH, width, height, nil
	}
	outW, outH, err = resolveOutputSize(fw, fh, 1, width, height)
	return outW, outH, 0, 0, err
}

// enhanceSink applies an enhancement model (for example Rhea) to every frame
// of an interpolation run in the same pass. It keeps a moving temporal window
// and writes RGB24 frames sized outW x outH, centered in padW x padH when a
// padding canvas is set.
type enhanceSink struct {
	r         *Runner
	pipe      *enhancePipeline
	writer    *frameWriter
	keepColor bool
	temporal  int
	center    int
	lookAhead int
	ring      []*Frame
	pushed    int
	emitted   int
	padW      int
	padH      int
	padPool   *rgbBufferPool
	hasHRPrev bool

	// The resize, keepColor and padding of one frame run on a goroutine while
	// the next frame is being inferred, so they do not block the GPU.
	finCh   chan finishTask
	finDone []chan struct{}
	finWG   sync.WaitGroup
	stopped bool
}

// finishTask carries the processed canvas and the source frame of one
// output frame to the finisher goroutine.
type finishTask struct {
	raw    *Frame
	center *Frame
	done   chan struct{}
}

// newEnhanceSink creates the enhancement stage for the one-pass pipeline.
func newEnhanceSink(r *Runner, outW, outH int, writer *frameWriter, keepColor bool, padW, padH int) (*enhanceSink, error) {
	temporal := max(r.cfg.Model.Temporal, 1)
	center := r.cfg.Model.CenterIdx
	if center >= temporal {
		center = temporal - 1
	}
	if temporal != 3 || center != 1 {
		return nil, fmt.Errorf("the one-pass pipeline needs a 3-frame enhancement model with center frame 1, got temporal %d center %d", temporal, center)
	}
	s := &enhanceSink{
		r: r, pipe: newEnhancePipeline(r, outW, outH), writer: writer, keepColor: keepColor,
		temporal: temporal, center: center, lookAhead: temporal - center - 1,
		ring: make([]*Frame, temporal+1), padW: padW, padH: padH,
		padPool: newRGBBufferPool(4), finCh: make(chan finishTask, 1),
		hasHRPrev: r.HasInput("hr_prev"),
	}
	s.finWG.Add(1)
	go s.runFinisher()
	return s, nil
}

// runFinisher converts finished canvases to RGB24, pads them and hands them to
// the frame writer, in order.
func (s *enhanceSink) runFinisher() {
	defer s.finWG.Done()
	for t := range s.finCh {
		rgb := s.pipe.finishFrame(t.center, t.raw, s.keepColor)
		if s.padW > s.pipe.outW || s.padH > s.pipe.outH {
			padded := s.padPool.get(s.padW * s.padH * 3)
			x0 := (s.padW - s.pipe.outW) / 2
			y0 := (s.padH - s.pipe.outH) / 2
			row := s.pipe.outW * 3
			for y := 0; y < s.pipe.outH; y++ {
				copy(padded[((y0+y)*s.padW+x0)*3:(y0+y)*s.padW*3+x0*3+row], rgb[y*row:(y+1)*row])
			}
			s.pipe.rgbPool.put(rgb)
			s.writer.WriteRGB(padded, s.padPool)
		} else {
			s.writer.WriteRGB(rgb, s.pipe.rgbPool)
		}
		close(t.done)
	}
}

// frameAt returns the pushed frame at index i with boundary clamping.
func (s *enhanceSink) frameAt(i int) *Frame {
	if i < 0 {
		i = 0
	}
	if i >= s.pushed {
		i = s.pushed - 1
	}
	return s.ring[i%len(s.ring)]
}

// push adds the next interpolated frame and processes every frame whose
// temporal window is complete.
func (s *enhanceSink) push(f *Frame) error {
	s.ring[s.pushed%len(s.ring)] = f
	s.pushed++
	for s.emitted+s.lookAhead < s.pushed {
		if err := s.process(s.emitted); err != nil {
			return err
		}
		s.emitted++
	}
	return nil
}

// flush processes the remaining frames at the end of the input and waits for
// the finisher to write all of them.
func (s *enhanceSink) flush() error {
	for s.emitted < s.pushed {
		if err := s.process(s.emitted); err != nil {
			return err
		}
		s.emitted++
	}
	s.stop()
	return nil
}

// stop waits for every queued output frame and stops the finisher. It must run
// before the frame writer closes, and it is safe to call more than once.
func (s *enhanceSink) stop() {
	if s.stopped {
		return
	}
	s.stopped = true
	for _, d := range s.finDone {
		<-d
	}
	s.finDone = nil
	close(s.finCh)
	s.finWG.Wait()
}

// process runs the enhancement model for frame idx and queues the result.
func (s *enhanceSink) process(idx int) error {
	win := make([]*Frame, s.temporal)
	for j := range win {
		win[j] = s.frameAt(idx - s.center + j)
	}
	current := s.frameAt(idx)
	if s.r.autoSess != nil && s.center > 0 {
		if err := s.r.autoParams(win[s.center-1], win[s.center]); err != nil {
			Warnf("auto parameters failed: %v", err)
		}
	}
	needTemporal := s.hasHRPrev
	if needTemporal && s.r.prevHR == nil {
		ns := s.r.NativeScale()
		s.r.ResetTemporal(current.UpscaleBilinear(s.r.cfg.FW*ns, s.r.cfg.FH*ns))
	}
	// The canvas of frame idx-2 is reused now; wait until its finisher is done.
	if len(s.finDone) >= 2 {
		<-s.finDone[0]
		s.finDone = s.finDone[1:]
	}
	raw, err := s.pipe.processFrame(win, s.pipe.execTile)
	if err != nil {
		return err
	}
	done := make(chan struct{})
	s.finCh <- finishTask{raw: raw, center: current, done: done}
	s.finDone = append(s.finDone, done)
	if needTemporal {
		s.r.SetPrevOutput(raw)
	}
	return nil
}
