package main

import (
	"io"
	"sync"
)

type frameReader struct {
	ch   chan *Frame
	free chan *Frame
	done chan struct{}
	once sync.Once
	wg   sync.WaitGroup
	mu   sync.Mutex
	err  error
}

func startFrameReader(dec *VideoDecoder, w, h, total int) *frameReader {
	r := &frameReader{ch: make(chan *Frame, 2), done: make(chan struct{})}
	r.wg.Add(1)
	go r.run(dec, w, h, total)
	return r
}

// startFrameReaderPooled is like startFrameReader but preallocates poolSize
// frames that are reused through Release, so the reader does not allocate a
// new frame per decoded picture.
func startFrameReaderPooled(dec *VideoDecoder, w, h, total, poolSize int) *frameReader {
	r := &frameReader{ch: make(chan *Frame, 2), free: make(chan *Frame, poolSize), done: make(chan struct{})}
	for range poolSize {
		r.free <- NewFrame(w, h)
	}
	r.wg.Add(1)
	go r.run(dec, w, h, total)
	return r
}

func (r *frameReader) run(dec *VideoDecoder, w, h, total int) {
	defer r.wg.Done()
	defer close(r.ch)
	buf := make([]byte, w*h*3)
	for read := 0; total <= 0 || read < total; read++ {
		var f *Frame
		if r.free != nil {
			select {
			case f = <-r.free:
			case <-r.done:
				return
			}
		}
		if err := dec.ReadFrame(buf); err != nil {
			if err != io.EOF {
				select {
				case <-r.done:
				default:
					r.mu.Lock()
					r.err = err
					r.mu.Unlock()
				}
			}
			return
		}
		if f == nil {
			f = FromRGB24(buf, w, h)
		} else {
			FromRGB24Into(f, buf)
		}
		select {
		case r.ch <- f:
		case <-r.done:
			return
		}
	}
}

func (r *frameReader) Next() (*Frame, bool) {
	f, ok := <-r.ch
	return f, ok
}

// Release returns a consumed frame to the reader's free list so it can be
// reused for a later decoded frame.
func (r *frameReader) Release(f *Frame) {
	if f == nil || r.free == nil {
		return
	}
	select {
	case <-r.done:
	case r.free <- f:
	default:
	}
}

func (r *frameReader) Stop() {
	r.once.Do(func() { close(r.done) })
}

func (r *frameReader) Err() error {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.err
}

type outFrame struct {
	f    *Frame
	inv  []float32
	rgb  []byte
	pool *rgbBufferPool
}

type frameWriter struct {
	ch  chan outFrame
	enc *VideoEncoder
	wg  sync.WaitGroup
	err error
}

func startFrameWriter(enc *VideoEncoder) *frameWriter {
	w := &frameWriter{ch: make(chan outFrame, 4), enc: enc}
	w.wg.Add(1)
	go w.run()
	return w
}

func (w *frameWriter) run() {
	defer w.wg.Done()
	for of := range w.ch {
		if of.rgb != nil {
			if w.err == nil {
				w.err = w.enc.WriteFrame(of.rgb)
			}
			of.pool.put(of.rgb)
			continue
		}
		if w.err != nil {
			continue
		}
		var buf []byte
		if of.inv != nil {
			buf = of.f.ToRGB24Norm(of.inv)
		} else {
			buf = of.f.ToRGB24()
		}
		if err := w.enc.WriteFrame(buf); err != nil {
			w.err = err
		}
	}
}

func (w *frameWriter) Write(f *Frame) {
	w.ch <- outFrame{f: f}
}

// WriteRGB queues ready RGB24 bytes for encoding. The writer returns buf to
// pool after ffmpeg has consumed it.
func (w *frameWriter) WriteRGB(buf []byte, pool *rgbBufferPool) {
	w.ch <- outFrame{rgb: buf, pool: pool}
}

func (w *frameWriter) WriteNorm(f *Frame, inv []float32) {
	w.ch <- outFrame{f: f, inv: inv}
}

func (w *frameWriter) Close() error {
	close(w.ch)
	w.wg.Wait()
	return w.err
}
