package main

import (
	"fmt"
	"math"
)

// resolveOutputSize returns the final enhancement output size. When width and
// height are both zero the size follows the requested scale. When only one is
// set, the other follows the input aspect ratio. Explicit sizes must be even so
// 4:2:0 encoders accept them.
func resolveOutputSize(fw, fh, scale, width, height int) (int, int, error) {
	if fw <= 0 || fh <= 0 {
		return 0, 0, fmt.Errorf("invalid input size %dx%d", fw, fh)
	}
	if width < 0 || height < 0 {
		return 0, 0, fmt.Errorf("output resolution cannot be negative")
	}
	if width%2 != 0 || height%2 != 0 {
		return 0, 0, fmt.Errorf("output width and height must be even")
	}
	switch {
	case width > 0 && height > 0:
		return width, height, nil
	case width > 0:
		h := evenRound(float64(width) * float64(fh) / float64(fw))
		return width, h, nil
	case height > 0:
		w := evenRound(float64(height) * float64(fw) / float64(fh))
		return w, height, nil
	default:
		if scale <= 0 {
			return 0, 0, fmt.Errorf("invalid scale %d", scale)
		}
		return fw * scale, fh * scale, nil
	}
}

// evenRound rounds v to the nearest positive even integer.
func evenRound(v float64) int {
	n := int(math.Round(v/2)) * 2
	if n < 2 {
		n = 2
	}
	return n
}
