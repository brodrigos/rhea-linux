//go:build !(linux && desktop && cgo)

package main

import "fmt"

// desktopUIAvailable reports whether this build opens a native window.
func desktopUIAvailable() bool { return false }

// closeDesktopWindow is only implemented by the Linux desktop build.
func closeDesktopWindow() {}

// showDesktopWindow is only implemented by the Linux desktop build.
func showDesktopWindow(url string) error {
	return fmt.Errorf("desktop window is not available in this build")
}
