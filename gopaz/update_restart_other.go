//go:build !linux

package main

import "os/exec"

// detachProcess is a no-op outside Linux; automatic updates target the Linux AppImage.
func detachProcess(cmd *exec.Cmd) {}
