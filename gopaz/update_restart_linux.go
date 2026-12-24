//go:build linux

package main

import (
	"os/exec"
	"syscall"
)

// detachProcess starts the updated app in its own session so it survives the
// current process exiting.
func detachProcess(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
}
