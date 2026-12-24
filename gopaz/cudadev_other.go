//go:build !windows

package main

import (
	"os/exec"
	"strings"
)

// cudaDevices lists CUDA devices on Linux via nvidia-smi, since there is no
// portable equivalent of the nvcuda.dll driver API here. An empty list means
// nvidia-smi is absent or the driver did not respond.
func cudaDevices() []deviceInfo {
	out, err := exec.Command("nvidia-smi", "--query-gpu=index,name", "--format=csv,noheader").Output()
	if err != nil {
		return nil
	}
	var devs []deviceInfo
	for _, line := range strings.Split(string(out), "\n") {
		idx, name, ok := strings.Cut(strings.TrimSpace(line), ", ")
		if !ok {
			continue
		}
		devs = append(devs, deviceInfo{ID: idx, Display: name})
	}
	return devs
}