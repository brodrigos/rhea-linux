package main

import (
	"fmt"
	"strconv"
	"strings"
)

// Provider identifies the ONNX Runtime execution provider.
type Provider string

const (
	ProviderAuto     Provider = "auto"
	ProviderCPU      Provider = "cpu"
	ProviderCUDA     Provider = "cuda"
	ProviderTensorRT Provider = "tensorrt"
	ProviderDML      Provider = "dml"
	ProviderOpenVINO Provider = "openvino"
)

// autoProvider resolves the automatic provider: TensorRT when both the
// TensorRT libraries and the ONNX Runtime TensorRT provider are installed,
// else CUDA.
func autoProvider() Provider {
	if hasTensorRTRuntime() && ProviderAvailable(ProviderTensorRT) {
		return ProviderTensorRT
	}
	return ProviderCUDA
}

// normalizeProvider validates a provider name and resolves auto.
func normalizeProvider(value string) (Provider, error) {
	switch strings.ToLower(strings.TrimSpace(value)) {
	case "", "auto":
		return autoProvider(), nil
	case "cpu":
		return ProviderCPU, nil
	case "cuda":
		return ProviderCUDA, nil
	case "tensorrt", "trt":
		return ProviderTensorRT, nil
	case "dml", "directml":
		return ProviderDML, nil
	case "openvino", "ov":
		return ProviderOpenVINO, nil
	default:
		return "", fmt.Errorf("unknown provider %q; use cuda, tensorrt, dml, openvino, or cpu", value)
	}
}

// providerAPIVersion returns the ORT C API version supported by the provider runtime.
func providerAPIVersion(p Provider) uint32 {
	switch p {
	case ProviderDML, ProviderOpenVINO:
		return 24
	default:
		return 31
	}
}

// providerNeedsCUDA reports whether the provider uses the CUDA execution provider.
func providerNeedsCUDA(p Provider) bool {
	return p == ProviderCUDA || p == ProviderTensorRT
}

// providerSingleThreaded reports whether a provider session requires serial
// inference. TensorRT enhancement uses one session per worker (see
// providerSessionPerWorker) instead of sharing the session.
func providerSingleThreaded(p Provider) bool {
	return p == ProviderTensorRT || p == ProviderDML
}

// providerSessionPerWorker reports whether every worker needs its own session.
// TensorRT sessions cannot run concurrently, so TensorRT enhancement runs one
// session per worker instead of sharing a session.
func providerSessionPerWorker(p Provider, kind Kind) bool {
	return p == ProviderTensorRT && kind == KindEnhance
}

// providerDefaultWorkers returns the automatic worker count for a provider.
func providerDefaultWorkers(p Provider, kind Kind, device string) int {
	if p != ProviderOpenVINO {
		return 0
	}
	if strings.EqualFold(device, "NPU") || strings.EqualFold(device, "CPU") || kind == KindInterp {
		return 1
	}
	return 4
}

// autoWorkersNeedFreeGB returns the free VRAM required to use two automatic
// workers. Two enhancement sessions need less memory than other providers.
func autoWorkersNeedFreeGB(k Kind) float64 {
	if k == KindEnhance {
		return 6.0
	}
	return 12.0
}

// autoWorkerCount picks the automatic worker count from free GPU memory.
// freeGB <= 0 means the free memory could not be measured.
func autoWorkerCount(k Kind, freeGB float64) int {
	if freeGB > 0 && freeGB < autoWorkersNeedFreeGB(k) {
		return 1
	}
	return 2
}

// deviceIndex parses a non-negative numeric device index; empty means 0.
func deviceIndex(value string) (int, error) {
	value = strings.TrimSpace(value)
	if value == "" {
		return 0, nil
	}
	id, err := strconv.Atoi(value)
	if err != nil || id < 0 {
		return 0, fmt.Errorf("invalid device index %q", value)
	}
	return id, nil
}

// openVINODevice returns a validated OpenVINO device string.
func openVINODevice(value string) (string, error) {
	value = strings.TrimSpace(value)
	if value == "" {
		return "GPU.0", nil
	}
	upper := strings.ToUpper(value)
	switch {
	case upper == "NPU", upper == "CPU", upper == "GPU", strings.HasPrefix(upper, "GPU."):
		return upper, nil
	default:
		return "", fmt.Errorf("invalid OpenVINO device %q; use GPU.0, GPU.1, NPU, or CPU", value)
	}
}
