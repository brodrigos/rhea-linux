package main

import (
	"os"
	"path/filepath"
	"slices"
	"testing"
)

// TestProviderAvailableOverride checks drop-in provider detection with an explicit ORT.
func TestProviderAvailableOverride(t *testing.T) {
	dir := t.TempDir()
	ort := filepath.Join(dir, "onnxruntime.dll")
	if err := os.WriteFile(ort, []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Setenv("GOPAZ_ORT_DLL", ort)
	// A CPU-only ORT build must not offer CUDA or TensorRT.
	for _, p := range []Provider{ProviderCUDA, ProviderTensorRT} {
		if ProviderAvailable(p) {
			t.Fatalf("%s should need providers_cuda beside the ORT library", p)
		}
	}
	for _, p := range []Provider{ProviderCPU, ProviderDML, ProviderOpenVINO} {
		if !ProviderAvailable(p) {
			t.Fatalf("%s should be available with GOPAZ_ORT_DLL", p)
		}
	}
	if err := os.WriteFile(filepath.Join(dir, "onnxruntime_providers_cuda.dll"), []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	for _, p := range []Provider{ProviderCUDA, ProviderTensorRT, ProviderDML, ProviderOpenVINO, ProviderCPU} {
		if !ProviderAvailable(p) {
			t.Fatalf("%s should be available with GOPAZ_ORT_DLL and providers_cuda", p)
		}
	}
}

// TestProviderRuntimeDirEnv checks external runtime roots via GOPAZ_RUNTIME_DIR.
func TestProviderRuntimeDirEnv(t *testing.T) {
	t.Setenv("GOPAZ_ORT_DLL", "")
	t.Setenv("PATH", t.TempDir())
	t.Chdir(t.TempDir())
	root := t.TempDir()
	t.Setenv("GOPAZ_RUNTIME_DIR", root)
	cudaDir := filepath.Join(root, "NVIDIA", "CUDA")
	if err := os.MkdirAll(cudaDir, 0o755); err != nil {
		t.Fatal(err)
	}
	ort := filepath.Join(cudaDir, "libonnxruntime.so")
	if err := os.WriteFile(ort, []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	if !ProviderAvailable(ProviderCPU) {
		t.Fatal("CPU should be available from GOPAZ_RUNTIME_DIR")
	}
	if ProviderAvailable(ProviderCUDA) {
		t.Fatal("CUDA should need providers_cuda in GOPAZ_RUNTIME_DIR")
	}
	if err := os.WriteFile(filepath.Join(cudaDir, "libonnxruntime_providers_cuda.so"), []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	if !ProviderAvailable(ProviderCUDA) {
		t.Fatal("CUDA should be available from GOPAZ_RUNTIME_DIR with providers_cuda")
	}
	if ProviderAvailable(ProviderTensorRT) {
		t.Fatal("TensorRT should need the TensorRT runtime")
	}
	if ProviderAvailable(ProviderDML) || ProviderAvailable(ProviderOpenVINO) {
		t.Fatal("DML and OpenVINO should not be available from a CUDA-only root")
	}
	// With the TensorRT libraries installed, TensorRT becomes available and
	// auto picks it; an explicit cuda stays CUDA.
	trtDir := filepath.Join(root, "NVIDIA", "TensorRT", "tensorrt_libs")
	if err := os.MkdirAll(trtDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(trtDir, "libnvinfer.so.10"), []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	if !ProviderAvailable(ProviderTensorRT) {
		t.Fatal("TensorRT should be available from GOPAZ_RUNTIME_DIR with the TensorRT libraries")
	}
	for _, value := range []string{"", "auto"} {
		if got, err := normalizeProvider(value); err != nil || got != ProviderTensorRT {
			t.Fatalf("%q with TensorRT runtime = %q, %v", value, got, err)
		}
	}
	if got, err := normalizeProvider("cuda"); err != nil || got != ProviderCUDA {
		t.Fatalf("explicit cuda = %q, %v", got, err)
	}
}

// TestProviderRuntimeDirs checks the modular runtime layout mapping.
func TestProviderRuntimeDirs(t *testing.T) {
	trt := providerRuntimeDirs(ProviderTensorRT)
	for _, want := range []string{
		filepath.Join("runtime", "NVIDIA", "CUDA"),
		filepath.Join("runtime", "NVIDIA", "TensorRT"),
		filepath.Join("runtime", "NVIDIA", "Compute"),
	} {
		if !slices.Contains(trt, want) {
			t.Fatalf("tensorrt dirs %v missing %q", trt, want)
		}
	}
	if len(providerRuntimeDirs(ProviderCUDA)) != 2 {
		t.Fatalf("cuda dirs = %v", providerRuntimeDirs(ProviderCUDA))
	}
	if len(providerRuntimeDirs(ProviderDML)) != 1 {
		t.Fatalf("dml dirs = %v", providerRuntimeDirs(ProviderDML))
	}
	ov := providerRuntimeDirs(ProviderOpenVINO)
	if len(ov) != 2 || ov[1] != filepath.Join(ov[0], "libs") {
		t.Fatalf("openvino dirs = %v", ov)
	}
}

// TestNormalizeProvider checks provider aliases and API versions.
func TestNormalizeProvider(t *testing.T) {
	// Hermetic: no TensorRT runtime, so auto resolves to CUDA.
	t.Setenv("GOPAZ_ORT_DLL", "")
	t.Setenv("GOPAZ_RUNTIME_DIR", t.TempDir())
	t.Setenv("PATH", t.TempDir())
	t.Chdir(t.TempDir())
	cases := []struct {
		value string
		want  Provider
		bad   bool
	}{
		{"", ProviderCUDA, false},
		{"auto", ProviderCUDA, false},
		{"cuda", ProviderCUDA, false},
		{"tensorrt", ProviderTensorRT, false},
		{"trt", ProviderTensorRT, false},
		{"dml", ProviderDML, false},
		{"directml", ProviderDML, false},
		{"openvino", ProviderOpenVINO, false},
		{"ov", ProviderOpenVINO, false},
		{"cpu", ProviderCPU, false},
		{"unknown", "", true},
	}
	for _, c := range cases {
		got, err := normalizeProvider(c.value)
		if c.bad {
			if err == nil {
				t.Fatalf("%q: expected an error", c.value)
			}
			continue
		}
		if err != nil || got != c.want {
			t.Fatalf("%q: got %q, %v", c.value, got, err)
		}
	}
	if providerAPIVersion(ProviderDML) != 24 || providerAPIVersion(ProviderOpenVINO) != 24 || providerAPIVersion(ProviderCUDA) != 31 {
		t.Fatal("unexpected provider API versions")
	}
}

// TestProviderDevices checks numeric and OpenVINO device parsing.
func TestProviderDevices(t *testing.T) {
	if id, err := deviceIndex(""); err != nil || id != 0 {
		t.Fatalf("empty device = %d, %v", id, err)
	}
	if id, err := deviceIndex("1"); err != nil || id != 1 {
		t.Fatalf("device = %d, %v", id, err)
	}
	if id, err := deviceIndex(" 3 "); err != nil || id != 3 {
		t.Fatalf("padded device = %d, %v", id, err)
	}
	if _, err := deviceIndex("-1"); err == nil {
		t.Fatal("negative device should fail")
	}
	if _, err := deviceIndex("GPU.0"); err == nil {
		t.Fatal("non-numeric device should fail")
	}
	if dev, err := openVINODevice(""); err != nil || dev != "GPU.0" {
		t.Fatalf("default OpenVINO device = %q, %v", dev, err)
	}
	if dev, err := openVINODevice("npu"); err != nil || dev != "NPU" {
		t.Fatalf("OpenVINO NPU device = %q, %v", dev, err)
	}
	if _, err := openVINODevice("TPU"); err == nil {
		t.Fatal("unknown OpenVINO device should fail")
	}
}

// TestProviderSingleThreaded checks which providers require serial inference.
func TestProviderSingleThreaded(t *testing.T) {
	cases := []struct {
		provider Provider
		want     bool
	}{
		{ProviderCUDA, false},
		{ProviderTensorRT, true},
		{ProviderDML, true},
		{ProviderOpenVINO, false},
		{ProviderCPU, false},
	}
	for _, c := range cases {
		if got := providerSingleThreaded(c.provider); got != c.want {
			t.Fatalf("%s: got %v, want %v", c.provider, got, c.want)
		}
	}
}

// TestProviderSessionPerWorker checks which provider/kind combinations need
// one session per worker.
func TestProviderSessionPerWorker(t *testing.T) {
	cases := []struct {
		provider Provider
		kind     Kind
		want     bool
	}{
		{ProviderTensorRT, KindEnhance, true},
		{ProviderTensorRT, KindInterp, false},
		{ProviderCUDA, KindEnhance, false},
		{ProviderDML, KindEnhance, false},
		{ProviderOpenVINO, KindEnhance, false},
	}
	for _, c := range cases {
		if got := providerSessionPerWorker(c.provider, c.kind); got != c.want {
			t.Fatalf("%v %v: got %v, want %v", c.provider, c.kind, got, c.want)
		}
	}
}

// TestProviderDefaultWorkers checks the automatic OpenVINO worker count.
func TestProviderDefaultWorkers(t *testing.T) {
	cases := []struct {
		provider Provider
		kind     Kind
		device   string
		want     int
	}{
		{ProviderOpenVINO, KindEnhance, "GPU.0", 4},
		{ProviderOpenVINO, KindEnhance, "NPU", 1},
		{ProviderOpenVINO, KindEnhance, "CPU", 1},
		{ProviderOpenVINO, KindInterp, "GPU.0", 1},
		{ProviderCUDA, KindEnhance, "", 0},
		{ProviderTensorRT, KindInterp, "", 0},
		{ProviderDML, KindEnhance, "1", 0},
	}
	for _, c := range cases {
		if got := providerDefaultWorkers(c.provider, c.kind, c.device); got != c.want {
			t.Fatalf("%s %s: got %d, want %d", c.provider, c.device, got, c.want)
		}
	}
}

// TestAutoWorkerCount checks the free-VRAM guard for automatic workers.
func TestAutoWorkerCount(t *testing.T) {
	cases := []struct {
		kind   Kind
		freeGB float64
		want   int
	}{
		{KindEnhance, 0, 2},
		{KindEnhance, 4.4, 1},
		{KindEnhance, 6.0, 2},
		{KindInterp, 8.0, 1},
		{KindInterp, 12.0, 2},
	}
	for _, c := range cases {
		if got := autoWorkerCount(c.kind, c.freeGB); got != c.want {
			t.Errorf("autoWorkerCount(%v, %.1f) = %d, want %d", c.kind, c.freeGB, got, c.want)
		}
	}
}
