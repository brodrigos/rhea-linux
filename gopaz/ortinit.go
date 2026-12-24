package main

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
)

// providerRuntimeDirs returns the runtime subdirectories a provider needs in
// the modular layout. CUDA, TensorRT and CPU share the CUDA ORT build.
func providerRuntimeDirs(provider Provider) []string {
	nvidia := filepath.Join("runtime", "NVIDIA")
	switch provider {
	case ProviderCUDA, ProviderCPU:
		return []string{filepath.Join(nvidia, "CUDA"), filepath.Join(nvidia, "Compute")}
	case ProviderTensorRT:
		return []string{
			filepath.Join(nvidia, "CUDA"),
			filepath.Join(nvidia, "TensorRT"),
			filepath.Join(nvidia, "TensorRT", "tensorrt_libs"),
			filepath.Join(nvidia, "Compute"),
		}
	case ProviderDML:
		return []string{filepath.Join("runtime", "DirectML")}
	case ProviderOpenVINO:
		return []string{filepath.Join("runtime", "OpenVINO"), filepath.Join("runtime", "OpenVINO", "libs")}
	}
	return nil
}

// ortCUDAProviderPresent reports whether the CUDA provider library sits next
// to the ORT library. CPU-only ORT builds cannot run the CUDA provider.
func ortCUDAProviderPresent(ortPath string) bool {
	dir := filepath.Dir(ortPath)
	for _, name := range []string{"libonnxruntime_providers_cuda.so", "onnxruntime_providers_cuda.dll"} {
		if fileExists(filepath.Join(dir, name)) {
			return true
		}
	}
	return false
}

// ortCandidateUsable reports whether an ORT library can run a provider.
// CUDA and TensorRT require the CUDA provider library beside the ORT library.
func ortCandidateUsable(provider Provider, ortPath string) bool {
	if providerNeedsCUDA(provider) {
		return ortCUDAProviderPresent(ortPath)
	}
	return true
}

// runtimeDir returns the external runtime root from GOPAZ_RUNTIME_DIR. It
// uses the same layout as the bundled runtime/ folder (NVIDIA/..., DirectML/...).
func runtimeDir() string {
	return strings.TrimSpace(os.Getenv("GOPAZ_RUNTIME_DIR"))
}

// runtimeSub joins a runtime subdirectory ("runtime/NVIDIA/CUDA") to an
// external runtime root, dropping the leading "runtime" segment.
func runtimeSub(root, sub string) string {
	rel := strings.TrimPrefix(sub, "runtime"+string(filepath.Separator))
	return filepath.Join(root, rel)
}

// ortDllCandidates returns onnxruntime.dll lookup paths for a provider.
// The CPU provider accepts any bundled ORT build.
func ortDllCandidates(provider Provider) []string {
	var cands []string
	if v := os.Getenv("GOPAZ_ORT_DLL"); v != "" {
		cands = append(cands, v)
	}
	if root := runtimeDir(); root != "" {
		subs := providerRuntimeDirs(provider)
		if provider == ProviderCPU {
			subs = append(subs, providerRuntimeDirs(ProviderDML)...)
			subs = append(subs, providerRuntimeDirs(ProviderOpenVINO)...)
		}
		if provider != ProviderCUDA && provider != ProviderCPU {
			subs = append(subs, filepath.Join("ort-dll", string(provider)))
		}
		for _, sub := range subs {
			cands = append(cands, filepath.Join(runtimeSub(root, sub), ortLibName()))
		}
	}
	var bases []string
	if exe, err := os.Executable(); err == nil {
		bases = append(bases, filepath.Dir(exe))
	}
	if wd, err := os.Getwd(); err == nil {
		bases = append(bases, wd)
	}
	for _, base := range bases {
		for _, sub := range providerRuntimeDirs(provider) {
			cands = append(cands, filepath.Join(base, sub, ortLibName()))
		}
		if provider == ProviderCPU {
			for _, p := range []Provider{ProviderDML, ProviderOpenVINO} {
				for _, sub := range providerRuntimeDirs(p) {
					cands = append(cands, filepath.Join(base, sub, ortLibName()))
				}
			}
		}
		if provider != ProviderCUDA && provider != ProviderCPU {
			cands = append(cands, filepath.Join(base, "ort-dll", string(provider), ortLibName()))
		} else {
			cands = append(cands, filepath.Join(base, "ort-dll", ortLibName()), filepath.Join(base, ortLibName()))
		}
	}
	usable := cands[:0]
	for _, c := range cands {
		if ortCandidateUsable(provider, c) {
			usable = append(usable, c)
		}
	}
	return usable
}

// ProviderAvailable reports whether the runtime files of a provider are present.
// Bundled runtime folders and system-installed libraries both count.
func ProviderAvailable(provider Provider) bool {
	if v := strings.TrimSpace(os.Getenv("GOPAZ_ORT_DLL")); v != "" {
		return ortCandidateUsable(provider, v)
	}
	if provider == ProviderTensorRT && !hasTensorRTRuntime() {
		return false
	}
	return providerORTPresent(provider)
}

// runtimeBases returns the directories searched for bundled runtime files.
func runtimeBases() []string {
	var bases []string
	if exe, err := os.Executable(); err == nil {
		bases = append(bases, filepath.Dir(exe))
	}
	if wd, err := os.Getwd(); err == nil {
		bases = append(bases, wd)
	}
	return bases
}

// providerORTPresent reports whether an onnxruntime build for the provider is installed.
func providerORTPresent(provider Provider) bool {
	for _, candidate := range ortDllCandidates(provider) {
		if st, err := os.Stat(candidate); err == nil && !st.IsDir() {
			return true
		}
	}
	return false
}

// hasTensorRTRuntime reports whether the TensorRT libraries are installed.
func hasTensorRTRuntime() bool {
	if root := runtimeDir(); root != "" {
		for _, sub := range []string{
			filepath.Join("NVIDIA", "TensorRT", "tensorrt_libs"),
			filepath.Join("NVIDIA", "TensorRT"),
		} {
			for _, name := range tensorRTLibNames() {
				if fileExists(filepath.Join(root, sub, name)) {
					return true
				}
			}
		}
	}
	for _, base := range runtimeBases() {
		for _, sub := range []string{
			filepath.Join("runtime", "NVIDIA", "TensorRT", "tensorrt_libs"),
			filepath.Join("ort-dll", "tensorrt", "tensorrt_libs"),
		} {
			for _, name := range tensorRTLibNames() {
				if fileExists(filepath.Join(base, sub, name)) {
					return true
				}
			}
		}
	}
	for _, name := range tensorRTLibNames() {
		if _, err := exec.LookPath(name); err == nil {
			return true
		}
	}
	return false
}

// initORT locates and initializes the onnxruntime library for a provider.
func initORT(provider Provider) error {
	exeDir := ""
	if exe, err := os.Executable(); err == nil {
		exeDir = filepath.Dir(exe)
	}
	paths := providerPaths(provider, exeDir)
	if len(paths) > 0 {
		os.Setenv(ortLibEnvVar(), strings.Join(paths, string(os.PathListSeparator))+string(os.PathListSeparator)+os.Getenv(ortLibEnvVar()))
	}
	for _, c := range ortDllCandidates(provider) {
		if st, err := os.Stat(c); err == nil && !st.IsDir() {
			if err := Init(c, providerAPIVersion(provider)); err != nil {
				return fmt.Errorf("failed to initialize onnxruntime for %s (%s): %w", provider, c, err)
			}
			Debugf("onnxruntime: %s (%s)", c, provider)
			return nil
		}
	}
	return fmt.Errorf("%s for %s not found under %s or GOPAZ_ORT_DLL", ortLibName(), provider, filepath.Join(exeDir, "runtime"))
}

// providerPaths returns the directories that must be searchable for provider DLLs.
func providerPaths(provider Provider, exeDir string) []string {
	var paths []string
	add := func(p string) {
		if st, err := os.Stat(p); err == nil && st.IsDir() {
			paths = append(paths, p)
		}
	}
	if root := runtimeDir(); root != "" {
		for _, sub := range providerRuntimeDirs(provider) {
			add(runtimeSub(root, sub))
		}
		if provider != ProviderCUDA && provider != ProviderCPU {
			base := filepath.Join(root, "ort-dll", string(provider))
			for _, sub := range []string{"", "tensorrt_libs", "libs"} {
				add(filepath.Join(base, sub))
			}
		}
	}
	if exeDir != "" {
		for _, sub := range providerRuntimeDirs(provider) {
			add(filepath.Join(exeDir, sub))
		}
		for _, sub := range []string{"runtime", "cuda", "cudnn"} {
			add(filepath.Join(exeDir, sub))
		}
		if provider != ProviderCUDA && provider != ProviderCPU {
			base := filepath.Join(exeDir, "ort-dll", string(provider))
			for _, sub := range []string{"", "tensorrt_libs", "libs"} {
				add(filepath.Join(base, sub))
			}
		}
		paths = append(paths, exeDir)
	}
	return paths
}
