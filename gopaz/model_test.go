package main

import (
	"os"
	"path/filepath"
	"testing"
)

func hasTile(tiles [][2]int, w, h int) bool {
	for _, t := range tiles {
		if t[0] == w && t[1] == h {
			return true
		}
	}
	return false
}

// TestModelDefaults checks model ranges, tile tables, and default overlap.
func TestModelDefaults(t *testing.T) {
	if len(ModelKeys()) != 10 {
		t.Fatalf("模型数量 = %d, want 10", len(ModelKeys()))
	}
	if !hasTile(ModelRegistry()["proteus"].TileHW, 672, 576) {
		t.Fatalf("proteus 缺少 672x576")
	}
	if !hasTile(ModelRegistry()["apollo"].TileHW, 1344, 1152) {
		t.Fatalf("apollo 缺少 1344x1152")
	}
	if got := ModelRegistry()["aion"].BlockOverlapOrDefault(); got != 32 {
		t.Fatalf("aion overlap = %d, want 32", got)
	}
	chf := ModelRegistry()["chronos-fast"]
	if !chf.Timestep || chf.OutFrames != 8 {
		t.Fatalf("chronos-fast timestep=%v out=%d, want true/8", chf.Timestep, chf.OutFrames)
	}
	if !hasTile(chf.TileHW, 384, 480) || hasTile(chf.TileHW, 1056, 1088) {
		t.Fatalf("chronos-fast tiles = %v", chf.TileHW)
	}
	dir := t.TempDir()
	p := filepath.Join(dir, "chf-v3-fp16-480x384-ox.tz")
	if err := os.WriteFile(p, []byte("tz"), 0o644); err != nil {
		t.Fatal(err)
	}
	got, err := chf.TZPath(dir, 384, 480, 1)
	if err != nil {
		t.Fatal(err)
	}
	if filepath.Base(got) != "chf-v3-fp16-480x384-ox.tz" {
		t.Fatalf("chronos-fast path = %s", filepath.Base(got))
	}
	if got := ModelRegistry()["proteus"].BlockOverlapOrDefault(); got != 48 {
		t.Fatalf("proteus overlap = %d, want 48", got)
	}
}

// TestModelTilesByScale checks scale-specific tile tables and file names.
func TestModelTilesByScale(t *testing.T) {
	nyx := ModelRegistry()["nyx"]
	if !hasTile(nyx.Tiles(1), 1024, 1088) {
		t.Fatal("nyx 1x 缺少 1024x1088")
	}
	if hasTile(nyx.Tiles(1), 1024, 768) {
		t.Fatal("nyx 1x 不应包含 1024x768")
	}
	if !hasTile(nyx.Tiles(2), 1024, 768) {
		t.Fatal("nyx 2x 缺少 1024x768")
	}
	if hasTile(nyx.Tiles(2), 1024, 1088) {
		t.Fatal("nyx 2x 不应包含 1024x1088")
	}
	nxf := ModelRegistry()["nyx-fast"]
	if !hasTile(nxf.Tiles(1), 672, 576) {
		t.Fatal("nyx-fast 缺少 672x576")
	}
	dir := t.TempDir()
	p := filepath.Join(dir, "nyx-v3-fgnet-fp16-768x1024-2x-ox.tz")
	if err := os.WriteFile(p, []byte("tz"), 0o644); err != nil {
		t.Fatal(err)
	}
	got, err := nyx.TZPath(dir, 1024, 768, 2)
	if err != nil {
		t.Fatal(err)
	}
	if filepath.Base(got) != "nyx-v3-fgnet-fp16-768x1024-2x-ox.tz" {
		t.Fatalf("nyx 2x path = %s", filepath.Base(got))
	}
}

// TestRheaScales checks Rhea/Rhea XL output scales and native 4x files.
func TestRheaScales(t *testing.T) {
	for _, key := range []string{"rhea", "rhea-xl"} {
		m := ModelRegistry()[key]
		for _, s := range []int{1, 2, 4} {
			if !containsInt(m.Scales, s) {
				t.Fatalf("%s missing scale %d", key, s)
			}
			if got := m.NativeScaleFor(s); got != 4 {
				t.Fatalf("%s native scale for %d = %d, want 4", key, s, got)
			}
		}
		dir := t.TempDir()
		prefix := "rhea-v1-fgnet"
		if key == "rhea-xl" {
			prefix = "rxl-v1-fgnet"
		}
		p := filepath.Join(dir, prefix+"-fp16-256x352-4x-ox.tz")
		if err := os.WriteFile(p, []byte("tz"), 0o644); err != nil {
			t.Fatal(err)
		}
		got, err := m.TZPath(dir, 352, 256, m.NativeScaleFor(1))
		if err != nil {
			t.Fatal(err)
		}
		if filepath.Base(got) != filepath.Base(p) {
			t.Fatalf("%s 1x path = %s, want %s", key, filepath.Base(got), filepath.Base(p))
		}
	}
}

// TestModelNPUFlags checks the OpenVINO NPU capability flags.
func TestModelNPUFlags(t *testing.T) {
	if !ModelRegistry()["aion"].NPUUnsupported {
		t.Fatal("aion should be NPUUnsupported")
	}
	for _, key := range []string{"proteus", "gaia", "gaia-cg", "apollo", "nyx", "nyx-fast"} {
		if ModelRegistry()[key].NPUUnsupported {
			t.Fatalf("%s should run on the NPU", key)
		}
	}
}

// TestModelAvailable checks drop-in model folder detection.
func TestModelAvailable(t *testing.T) {
	dir := t.TempDir()
	m := ModelRegistry()["apollo"]
	if m.Available(dir) {
		t.Fatal("empty dir should not be available")
	}
	if err := os.MkdirAll(filepath.Join(dir, "apollo"), 0o755); err != nil {
		t.Fatal(err)
	}
	if m.Available(dir) {
		t.Fatal("empty subdirectory should not be available")
	}
	p := filepath.Join(dir, "apollo", "apo-v8-fp16-576x672-ox.onnx")
	if err := os.WriteFile(p, []byte("onnx"), 0o644); err != nil {
		t.Fatal(err)
	}
	if !m.Available(dir) {
		t.Fatal("subdirectory model should be available")
	}
	flat := t.TempDir()
	p = filepath.Join(flat, "apo-v8-fp16-576x672-ox.tz")
	if err := os.WriteFile(p, []byte("tz"), 0o644); err != nil {
		t.Fatal(err)
	}
	if !m.Available(flat) {
		t.Fatal("flat layout model should be available")
	}
	aion := ModelRegistry()["aion"]
	if aion.Available(t.TempDir()) {
		t.Fatal("missing aion should not be available")
	}
}

// TestModelAutoFile checks the parameter estimation model wiring.
func TestModelAutoFile(t *testing.T) {
	for _, key := range []string{"proteus", "nyx", "nyx-fast"} {
		if ModelRegistry()[key].AutoFile == "" {
			t.Fatalf("%s should declare an auto parameter model", key)
		}
	}
	for _, key := range []string{"gaia", "gaia-cg", "apollo", "aion", "chronos-fast"} {
		if ModelRegistry()[key].AutoFile != "" {
			t.Fatalf("%s should not declare an auto parameter model", key)
		}
	}
}

// TestProteusParamRanges checks that every Proteus parameter allows negative values.
func TestProteusParamRanges(t *testing.T) {
	for _, p := range ModelRegistry()["proteus"].Params {
		if p.Min != -1 || p.Max != 1 {
			t.Fatalf("%s range = %v..%v, want -1..1", p.Key, p.Min, p.Max)
		}
	}
}

// TestRheaRecoverOriginalDetail checks the Rhea post-process blend control:
// it is declared for Rhea and Rhea XL only, outside the params tensor.
func TestRheaRecoverOriginalDetail(t *testing.T) {
	for _, key := range []string{"rhea", "rhea-xl"} {
		m := ModelRegistry()[key]
		if !m.HasParam(RecoverOriginalDetailKey) {
			t.Fatalf("%s missing %s", key, RecoverOriginalDetailKey)
		}
		for _, p := range m.Params {
			if p.Key != RecoverOriginalDetailKey {
				continue
			}
			if p.Tensor != -1 || p.Min != 0 || p.Max != 1 {
				t.Fatalf("%s %s = tensor %d range %v..%v, want -1 0..1", key, p.Key, p.Tensor, p.Min, p.Max)
			}
		}
		if got := tensorParamSlots(m); got != 6 {
			t.Fatalf("%s tensor slots = %d, want 6", key, got)
		}
	}
	for _, key := range []string{"proteus", "gaia", "nyx", "nyx-fast"} {
		if ModelRegistry()[key].HasParam(RecoverOriginalDetailKey) {
			t.Fatalf("%s should not have %s", key, RecoverOriginalDetailKey)
		}
	}
	if got := tensorParamSlots(ModelRegistry()["proteus"]); got != 6 {
		t.Fatalf("proteus tensor slots = %d, want 6", got)
	}
	if got := tensorParamSlots(ModelRegistry()["gaia"]); got != 6 {
		t.Fatalf("gaia tensor slots = %d, want 6", got)
	}
}

// TestNyxParamRanges checks that every Nyx parameter matches the Topaz filter range.
func TestNyxParamRanges(t *testing.T) {
	for _, key := range []string{"nyx", "nyx-fast"} {
		for _, p := range ModelRegistry()[key].Params {
			if p.Min != -1 || p.Max != 1 {
				t.Fatalf("%s %s range = %v..%v, want -1..1", key, p.Key, p.Min, p.Max)
			}
		}
	}
}
