package main

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"unicode/utf8"
)

func TestNormalizePresetName(t *testing.T) {
	if got, err := normalizePresetName("  Rhea 2x  "); err != nil || got != "Rhea 2x" {
		t.Fatalf("normalizePresetName trim = %q, %v", got, err)
	}
	for _, bad := range []string{"", "   ", "a/b", "a:b", "CON", strings.Repeat("a", 65)} {
		if _, err := normalizePresetName(bad); err == nil {
			t.Errorf("normalizePresetName(%q) succeeded, want error", bad)
		}
	}
	ok := strings.Repeat("é", 64)
	if _, err := normalizePresetName(ok); err != nil {
		t.Fatalf("64-rune name rejected: %v", err)
	}
}

func TestNormalizePresetSettingsModel(t *testing.T) {
	if _, err := normalizePresetSettings(PresetSettings{Model: "nope"}); err == nil {
		t.Fatal("unknown model accepted")
	}
	out, err := normalizePresetSettings(PresetSettings{Model: "rhea", Scale: 3, Width: 1279, Height: 1, Auto: true, Sensitivity: 50})
	if err != nil {
		t.Fatal(err)
	}
	if out.Model != "rhea" || out.Scale != 2 || out.Width != 1278 || out.Height != 0 {
		t.Fatalf("rhea normalize = %+v", out)
	}
	if !out.Auto {
		t.Fatal("rhea should support auto params")
	}
	if out.Sensitivity != 10 || out.Factor != 2 {
		t.Fatalf("enhance fields changed: %+v", out)
	}
	out, err = normalizePresetSettings(PresetSettings{Model: "rhea", Scale: 4})
	if err != nil || out.Scale != 4 {
		t.Fatalf("rhea scale 4 = %d, %v", out.Scale, err)
	}

	// Params clamp to the model range in GUI units and undeclared keys drop.
	model, _ := GetModel("rhea")
	if len(model.Params) == 0 {
		t.Fatal("rhea has no params")
	}
	p := model.Params[0]
	in := PresetSettings{Model: "rhea", Params: map[string]float64{
		p.Key:   1e6,
		"bogus": 12,
	}}
	out, err = normalizePresetSettings(in)
	if err != nil {
		t.Fatal(err)
	}
	if got := out.Params[p.Key]; got != p.Max*100 {
		t.Fatalf("param %s = %v, want max %v", p.Key, got, p.Max*100)
	}
	if len(out.Params) != len(model.Params) {
		t.Fatalf("params keys = %d, want %d", len(out.Params), len(model.Params))
	}
	if _, ok := out.Params["bogus"]; ok {
		t.Fatal("unknown param kept")
	}

	out, err = normalizePresetSettings(PresetSettings{Model: "apollo", Scale: 4, Factor: 99, Sensitivity: -5, Auto: true, Width: 1280})
	if err != nil {
		t.Fatal(err)
	}
	if out.Scale != 0 || out.Width != 0 || out.Auto || out.Factor != 16 || out.Sensitivity != 0 || out.KColor != 1 || out.SceneThreshold != 6.5 || len(out.Params) != 0 {
		t.Fatalf("interp normalize = %+v", out)
	}

	// A factor the GUI does not offer falls back to 2x; interp ignores enhance-only fields.
	out, err = normalizePresetSettings(PresetSettings{Model: "apollo", Factor: 5, Sensitivity: 150, KColor: 0, SceneThreshold: 12})
	if err != nil {
		t.Fatal(err)
	}
	if out.Factor != 2 || out.Sensitivity != 100 || out.KColor != 1 || out.SceneThreshold != 6.5 {
		t.Fatalf("interp fallback = %+v", out)
	}
	// Enhance ignores interp-only fields.
	out, err = normalizePresetSettings(PresetSettings{Model: "rhea", Factor: 8, Sensitivity: 40})
	if err != nil || out.Factor != 2 || out.Sensitivity != 10 {
		t.Fatalf("enhance fallback = %+v, %v", out, err)
	}
	// A factor outside 2..16 clamps to a supported factor.
	out, err = normalizePresetSettings(PresetSettings{Model: "apollo", Factor: 1})
	if err != nil || out.Factor != 2 {
		t.Fatalf("factor 1 = %+v, %v", out, err)
	}
}

func TestNormalizePresetSettingsEncoding(t *testing.T) {
	out, err := normalizePresetSettings(PresetSettings{
		Model: "proteus", Encoder: "av1-svt-10bit", Container: ".MKV", Quality: "Mid",
		RateControl: "cbr", Bitrate: 5000, FPS: 60, VMAFTarget: 90, AV1Preset: 4,
		AudioCodec: "aac", AudioBitrate: 192, KColor: 5, SceneThreshold: 12,
		StartFrame: -9, EndFrame: 30, Threads: 99, Workers: -1, VramGB: 500, DeviceVRAMGB: 4,
		Overlap: 9999, Instances: 9, RDT: 0.5, QP: 30,
	})
	if err != nil {
		t.Fatal(err)
	}
	if out.Encoder != "av1-svt-10bit" || out.Container != "mkv" || out.Quality != "Mid" {
		t.Fatalf("encoder fields = %+v", out)
	}
	if out.RateControl != "cq" {
		t.Fatalf("AutoVMAF encoder rateControl = %q, want cq", out.RateControl)
	}
	if out.Bitrate != 1000 || out.FPS != 60 || out.VMAFTarget != 90 || out.AV1Preset != 4 || out.QP != 30 {
		t.Fatalf("rate/quality fields = %+v", out)
	}
	if out.AudioCodec != "aac" || out.AudioBitrate != 192 || out.KColor != 1 || out.SceneThreshold != 12 {
		t.Fatalf("audio/color fields = %+v", out)
	}
	if out.StartFrame != -1 || out.EndFrame != 30 || out.Threads != 16 || out.Workers != 0 {
		t.Fatalf("range/thread fields = %+v", out)
	}
	if out.VramGB != 128 || out.DeviceVRAMGB != 4 || out.Overlap != 2048 || out.Instances != 3 || out.RDT != 0.5 {
		t.Fatalf("memory fields = %+v", out)
	}

	// Invalid values fall back to defaults; an unknown encoder becomes empty.
	out, err = normalizePresetSettings(PresetSettings{
		Model: "proteus", Encoder: "bogus", Container: "mkv", Quality: "Ultra", RateControl: "x",
		Bitrate: 0, FPS: 500, VMAFTarget: 10, AV1Preset: 7, AudioCodec: "mp3", AudioBitrate: 0,
		SceneThreshold: 0, RDT: -3, QP: 60,
	})
	if err != nil {
		t.Fatal(err)
	}
	if out.Encoder != "" || out.Container != "" {
		t.Fatalf("unknown encoder kept: %+v", out)
	}
	if out.Quality != "High" || out.RateControl != "cq" || out.Bitrate != 20 || out.FPS != 0 ||
		out.VMAFTarget != 95 || out.AV1Preset != 8 || out.AudioCodec != "copy" || out.AudioBitrate != 320 ||
		out.SceneThreshold != 6.5 || out.RDT != -1 || out.QP != 0 {
		t.Fatalf("defaults not applied: %+v", out)
	}

	// A minimal imported preset fills missing fields with defaults.
	parsed, err := parsePresetFile([]byte(`{"name":"Min","settings":{"model":"proteus","kcolor":0}}`))
	if err != nil {
		t.Fatal(err)
	}
	min := parsed[0].Settings
	if min.KColor != 0 || min.StartFrame != -1 || min.EndFrame != -1 || min.RDT != -1 || min.Factor != 2 ||
		min.Sensitivity != 10 || min.Scale != 2 || min.Quality != "High" || min.AudioCodec != "copy" ||
		min.AudioBitrate != 320 || min.SceneThreshold != 6.5 || min.VMAFTarget != 95 || min.AV1Preset != 8 {
		t.Fatalf("minimal import = %+v", min)
	}
	parsed, err = parsePresetFile([]byte(`{"name":"Min2","settings":{"model":"apollo"}}`))
	if err != nil {
		t.Fatal(err)
	}
	if parsed[0].Settings.KColor != 1 || parsed[0].Settings.Factor != 2 || parsed[0].Settings.Scale != 0 {
		t.Fatalf("minimal interp import = %+v", parsed[0].Settings)
	}

	// A valid container for a software encoder is kept; an invalid one falls back to mp4.
	out, err = normalizePresetSettings(PresetSettings{Model: "proteus", Encoder: "h264-main-sw", Container: "mkv"})
	if err != nil || out.Container != "mkv" {
		t.Fatalf("h264-main-sw mkv = %q, %v", out.Container, err)
	}
	out, err = normalizePresetSettings(PresetSettings{Model: "proteus", Encoder: "h264-main-sw", Container: "exe"})
	if err != nil || out.Container != "mp4" {
		t.Fatalf("h264-main-sw exe = %q, %v", out.Container, err)
	}
}

func TestSaveDeletePresetPersists(t *testing.T) {
	path := filepath.Join(t.TempDir(), "config.json")
	t.Setenv("GOPAZ_CONFIG", path)
	os.WriteFile(path, []byte(`{"schema":2,"saveState":true,"port":9999,"state":{"provider":"cuda","lang":"zh"}}`), 0o644)

	first := PresetSettings{Model: "rhea", Scale: 4, Encoder: "h264-main-sw", Container: "mkv", Quality: "High"}
	p, list, err := savePreset("  Rhea 4x ", first)
	if err != nil {
		t.Fatal(err)
	}
	if p.Name != "Rhea 4x" || len(list) != 1 || list[0].Name != "Rhea 4x" {
		t.Fatalf("savePreset = %+v, %+v", p, list)
	}

	// Saving with the same name replaces the preset.
	second := PresetSettings{Model: "apollo", Factor: 8}
	_, list, err = savePreset("Rhea 4x", second)
	if err != nil {
		t.Fatal(err)
	}
	if len(list) != 1 || list[0].Settings.Model != "apollo" || list[0].Settings.Factor != 8 {
		t.Fatalf("replace = %+v", list)
	}
	if _, list, err = savePreset("Apollo 8x", second); err != nil || len(list) != 2 {
		t.Fatalf("second preset = %+v, %v", list, err)
	}

	// Other config fields survive the preset writes.
	cfg := loadAppConfig()
	if cfg.Port != 9999 || cfg.State.Provider != "cuda" || cfg.State.Lang != "zh" {
		t.Fatalf("config fields lost: %+v", cfg)
	}
	if len(cfg.Presets) != 2 {
		t.Fatalf("presets on disk = %d, want 2", len(cfg.Presets))
	}

	// Saving UI state keeps presets.
	saveAppState(AppState{Provider: "auto"})
	cfg = loadAppConfig()
	if len(cfg.Presets) != 2 || cfg.State.Provider != "auto" {
		t.Fatalf("saveAppState lost presets: presets=%d provider=%q", len(cfg.Presets), cfg.State.Provider)
	}

	if list, err = deletePreset("Apollo 8x"); err != nil || len(list) != 1 || list[0].Name != "Rhea 4x" {
		t.Fatalf("deletePreset = %+v, %v", list, err)
	}
	if _, err := deletePreset("Apollo 8x"); err == nil {
		t.Fatal("deleting a missing preset succeeded")
	}
	if _, ok := findPreset("Rhea 4x"); !ok {
		t.Fatal("findPreset missed saved preset")
	}
	if _, ok := findPreset("Rhea 4x "); !ok {
		t.Fatal("findPreset did not trim the name")
	}
}

func TestConfigMigrationKeepsPresets(t *testing.T) {
	path := filepath.Join(t.TempDir(), "config.json")
	t.Setenv("GOPAZ_CONFIG", path)
	raw := `{"schema":1,"saveState":true,"state":{"provider":"cuda"},"presets":[{"name":"Old","settings":{"model":"rhea","scale":2}}]}`
	os.WriteFile(path, []byte(raw), 0o644)
	cfg := loadAppConfig()
	if cfg.Schema != appConfigSchema || cfg.State.Provider != "auto" {
		t.Fatalf("migration = schema %d provider %q", cfg.Schema, cfg.State.Provider)
	}
	if len(cfg.Presets) != 1 || cfg.Presets[0].Name != "Old" {
		t.Fatalf("migration dropped presets: %+v", cfg.Presets)
	}
	b, _ := os.ReadFile(path)
	if !bytes.Contains(b, []byte(`"presets"`)) {
		t.Fatal("migrated config on disk has no presets")
	}
}

func TestExportImportRoundTrip(t *testing.T) {
	path := filepath.Join(t.TempDir(), "config.json")
	t.Setenv("GOPAZ_CONFIG", path)
	settings := PresetSettings{
		Model: "rhea", Scale: 2, Width: 1920, Height: 1080, Auto: true,
		Encoder: "h264-main-sw", Container: "mkv", Quality: "Mid", RateControl: "vbr",
		Bitrate: 40, FPS: 30, AudioCodec: "aac", AudioBitrate: 192, KColor: 0,
		SceneThreshold: 8, StartFrame: 10, EndFrame: 200, Threads: 4, Workers: 2,
		Overlap: 4, Instances: 1, RDT: 0.25,
	}
	saved, _, err := savePreset("Round Trip", settings)
	if err != nil {
		t.Fatal(err)
	}
	data, err := exportPresetBytes(saved)
	if err != nil {
		t.Fatal(err)
	}
	parsed, err := parsePresetFile(data)
	if err != nil {
		t.Fatal(err)
	}
	if len(parsed) != 1 || parsed[0].Name != "Round Trip" || !reflect.DeepEqual(parsed[0].Settings, saved.Settings) {
		t.Fatalf("round trip = %+v\nwant %+v", parsed, saved.Settings)
	}

	// Write to a path without extension: .json is added.
	dir := t.TempDir()
	out, err := writePresetFile(filepath.Join(dir, "backup"), saved)
	if err != nil {
		t.Fatal(err)
	}
	if out != filepath.Join(dir, "backup.json") {
		t.Fatalf("writePresetFile path = %q", out)
	}
	if b, err := os.ReadFile(out); err != nil || !bytes.Contains(b, []byte(`"gopaz-preset"`)) {
		t.Fatalf("exported file = %q, %v", b, err)
	}
	// A path that already has an extension is kept.
	if out, err = writePresetFile(filepath.Join(dir, "p.json"), saved); err != nil || out != filepath.Join(dir, "p.json") {
		t.Fatalf("writePresetFile .json path = %q, %v", out, err)
	}

	// Importing into an empty config restores the preset.
	if _, err := deletePreset("Round Trip"); err != nil {
		t.Fatal(err)
	}
	imported, list, err := importPresetBytes(data)
	if err != nil {
		t.Fatal(err)
	}
	if len(imported) != 1 || imported[0] != "Round Trip" || len(list) != 1 || !reflect.DeepEqual(list[0].Settings, saved.Settings) {
		t.Fatalf("import = %v %+v", imported, list)
	}

	// Importing the same file again renames the new copy and keeps the old one.
	imported, list, err = importPresetBytes(data)
	if err != nil {
		t.Fatal(err)
	}
	if len(imported) != 1 || imported[0] != "Round Trip (2)" || len(list) != 2 || list[0].Name != "Round Trip" {
		t.Fatalf("conflict import = %v %+v", imported, list)
	}
	imported, list, err = importPresetBytes(data)
	if err != nil || len(imported) != 1 || imported[0] != "Round Trip (3)" || len(list) != 3 {
		t.Fatalf("third import = %v %+v, %v", imported, list, err)
	}
}

func TestParsePresetFileShapes(t *testing.T) {
	// Bare preset.
	got, err := parsePresetFile([]byte(`{"name":"Solo","settings":{"model":"apollo","factor":8}}`))
	if err != nil || len(got) != 1 || got[0].Name != "Solo" || got[0].Settings.Factor != 8 || got[0].Settings.Model != "apollo" {
		t.Fatalf("bare preset = %+v, %v", got, err)
	}
	// Array of presets.
	got, err = parsePresetFile([]byte(`[{"name":"A","settings":{"model":"rhea","scale":4}},{"name":"B","settings":{"model":"apollo","factor":4}}]`))
	if err != nil || len(got) != 2 || got[0].Settings.Scale != 4 || got[1].Settings.Factor != 4 {
		t.Fatalf("array = %+v, %v", got, err)
	}
	// Export envelope with an empty presets list is rejected.
	if _, err := parsePresetFile([]byte(`{"format":"gopaz-preset","version":1,"presets":[]}`)); err == nil {
		t.Fatal("empty presets list accepted")
	}
}

func TestParsePresetFileErrors(t *testing.T) {
	cases := map[string]string{
		"empty":         ``,
		"bad json":      `{bad`,
		"bad format":    `{"format":"other","presets":[{"name":"A","settings":{"model":"rhea"}}]}`,
		"new version":   `{"format":"gopaz-preset","version":2,"presets":[{"name":"A","settings":{"model":"rhea"}}]}`,
		"no fields":     `{}`,
		"bad model":     `{"format":"gopaz-preset","version":1,"presets":[{"name":"A","settings":{"model":"nope"}}]}`,
		"bad name":      `{"format":"gopaz-preset","version":1,"presets":[{"name":"a/b","settings":{"model":"rhea"}}]}`,
		"missing name":  `{"format":"gopaz-preset","version":1,"presets":[{"settings":{"model":"rhea"}}]}`,
		"bad item type": `[1, 2]`,
		"bad settings":  `{"format":"gopaz-preset","version":1,"presets":[{"name":"A","settings":"x"}]}`,
	}
	for name, raw := range cases {
		if _, err := parsePresetFile([]byte(raw)); err == nil {
			t.Errorf("%s: parse succeeded, want error", name)
		}
	}
	// The error for a bad model names the preset.
	_, err := parsePresetFile([]byte(`{"format":"gopaz-preset","version":1,"presets":[{"name":"Mine","settings":{"model":"nope"}}]}`))
	if err == nil || !strings.Contains(err.Error(), "Mine") {
		t.Fatalf("bad model error = %v, want preset name", err)
	}
}

func TestUniquePresetNameTruncates(t *testing.T) {
	base := strings.Repeat("é", maxPresetName)
	taken := map[string]bool{base: true}
	got := uniquePresetName(base, taken)
	if utf8.RuneCountInString(got) != maxPresetName || !strings.HasSuffix(got, " (2)") {
		t.Fatalf("uniquePresetName = %q (%d runes)", got, utf8.RuneCountInString(got))
	}
}

func TestPresetHandlers(t *testing.T) {
	path := filepath.Join(t.TempDir(), "config.json")
	t.Setenv("GOPAZ_CONFIG", path)

	post := func(handler http.HandlerFunc, body any) *httptest.ResponseRecorder {
		var buf bytes.Buffer
		if s, ok := body.(string); ok {
			buf.WriteString(s)
		} else {
			json.NewEncoder(&buf).Encode(body)
		}
		req := httptest.NewRequest(http.MethodPost, "/", &buf)
		rec := httptest.NewRecorder()
		handler(rec, req)
		return rec
	}

	rec := post(handlePresetSave, map[string]any{
		"name":     "Teste",
		"settings": map[string]any{"model": "rhea", "scale": 4, "encoder": "h264-main-sw", "container": "mkv", "auto": true},
	})
	if rec.Code != http.StatusOK {
		t.Fatalf("save status = %d body %s", rec.Code, rec.Body.String())
	}
	var res presetsResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &res); err != nil {
		t.Fatal(err)
	}
	if res.Preset == nil || res.Preset.Name != "Teste" || len(res.Presets) != 1 || res.Preset.Settings.Scale != 4 {
		t.Fatalf("save response = %+v", res)
	}

	// Invalid names and unknown models are rejected.
	if rec = post(handlePresetSave, map[string]any{"name": "a/b", "settings": map[string]any{"model": "rhea"}}); rec.Code != http.StatusBadRequest {
		t.Fatalf("bad name status = %d", rec.Code)
	}
	if rec = post(handlePresetSave, map[string]any{"name": "X", "settings": map[string]any{"model": "nope"}}); rec.Code != http.StatusBadRequest {
		t.Fatalf("bad model status = %d", rec.Code)
	}
	// GET is not allowed.
	rec = httptest.NewRecorder()
	handlePresetSave(rec, httptest.NewRequest(http.MethodGet, "/", nil))
	if rec.Code != http.StatusMethodNotAllowed {
		t.Fatalf("GET status = %d", rec.Code)
	}

	// Export data for the stored preset, then delete it.
	preset, ok := findPreset("Teste")
	if !ok {
		t.Fatal("saved preset not found")
	}
	data, err := exportPresetBytes(preset)
	if err != nil {
		t.Fatal(err)
	}
	if rec = post(handlePresetDelete, map[string]any{"name": "Teste"}); rec.Code != http.StatusOK {
		t.Fatalf("delete status = %d body %s", rec.Code, rec.Body.String())
	} else {
		res = presetsResponse{}
		json.Unmarshal(rec.Body.Bytes(), &res)
		if len(res.Presets) != 0 {
			t.Fatalf("delete response = %+v", res)
		}
	}
	if rec = post(handlePresetDelete, map[string]any{"name": "Teste"}); rec.Code != http.StatusBadRequest {
		t.Fatalf("delete missing status = %d", rec.Code)
	}
	if rec = post(handlePresetExport, map[string]any{"name": "Teste"}); rec.Code != http.StatusBadRequest {
		t.Fatalf("export missing status = %d", rec.Code)
	}

	// Import from file content (browser fallback path).
	rec = post(handlePresetImport, map[string]any{"content": string(data)})
	if rec.Code != http.StatusOK {
		t.Fatalf("import status = %d body %s", rec.Code, rec.Body.String())
	}
	res = presetsResponse{}
	if err := json.Unmarshal(rec.Body.Bytes(), &res); err != nil {
		t.Fatal(err)
	}
	if len(res.Imported) != 1 || res.Imported[0] != "Teste" || len(res.Presets) != 1 {
		t.Fatalf("import response = %+v", res)
	}
	if !reflect.DeepEqual(res.Presets[0].Settings, preset.Settings) {
		t.Fatalf("imported settings = %+v, want %+v", res.Presets[0].Settings, preset.Settings)
	}
	if rec = post(handlePresetImport, map[string]any{"content": "not json"}); rec.Code != http.StatusBadRequest {
		t.Fatalf("bad import status = %d", rec.Code)
	}
}
