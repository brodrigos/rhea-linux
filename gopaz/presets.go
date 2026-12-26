package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"unicode/utf8"
)

// Preset file format markers. Exported files carry these fields so imports can
// reject unrelated files and files written by a newer version.
const (
	presetFormat   = "gopaz-preset"
	presetVersion  = 1
	presetFileExt  = ".json"
	maxPresetName  = 64
	maxPresets     = 200
	maxPresetBytes = 1 << 20
)

// presetFactors lists the slow-motion factors offered by the GUI; imported
// interpolation presets with any other factor fall back to 2x.
var presetFactors = []int{2, 3, 4, 6, 8, 10, 12, 16}

// PresetSettings holds the portable job settings of a preset: model, quality
// parameters and encoding options. Machine and path settings (input, output,
// provider, device, GPU) are not part of a preset.
type PresetSettings struct {
	Model          string             `json:"model"`
	Scale          int                `json:"scale"`
	Width          int                `json:"width"`
	Height         int                `json:"height"`
	Factor         int                `json:"factor"`
	Sensitivity    int                `json:"sensitivity"`
	Auto           bool               `json:"auto"`
	Params         map[string]float64 `json:"params"`
	Encoder        string             `json:"encoder"`
	Container      string             `json:"container"`
	Quality        string             `json:"quality"`
	RateControl    string             `json:"rateControl"`
	Bitrate        int                `json:"bitrate"`
	FPS            float64            `json:"fps"`
	VMAFTarget     float64            `json:"vmafTarget"`
	AV1Preset      int                `json:"av1Preset"`
	QP             int                `json:"qp"`
	AudioCodec     string             `json:"audioCodec"`
	AudioBitrate   int                `json:"audioBitrate"`
	KColor         int                `json:"kcolor"`
	SceneThreshold float64            `json:"sceneThreshold"`
	StartFrame     int                `json:"startFrame"`
	EndFrame       int                `json:"endFrame"`
	Threads        int                `json:"threads"`
	Workers        int                `json:"workers"`
	VramGB         float64            `json:"vram"`
	DeviceVRAMGB   float64            `json:"gpuVram"`
	Overlap        int                `json:"overlap"`
	Instances      int                `json:"instances"`
	RDT            float64            `json:"rdt"`
}

// Preset is one named snapshot of PresetSettings.
type Preset struct {
	Name     string         `json:"name"`
	Settings PresetSettings `json:"settings"`
}

// presetFile is the exported file layout.
type presetFile struct {
	Format  string   `json:"format"`
	Version int      `json:"version"`
	Presets []Preset `json:"presets"`
}

// defaultPresetSettings returns the fallback settings used for fields that are
// missing or invalid in an imported preset.
func defaultPresetSettings() PresetSettings {
	return PresetSettings{
		Model: "proteus", Scale: 2, Factor: 2, Sensitivity: 10,
		Quality: "High", RateControl: "cq", Bitrate: 20,
		VMAFTarget: defaultVMAFTarget, AV1Preset: defaultAV1Preset,
		AudioCodec: "copy", AudioBitrate: 320, KColor: 1,
		SceneThreshold: 6.5, StartFrame: -1, EndFrame: -1, RDT: -1,
	}
}

// normalizePresetName trims and validates a preset name. The name is also the
// default export file name, so path-unsafe characters are rejected.
func normalizePresetName(name string) (string, error) {
	name = strings.TrimSpace(name)
	if name == "" {
		return "", errors.New("preset name is required")
	}
	if utf8.RuneCountInString(name) > maxPresetName {
		return "", fmt.Errorf("preset name is too long (max %d characters)", maxPresetName)
	}
	if invalidFilename(name) {
		return "", errors.New("preset name contains invalid characters")
	}
	return name, nil
}

// evenSize keeps custom output sizes non-negative, even and within a sane
// limit; zero means automatic.
func evenSize(v int) int {
	if v <= 0 {
		return 0
	}
	if v > 16384 {
		v = 16384
	}
	return v &^ 1
}

// normalizePresetSettings validates and cleans preset settings so every stored
// preset applies cleanly. An unknown model is an error; out-of-range values
// are clamped or replaced with defaults, and an unknown encoder falls back to
// the default encoder (empty ID).
func normalizePresetSettings(in PresetSettings) (PresetSettings, error) {
	out := defaultPresetSettings()
	model, err := GetModel(strings.ToLower(strings.TrimSpace(in.Model)))
	if err != nil {
		return out, err
	}
	out.Model = model.Key
	if model.Kind == KindEnhance {
		out.Scale = in.Scale
		if !slices.Contains(model.Scales, out.Scale) {
			out.Scale = 2
			if !slices.Contains(model.Scales, out.Scale) {
				out.Scale = model.Scales[0]
			}
		}
		out.Width = evenSize(in.Width)
		out.Height = evenSize(in.Height)
		out.Auto = in.Auto && model.AutoFile != ""
		out.Params = map[string]float64{}
		for _, p := range model.Params {
			// Slider values use -100..100 (model value x 100).
			lo := math.Round(p.Min * 100)
			hi := math.Round(p.Max * 100)
			out.Params[p.Key] = clampFloat(in.Params[p.Key], lo, hi)
		}
	} else {
		out.Scale = 0
		out.Auto = false
		out.Params = map[string]float64{}
		out.Factor = clampInt(in.Factor, 2, 16)
		if !slices.Contains(presetFactors, out.Factor) {
			out.Factor = 2
		}
		out.Sensitivity = clampInt(in.Sensitivity, 0, 100)
	}

	if enc, err := GetEncoder(strings.TrimSpace(in.Encoder)); err == nil {
		out.Encoder = enc.ID
		ext := strings.TrimPrefix(strings.ToLower(strings.TrimSpace(in.Container)), ".")
		if !slices.Contains(enc.Extensions, ext) {
			ext = ""
			if slices.Contains(enc.Extensions, "mp4") {
				ext = "mp4"
			} else if len(enc.Extensions) > 0 {
				ext = enc.Extensions[0]
			}
		}
		out.Container = ext
	}
	switch in.Quality {
	case "High", "Mid", "Low":
		out.Quality = in.Quality
	}
	rc := in.RateControl
	if rc != "cbr" && rc != "vbr" {
		rc = "cq"
	}
	if enc, err := GetEncoder(out.Encoder); err == nil && (!enc.RateControl || enc.AutoVMAF) {
		rc = "cq"
	}
	out.RateControl = rc
	if in.Bitrate <= 0 {
		out.Bitrate = 20
	} else {
		out.Bitrate = clampInt(in.Bitrate, 1, 1000)
	}
	if in.QP >= 0 && in.QP <= 51 {
		out.QP = in.QP
	}
	fps := in.FPS
	if math.IsNaN(fps) || math.IsInf(fps, 0) || fps < 1 || fps > 240 {
		fps = 0
	}
	out.FPS = fps
	if in.VMAFTarget >= 50 && in.VMAFTarget <= 100 {
		out.VMAFTarget = in.VMAFTarget
	}
	switch in.AV1Preset {
	case 4, 6, 8:
		out.AV1Preset = in.AV1Preset
	}
	switch in.AudioCodec {
	case "copy", "aac", "ac3", "pcm", "vorbis", "none":
		out.AudioCodec = in.AudioCodec
	}
	if in.AudioBitrate <= 0 {
		out.AudioBitrate = 320
	} else {
		out.AudioBitrate = clampInt(in.AudioBitrate, 32, 1024)
	}
	if model.Kind == KindEnhance {
		out.KColor = 0
		if in.KColor != 0 {
			out.KColor = 1
		}
		if !math.IsNaN(in.SceneThreshold) && in.SceneThreshold > 0 && in.SceneThreshold <= 100 {
			out.SceneThreshold = in.SceneThreshold
		}
	}
	out.StartFrame = in.StartFrame
	if out.StartFrame < -1 {
		out.StartFrame = -1
	}
	out.EndFrame = in.EndFrame
	if out.EndFrame < -1 {
		out.EndFrame = -1
	}
	out.Threads = clampInt(in.Threads, 0, 16)
	out.Workers = clampInt(in.Workers, 0, 16)
	out.VramGB = clampFloat(in.VramGB, 0, 128)
	out.DeviceVRAMGB = clampFloat(in.DeviceVRAMGB, 0, 128)
	out.Overlap = clampInt(in.Overlap, 0, 2048)
	out.Instances = clampInt(in.Instances, 0, 3)
	out.RDT = -1
	if !math.IsNaN(in.RDT) && in.RDT >= 0 {
		out.RDT = math.Min(in.RDT, 1)
	}
	return out, nil
}

// updatePresets reads the presets stored in config.json under the config lock,
// applies fn and writes the result back.
func updatePresets(fn func([]Preset) ([]Preset, error)) ([]Preset, error) {
	appCfgMu.Lock()
	defer appCfgMu.Unlock()
	cfg := defaultAppConfig()
	if b, err := os.ReadFile(appConfigPath()); err == nil {
		_ = json.Unmarshal(b, &cfg)
	}
	next, err := fn(append([]Preset(nil), cfg.Presets...))
	if err != nil {
		return nil, err
	}
	cfg.Presets = next
	writeAppConfigLocked(cfg)
	return next, nil
}

// savePreset stores a preset in config.json, replacing an existing preset with
// the same name.
func savePreset(name string, settings PresetSettings) (Preset, []Preset, error) {
	nname, err := normalizePresetName(name)
	if err != nil {
		return Preset{}, nil, err
	}
	ns, err := normalizePresetSettings(settings)
	if err != nil {
		return Preset{}, nil, err
	}
	preset := Preset{Name: nname, Settings: ns}
	list, err := updatePresets(func(list []Preset) ([]Preset, error) {
		for i := range list {
			if list[i].Name == nname {
				list[i] = preset
				return list, nil
			}
		}
		if len(list) >= maxPresets {
			return nil, fmt.Errorf("too many presets (max %d)", maxPresets)
		}
		return append(list, preset), nil
	})
	if err != nil {
		return Preset{}, nil, err
	}
	return preset, list, nil
}

// deletePreset removes a preset by name from config.json.
func deletePreset(name string) ([]Preset, error) {
	nname := strings.TrimSpace(name)
	return updatePresets(func(list []Preset) ([]Preset, error) {
		for i := range list {
			if list[i].Name == nname {
				return append(list[:i], list[i+1:]...), nil
			}
		}
		return nil, fmt.Errorf("preset %q not found", nname)
	})
}

// storedPresets returns the presets on disk without writing the config.
func storedPresets() []Preset {
	appCfgMu.Lock()
	defer appCfgMu.Unlock()
	cfg := defaultAppConfig()
	if b, err := os.ReadFile(appConfigPath()); err == nil {
		_ = json.Unmarshal(b, &cfg)
	}
	return cfg.Presets
}

// findPreset returns the stored preset with this name.
func findPreset(name string) (Preset, bool) {
	name = strings.TrimSpace(name)
	for _, p := range storedPresets() {
		if p.Name == name {
			return p, true
		}
	}
	return Preset{}, false
}

// exportPresetBytes builds the JSON document for one preset.
func exportPresetBytes(preset Preset) ([]byte, error) {
	doc := presetFile{Format: presetFormat, Version: presetVersion, Presets: []Preset{preset}}
	b, err := json.MarshalIndent(doc, "", "  ")
	if err != nil {
		return nil, err
	}
	return append(b, '\n'), nil
}

// writePresetFile writes an exported preset, adding the .json extension when
// the chosen path has none.
func writePresetFile(path string, preset Preset) (string, error) {
	path = normalizePath(path)
	if path == "" {
		return "", errors.New("export path is required")
	}
	if filepath.Ext(path) == "" {
		path += presetFileExt
	}
	data, err := exportPresetBytes(preset)
	if err != nil {
		return "", err
	}
	if err := os.WriteFile(path, data, 0o644); err != nil {
		return "", fmt.Errorf("could not write the preset file: %w", err)
	}
	return path, nil
}

// parsePresetFile accepts an exported {format, version, presets} file, a bare
// {name, settings} preset, or an array of presets.
func parsePresetFile(data []byte) ([]Preset, error) {
	trimmed := bytes.TrimSpace(data)
	if len(trimmed) == 0 {
		return nil, errors.New("the preset file is empty")
	}
	if len(trimmed) > maxPresetBytes {
		return nil, errors.New("the preset file is too large")
	}
	if trimmed[0] == '[' {
		var items []json.RawMessage
		if err := json.Unmarshal(trimmed, &items); err != nil {
			return nil, errors.New("not a valid Gopaz preset file")
		}
		return parsePresetItems(items)
	}
	var raw struct {
		Format   string            `json:"format"`
		Version  int               `json:"version"`
		Presets  []json.RawMessage `json:"presets"`
		Name     string            `json:"name"`
		Settings json.RawMessage   `json:"settings"`
	}
	if err := json.Unmarshal(trimmed, &raw); err != nil {
		return nil, errors.New("not a valid Gopaz preset file")
	}
	if raw.Format != "" && raw.Format != presetFormat {
		return nil, fmt.Errorf("unsupported file format %q", raw.Format)
	}
	if raw.Version > presetVersion {
		return nil, fmt.Errorf("preset file version %d is newer than this Gopaz supports", raw.Version)
	}
	if len(raw.Presets) > 0 {
		return parsePresetItems(raw.Presets)
	}
	if raw.Name != "" || len(bytes.TrimSpace(raw.Settings)) > 0 {
		return parsePresetItems([]json.RawMessage{trimmed})
	}
	return nil, errors.New("no presets found in the file")
}

// parsePresetSettings decodes preset settings over the defaults so fields
// missing from an imported file keep their default instead of the Go zero value.
func parsePresetSettings(raw json.RawMessage) (PresetSettings, error) {
	s := defaultPresetSettings()
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || string(trimmed) == "null" {
		return s, nil
	}
	if err := json.Unmarshal(trimmed, &s); err != nil {
		return s, errors.New("invalid settings")
	}
	return s, nil
}

func parsePresetItems(items []json.RawMessage) ([]Preset, error) {
	if len(items) == 0 {
		return nil, errors.New("no presets found in the file")
	}
	if len(items) > maxPresets {
		return nil, fmt.Errorf("too many presets in the file (max %d)", maxPresets)
	}
	out := make([]Preset, 0, len(items))
	for i, item := range items {
		var raw struct {
			Name     string          `json:"name"`
			Settings json.RawMessage `json:"settings"`
		}
		if err := json.Unmarshal(item, &raw); err != nil {
			return nil, fmt.Errorf("preset %d is not valid", i+1)
		}
		name, err := normalizePresetName(raw.Name)
		if err != nil {
			return nil, fmt.Errorf("preset %d: %w", i+1, err)
		}
		settings, err := parsePresetSettings(raw.Settings)
		if err != nil {
			return nil, fmt.Errorf("preset %q: %w", name, err)
		}
		settings, err = normalizePresetSettings(settings)
		if err != nil {
			return nil, fmt.Errorf("preset %q: %w", name, err)
		}
		out = append(out, Preset{Name: name, Settings: settings})
	}
	return out, nil
}

// uniquePresetName returns base, or "base (2)", "base (3)"... when the name is
// already taken, keeping the result within the name length limit.
func uniquePresetName(base string, taken map[string]bool) string {
	if !taken[base] {
		return base
	}
	for i := 2; ; i++ {
		suffix := fmt.Sprintf(" (%d)", i)
		stem := base
		if utf8.RuneCountInString(stem) > maxPresetName-utf8.RuneCountInString(suffix) {
			runes := []rune(stem)
			stem = string(runes[:maxPresetName-utf8.RuneCountInString(suffix)])
		}
		name := stem + suffix
		if !taken[name] {
			return name
		}
	}
}

// importPresetBytes validates the presets in a file and adds them to
// config.json. Names that already exist are kept and the imported preset is
// renamed with a numeric suffix.
func importPresetBytes(data []byte) (imported []string, list []Preset, err error) {
	presets, err := parsePresetFile(data)
	if err != nil {
		return nil, nil, err
	}
	list, err = updatePresets(func(list []Preset) ([]Preset, error) {
		taken := map[string]bool{}
		for _, p := range list {
			taken[p.Name] = true
		}
		for _, p := range presets {
			if len(list) >= maxPresets {
				return nil, fmt.Errorf("too many presets (max %d)", maxPresets)
			}
			p.Name = uniquePresetName(p.Name, taken)
			taken[p.Name] = true
			list = append(list, p)
			imported = append(imported, p.Name)
		}
		return list, nil
	})
	if err != nil {
		return nil, nil, err
	}
	return imported, list, nil
}

type presetSaveRequest struct {
	Name     string          `json:"name"`
	Settings json.RawMessage `json:"settings"`
}

type presetsResponse struct {
	Preset   *Preset  `json:"preset,omitempty"`
	Presets  []Preset `json:"presets"`
	Imported []string `json:"imported,omitempty"`
	Path     string   `json:"path,omitempty"`
}

func handlePresetSave(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	var req presetSaveRequest
	if err := decodeJSON(r, &req); err != nil {
		writeError(w, http.StatusBadRequest, "invalid request")
		return
	}
	settings, err := parsePresetSettings(req.Settings)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	preset, list, err := savePreset(req.Name, settings)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, presetsResponse{Preset: &preset, Presets: list})
}

func handlePresetDelete(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	var req struct {
		Name string `json:"name"`
	}
	if err := decodeJSON(r, &req); err != nil {
		writeError(w, http.StatusBadRequest, "invalid request")
		return
	}
	list, err := deletePreset(req.Name)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, presetsResponse{Presets: list})
}

func handlePresetExport(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	var req struct {
		Name string `json:"name"`
	}
	if err := decodeJSON(r, &req); err != nil {
		writeError(w, http.StatusBadRequest, "invalid request")
		return
	}
	preset, ok := findPreset(req.Name)
	if !ok {
		writeError(w, http.StatusBadRequest, fmt.Sprintf("preset %q not found", strings.TrimSpace(req.Name)))
		return
	}
	path, err := pickPresetSave(preset.Name + presetFileExt)
	if err != nil {
		if isPickerCancel(err) {
			writeJSON(w, http.StatusOK, map[string]bool{"cancelled": true})
			return
		}
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	out, err := writePresetFile(path, preset)
	if err != nil {
		writeError(w, http.StatusInternalServerError, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, presetsResponse{Path: out})
}

func handlePresetImport(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	var req struct {
		Content string `json:"content"`
	}
	if err := decodeJSON(r, &req); err != nil {
		writeError(w, http.StatusBadRequest, "invalid request")
		return
	}
	var data []byte
	if strings.TrimSpace(req.Content) != "" {
		data = []byte(req.Content)
	} else {
		path, err := pickPresetFile()
		if err != nil {
			if isPickerCancel(err) {
				writeJSON(w, http.StatusOK, map[string]bool{"cancelled": true})
				return
			}
			writeError(w, http.StatusInternalServerError, err.Error())
			return
		}
		info, err := os.Stat(path)
		if err != nil || info.IsDir() {
			writeError(w, http.StatusBadRequest, "preset file not found")
			return
		}
		if info.Size() > maxPresetBytes {
			writeError(w, http.StatusBadRequest, "the preset file is too large")
			return
		}
		data, err = os.ReadFile(path)
		if err != nil {
			writeError(w, http.StatusBadRequest, "could not read the preset file")
			return
		}
	}
	imported, list, err := importPresetBytes(data)
	if err != nil {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, presetsResponse{Presets: list, Imported: imported})
}
