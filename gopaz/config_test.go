package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

func TestAppConfigFirstRun(t *testing.T) {
	path := filepath.Join(t.TempDir(), "config.json")
	t.Setenv("GOPAZ_CONFIG", path)
	cfg := loadAppConfig()
	if !cfg.SaveState || !cfg.RestoreVideo || cfg.Port != 8765 || cfg.PreviewDuration != 2 {
		t.Fatalf("defaults = %+v", cfg)
	}
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("config not created: %v", err)
	}
	var ondisk AppConfig
	if err := json.Unmarshal(b, &ondisk); err != nil {
		t.Fatal(err)
	}
	if ondisk.State.Model != "proteus" || ondisk.State.Provider != "auto" || ondisk.State.Lang != "en" {
		t.Fatalf("state defaults = %+v", ondisk.State)
	}
}

// TestAppConfigMigratesLegacyCudaToAuto checks the schema-2 migration: older
// configs with the old implicit cuda default move to auto; explicit choices
// stay, and a migrated config keeps a later explicit cuda.
func TestAppConfigMigratesLegacyCudaToAuto(t *testing.T) {
	path := filepath.Join(t.TempDir(), "config.json")
	t.Setenv("GOPAZ_CONFIG", path)
	legacy := `{"saveState":true,"restoreVideo":true,"port":8765,"state":{"model":"rhea","provider":"cuda"}}`
	if err := os.WriteFile(path, []byte(legacy), 0o644); err != nil {
		t.Fatal(err)
	}
	cfg := loadAppConfig()
	if cfg.State.Provider != "auto" || cfg.State.Model != "rhea" {
		t.Fatalf("migrated state = %+v", cfg.State)
	}
	var ondisk AppConfig
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(b, &ondisk); err != nil {
		t.Fatal(err)
	}
	if ondisk.Schema != appConfigSchema || ondisk.State.Provider != "auto" {
		t.Fatalf("migrated file = %+v", ondisk)
	}
	for _, keep := range []string{"tensorrt", "cpu", "openvino"} {
		raw := `{"state":{"provider":"` + keep + `"}}`
		if err := os.WriteFile(path, []byte(raw), 0o644); err != nil {
			t.Fatal(err)
		}
		if got := loadAppConfig().State.Provider; got != keep {
			t.Fatalf("explicit provider %q changed to %q", keep, got)
		}
	}
	migrated := `{"schema":2,"state":{"provider":"cuda"}}`
	if err := os.WriteFile(path, []byte(migrated), 0o644); err != nil {
		t.Fatal(err)
	}
	if got := loadAppConfig().State.Provider; got != "cuda" {
		t.Fatalf("explicit cuda after migration changed to %q", got)
	}
}

func TestSaveAppStateRespectsFlag(t *testing.T) {
	path := filepath.Join(t.TempDir(), "config.json")
	t.Setenv("GOPAZ_CONFIG", path)
	cfg := loadAppConfig()
	cfg.SaveState = false
	b, _ := json.MarshalIndent(cfg, "", "  ")
	if err := os.WriteFile(path, b, 0o644); err != nil {
		t.Fatal(err)
	}
	saveAppState(AppState{Model: "apollo"})
	if got := loadAppConfig(); got.State.Model != "proteus" {
		t.Fatalf("state saved while disabled: %+v", got.State)
	}
	cfg.SaveState = true
	b, _ = json.MarshalIndent(cfg, "", "  ")
	if err := os.WriteFile(path, b, 0o644); err != nil {
		t.Fatal(err)
	}
	saveAppState(AppState{Model: "apollo", Params: map[string]float64{"deblur": 5}})
	got := loadAppConfig()
	if got.State.Model != "apollo" || got.State.Params["deblur"] != 5 {
		t.Fatalf("state not saved: %+v", got.State)
	}
}

func TestSaveAppStatePersistsPreviewDuration(t *testing.T) {
	path := filepath.Join(t.TempDir(), "config.json")
	t.Setenv("GOPAZ_CONFIG", path)
	loadAppConfig()
	saveAppState(AppState{Model: "proteus", PreviewDuration: 20})
	cfg := loadAppConfig()
	if cfg.State.PreviewDuration != 20 || cfg.PreviewDuration != 20 {
		t.Fatalf("preview duration not persisted: top=%v state=%v", cfg.PreviewDuration, cfg.State.PreviewDuration)
	}
	saveAppState(AppState{Model: "proteus"})
	if got := loadAppConfig().PreviewDuration; got != 20 {
		t.Fatalf("preview duration reset to %v", got)
	}
}

func TestSaveAppStatePersistsAV1VMAF(t *testing.T) {
	path := filepath.Join(t.TempDir(), "config.json")
	t.Setenv("GOPAZ_CONFIG", path)
	loadAppConfig()
	saveAppState(AppState{Model: "proteus", VMAFTarget: 97.5, AV1Preset: 6})
	got := loadAppConfig().State
	if got.VMAFTarget != 97.5 || got.AV1Preset != 6 {
		t.Fatalf("AV1 settings not persisted: target=%v preset=%d", got.VMAFTarget, got.AV1Preset)
	}
}

func TestSaveAppStateModelParams(t *testing.T) {
	path := filepath.Join(t.TempDir(), "config.json")
	t.Setenv("GOPAZ_CONFIG", path)
	saveAppState(AppState{
		Model: "proteus",
		ModelParams: map[string]map[string]float64{
			"proteus": {"denoise": 12, "detail": -3},
		},
		LogOpen: true,
	})
	got := loadAppConfig().State
	if !got.LogOpen {
		t.Fatal("log panel state was not saved")
	}
	if got.ModelParams["proteus"]["denoise"] != 12 || got.ModelParams["proteus"]["detail"] != -3 {
		t.Fatalf("model params = %+v", got.ModelParams)
	}
}
