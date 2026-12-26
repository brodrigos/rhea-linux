package main

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestNormalizeQueueItems(t *testing.T) {
	if got, err := normalizeQueueItems(nil); err != nil || len(got) != 0 {
		t.Fatalf("normalizeQueueItems(nil) = %v, %v", got, err)
	}
	items, err := normalizeQueueItems([]QueueItem{
		{ID: "a", Name: "", Status: "running", Pct: 42, Error: "stale", Request: jobRequest{Input: " /v/a.mp4 ", Model: "rhea", Scale: 4, Encoder: "h264-main-sw"}},
		{ID: "a", Name: "B", Status: "DONE", Output: " /out/b.mp4 ", Request: jobRequest{Input: "/v/b.mp4"}},
		{ID: "", Name: "C", Status: "weird", Pct: 30, Output: "/out/c.mp4", Request: jobRequest{Input: "/v/c.mp4"}},
		{ID: "d", Name: "D", Status: "error", Pct: 55, Error: " input missing ", Request: jobRequest{Input: "/v/d.mp4"}},
		{ID: "e", Name: "E", Status: "cancelled", Pct: 80, Error: "old", Request: jobRequest{Input: "/v/e.mp4"}},
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(items) != 5 {
		t.Fatalf("len = %d, want 5", len(items))
	}
	// Running becomes queued; the snapshot stays intact and stale state clears.
	a := items[0]
	if a.Status != "queued" || a.Pct != 0 || a.Error != "" || a.Input != "/v/a.mp4" || a.Name != "a.mp4" {
		t.Fatalf("running item = %+v", a)
	}
	if a.Request.Model != "rhea" || a.Request.Scale != 4 || a.Request.Encoder != "h264-main-sw" || a.Request.Input != "/v/a.mp4" {
		t.Fatalf("snapshot changed: %+v", a.Request)
	}
	// Duplicate ids get a new one, done keeps pct 100 and status is lowercased.
	b := items[1]
	if b.ID == a.ID || b.ID == "" || b.Status != "done" || b.Pct != 100 || b.Output != "/out/b.mp4" {
		t.Fatalf("done item = %+v", b)
	}
	c := items[2]
	if c.ID == "" || c.Status != "queued" || c.Pct != 0 || c.Output != "/out/c.mp4" {
		t.Fatalf("unknown status item = %+v", c)
	}
	d := items[3]
	if d.Status != "error" || d.Error != "input missing" || d.Pct != 0 {
		t.Fatalf("error item = %+v", d)
	}
	e := items[4]
	if e.Status != "cancelled" || e.Error != "" || e.Pct != 0 {
		t.Fatalf("cancelled item = %+v", e)
	}

	// An item without an input file is rejected.
	if _, err := normalizeQueueItems([]QueueItem{{ID: "x", Status: "queued", Request: jobRequest{Model: "rhea"}}}); err == nil {
		t.Fatal("item without input accepted")
	}
	// Too many items are rejected.
	many := make([]QueueItem, maxQueueItems+1)
	for i := range many {
		many[i] = QueueItem{ID: "q", Status: "queued", Request: jobRequest{Input: "/v/a.mp4"}}
	}
	if _, err := normalizeQueueItems(many); err == nil || !strings.Contains(err.Error(), "too many") {
		t.Fatalf("too many items error = %v", err)
	}
	if _, err := normalizeQueueItems(many[:maxQueueItems]); err != nil {
		t.Fatalf("max items rejected: %v", err)
	}
}

func TestQueueHandlers(t *testing.T) {
	path := filepath.Join(t.TempDir(), "config.json")
	t.Setenv("GOPAZ_CONFIG", path)

	do := func(method string, body any) *httptest.ResponseRecorder {
		var buf bytes.Buffer
		if s, ok := body.(string); ok {
			buf.WriteString(s)
		} else if body != nil {
			json.NewEncoder(&buf).Encode(body)
		}
		rec := httptest.NewRecorder()
		handleQueue(rec, httptest.NewRequest(method, "/api/queue", &buf))
		return rec
	}

	// Empty config: GET returns an empty list, not null.
	rec := do(http.MethodGet, nil)
	if rec.Code != http.StatusOK {
		t.Fatalf("GET status = %d body %s", rec.Code, rec.Body.String())
	}
	var res queueResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &res); err != nil {
		t.Fatal(err)
	}
	if res.Items == nil || len(res.Items) != 0 {
		t.Fatalf("empty queue = %+v", res.Items)
	}

	// POST stores the items with their request snapshot.
	items := []map[string]any{
		{
			"id": "q1", "name": "clip-a.mp4", "status": "running", "pct": 37,
			"request": map[string]any{"input": "/v/clip-a.mp4", "model": "rhea", "scale": 4, "encoder": "h264-main-sw", "container": "mkv", "quality": "Low", "params": map[string]float64{"deblur": 0.2}},
		},
		{
			"id": "q2", "name": "clip-b.mp4", "status": "error", "error": "input video does not exist or is not accessible",
			"request": map[string]any{"input": "/v/clip-b.mp4", "model": "apollo", "factor": 4},
		},
	}
	rec = do(http.MethodPost, map[string]any{"items": items})
	if rec.Code != http.StatusOK {
		t.Fatalf("POST status = %d body %s", rec.Code, rec.Body.String())
	}
	res = queueResponse{}
	if err := json.Unmarshal(rec.Body.Bytes(), &res); err != nil {
		t.Fatal(err)
	}
	if len(res.Items) != 2 {
		t.Fatalf("POST items = %+v", res.Items)
	}
	if res.Items[0].Status != "queued" || res.Items[0].Pct != 0 || res.Items[0].Request.Model != "rhea" || res.Items[0].Request.Scale != 4 || res.Items[0].Request.Params["deblur"] != 0.2 {
		t.Fatalf("stored first item = %+v", res.Items[0])
	}
	if res.Items[1].Status != "error" || res.Items[1].Error == "" || res.Items[1].Request.Model != "apollo" || res.Items[1].Request.Factor != 4 {
		t.Fatalf("stored second item = %+v", res.Items[1])
	}

	// The queue is in config.json and survives a reload of the config.
	cfg := loadAppConfig()
	if len(cfg.Queue) != 2 || cfg.Queue[0].Input != "/v/clip-a.mp4" || cfg.Queue[1].Request.Factor != 4 {
		t.Fatalf("config queue = %+v", cfg.Queue)
	}
	rec = do(http.MethodGet, nil)
	res = queueResponse{}
	json.Unmarshal(rec.Body.Bytes(), &res)
	if len(res.Items) != 2 || res.Items[0].Request.Encoder != "h264-main-sw" {
		t.Fatalf("GET after POST = %+v", res.Items)
	}

	// Bad requests: invalid JSON, item without input, wrong method.
	if rec = do(http.MethodPost, "not json"); rec.Code != http.StatusBadRequest {
		t.Fatalf("bad JSON status = %d", rec.Code)
	}
	if rec = do(http.MethodPost, map[string]any{"items": []map[string]any{{"status": "queued", "request": map[string]any{"model": "rhea"}}}}); rec.Code != http.StatusBadRequest {
		t.Fatalf("item without input status = %d", rec.Code)
	}
	// A body without an items field must not clear the saved queue.
	for _, body := range []any{map[string]any{}, map[string]any{"items": nil}} {
		if rec = do(http.MethodPost, body); rec.Code != http.StatusBadRequest {
			t.Fatalf("missing items status = %d body %s", rec.Code, rec.Body.String())
		}
	}
	if got := storedQueue(); len(got) != 2 {
		t.Fatalf("bad POST changed the queue = %+v", got)
	}
	if rec = do(http.MethodPut, nil); rec.Code != http.StatusMethodNotAllowed {
		t.Fatalf("PUT status = %d", rec.Code)
	}

	// POST with an empty list clears the queue.
	rec = do(http.MethodPost, map[string]any{"items": []any{}})
	if rec.Code != http.StatusOK {
		t.Fatalf("clear status = %d body %s", rec.Code, rec.Body.String())
	}
	if got := storedQueue(); len(got) != 0 {
		t.Fatalf("queue after clear = %+v", got)
	}
}

func TestQueueSurvivesOtherConfigSaves(t *testing.T) {
	path := filepath.Join(t.TempDir(), "config.json")
	t.Setenv("GOPAZ_CONFIG", path)

	// A config without a queue field (older versions) loads with an empty queue.
	if err := os.WriteFile(path, []byte(`{"schema":2,"state":{"model":"rhea","provider":"auto"}}`), 0o644); err != nil {
		t.Fatal(err)
	}
	if cfg := loadAppConfig(); len(cfg.Queue) != 0 {
		t.Fatalf("old config queue = %+v", cfg.Queue)
	}

	if _, err := saveQueue([]QueueItem{{
		ID: "q1", Name: "clip.mp4", Status: "queued", OutputName: "clip_rhea1.mkv",
		Request: jobRequest{Input: "/v/clip.mp4", Model: "rhea", Scale: 2, Encoder: "h264-main-sw", Container: "mkv", Quality: "Low", Provider: "cuda"},
	}}); err != nil {
		t.Fatal(err)
	}
	// Saving UI state and presets must keep the persisted queue.
	saveAppState(AppState{Lang: "en", Model: "rhea", Provider: "auto"})
	if _, _, err := savePreset("Mine", PresetSettings{Model: "rhea", Scale: 4}); err != nil {
		t.Fatal(err)
	}
	cfg := loadAppConfig()
	if len(cfg.Queue) != 1 || cfg.Queue[0].Request.Provider != "cuda" || cfg.Queue[0].OutputName != "clip_rhea1.mkv" || cfg.Queue[0].Status != "queued" {
		t.Fatalf("queue after other saves = %+v", cfg.Queue)
	}
	if len(cfg.Presets) != 1 || cfg.State.Model != "rhea" {
		t.Fatalf("other config fields changed: presets=%+v state=%+v", cfg.Presets, cfg.State)
	}
	// A running item on disk is served as queued.
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(raw), `"queue"`) {
		t.Fatalf("config.json has no queue field: %s", raw)
	}
	var disk AppConfig
	if err := json.Unmarshal(raw, &disk); err != nil {
		t.Fatal(err)
	}
	disk.Queue[0].Status = "running"
	disk.Queue[0].Pct = 50
	b, _ := json.Marshal(disk)
	if err := os.WriteFile(path, b, 0o644); err != nil {
		t.Fatal(err)
	}
	if cfg = loadAppConfig(); len(cfg.Queue) != 1 || cfg.Queue[0].Status != "queued" || cfg.Queue[0].Pct != 0 {
		t.Fatalf("running item on disk = %+v", cfg.Queue)
	}
}
