package main

import (
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
)

// maxQueueItems is the largest queue kept in config.json.
const maxQueueItems = 200

// queueStatuses lists the stored item states. A running item is stored as
// queued: nothing is running anymore after a reload or a restart.
var queueStatuses = []string{"queued", "running", "done", "error", "cancelled"}

// QueueItem is one persisted processing queue entry: the snapshot of the job
// request captured when the item was added plus its last known state.
type QueueItem struct {
	ID         string     `json:"id"`
	Input      string     `json:"input"`
	Name       string     `json:"name"`
	Request    jobRequest `json:"request"`
	OutputName string     `json:"outputName,omitempty"`
	Status     string     `json:"status"`
	Pct        int        `json:"pct,omitempty"`
	Output     string     `json:"output,omitempty"`
	Error      string     `json:"error,omitempty"`
}

// normalizeQueueItems validates the queue before it is stored or served: an
// input file is required, ids and names are filled in, unknown states become
// queued, running items become queued, done items keep pct 100 and only failed
// items keep an error message.
func normalizeQueueItems(items []QueueItem) ([]QueueItem, error) {
	if len(items) > maxQueueItems {
		return nil, fmt.Errorf("too many queue items (max %d)", maxQueueItems)
	}
	out := make([]QueueItem, 0, len(items))
	seen := make(map[string]bool, len(items))
	for i, it := range items {
		req := it.Request
		req.Input = strings.TrimSpace(req.Input)
		if req.Input == "" {
			return nil, fmt.Errorf("queue item %d has no input file", i+1)
		}
		id := strings.TrimSpace(it.ID)
		if id == "" || seen[id] {
			id = fmt.Sprintf("q%d", i+1)
			for seen[id] {
				id += "x"
			}
		}
		seen[id] = true
		name := strings.TrimSpace(it.Name)
		if name == "" {
			name = filepath.Base(req.Input)
		}
		status := strings.ToLower(strings.TrimSpace(it.Status))
		if status == "running" || !slices.Contains(queueStatuses, status) {
			status = "queued"
		}
		next := QueueItem{
			ID:         id,
			Input:      req.Input,
			Name:       name,
			Request:    req,
			OutputName: strings.TrimSpace(it.OutputName),
			Status:     status,
			Output:     strings.TrimSpace(it.Output),
		}
		switch status {
		case "done":
			next.Pct = 100
		case "error":
			next.Error = strings.TrimSpace(it.Error)
		}
		out = append(out, next)
	}
	return out, nil
}

// sanitizeStoredQueue returns the normalized queue, or an empty queue when the
// stored data is not valid.
func sanitizeStoredQueue(items []QueueItem) []QueueItem {
	out, err := normalizeQueueItems(items)
	if err != nil {
		return []QueueItem{}
	}
	return out
}

// saveQueue normalizes the queue and writes it to config.json under the config
// lock, keeping the rest of the config untouched.
func saveQueue(items []QueueItem) ([]QueueItem, error) {
	next, err := normalizeQueueItems(items)
	if err != nil {
		return nil, err
	}
	appCfgMu.Lock()
	defer appCfgMu.Unlock()
	cfg := defaultAppConfig()
	if b, err := os.ReadFile(appConfigPath()); err == nil {
		_ = json.Unmarshal(b, &cfg)
	}
	cfg.Queue = next
	writeAppConfigLocked(cfg)
	return next, nil
}

// storedQueue returns the queue on disk without writing the config.
func storedQueue() []QueueItem {
	appCfgMu.Lock()
	defer appCfgMu.Unlock()
	cfg := defaultAppConfig()
	if b, err := os.ReadFile(appConfigPath()); err == nil {
		_ = json.Unmarshal(b, &cfg)
	}
	return sanitizeStoredQueue(cfg.Queue)
}

type queueResponse struct {
	Items []QueueItem `json:"items"`
}

// handleQueue serves the saved processing queue: GET returns it, POST replaces
// it with the posted items. Both use the normalized list.
func handleQueue(w http.ResponseWriter, r *http.Request) {
	switch r.Method {
	case http.MethodGet:
		writeJSON(w, http.StatusOK, queueResponse{Items: storedQueue()})
	case http.MethodPost:
		// Items is a pointer so a body without the field is rejected instead
		// of clearing the saved queue; an explicit empty list clears it.
		var req struct {
			Items *[]QueueItem `json:"items"`
		}
		if err := decodeJSON(r, &req); err != nil || req.Items == nil {
			writeError(w, http.StatusBadRequest, "invalid request")
			return
		}
		items, err := saveQueue(*req.Items)
		if err != nil {
			writeError(w, http.StatusBadRequest, err.Error())
			return
		}
		writeJSON(w, http.StatusOK, queueResponse{Items: items})
	default:
		writeError(w, http.StatusMethodNotAllowed, "method not allowed")
	}
}
