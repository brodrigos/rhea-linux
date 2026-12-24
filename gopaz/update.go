package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"time"
)

const (
	updateRepoOwner       = "brodrigos"
	updateRepoName        = "rhea-linux"
	defaultUpdateAPI      = "https://api.github.com"
	updateCheckInterval   = 30 * time.Minute
	updateDownloadIdle    = 60 * time.Second
	updateMaxDownloadSize = 1 << 30
)

const (
	updateStateIdle        = "idle"
	updateStateChecking    = "checking"
	updateStateUpToDate    = "up-to-date"
	updateStateAvailable   = "available"
	updateStateDownloading = "downloading"
	updateStateInstalling  = "installing"
	updateStateReady       = "ready"
	updateStateRestarting  = "restarting"
	updateStateError       = "error"
)

// UpdateStatus is the auto-update state exposed by /api/update.
type UpdateStatus struct {
	Current         string `json:"current"`
	Latest          string `json:"latest,omitempty"`
	State           string `json:"state"`
	Available       bool   `json:"available"`
	CanSelfUpdate   bool   `json:"canSelfUpdate"`
	RestartRequired bool   `json:"restartRequired"`
	Progress        int    `json:"progress"`
	Downloaded      int64  `json:"downloaded,omitempty"`
	Total           int64  `json:"total,omitempty"`
	ReleaseURL      string `json:"releaseUrl,omitempty"`
	Error           string `json:"error,omitempty"`
	CheckedAt       string `json:"checkedAt,omitempty"`
}

type semver struct {
	major int
	minor int
	patch int
}

// parseVersion parses a plain vMAJOR.MINOR.PATCH tag. Pre-releases and
// build metadata are not used for automatic updates.
func parseVersion(s string) (semver, bool) {
	s = strings.TrimSpace(s)
	if len(s) > 0 && (s[0] == 'v' || s[0] == 'V') {
		s = s[1:]
	}
	if s == "" || strings.ContainsAny(s, "-+") {
		return semver{}, false
	}
	parts := strings.Split(s, ".")
	if len(parts) != 3 {
		return semver{}, false
	}
	var nums [3]int
	for i, part := range parts {
		if part == "" || len(part) > 9 {
			return semver{}, false
		}
		for _, r := range part {
			if r < '0' || r > '9' {
				return semver{}, false
			}
		}
		n, err := strconv.Atoi(part)
		if err != nil {
			return semver{}, false
		}
		nums[i] = n
	}
	return semver{major: nums[0], minor: nums[1], patch: nums[2]}, true
}

func (v semver) greater(o semver) bool {
	if v.major != o.major {
		return v.major > o.major
	}
	if v.minor != o.minor {
		return v.minor > o.minor
	}
	return v.patch > o.patch
}

type githubRelease struct {
	TagName    string        `json:"tag_name"`
	HTMLURL    string        `json:"html_url"`
	Draft      bool          `json:"draft"`
	Prerelease bool          `json:"prerelease"`
	Assets     []githubAsset `json:"assets"`
}

type githubAsset struct {
	Name               string `json:"name"`
	Size               int64  `json:"size"`
	BrowserDownloadURL string `json:"browser_download_url"`
	Digest             string `json:"digest"`
}

type updateRelease struct {
	Tag         string
	Version     semver
	ReleaseURL  string
	AssetURL    string
	AssetSize   int64
	AssetDigest string
}

func assetMatchesPlatform(name string) bool {
	lower := strings.ToLower(strings.TrimSpace(name))
	if !strings.HasSuffix(lower, ".appimage") {
		return false
	}
	switch runtime.GOARCH {
	case "amd64":
		return strings.Contains(lower, "x86_64") || strings.Contains(lower, "amd64")
	case "arm64":
		return strings.Contains(lower, "aarch64") || strings.Contains(lower, "arm64")
	default:
		return false
	}
}

func chooseUpdateAsset(assets []githubAsset) *githubAsset {
	for i := range assets {
		a := &assets[i]
		if strings.TrimSpace(a.BrowserDownloadURL) == "" {
			continue
		}
		if assetMatchesPlatform(a.Name) {
			return a
		}
	}
	return nil
}

// selectUpdateRelease returns the newest published release with a matching
// AppImage asset and whether it is newer than the running version.
func selectUpdateRelease(releases []githubRelease, current semver) (*updateRelease, bool) {
	var best *updateRelease
	for _, r := range releases {
		if r.Draft || r.Prerelease {
			continue
		}
		v, ok := parseVersion(r.TagName)
		if !ok {
			continue
		}
		asset := chooseUpdateAsset(r.Assets)
		if asset == nil {
			continue
		}
		if best != nil && !v.greater(best.Version) {
			continue
		}
		best = &updateRelease{
			Tag:         strings.TrimSpace(r.TagName),
			Version:     v,
			ReleaseURL:  strings.TrimSpace(r.HTMLURL),
			AssetURL:    strings.TrimSpace(asset.BrowserDownloadURL),
			AssetSize:   asset.Size,
			AssetDigest: strings.TrimSpace(asset.Digest),
		}
	}
	if best == nil {
		return nil, false
	}
	return best, best.Version.greater(current)
}

func updateAPIBase() string {
	base := strings.TrimSpace(os.Getenv("GOPAZ_UPDATE_API"))
	if base == "" {
		base = defaultUpdateAPI
	}
	return strings.TrimRight(base, "/")
}

func updateDisabled() bool {
	switch strings.ToLower(strings.TrimSpace(os.Getenv("GOPAZ_UPDATE_DISABLE"))) {
	case "1", "true", "yes", "on":
		return true
	}
	return false
}

var updateHTTPClient = &http.Client{Timeout: 20 * time.Second}

func newUpdateDownloadClient() *http.Client {
	tr, ok := http.DefaultTransport.(*http.Transport)
	if !ok {
		return &http.Client{}
	}
	clone := tr.Clone()
	clone.ResponseHeaderTimeout = 30 * time.Second
	return &http.Client{Transport: clone}
}

var updateDownloadClient = newUpdateDownloadClient()

func fetchGitHubReleases() ([]githubRelease, error) {
	endpoint := updateAPIBase() + "/repos/" + updateRepoOwner + "/" + updateRepoName + "/releases?per_page=30"
	req, err := http.NewRequest(http.MethodGet, endpoint, nil)
	if err != nil {
		return nil, fmt.Errorf("invalid update endpoint: %w", err)
	}
	req.Header.Set("Accept", "application/vnd.github+json")
	req.Header.Set("X-GitHub-Api-Version", "2022-11-28")
	req.Header.Set("User-Agent", "gopaz-updater/"+version)
	resp, err := updateHTTPClient.Do(req)
	if err != nil {
		return nil, fmt.Errorf("could not reach GitHub: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		msg := strings.TrimSpace(string(body))
		var ghErr struct {
			Message string `json:"message"`
		}
		if json.Unmarshal(body, &ghErr) == nil && ghErr.Message != "" {
			msg = ghErr.Message
		}
		if msg == "" {
			msg = resp.Status
		}
		return nil, fmt.Errorf("GitHub API returned %d: %s", resp.StatusCode, msg)
	}
	var releases []githubRelease
	if err := json.NewDecoder(io.LimitReader(resp.Body, 8<<20)).Decode(&releases); err != nil {
		return nil, fmt.Errorf("invalid GitHub release list: %w", err)
	}
	return releases, nil
}

// detectUpdateTarget returns the running AppImage path when it is a regular
// file in a writable directory. GOPAZ_APPIMAGE is exported only by this
// AppImage's AppRun when APPDIR matches its own directory; a stale APPIMAGE
// inherited from a parent AppImage must never be used.
func detectUpdateTarget() (string, bool) {
	appImage := strings.TrimSpace(os.Getenv("GOPAZ_APPIMAGE"))
	if appImage == "" {
		return "", false
	}
	abs, err := filepath.Abs(appImage)
	if err != nil {
		return "", false
	}
	if resolved, err := filepath.EvalSymlinks(abs); err == nil {
		abs = resolved
	}
	info, err := os.Stat(abs)
	if err != nil || !info.Mode().IsRegular() {
		return "", false
	}
	dir := filepath.Dir(abs)
	probe, err := os.CreateTemp(dir, ".gopaz-update-probe-*")
	if err != nil {
		return "", false
	}
	name := probe.Name()
	_ = probe.Close()
	_ = os.Remove(name)
	return abs, true
}

func parseSHA256Digest(digest string) (string, bool) {
	digest = strings.TrimSpace(digest)
	lower := strings.ToLower(digest)
	if !strings.HasPrefix(lower, "sha256:") {
		return "", false
	}
	sum := strings.TrimSpace(digest[len("sha256:"):])
	if len(sum) != 64 {
		return "", false
	}
	if _, err := hex.DecodeString(sum); err != nil {
		return "", false
	}
	return strings.ToLower(sum), true
}

type updater struct {
	current string

	mu     sync.Mutex
	status UpdateStatus
	target string
}

func newUpdater(current string) *updater {
	target, can := detectUpdateTarget()
	return &updater{
		current: current,
		target:  target,
		status: UpdateStatus{
			Current:       current,
			State:         updateStateIdle,
			CanSelfUpdate: can,
		},
	}
}

var (
	defaultUpdaterMu   sync.Mutex
	defaultUpdaterInst *updater
)

func updaterInstance() *updater {
	defaultUpdaterMu.Lock()
	defer defaultUpdaterMu.Unlock()
	if defaultUpdaterInst == nil {
		defaultUpdaterInst = newUpdater(version)
	}
	return defaultUpdaterInst
}

func setDefaultUpdater(u *updater) {
	defaultUpdaterMu.Lock()
	defaultUpdaterInst = u
	defaultUpdaterMu.Unlock()
}

func (u *updater) Status() UpdateStatus {
	u.mu.Lock()
	defer u.mu.Unlock()
	s := u.status
	s.Current = u.current
	return s
}

// startAutoUpdate checks GitHub shortly after the UI server starts, installs a
// newer release automatically, and keeps checking periodically while the app
// stays open. It only runs for a writable AppImage target.
func startAutoUpdate() {
	if updateDisabled() {
		return
	}
	if _, ok := detectUpdateTarget(); !ok {
		return
	}
	go func() {
		time.Sleep(900 * time.Millisecond)
		updaterInstance().checkNow(true)
		ticker := time.NewTicker(updateCheckInterval)
		defer ticker.Stop()
		for range ticker.C {
			updaterInstance().checkNow(true)
		}
	}()
}

// checkNow queries GitHub for the latest release. When install is true and a
// newer release is available, the download and atomic replacement of the
// running AppImage start in the background.
func (u *updater) checkNow(install bool) UpdateStatus {
	u.mu.Lock()
	switch u.status.State {
	case updateStateDownloading, updateStateInstalling, updateStateReady, updateStateRestarting:
		s := u.status
		u.mu.Unlock()
		return s
	case updateStateChecking:
		s := u.status
		u.mu.Unlock()
		return s
	}
	target, can := detectUpdateTarget()
	u.target = target
	u.status.CanSelfUpdate = can
	u.status.State = updateStateChecking
	u.status.Error = ""
	u.mu.Unlock()

	releases, err := fetchGitHubReleases()
	checkedAt := time.Now().UTC().Format(time.RFC3339)

	u.mu.Lock()
	defer u.mu.Unlock()
	u.status.CheckedAt = checkedAt
	if err != nil {
		u.status.State = updateStateError
		u.status.Error = err.Error()
		return u.status
	}
	current, ok := parseVersion(u.current)
	if !ok {
		u.status.State = updateStateError
		u.status.Error = fmt.Sprintf("invalid current version %q", u.current)
		return u.status
	}
	release, available := selectUpdateRelease(releases, current)
	if release == nil {
		u.status.Available = false
		u.status.RestartRequired = false
		u.status.Progress = 0
		u.status.Downloaded = 0
		u.status.Total = 0
		u.status.Latest = u.current
		u.status.ReleaseURL = ""
		u.status.Error = ""
		u.status.State = updateStateUpToDate
		return u.status
	}
	u.status.Latest = release.Tag
	u.status.ReleaseURL = release.ReleaseURL
	u.status.Total = release.AssetSize
	u.status.Downloaded = 0
	u.status.Progress = 0
	u.status.Error = ""
	if !available {
		u.status.Available = false
		u.status.RestartRequired = false
		u.status.State = updateStateUpToDate
		return u.status
	}
	u.status.Available = true
	u.status.RestartRequired = false
	if install && target != "" && can {
		u.status.State = updateStateDownloading
		go u.install(release, target)
		return u.status
	}
	u.status.State = updateStateAvailable
	return u.status
}

func (u *updater) setProgress(downloaded, total int64) {
	u.mu.Lock()
	defer u.mu.Unlock()
	if u.status.State != updateStateDownloading {
		return
	}
	u.status.Downloaded = downloaded
	if total > 0 {
		u.status.Total = total
		p := int(downloaded * 100 / total)
		if p > 99 {
			p = 99
		}
		if p < 0 {
			p = 0
		}
		u.status.Progress = p
	}
}

func (u *updater) install(rel *updateRelease, target string) {
	err := u.downloadAndInstall(rel, target)
	u.mu.Lock()
	defer u.mu.Unlock()
	if err != nil {
		u.status.State = updateStateError
		u.status.Error = err.Error()
		u.status.Downloaded = 0
		u.status.Progress = 0
		return
	}
	u.status.State = updateStateReady
	u.status.RestartRequired = true
	u.status.Available = true
	u.status.Error = ""
	u.status.Progress = 100
	if rel.AssetSize > 0 {
		u.status.Total = rel.AssetSize
		u.status.Downloaded = rel.AssetSize
	}
}

func cleanStaleUpdateParts(dir string) {
	matches, err := filepath.Glob(filepath.Join(dir, ".gopaz-update-*.part"))
	if err != nil {
		return
	}
	cutoff := time.Now().Add(-24 * time.Hour)
	for _, p := range matches {
		if st, err := os.Stat(p); err == nil && st.ModTime().Before(cutoff) {
			_ = os.Remove(p)
		}
	}
}

func (u *updater) downloadAndInstall(rel *updateRelease, target string) error {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	idle := time.AfterFunc(updateDownloadIdle, cancel)
	defer idle.Stop()

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, rel.AssetURL, nil)
	if err != nil {
		return fmt.Errorf("invalid download URL: %w", err)
	}
	req.Header.Set("User-Agent", "gopaz-updater/"+version)
	req.Header.Set("Accept", "application/octet-stream")
	resp, err := updateDownloadClient.Do(req)
	if err != nil {
		return fmt.Errorf("download failed: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("download failed: HTTP %d", resp.StatusCode)
	}
	dir := filepath.Dir(target)
	cleanStaleUpdateParts(dir)
	tmp, err := os.CreateTemp(dir, ".gopaz-update-*.part")
	if err != nil {
		return fmt.Errorf("cannot write to %s: %w", dir, err)
	}
	tmpPath := tmp.Name()
	renamed := false
	closed := false
	defer func() {
		if !closed {
			_ = tmp.Close()
		}
		if !renamed {
			_ = os.Remove(tmpPath)
		}
	}()

	hash := sha256.New()
	writer := io.MultiWriter(tmp, hash)
	limit := rel.AssetSize
	if limit <= 0 {
		limit = updateMaxDownloadSize
	}
	var magic [4]byte
	if _, err := io.ReadFull(resp.Body, magic[:]); err != nil {
		if ctx.Err() != nil {
			return fmt.Errorf("download stalled for %s", updateDownloadIdle)
		}
		return fmt.Errorf("download failed: %w", err)
	}
	if string(magic[:]) != "\x7fELF" {
		return errors.New("downloaded file is not an AppImage")
	}
	if _, err := writer.Write(magic[:]); err != nil {
		return fmt.Errorf("write failed: %w", err)
	}
	downloaded := int64(len(magic))
	if downloaded > limit {
		return errors.New("download is larger than expected")
	}
	buf := make([]byte, 64*1024)
	lastProgress := time.Now()
	for {
		n, rerr := resp.Body.Read(buf)
		if n > 0 {
			idle.Reset(updateDownloadIdle)
			if _, werr := writer.Write(buf[:n]); werr != nil {
				return fmt.Errorf("write failed: %w", werr)
			}
			downloaded += int64(n)
			if downloaded > limit {
				return errors.New("download is larger than expected")
			}
			if now := time.Now(); now.Sub(lastProgress) >= 150*time.Millisecond {
				lastProgress = now
				u.setProgress(downloaded, rel.AssetSize)
			}
		}
		if rerr == io.EOF {
			break
		}
		if rerr != nil {
			if ctx.Err() != nil {
				return fmt.Errorf("download stalled for %s", updateDownloadIdle)
			}
			return fmt.Errorf("download failed: %w", rerr)
		}
	}
	u.setProgress(downloaded, rel.AssetSize)
	if rel.AssetSize > 0 && downloaded != rel.AssetSize {
		return fmt.Errorf("download size mismatch: got %d bytes, want %d", downloaded, rel.AssetSize)
	}
	sum := hex.EncodeToString(hash.Sum(nil))
	if rel.AssetDigest != "" {
		expected, ok := parseSHA256Digest(rel.AssetDigest)
		if !ok {
			return fmt.Errorf("unsupported release digest %q", rel.AssetDigest)
		}
		if !strings.EqualFold(sum, expected) {
			return errors.New("downloaded file checksum does not match the release digest")
		}
	}
	if err := tmp.Sync(); err != nil {
		return fmt.Errorf("write failed: %w", err)
	}
	if err := tmp.Close(); err != nil {
		return fmt.Errorf("write failed: %w", err)
	}
	closed = true
	if err := os.Chmod(tmpPath, 0o755); err != nil {
		return fmt.Errorf("chmod failed: %w", err)
	}

	u.mu.Lock()
	u.status.State = updateStateInstalling
	u.status.Progress = 99
	u.mu.Unlock()

	if err := os.Rename(tmpPath, target); err != nil {
		return fmt.Errorf("could not replace %s: %w", filepath.Base(target), err)
	}
	renamed = true
	if d, err := os.Open(dir); err == nil {
		_ = d.Sync()
		_ = d.Close()
	}
	return nil
}

// restart starts the replaced AppImage as a detached process, preserving the
// original arguments so headless/browser modes come back the same way.
func (u *updater) restart() error {
	u.mu.Lock()
	if !u.status.RestartRequired {
		u.mu.Unlock()
		return errors.New("no installed update to apply")
	}
	if u.status.State == updateStateRestarting {
		u.mu.Unlock()
		return errors.New("restart already in progress")
	}
	target := u.target
	prevState := u.status.State
	u.status.State = updateStateRestarting
	u.mu.Unlock()

	fail := func(err error) error {
		u.mu.Lock()
		u.status.State = prevState
		u.mu.Unlock()
		return err
	}
	if target == "" {
		var ok bool
		target, ok = detectUpdateTarget()
		if !ok {
			return fail(errors.New("update target not found"))
		}
	}
	if st, err := os.Stat(target); err != nil || !st.Mode().IsRegular() {
		return fail(errors.New("installed AppImage not found"))
	}
	args := os.Args[1:]
	var cmd *exec.Cmd
	if len(args) > 0 {
		// Let the old process release its port before the new instance starts.
		shArgs := append([]string{"-c", `sleep 1; exec "$0" "$@"`, target}, args...)
		cmd = exec.Command("/bin/sh", shArgs...)
	} else {
		cmd = exec.Command(target)
	}
	cmd.Env = os.Environ()
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	detachProcess(cmd)
	if err := cmd.Start(); err != nil {
		return fail(fmt.Errorf("could not start updated app: %w", err))
	}
	_ = cmd.Process.Release()
	return nil
}

var (
	appExitMu sync.Mutex
	appExitFn func()
)

func setAppExitFunc(fn func()) {
	appExitMu.Lock()
	appExitFn = fn
	appExitMu.Unlock()
}

func requestAppExit() {
	appExitMu.Lock()
	fn := appExitFn
	appExitMu.Unlock()
	if fn != nil {
		fn()
		return
	}
	closeDesktopWindow()
}

func handleUpdate(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		writeError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	writeJSON(w, http.StatusOK, updaterInstance().Status())
}

func handleUpdateTrigger(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	writeJSON(w, http.StatusOK, updaterInstance().checkNow(true))
}

func handleUpdateRestart(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	u := updaterInstance()
	if err := u.restart(); err != nil {
		writeError(w, http.StatusConflict, err.Error())
		return
	}
	writeJSON(w, http.StatusOK, u.Status())
	if flusher, ok := w.(http.Flusher); ok {
		flusher.Flush()
	}
	go func() {
		time.Sleep(250 * time.Millisecond)
		requestAppExit()
	}()
}
