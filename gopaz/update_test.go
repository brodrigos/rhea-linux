package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"
)

func TestParseVersion(t *testing.T) {
	valid := []struct {
		in   string
		want semver
	}{
		{"v0.2.0", semver{0, 2, 0}},
		{"0.3.0", semver{0, 3, 0}},
		{"V1.10.20", semver{1, 10, 20}},
		{" v9.9.9 ", semver{9, 9, 9}},
	}
	for _, tc := range valid {
		got, ok := parseVersion(tc.in)
		if !ok || got != tc.want {
			t.Errorf("parseVersion(%q) = %+v, %v; want %+v, true", tc.in, got, ok, tc.want)
		}
	}
	for _, in := range []string{"", "v", "v1", "v1.2", "v1.2.3.4", "v1.2.3-rc1", "v1.2.3+meta", "abc", "v1.2.x"} {
		if _, ok := parseVersion(in); ok {
			t.Errorf("parseVersion(%q) ok = true, want false", in)
		}
	}
	if !(semver{0, 4, 0}).greater(semver{0, 3, 9}) {
		t.Error("0.4.0 should be greater than 0.3.9")
	}
	if (semver{0, 3, 0}).greater(semver{0, 3, 0}) {
		t.Error("equal versions must not compare greater")
	}
}

func TestSelectUpdateRelease(t *testing.T) {
	asset := func(name string) []githubAsset {
		return []githubAsset{{Name: name, Size: 10, BrowserDownloadURL: "https://example.test/" + name}}
	}
	releases := []githubRelease{
		{TagName: "v9.9.9", Prerelease: true, Assets: asset("Gopaz-v9.9.9-x86_64.AppImage")},
		{TagName: "v9.9.8", Draft: true, Assets: asset("Gopaz-v9.9.8-x86_64.AppImage")},
		{TagName: "v9.9.7", Assets: asset("Gopaz-v9.9.7-arm64.AppImage")},
		{TagName: "v0.3.5", HTMLURL: "https://example.test/release", Assets: asset("Gopaz-v0.3.5-x86_64.AppImage")},
		{TagName: "v0.4.0", Assets: asset("Gopaz-v0.4.0-x86_64.tar.gz")},
		{TagName: "v0.3.0", Assets: asset("Gopaz-v0.3.0-x86_64.AppImage")},
	}
	release, available := selectUpdateRelease(releases, semver{0, 3, 0})
	if runtime.GOARCH != "amd64" {
		t.Skip("asset matching test assumes amd64")
	}
	if release == nil || release.Tag != "v0.3.5" || !available {
		t.Fatalf("selectUpdateRelease = %+v, %v; want v0.3.5, true", release, available)
	}
	if release.AssetURL == "" || release.ReleaseURL != "https://example.test/release" {
		t.Fatalf("unexpected release fields: %+v", release)
	}
	release, available = selectUpdateRelease(releases, semver{0, 3, 5})
	if release == nil || release.Tag != "v0.3.5" || available {
		t.Fatalf("selectUpdateRelease at latest = %+v, %v; want v0.3.5, false", release, available)
	}
	if release, available := selectUpdateRelease(releases[2:3], semver{0, 1, 0}); release != nil || available {
		t.Fatalf("release without matching asset should be ignored: %+v, %v", release, available)
	}
}

func testAsset(prefix string) []byte {
	return append([]byte("\x7fELF"), bytes.Repeat([]byte(prefix), 4096)...)
}

func assetDigest(data []byte) string {
	sum := sha256.Sum256(data)
	return "sha256:" + hex.EncodeToString(sum[:])
}

func newMockReleaseServer(t *testing.T, releases []githubRelease, assets map[string][]byte, hits *int) *httptest.Server {
	t.Helper()
	var srv *httptest.Server
	srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.URL.Path == "/repos/"+updateRepoOwner+"/"+updateRepoName+"/releases":
			if hits != nil {
				*hits++
			}
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(releases)
		case strings.HasPrefix(r.URL.Path, "/asset/"):
			data, ok := assets[strings.TrimPrefix(r.URL.Path, "/asset/")]
			if !ok {
				http.NotFound(w, r)
				return
			}
			_, _ = w.Write(data)
		default:
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(srv.Close)
	// Patch relative asset URLs to this server.
	for i := range releases {
		for j := range releases[i].Assets {
			if strings.HasPrefix(releases[i].Assets[j].BrowserDownloadURL, "/") {
				releases[i].Assets[j].BrowserDownloadURL = srv.URL + releases[i].Assets[j].BrowserDownloadURL
			}
		}
	}
	return srv
}

func waitForUpdateState(t *testing.T, u *updater, want string) UpdateStatus {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for {
		st := u.Status()
		if st.State == want {
			return st
		}
		if time.Now().After(deadline) {
			t.Fatalf("update state = %q (%+v), want %q", st.State, st, want)
		}
		time.Sleep(10 * time.Millisecond)
	}
}

func TestUpdateCheckAndInstall(t *testing.T) {
	if runtime.GOARCH != "amd64" {
		t.Skip("asset matching test assumes amd64")
	}
	asset := testAsset("new-version")
	release := githubRelease{
		TagName: "v9.1.0",
		HTMLURL: "https://example.test/releases/v9.1.0",
		Assets: []githubAsset{{
			Name:               "Gopaz-v9.1.0-x86_64.AppImage",
			Size:               int64(len(asset)),
			BrowserDownloadURL: "/asset/Gopaz-v9.1.0-x86_64.AppImage",
			Digest:             assetDigest(asset),
		}},
	}
	hits := 0
	srv := newMockReleaseServer(t, []githubRelease{release}, map[string][]byte{
		"Gopaz-v9.1.0-x86_64.AppImage": asset,
	}, &hits)
	t.Setenv("GOPAZ_UPDATE_API", srv.URL)

	dir := t.TempDir()
	target := filepath.Join(dir, "Gopaz.AppImage")
	old := testAsset("old-version")
	if err := os.WriteFile(target, old, 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("GOPAZ_APPIMAGE", target)

	u := newUpdater("v0.3.0")
	st := u.checkNow(true)
	if st.State != updateStateDownloading && st.State != updateStateReady {
		t.Fatalf("after check state = %q (%+v), want downloading or ready", st.State, st)
	}
	st = waitForUpdateState(t, u, updateStateReady)
	if !st.Available || !st.RestartRequired || st.Latest != "v9.1.0" {
		t.Fatalf("unexpected ready status: %+v", st)
	}
	if st.Progress != 100 || st.Error != "" {
		t.Fatalf("unexpected progress/error: %+v", st)
	}
	if st.ReleaseURL != "https://example.test/releases/v9.1.0" {
		t.Fatalf("releaseUrl = %q", st.ReleaseURL)
	}
	got, err := os.ReadFile(target)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(got, asset) {
		t.Fatal("target file was not replaced with the downloaded asset")
	}
	info, err := os.Stat(target)
	if err != nil {
		t.Fatal(err)
	}
	if info.Mode().Perm()&0o111 == 0 {
		t.Fatalf("target mode = %v, want executable", info.Mode().Perm())
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	for _, e := range entries {
		if strings.HasPrefix(e.Name(), ".gopaz-update-") {
			t.Fatalf("leftover temp file: %s", e.Name())
		}
	}
	if hits != 1 {
		t.Fatalf("GitHub API hits = %d, want 1", hits)
	}
	// Once an update is ready, another check must not start a new download.
	if again := u.checkNow(true); again.State != updateStateReady {
		t.Fatalf("check while ready = %+v, want ready", again)
	}
	if hits != 1 {
		t.Fatalf("GitHub API hits after ready check = %d, want 1", hits)
	}
}

func TestUpdateCheckUpToDate(t *testing.T) {
	if runtime.GOARCH != "amd64" {
		t.Skip("asset matching test assumes amd64")
	}
	release := githubRelease{
		TagName: "v0.3.0",
		Assets: []githubAsset{{
			Name:               "Gopaz-v0.3.0-x86_64.AppImage",
			Size:               10,
			BrowserDownloadURL: "https://example.test/Gopaz-v0.3.0-x86_64.AppImage",
		}},
	}
	srv := newMockReleaseServer(t, []githubRelease{release}, nil, nil)
	t.Setenv("GOPAZ_UPDATE_API", srv.URL)
	target := filepath.Join(t.TempDir(), "Gopaz.AppImage")
	old := testAsset("old")
	if err := os.WriteFile(target, old, 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("GOPAZ_APPIMAGE", target)

	u := newUpdater("v0.3.0")
	st := u.checkNow(true)
	if st.State != updateStateUpToDate || st.Available || st.RestartRequired {
		t.Fatalf("status = %+v, want up-to-date", st)
	}
	if st.Latest != "v0.3.0" {
		t.Fatalf("latest = %q, want v0.3.0", st.Latest)
	}
	got, _ := os.ReadFile(target)
	if !bytes.Equal(got, old) {
		t.Fatal("target changed on an up-to-date check")
	}
}

func TestUpdateDownloadErrors(t *testing.T) {
	if runtime.GOARCH != "amd64" {
		t.Skip("asset matching test assumes amd64")
	}
	good := testAsset("good")
	cases := []struct {
		name   string
		asset  []byte
		size   int64
		digest string
		want   string
	}{
		{
			name:   "digest mismatch",
			asset:  good,
			size:   int64(len(good)),
			digest: "sha256:" + strings.Repeat("0", 64),
			want:   "checksum",
		},
		{
			name:   "size mismatch",
			asset:  good,
			size:   int64(len(good)) + 5,
			digest: assetDigest(good),
			want:   "size mismatch",
		},
		{
			name:   "not an ELF",
			asset:  []byte("not an appimage"),
			size:   int64(len("not an appimage")),
			digest: assetDigest([]byte("not an appimage")),
			want:   "not an AppImage",
		},
		{
			name:   "malformed digest",
			asset:  good,
			size:   int64(len(good)),
			digest: "sha256:xyz",
			want:   "unsupported release digest",
		},
		{
			name:   "unsupported digest",
			asset:  good,
			size:   int64(len(good)),
			digest: "md5:abc",
			want:   "unsupported release digest",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			release := githubRelease{
				TagName: "v9.2.0",
				Assets: []githubAsset{{
					Name:               "Gopaz-v9.2.0-x86_64.AppImage",
					Size:               tc.size,
					BrowserDownloadURL: "/asset/Gopaz-v9.2.0-x86_64.AppImage",
					Digest:             tc.digest,
				}},
			}
			srv := newMockReleaseServer(t, []githubRelease{release}, map[string][]byte{
				"Gopaz-v9.2.0-x86_64.AppImage": tc.asset,
			}, nil)
			t.Setenv("GOPAZ_UPDATE_API", srv.URL)
			dir := t.TempDir()
			target := filepath.Join(dir, "Gopaz.AppImage")
			old := testAsset("old")
			if err := os.WriteFile(target, old, 0o755); err != nil {
				t.Fatal(err)
			}
			t.Setenv("GOPAZ_APPIMAGE", target)

			u := newUpdater("v0.3.0")
			u.checkNow(true)
			st := waitForUpdateState(t, u, updateStateError)
			if !strings.Contains(st.Error, tc.want) {
				t.Fatalf("error = %q, want substring %q", st.Error, tc.want)
			}
			if !st.Available || st.RestartRequired || st.State == updateStateReady {
				t.Fatalf("unexpected status after failed install: %+v", st)
			}
			got, _ := os.ReadFile(target)
			if !bytes.Equal(got, old) {
				t.Fatal("target changed after a failed install")
			}
			entries, _ := os.ReadDir(dir)
			for _, e := range entries {
				if strings.HasPrefix(e.Name(), ".gopaz-update-") {
					t.Fatalf("leftover temp file: %s", e.Name())
				}
			}
		})
	}
}

func TestUpdateWithoutAppImageTarget(t *testing.T) {
	if runtime.GOARCH != "amd64" {
		t.Skip("asset matching test assumes amd64")
	}
	asset := testAsset("new")
	release := githubRelease{
		TagName: "v9.3.0",
		Assets: []githubAsset{{
			Name:               "Gopaz-v9.3.0-x86_64.AppImage",
			Size:               int64(len(asset)),
			BrowserDownloadURL: "/asset/Gopaz-v9.3.0-x86_64.AppImage",
			Digest:             assetDigest(asset),
		}},
	}
	srv := newMockReleaseServer(t, []githubRelease{release}, map[string][]byte{
		"Gopaz-v9.3.0-x86_64.AppImage": asset,
	}, nil)
	t.Setenv("GOPAZ_UPDATE_API", srv.URL)
	t.Setenv("GOPAZ_APPIMAGE", "")

	u := newUpdater("v0.3.0")
	st := u.checkNow(true)
	if st.State != updateStateAvailable || !st.Available || st.CanSelfUpdate || st.RestartRequired {
		t.Fatalf("status = %+v, want available without self-update", st)
	}
	if err := u.restart(); err == nil {
		t.Fatal("restart without an installed update should fail")
	}
}

func TestUpdateIgnoresInheritedAppImage(t *testing.T) {
	if runtime.GOARCH != "amd64" {
		t.Skip("asset matching test assumes amd64")
	}
	asset := testAsset("new")
	release := githubRelease{
		TagName: "v9.5.0",
		Assets: []githubAsset{{
			Name:               "Gopaz-v9.5.0-x86_64.AppImage",
			Size:               int64(len(asset)),
			BrowserDownloadURL: "/asset/Gopaz-v9.5.0-x86_64.AppImage",
			Digest:             assetDigest(asset),
		}},
	}
	srv := newMockReleaseServer(t, []githubRelease{release}, map[string][]byte{
		"Gopaz-v9.5.0-x86_64.AppImage": asset,
	}, nil)
	t.Setenv("GOPAZ_UPDATE_API", srv.URL)
	victim := filepath.Join(t.TempDir(), "freebuff.AppImage")
	old := testAsset("victim")
	if err := os.WriteFile(victim, old, 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("APPIMAGE", victim)
	t.Setenv("GOPAZ_APPIMAGE", "")

	u := newUpdater("v0.3.0")
	st := u.checkNow(true)
	if st.State != updateStateAvailable || !st.Available || st.CanSelfUpdate || st.RestartRequired {
		t.Fatalf("status = %+v, want available without self-update", st)
	}
	got, err := os.ReadFile(victim)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(got, old) {
		t.Fatal("inherited APPIMAGE target was modified")
	}
}

func TestUpdateRestart(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("shell script restart test")
	}
	dir := t.TempDir()
	target := filepath.Join(dir, "Gopaz.AppImage")
	marker := filepath.Join(dir, "restarted")
	script := "#!/bin/sh\necho ok > \"$GOPAZ_TEST_RESTART_MARKER\"\n"
	if err := os.WriteFile(target, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("GOPAZ_TEST_RESTART_MARKER", marker)
	u := newUpdater("v0.3.0")
	u.mu.Lock()
	u.target = target
	u.status.State = updateStateReady
	u.status.RestartRequired = true
	u.status.Available = true
	u.status.Latest = "v9.4.0"
	u.mu.Unlock()

	if err := u.restart(); err != nil {
		t.Fatalf("restart: %v", err)
	}
	if st := u.Status(); st.State != updateStateRestarting {
		t.Fatalf("state after restart = %q, want restarting", st.State)
	}
	if err := u.restart(); err == nil {
		t.Fatal("second restart should fail while restarting")
	}
	deadline := time.Now().Add(5 * time.Second)
	for {
		if _, err := os.Stat(marker); err == nil {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("restarted process did not run")
		}
		time.Sleep(20 * time.Millisecond)
	}
}

func TestUpdateHandlers(t *testing.T) {
	if runtime.GOARCH != "amd64" {
		t.Skip("asset matching test assumes amd64")
	}
	release := githubRelease{
		TagName: "v0.3.0",
		Assets: []githubAsset{{
			Name:               "Gopaz-v0.3.0-x86_64.AppImage",
			Size:               10,
			BrowserDownloadURL: "https://example.test/Gopaz-v0.3.0-x86_64.AppImage",
		}},
	}
	srv := newMockReleaseServer(t, []githubRelease{release}, nil, nil)
	t.Setenv("GOPAZ_UPDATE_API", srv.URL)
	t.Setenv("GOPAZ_APPIMAGE", "")
	prev := defaultUpdaterInst
	setDefaultUpdater(newUpdater(version))
	defer func() { setDefaultUpdater(prev) }()

	mux := newMux()
	rec := httptest.NewRecorder()
	mux.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/api/update", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("GET /api/update status = %d", rec.Code)
	}
	var st UpdateStatus
	if err := json.Unmarshal(rec.Body.Bytes(), &st); err != nil {
		t.Fatal(err)
	}
	if st.Current != version || st.State != updateStateIdle {
		t.Fatalf("initial status = %+v", st)
	}

	rec = httptest.NewRecorder()
	mux.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/api/update", nil))
	if rec.Code != http.StatusMethodNotAllowed {
		t.Fatalf("POST /api/update status = %d, want 405", rec.Code)
	}
	rec = httptest.NewRecorder()
	mux.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/api/update/check", nil))
	if rec.Code != http.StatusMethodNotAllowed {
		t.Fatalf("GET /api/update/check status = %d, want 405", rec.Code)
	}

	rec = httptest.NewRecorder()
	mux.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/api/update/check", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("POST /api/update/check status = %d", rec.Code)
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &st); err != nil {
		t.Fatal(err)
	}
	if st.State != updateStateUpToDate || st.Available {
		t.Fatalf("check status = %+v, want up-to-date", st)
	}
	rec = httptest.NewRecorder()
	mux.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/api/update/restart", nil))
	if rec.Code != http.StatusConflict {
		t.Fatalf("POST /api/update/restart status = %d, want 409", rec.Code)
	}
}
