#!/usr/bin/env bash
# Build, tag and publish a Gopaz release on GitHub.
#
# Reads the version from gopaz/main.go, runs the checks, builds the AppImage,
# tags the current main commit, pushes main and the tag, creates the GitHub
# release (or resumes an unfinished one), uploads Gopaz-<version>-x86_64.AppImage
# and verifies the asset size and SHA-256 digest reported by the GitHub API.
#
# Requirements: git, curl, python3, sha256sum, Go and the AppImage build
# toolchain (see packaging/build-appimage.sh), and a GitHub token with write
# access to the repository (Contents: read and write) in GH_TOKEN or
# GITHUB_TOKEN. Git pushes authenticate with the same token.
set -euo pipefail

BRANCH="main"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CALLER_PWD="$PWD"

usage() {
  cat <<'EOF'
Usage: packaging/release.sh [options]

Reads the version from gopaz/main.go (vX.Y.Z) and publishes it on GitHub:
tests -> AppImage build -> tag -> git push -> GitHub release -> asset upload
-> size and SHA-256 digest verification.

The working tree must be clean, on main, and main must not be behind
origin/main. The tag vX.Y.Z is created on HEAD. If the tag, the release or the
asset already exist from an interrupted run, matching ones are reused.

Options:
  --title <text>        Release title (default: "Gopaz <version>")
  --notes <text>        Release notes text (default: generated summary)
  --notes-file <file>   Read release notes from a file
  --skip-tests          Do not run go test before building
  --skip-build          Reuse dist/Gopaz-<version>-x86_64.AppImage
  --dry-run             Run preflight checks and print the plan; change nothing
  -h, --help            Show this help

Environment:
  GH_TOKEN, GITHUB_TOKEN   GitHub token with write access (required)
  RELEASE_REPO             owner/name (default: parsed from the origin remote)
  GITHUB_API_URL           API base URL (default: https://api.github.com)
  DIST                     AppImage output directory (default: <repo>/dist)
  RELEASE_UPLOAD_TIMEOUT   Upload time limit in seconds (default: 900)
EOF
}

die() { echo "release: error: $*" >&2; exit 1; }
note() { echo "==> $*"; }

TITLE=""
NOTES=""
NOTES_FILE=""
SKIP_TESTS=0
SKIP_BUILD=0
DRY_RUN=0

while [ $# -gt 0 ]; do
  case "$1" in
    --title) [ $# -ge 2 ] || die "--title needs a value"; TITLE="$2"; shift 2 ;;
    --notes) [ $# -ge 2 ] || die "--notes needs a value"; NOTES="$2"; shift 2 ;;
    --notes-file) [ $# -ge 2 ] || die "--notes-file needs a path"; NOTES_FILE="$2"; shift 2 ;;
    --skip-tests) SKIP_TESTS=1; shift ;;
    --skip-build) SKIP_BUILD=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "unknown option: $1 (try --help)" ;;
  esac
done

[ -z "$NOTES" ] || [ -z "$NOTES_FILE" ] || die "--notes and --notes-file cannot be used together"
if [ -n "$NOTES_FILE" ]; then
  NOTES_FILE="$(cd "$(dirname "$NOTES_FILE")" 2>/dev/null && pwd)/$(basename "$NOTES_FILE")" || die "notes file not found: $NOTES_FILE"
  [ -f "$NOTES_FILE" ] || die "notes file not found: $NOTES_FILE"
fi
DIST="${DIST:-$ROOT/dist}"
case "$DIST" in
  /*) ;;
  *) DIST="$CALLER_PWD/$DIST" ;;
esac

for tool in git curl python3 sha256sum; do
  command -v "$tool" >/dev/null 2>&1 || die "required tool not found: $tool"
done
if ! command -v go >/dev/null 2>&1 && [ -x "$HOME/.local/go/bin/go" ]; then
  export PATH="$HOME/.local/go/bin:$PATH"
fi

cd "$ROOT"

[ -f gopaz/main.go ] || die "gopaz/main.go not found in $ROOT"
VERSION="$(sed -n 's/^const version = "\(.*\)"/\1/p' gopaz/main.go | head -n 1)"
[ -n "$VERSION" ] || die "cannot read the version from gopaz/main.go"
[[ "$VERSION" =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]] || die "version '$VERSION' in gopaz/main.go must be vMAJOR.MINOR.PATCH; the in-app updater only accepts plain vX.Y.Z tags"

ASSET="Gopaz-$VERSION-x86_64.AppImage"
APPIMAGE="$DIST/$ASSET"

note "version $VERSION (from gopaz/main.go)"

git rev-parse --is-inside-work-tree >/dev/null 2>&1 || die "$ROOT is not a git repository"
HEAD_SHA="$(git rev-parse HEAD)"
CURRENT_BRANCH="$(git symbolic-ref --quiet --short HEAD || true)"
[ "$CURRENT_BRANCH" = "$BRANCH" ] || die "current branch is '${CURRENT_BRANCH:-detached HEAD}'; releases are made from '$BRANCH'"
[ -z "$(git status --porcelain)" ] || die "working tree is not clean; commit or stash the changes first"

if [ -n "${RELEASE_REPO:-}" ]; then
  SLUG="$RELEASE_REPO"
else
  ORIGIN_URL="$(git remote get-url origin 2>/dev/null || true)"
  [ -n "$ORIGIN_URL" ] || die "no origin remote; add one or set RELEASE_REPO=owner/repo"
  SLUG="$(python3 - "$ORIGIN_URL" <<'PY'
import re, sys
url = sys.argv[1].strip()
m = re.match(r"^(?:https?://(?:[^@/]+@)?github\.com/|ssh://git@github\.com/|git@github\.com:)([^/]+)/([^/]+?)(?:\.git)?/?$", url)
if m:
    print(f"{m.group(1)}/{m.group(2)}")
PY
)"
  [ -n "$SLUG" ] || die "cannot read owner/repo from origin '$ORIGIN_URL'; set RELEASE_REPO=owner/repo"
fi
[[ "$SLUG" =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]] || die "invalid repository '$SLUG' (expected owner/name)"

git fetch --quiet --tags origin "+refs/heads/$BRANCH:refs/remotes/origin/$BRANCH" || die "git fetch origin failed"
git merge-base --is-ancestor "refs/remotes/origin/$BRANCH" HEAD || die "local $BRANCH is behind or diverged from origin/$BRANCH; pull or rebase first"

TAG_LOCAL="$(git rev-parse -q --verify "refs/tags/$VERSION^{commit}" || true)"
if [ -n "$TAG_LOCAL" ] && [ "$TAG_LOCAL" != "$HEAD_SHA" ]; then
  die "tag $VERSION already exists at ${TAG_LOCAL:0:12}, not at HEAD ${HEAD_SHA:0:12}"
fi
REMOTE_TAGS="$(git ls-remote origin "refs/tags/$VERSION" "refs/tags/$VERSION^{}" 2>/dev/null || true)"
if [ -n "$REMOTE_TAGS" ]; then
  REMOTE_TAG_COMMIT="$(printf '%s\n' "$REMOTE_TAGS" | python3 -c '
import sys
rows = [line.split() for line in sys.stdin if line.strip()]
print(next((r[0] for r in rows if r[1].endswith("^{}")), rows[0][0] if rows else ""))
')"
  [ "$REMOTE_TAG_COMMIT" = "$HEAD_SHA" ] || die "remote tag $VERSION already exists at ${REMOTE_TAG_COMMIT:0:12}, not at HEAD ${HEAD_SHA:0:12}"
fi

TOKEN="${GH_TOKEN:-${GITHUB_TOKEN:-}}"
if [ "$DRY_RUN" = 0 ]; then
  [ -n "$TOKEN" ] || die "GH_TOKEN (or GITHUB_TOKEN) is required; use a token with write access to $SLUG"
  case "$TOKEN" in
    *[[:space:]\"\\]*) die "GH_TOKEN contains invalid characters" ;;
  esac
else
  echo "==> dry run: no tests, build, tag, push or GitHub API call will run"
fi

if [ "$DRY_RUN" = 1 ]; then
  if [ "$SKIP_TESTS" = 1 ]; then TESTS_PLAN="skipped"; else TESTS_PLAN="go test ./..."; fi
  if [ "$SKIP_BUILD" = 1 ]; then BUILD_PLAN="reuse $APPIMAGE"; else BUILD_PLAN="packaging/build-appimage.sh -> $APPIMAGE"; fi
  if [ -n "$TAG_LOCAL" ]; then TAG_PLAN="$VERSION (already at HEAD)"; else TAG_PLAN="$VERSION on HEAD"; fi
  echo "    repository:  $SLUG"
  echo "    commit:      $HEAD_SHA ($BRANCH)"
  echo "    tests:       $TESTS_PLAN"
  echo "    build:       $BUILD_PLAN"
  echo "    tag:         $TAG_PLAN"
  echo "    push:        $BRANCH and $VERSION to origin"
  echo "    release:     GitHub release $VERSION (title: ${TITLE:-Gopaz $VERSION})"
  echo "    upload:      $ASSET and verify size and sha256 digest"
  exit 0
fi

API="${GITHUB_API_URL:-https://api.github.com}"
API="${API%/}"

WORK="$(mktemp -d "${TMPDIR:-/tmp}/gopaz-release.XXXXXX")"
cleanup() { rm -rf "$WORK"; }
trap cleanup EXIT

GH_HTTP=""
api_call() {
  local method="$1" url="$2" out="$3"
  shift 3
  local code
  code="$(printf 'header = "Authorization: Bearer %s"\nheader = "Accept: application/vnd.github+json"\nheader = "X-GitHub-Api-Version: 2022-11-28"\n' "$TOKEN" \
    | curl -sS --config - -X "$method" -o "$out" -w '%{http_code}' "$@" "$url")" || die "GitHub API request failed: $method $url"
  GH_HTTP="$code"
}
api_error() {
  python3 - "$1" <<'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
except Exception:
    print("invalid JSON response")
    raise SystemExit
msgs = []
if isinstance(d, dict):
    if d.get("message"):
        msgs.append(str(d["message"]))
    for e in d.get("errors") or []:
        if isinstance(e, dict):
            msgs.append(str(e.get("message") or e.get("code") or e))
        else:
            msgs.append(str(e))
print(": ".join(msgs) or "unknown error")
PY
}
json_get() {
  python3 - "$1" "$2" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
for key in sys.argv[2].split("."):
    if key == "":
        continue
    if isinstance(d, list):
        d = d[int(key)] if key.isdigit() and int(key) < len(d) else None
    elif isinstance(d, dict):
        d = d.get(key)
    else:
        d = None
    if d is None:
        break
if d is None:
    print("")
elif isinstance(d, bool):
    print("true" if d else "false")
elif isinstance(d, (dict, list)):
    print(json.dumps(d))
else:
    print(d)
PY
}

note "checking token access to $SLUG"
api_call GET "$API/repos/$SLUG" "$WORK/repo.json"
if [ "$GH_HTTP" != 200 ]; then
  die "cannot access $SLUG with the token (HTTP $GH_HTTP): $(api_error "$WORK/repo.json")"
fi
if [ "$(json_get "$WORK/repo.json" permissions.push)" = "false" ]; then
  die "the token has no push access to $SLUG"
fi

if [ "$SKIP_TESTS" = 0 ]; then
  command -v go >/dev/null 2>&1 || die "go not found; install Go, put it on PATH or pass --skip-tests"
  note "running go test (CGO_ENABLED=0)"
  (cd "$ROOT/gopaz" && CGO_ENABLED=0 go test -count=1 ./...) || die "go test failed"
  if command -v node >/dev/null 2>&1; then
    node --check "$ROOT/gopaz/web/app.js" || die "node --check gopaz/web/app.js failed"
  fi
else
  note "skipping tests (--skip-tests)"
fi

if [ "$SKIP_BUILD" = 0 ]; then
  note "building $APPIMAGE"
  DIST="$DIST" "$ROOT/packaging/build-appimage.sh" || die "AppImage build failed"
else
  note "reusing $APPIMAGE (--skip-build)"
fi
[ -x "$APPIMAGE" ] || die "AppImage not found or not executable: $APPIMAGE"

APPIMAGE_OUT="$(NO_COLOR=1 "$APPIMAGE" -v 2>/dev/null || true)"
if [ "$APPIMAGE_OUT" != "gopaz $VERSION" ]; then
  APPIMAGE_OUT="$(NO_COLOR=1 APPIMAGE_EXTRACT_AND_RUN=1 "$APPIMAGE" -v 2>/dev/null || true)"
fi
[ "$APPIMAGE_OUT" = "gopaz $VERSION" ] || die "$APPIMAGE -v printed '${APPIMAGE_OUT:-nothing}', expected 'gopaz $VERSION'"
SIZE="$(stat -c %s "$APPIMAGE")"
SHA="$(sha256sum "$APPIMAGE" | awk '{print $1}')"
DIGEST="sha256:$SHA"
note "AppImage ready: $SIZE bytes, $DIGEST"

if [ -z "$TAG_LOCAL" ]; then
  git tag "$VERSION" "$HEAD_SHA"
  note "created tag $VERSION at ${HEAD_SHA:0:12}"
else
  note "reusing tag $VERSION at HEAD"
fi

ASKPASS="$WORK/git-askpass.sh"
cat > "$ASKPASS" <<'EOF'
#!/bin/sh
case "$1" in
  *Username*) printf '%s\n' "x-access-token" ;;
  *Password*) printf '%s\n' "${GH_TOKEN:-}" ;;
  *) printf '\n' ;;
esac
EOF
chmod 700 "$ASKPASS"
export GH_TOKEN="$TOKEN"
git_auth() { GIT_ASKPASS="$ASKPASS" GIT_TERMINAL_PROMPT=0 git -c credential.helper= "$@"; }

note "pushing $BRANCH and tag $VERSION to origin"
git_auth push origin "refs/heads/$BRANCH:refs/heads/$BRANCH" || die "git push of $BRANCH failed"
git_auth push origin "refs/tags/$VERSION:refs/tags/$VERSION" || die "git push of tag $VERSION failed"

REMOTE="$(git ls-remote origin "refs/heads/$BRANCH" "refs/tags/$VERSION" "refs/tags/$VERSION^{}")"
remote_ref() {
  printf '%s\n' "$REMOTE" | python3 -c '
import sys
want = sys.argv[1]
rows = [line.split() for line in sys.stdin if line.strip()]
print(next((r[0] for r in rows if r[1] == want), ""))
' "$1"
}
REMOTE_MAIN="$(remote_ref "refs/heads/$BRANCH")"
REMOTE_TAG_COMMIT="$(remote_ref "refs/tags/$VERSION^{}")"
[ -n "$REMOTE_TAG_COMMIT" ] || REMOTE_TAG_COMMIT="$(remote_ref "refs/tags/$VERSION")"
[ "$REMOTE_MAIN" = "$HEAD_SHA" ] || die "origin/$BRANCH is ${REMOTE_MAIN:-missing}, expected $HEAD_SHA"
[ "$REMOTE_TAG_COMMIT" = "$HEAD_SHA" ] || die "origin tag $VERSION is ${REMOTE_TAG_COMMIT:-missing}, expected $HEAD_SHA"
note "origin has $BRANCH and tag $VERSION at ${HEAD_SHA:0:12}"

if [ -z "$TITLE" ]; then TITLE="Gopaz $VERSION"; fi
if [ -n "$NOTES_FILE" ]; then NOTES="$(cat "$NOTES_FILE")"; fi
TITLE="$TITLE" NOTES="$NOTES" VERSION="$VERSION" ASSET="$ASSET" SIZE="$SIZE" SHA="$SHA" HEAD_SHA="$HEAD_SHA" \
python3 - "$WORK/release-payload.json" <<'PY'
import json, os, sys
version = os.environ["VERSION"]
asset = os.environ["ASSET"]
notes = os.environ["NOTES"]
if not notes.strip():
    notes = (
        f"## Gopaz {version}\n\n"
        "AppImage Linux x86_64 com ffmpeg, WebKitGTK e runtime CPU embutidos. "
        "Instalações do AppImage recebem esta versão pela atualização automática.\n\n"
        f"- Asset: `{asset}` ({int(os.environ['SIZE'])} bytes)\n"
        f"- SHA-256: `{os.environ['SHA']}`\n"
        f"- Commit: `{os.environ['HEAD_SHA']}`\n"
    )
payload = {
    "tag_name": version,
    "target_commitish": os.environ["HEAD_SHA"],
    "name": os.environ["TITLE"],
    "body": notes,
    "draft": False,
    "prerelease": False,
    "make_latest": "true",
}
with open(sys.argv[1], "w") as f:
    json.dump(payload, f)
PY

note "looking up release $VERSION on $SLUG"
api_call GET "$API/repos/$SLUG/releases/tags/$VERSION" "$WORK/release.json"
NEW_RELEASE=0
if [ "$GH_HTTP" = 404 ]; then
  note "creating release $VERSION"
  api_call POST "$API/repos/$SLUG/releases" "$WORK/release.json" \
    -H "Content-Type: application/json" --data-binary @"$WORK/release-payload.json"
  [ "$GH_HTTP" = 201 ] || die "creating the release failed (HTTP $GH_HTTP): $(api_error "$WORK/release.json")"
  NEW_RELEASE=1
elif [ "$GH_HTTP" != 200 ]; then
  die "looking up release $VERSION failed (HTTP $GH_HTTP): $(api_error "$WORK/release.json")"
else
  note "reusing existing release $VERSION"
fi

release_meta() {
  REL_TAG="$(json_get "$1" tag_name)"
  REL_DRAFT="$(json_get "$1" draft)"
  REL_PRE="$(json_get "$1" prerelease)"
  REL_URL="$(json_get "$1" html_url)"
  REL_TARGET="$(json_get "$1" target_commitish)"
}
check_release_meta() {
  [ "$REL_TAG" = "$VERSION" ] || die "release tag is '$REL_TAG', expected '$VERSION'"
  [ "$REL_DRAFT" = "false" ] || die "release $VERSION is a draft; publish or delete it before rerunning"
  [ "$REL_PRE" = "false" ] || die "release $VERSION is a pre-release; the in-app updater requires a full release"
}
release_meta "$WORK/release.json"
check_release_meta
if [ "$NEW_RELEASE" = 0 ] && [ "$REL_TARGET" != "$HEAD_SHA" ]; then
  note "note: existing release target is '$REL_TARGET' (tag $VERSION points to ${HEAD_SHA:0:12})"
fi

asset_info() {
  python3 - "$1" "$ASSET" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
for a in d.get("assets") or []:
    if a.get("name") == sys.argv[2]:
        print("|".join([str(a.get("state") or ""), str(a.get("size") if a.get("size") is not None else ""), str(a.get("digest") or "")]))
        break
PY
}
read_asset() {
  ASSET_STATE=""; ASSET_SIZE=""; ASSET_DIGEST=""
  ASSET_LINE="$(asset_info "$1")"
  if [ -n "$ASSET_LINE" ]; then
    IFS='|' read -r ASSET_STATE ASSET_SIZE ASSET_DIGEST <<< "$ASSET_LINE"
  fi
}
read_asset "$WORK/release.json"

if [ -n "$ASSET_LINE" ]; then
  if [ "$ASSET_STATE" = "uploaded" ] && [ "$ASSET_SIZE" = "$SIZE" ] && [ "$ASSET_DIGEST" = "$DIGEST" ]; then
    note "asset $ASSET is already uploaded with matching size and digest; skipping upload"
  else
    die "asset $ASSET already exists on release $VERSION (state=$ASSET_STATE size=$ASSET_SIZE digest=$ASSET_DIGEST); delete that asset on GitHub to replace it"
  fi
else
  UPLOAD_URL="$(json_get "$WORK/release.json" upload_url)"
  UPLOAD_URL="${UPLOAD_URL%%\{*}"
  [ -n "$UPLOAD_URL" ] || die "GitHub API response has no upload_url"
  note "uploading $ASSET ($SIZE bytes); this can take a few minutes"
  api_call POST "${UPLOAD_URL}?name=$ASSET" "$WORK/upload.json" \
    -H "Content-Type: application/octet-stream" --data-binary @"$APPIMAGE" \
    --max-time "${RELEASE_UPLOAD_TIMEOUT:-900}"
  if [ "$GH_HTTP" != 201 ] && [ "$GH_HTTP" != 200 ]; then
    die "asset upload failed (HTTP $GH_HTTP): $(api_error "$WORK/upload.json")"
  fi
  note "asset uploaded; verifying the release"
fi

attempt=0
while :; do
  api_call GET "$API/repos/$SLUG/releases/tags/$VERSION" "$WORK/release-final.json"
  [ "$GH_HTTP" = 200 ] || die "reading release $VERSION failed (HTTP $GH_HTTP): $(api_error "$WORK/release-final.json")"
  read_asset "$WORK/release-final.json"
  if [ "$ASSET_STATE" = "uploaded" ] && [ -n "$ASSET_DIGEST" ]; then
    break
  fi
  attempt=$((attempt + 1))
  [ "$attempt" -lt 30 ] || die "asset $ASSET not verified in time (state='${ASSET_STATE:-missing}' size='${ASSET_SIZE:-}' digest='${ASSET_DIGEST:-}')"
  sleep 2
done

[ "$ASSET_SIZE" = "$SIZE" ] || die "asset size mismatch: GitHub reports '$ASSET_SIZE', local file is $SIZE bytes"
[ "$ASSET_DIGEST" = "$DIGEST" ] || die "asset digest mismatch: GitHub reports '$ASSET_DIGEST', local file is '$DIGEST'"

release_meta "$WORK/release-final.json"
check_release_meta
if [ "$NEW_RELEASE" = 1 ]; then
  [ "$REL_TARGET" = "$HEAD_SHA" ] || die "release target is '$REL_TARGET', expected $HEAD_SHA"
  api_call GET "$API/repos/$SLUG/releases/latest" "$WORK/latest.json"
  [ "$GH_HTTP" = 200 ] || die "reading the latest release failed (HTTP $GH_HTTP): $(api_error "$WORK/latest.json")"
  LATEST_TAG="$(json_get "$WORK/latest.json" tag_name)"
  [ "$LATEST_TAG" = "$VERSION" ] || die "GitHub reports '$LATEST_TAG' as the latest release instead of '$VERSION'"
fi

echo
echo "Release $VERSION published: $REL_URL"
echo "Asset:   $ASSET"
echo "Size:    $SIZE bytes"
echo "SHA-256: $SHA (matches the GitHub asset digest)"
echo "Commit:  $HEAD_SHA"
