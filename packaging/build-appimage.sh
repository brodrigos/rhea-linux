#!/usr/bin/env bash
# Build the Gopaz Linux x86_64 AppImage with the native WebKitGTK window.
#
# Requirements: Go, gcc, pkg-config, gtk+-3.0 and webkit2gtk-4.1 development
# packages, python3, curl, tar, xz, ldd. The host's WebKitGTK, GStreamer and
# icon theme files are copied into the AppDir.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION="$(sed -n 's/^const version = "\(.*\)"/\1/p' "$ROOT/gopaz/main.go")"
[ -n "$VERSION" ] || VERSION="v0.3.10"
DIST="${DIST:-$ROOT/dist}"
CACHE="$DIST/.cache"
APPDIR="$DIST/Gopaz-${VERSION}-x86_64.AppDir"
APPIMAGE="$DIST/Gopaz-${VERSION}-x86_64.AppImage"
APPIMAGETOOL_URL="https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-x86_64.AppImage"

mkdir -p "$CACHE"
rm -rf "$APPDIR"
mkdir -p "$APPDIR/usr/bin" "$APPDIR/usr/lib" "$APPDIR/usr/share/applications" \
         "$APPDIR/usr/share/doc" "$APPDIR/usr/share/icons/hicolor/256x256/apps"

echo "[1/8] building the native desktop binary (Go + GTK3/WebKit2GTK)"
(cd "$ROOT/gopaz" && CGO_ENABLED=1 go build -tags desktop -ldflags="-s -w" -o "$APPDIR/usr/bin/gopaz" .)

echo "[2/8] copying ffmpeg"
# Use the host ffmpeg and its libraries: the GStreamer plugins bundled for the
# WebKit preview link the same ffmpeg sonames, so one version satisfies both.
install -m755 /usr/bin/ffmpeg /usr/bin/ffprobe "$APPDIR/usr/bin/"
for lic in /usr/share/licenses/ffmpeg/COPYING*; do
  [ -f "$lic" ] && install -m644 "$lic" "$APPDIR/usr/share/doc/ffmpeg-$(basename "$lic")"
done

echo "[3/8] bundling the CPU ONNX Runtime"
ORT_CPU="${ORT_CPU_LIB:-}"
if [ -z "$ORT_CPU" ]; then
  for candidate in \
    "$ROOT/gopaz/ort-dll/libonnxruntime.so.1.32.0" \
    "$ROOT/runtime/onnxruntime-linux-x64-1.32.0/lib/libonnxruntime.so.1.32.0"; do
    if [ -f "$candidate" ]; then
      ORT_CPU="$candidate"
      break
    fi
  done
fi
if [ -z "$ORT_CPU" ]; then
  ORT_VERSION="1.32.0"
  ORT_TGZ="$CACHE/onnxruntime-linux-x64-${ORT_VERSION}.tgz"
  if [ ! -f "$ORT_TGZ" ]; then
    curl -fsSL -o "$ORT_TGZ" \
      "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/onnxruntime-linux-x64-${ORT_VERSION}.tgz"
  fi
  tar -xzf "$ORT_TGZ" -C "$CACHE"
  ORT_CPU="$CACHE/onnxruntime-linux-x64-${ORT_VERSION}/lib/libonnxruntime.so.${ORT_VERSION}"
fi
install -Dm755 "$ORT_CPU" "$APPDIR/usr/bin/ort-dll/libonnxruntime.so"

echo "[4/8] copying WebKit helpers, GStreamer plugins, schemas and icons"
cp -a /usr/lib/webkit2gtk-4.1 "$APPDIR/usr/lib/"
mkdir -p "$APPDIR/usr/lib/gstreamer-1.0"
cp -a /usr/lib/gstreamer-1.0/*.so "$APPDIR/usr/lib/gstreamer-1.0/"
cp -a /usr/lib/gstreamer-1.0/gst-plugin-scanner "$APPDIR/usr/lib/gstreamer-1.0/"
install -Dm644 /usr/share/glib-2.0/schemas/gschemas.compiled \
  "$APPDIR/usr/share/glib-2.0/schemas/gschemas.compiled"
cp -a /usr/share/icons/Adwaita "$APPDIR/usr/share/icons/"
cp -a /usr/share/icons/hicolor "$APPDIR/usr/share/icons/"

echo "[5/8] collecting the library closure"
python3 "$ROOT/packaging/collect-libs.py" "$APPDIR/usr/lib" \
  "$APPDIR/usr/bin/gopaz" "$APPDIR/usr/bin/ffmpeg" "$APPDIR/usr/bin/ffprobe" \
  /usr/lib/libwebkit2gtk-4.1.so.0 /usr/lib/libjavascriptcoregtk-4.1.so.0 \
  "$APPDIR/usr/lib/webkit2gtk-4.1" \
  "$APPDIR/usr/lib/gstreamer-1.0"

# WebKit resolves its helper processes through a path compiled into the
# library. Point that path at a symlink that AppRun creates, so the helpers
# come from the AppImage instead of the host's /usr/lib/webkit2gtk-4.1.
echo "[6/8] redirecting WebKit helper processes to the bundled directory"
python3 - "$APPDIR/usr/lib/libwebkit2gtk-4.1.so.0" <<'PY'
import sys

path = sys.argv[1]
new_root = b"/tmp/.gopaz-webkit-4.1"
with open(path, "rb") as f:
    data = f.read()
for old, new in [
    (b"/usr/lib/webkit2gtk-4.1/injected-bundle/", new_root + b"/injected-bundle/"),
    (b"/usr/lib/webkit2gtk-4.1", new_root),
]:
    if old not in data:
        raise SystemExit(f"webkit helper path {old!r} not found in {path}")
    data = data.replace(old, new + b"\0" * (len(old) - len(new)))
with open(path, "wb") as f:
    f.write(data)
PY

echo "[7/8] writing AppDir metadata"
install -m755 "$ROOT/packaging/AppRun" "$APPDIR/AppRun"
install -m644 "$ROOT/packaging/gopaz.desktop" "$APPDIR/gopaz.desktop"
install -m644 "$ROOT/packaging/gopaz.desktop" "$APPDIR/usr/share/applications/gopaz.desktop"
install -m644 "$ROOT/packaging/gopaz.png" "$APPDIR/gopaz.png"
install -m644 "$ROOT/packaging/gopaz.png" "$APPDIR/usr/share/icons/hicolor/256x256/apps/gopaz.png"
ln -sf gopaz.png "$APPDIR/.DirIcon"
install -m644 "$ROOT/LICENSE" "$APPDIR/usr/share/doc/gopaz-LICENSE.txt"
cp "$ROOT/packaging/AppRun" "$APPDIR/usr/share/doc/AppRun.sh"

echo "[8/8] packaging the AppImage"
if [ ! -x "$CACHE/appimagetool" ]; then
  curl -fsSL -o "$CACHE/appimagetool" "$APPIMAGETOOL_URL"
  chmod +x "$CACHE/appimagetool"
fi
rm -f "$APPIMAGE"
ARCH=x86_64 APPIMAGE_EXTRACT_AND_RUN=1 "$CACHE/appimagetool" --no-appstream "$APPDIR" "$APPIMAGE"
echo "Built $APPIMAGE ($(du -h "$APPIMAGE" | cut -f1))"
