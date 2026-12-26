# Gopaz

Reverse-engineered local inference for Topaz Video AI in pure Go.

[中文](README_CN.md)

> **Fork notice** — this fork adds **Rhea and Rhea XL** with selectable **1x / 2x / 4x** output and custom output resolution, a **Linux port**, a **native Linux desktop AppImage** (GTK3 + WebKit2GTK window, no browser required), and **automatic in-app updates** from GitHub Releases: ORT 1.32 discovery via `GOPAZ_ORT_DLL`/`GOPAZ_RUNTIME_DIR`/`runtime/NVIDIA/...`, NVENC option probing for ffmpeg 8+ (`-spatial-aq`), `-fps_mode passthrough` for ffmpeg 9 frame ranges, and `nvidia-smi` device listing. See [STATUS.md](STATUS.md) for the full port log. Rhea/Rhea XL validated against Topaz Video AI output: **42.4 dB PSNR** mean over 30 frames on a clean native-4x reference. Original work © [zyoung11](https://github.com/zyoung11/Gopaz), MIT licensed; this fork inherits the same license.

<p align="center">
  <img src="images/web-ui.jpg" alt="Gopaz web UI showing an Aion 10x side-by-side comparison" width="100%">
</p>
<p align="center"><sub>Aion 10x slow motion with side-by-side comparison and live logs</sub></p>

Gopaz runs Topaz Video AI models locally on Windows. The core is pure Go: no cgo, no C compiler and no Python. The ONNX Runtime C API is bound directly through `syscall`, and video I/O uses ffmpeg subprocesses.

## Features

- **Local UI** — on Linux, a native desktop window (GTK3/WebKit2GTK, no browser needed); on all platforms the built-in web UI at `http://127.0.0.1:8765`. Import a video, preview a short range, compare the original and processed video side by side or with a divider, loop playback, and follow progress, speed, ETA and live logs.
- **Enhancement** — Proteus and Nyx with six parameters and automatic per-frame parameter prediction; Gaia and Gaia-CG for live action and computer-generated content; Nyx Fast for quick denoise; Rhea and Rhea XL for temporal enhancement. 1x, 2x and 4x.
- **Resolution control** — Rhea and Rhea XL run at their native 4x and offer 1x, 2x or 4x output; every enhancement model accepts a custom output resolution (`--width`/`--height` or the Width/Height fields).
- **Interpolation** — Apollo, Aion and Chronos Fast, from 2x to 16x slow motion, with scene-aware windowing and duplicate-frame replacement.
- **Backends** — CUDA, TensorRT and DirectML on GPU, OpenVINO on GPU or NPU, plus CPU fallback. The inference backend is independent of the video encoder.
- **Encoding** — NVIDIA NVENC and Intel Quick Sync H.264/H.265, plus software H.264, VP9, FFV1 and AV1 SVT-AV1 10-bit (`av1-svt-10bit`); audio copy, AAC, AC3, PCM or Vorbis. Slow-motion audio is retimed automatically. Output frame rate can be changed during encoding (`--fps`, e.g. 60, 90 or 120 fps) while keeping duration. AV1 SVT-AV1 in CQ mode picks the CRF automatically for a VMAF target (`--vmaf-target`, default 95) with preset 8, 6 or 4 (`--av1-preset`): up to three lossless samples of the processed video are scored with ffmpeg's built-in `libvmaf`, and the final encode uses the highest CRF (smallest file) that meets the target. No external tool is needed.
- **Portable** — one executable plus optional runtime and model packs. Missing backends and models are simply hidden from the UI; add the folders and refresh.
- **Persistence** — model, per-model parameters, backend, encoder, output options and the log panel state are restored from `config.json`.
- **Presets** — the side panel saves the current model, parameters and output settings as a named preset (input video, output folder, filename and compute device are excluded). Select a preset to apply it; editing a setting afterwards returns to custom settings. Presets are stored in `config.json`, can be deleted, and are shared as JSON files: **Export** writes `{"format":"gopaz-preset","version":1,"presets":[...]}` (native save dialog in the desktop window, browser download otherwise), and **Import** accepts that file, a single preset or an array of presets (native open dialog in the desktop window, file picker otherwise). Importing a name that already exists keeps both and renames the new one with ` (2)`. Unknown models or invalid values in an imported file are rejected with a message or normalized to valid ranges.
- **Queue** — the **Add queue** button next to **Start** saves the current video and all current settings (model, parameters, encoder, output folder and name, compute device) as a queue item. The **Queue** tab in the right panel, next to **Settings**, lists each item with its file, settings summary, output name, status and progress. **Start queue** processes the items one after another and shows the active file in the main progress bar and log panel; a failed item is marked and the rest continue. **Cancel** / **Stop queue** stops the current file and keeps the remaining items queued so **Start queue** can resume; finished items can be removed or cleared, and a failed or cancelled item has a **Retry** button that reuses its saved snapshot, checks the input and output again, puts the item back in the queue and starts the queue, so this item and any other queued items run in list order. The queue is saved in `config.json` with each item's request snapshot and restored when the app opens; reloading or closing the page keeps the list, and items that were running go back to `queued` so **Start queue** can run them again.
- **Automatic updates** — the AppImage build checks GitHub Releases at startup, downloads a newer release in the background, verifies its size and SHA-256 digest and atomically replaces the installed AppImage. The top bar shows progress and a **Restart to update** button; click the version label to check manually.

## Models

| Model | Task | Scale or factor | Notes |
|---|---|---|---|
| Proteus | Enhance | 1x / 2x / 4x | Six parameters plus Auto parameter estimation |
| Gaia | Enhance | 1x / 2x / 4x | High quality, live action |
| Gaia-CG | Enhance | 1x / 2x / 4x | Computer-generated content |
| Nyx | Enhance | 1x / 2x | Six parameters plus Auto, strong noise and grain removal |
| Nyx Fast | Enhance | 1x | Faster Nyx variant |
| Rhea | Enhance | 1x / 2x / 4x | Temporal (3 frames), six parameters + Recover Original Detail, prap auto, keep-color; native 4x, Lanczos resize for 1x/2x (fork) |
| Rhea XL | Enhance | 1x / 2x / 4x | Larger Rhea variant, six parameters + Recover Original Detail; native 4x, Lanczos resize for 1x/2x (fork) |
| Apollo | Interpolate | 2x–16x | Up to 8 subframes per inference |
| Aion | Interpolate | 2x–16x | 16 subframes, two-stage inference |
| Chronos Fast | Interpolate | 2x–16x | Two frames plus time t per inference; one intermediate frame each step |

Gopaz implements these ten models. Other Topaz models such as Iris, Theia and Artemis are not yet supported. See [ARCHITECTURE.md](ARCHITECTURE.md) for the inference pipeline.

## Download

### Linux AppImage (fork)

Download `Gopaz-v0.3.10-x86_64.AppImage` from this fork's [Releases](https://github.com/brodrigos/rhea-linux/releases/latest):

```bash
chmod +x Gopaz-v0.3.10-x86_64.AppImage
./Gopaz-v0.3.10-x86_64.AppImage
```

It opens a native desktop window (GTK3 + WebKit2GTK), not a browser. The AppImage bundles ffmpeg, GStreamer plugins, WebKitGTK libraries and helper processes (the patched `libwebkit2gtk` loads them from `/tmp/.gopaz-webkit-4.1`, a symlink to the bundled directory), schemas, icons and a CPU ONNX Runtime. It requires an X11/Wayland desktop with the usual base libraries (glibc, libstdc++, X11/Wayland, GL, fontconfig are not bundled) and **glibc 2.44 or newer** (built and tested on Arch Linux). Models are not bundled (Topaz license): place them in `~/.local/share/Gopaz/models`, `~/Applications/Gopaz/models`, `$PWD/models` or set `GOPAZ_MODEL_DIR`. CUDA is optional: an external runtime (`NVIDIA/CUDA`, `NVIDIA/Compute`) in `~/.local/share/Gopaz/runtime`, `~/Applications/Gopaz/runtime`, `$PWD/runtime` or `GOPAZ_RUNTIME_DIR` is detected automatically; without one the bundled CPU runtime is used.

### Windows (upstream)

Grab `gopaz.exe` and the packs you need from [Releases](https://github.com/zyoung11/Gopaz/releases/latest). There is no installer; build the portable folder as shown below.

| Asset | Location | Required for |
|---|---|---|
| `gopaz.exe` | Gopaz folder | everything |
| `ffmpeg.zip` | Gopaz folder | everything |
| `CUDA.zip` | `runtime/NVIDIA/` | CUDA, TensorRT and CPU |
| `Compute.zip` | `runtime/NVIDIA/` | CUDA and TensorRT; optional when the CUDA Toolkit and cuDNN are on `PATH` |
| `TensorRT.zip` | `runtime/NVIDIA/` | TensorRT; optional when TensorRT is on `PATH` |
| `DirectML.zip` | `runtime/` | DirectML |
| `OpenVINO.zip` | `runtime/` | OpenVINO |
| `proteus.zip` | `models/` | Proteus |
| `nyx.zip` | `models/` | Nyx |
| `nyx-fast.zip` | `models/` | Nyx Fast |
| `gaia-1.zip` | `models/` | Gaia-CG |
| `gaia-2.zip` | `models/` | Gaia |
| `rhea-v1-fgnet-fp16-*-4x-ox.tz` | `models/` | Rhea; 9 tiles from the CDN `veai-models.topazlabs.com` (fork) |
| `rxl-v1-fgnet-fp16-*-4x-ox.tz` | `models/` | Rhea XL; 9 tiles (fork) |
| `apollo-1.zip`, `apollo-2.zip` | `models/` | Apollo; both cover all tile sizes |
| `aion.zip` | `models/` | Aion |
| `chf-v3-fp16-<H>x<W>-ox.tz` | `models/` | Chronos Fast; tile files from the CDN `veai-models.topazlabs.com` (fork) |

CUDA also needs the NVIDIA driver. `CUDA.zip` contains the ONNX Runtime build with the CUDA and TensorRT execution providers; `Compute.zip` contains the CUDA math libraries and cuDNN. TensorRT, DirectML and OpenVINO each add one runtime folder. The CPU provider can use any of these ONNX Runtime builds.

The folder layout after extraction:

```
Gopaz/
├─ gopaz.exe
├─ config.json              generated on first run
├─ ffmpeg/
│  ├─ ffmpeg.exe
│  └─ ffprobe.exe
├─ models/
│  ├─ proteus/
│  ├─ nyx/
│  ├─ nyx-fast/
│  ├─ gaia/
│  ├─ apollo/
│  ├─ aion/
│  └─ chf/
├─ runtime/
│  ├─ NVIDIA/
│  │  ├─ CUDA/
│  │  ├─ Compute/
│  │  └─ TensorRT/
│  ├─ DirectML/
│  └─ OpenVINO/
└─ cache/                   generated, safe to delete
```

## Quick start

1. Put `gopaz.exe` and extract `ffmpeg.zip` into an empty folder.
2. Add a runtime, for example `CUDA.zip` and `Compute.zip` into `runtime/NVIDIA/`.
3. Extract the model packs you need into `models/`.
4. Run `gopaz.exe`. The web UI opens at `http://127.0.0.1:8765`.

Select a video, choose a model and settings, then start. Use **Preview** to render a short range at the current playback position; the **Preview length** selector next to it offers 2, 10, 20 and 30 seconds. **Logs** follows the pipeline.

## Usage

### Web UI

```bash
gopaz
gopaz serve --port 9000 --no-open
```

The UI provides native file and folder pickers, per-model settings, encoder and audio options, frame ranges, task cancel, progress with speed and ETA, live logs, and preview/compare modes. One task runs at a time; the CLI remains available.

Settings, per-model parameters and the log panel state are saved to `config.json` next to `gopaz.exe`. Selecting a model restores its own parameters.

The Linux desktop build (`-tags desktop`) and the AppImage open a native GTK3/WebKit2GTK window that loads the same local UI server; a browser is not needed. The pure-Go build keeps the browser workflow. `gopaz serve --no-open` starts only the local server and prints its URL (no window and no browser), so you can open that URL in any browser.

### Automatic updates

When running from the AppImage, Gopaz checks the latest release of `brodrigos/rhea-linux` on GitHub about a second after startup and every 30 minutes while it stays open. If a newer published release has an x86_64 AppImage asset, it downloads it in the background, checks the size, ELF header and SHA-256 digest (when the release provides one), and atomically replaces the AppImage file (temporary file next to it, then rename). The app keeps running the current version until you click **Restart to update** in the top bar; the new version then starts with the same arguments. Clicking the version label checks for updates immediately.

Automatic replacement works only when Gopaz runs from a writable AppImage file (the AppRun script exports its own path only when the AppImage runtime mounted it). The `serve --no-open` and desktop modes both perform the check; a CLI command (`gopaz upscale`, etc.) does not. The update API is local: `GET /api/update`, `POST /api/update/check`, `POST /api/update/install`, `POST /api/update/restart`. Releases must use plain `vX.Y.Z` tags (drafts and pre-releases are skipped) and attach an asset named like `Gopaz-vX.Y.Z-x86_64.AppImage`. The GitHub API is queried without a token (one request per startup, periodic check or manual check, within GitHub's unauthenticated rate limit). Set `GOPAZ_UPDATE_DISABLE=1` to disable automatic checks; `GOPAZ_UPDATE_API` overrides the GitHub API base URL for testing.

### CLI

| Command | Purpose |
|---|---|
| `gopaz upscale` | Upscale or restore a video |
| `gopaz interpolate` | Slow motion or frame interpolation |
| `gopaz prepare` | Convert `.tz` models to plain `.onnx` |
| `gopaz models` | List installed models |
| `gopaz encoders` | List available encoders |
| `gopaz devices` | List CUDA, DirectML and OpenVINO devices |
| `gopaz help` | Show all options |
| `gopaz -v` | Show the version |

Examples:

```bash
gopaz upscale -i input.mp4 -o output.mp4 --model proteus --scale 2 --encoder h264-main-sw
gopaz upscale -i input.mp4 -o output.mp4 --model rhea --scale 1 --width 1280 --provider cuda
gopaz upscale -i input.mp4 -o output.mp4 --model rhea --scale 2 --fps 60
gopaz upscale -i input.mp4 -o output.mkv --model rhea --scale 2 --encoder av1-svt-10bit --vmaf-target 95 --av1-preset 8
gopaz interpolate -i input.mp4 -o output.mp4 --model aion --factor 4 --sensitivity 65
```

Rhea and Rhea XL accept `--scale 1`, `2` or `4`; they always run at their native 4x and resize the result with Lanczos-3 for 1x and 2x. They also accept `--recover-original-detail <0-100>` (default 0): it mixes that percentage of the original input frame into the enhanced output, like Topaz's Recover Original Detail (`tvai_up` `blend`, 0..1). Topaz's Rhea default is 20. `--auto` does not change it. It works in `upscale` and in `interpolate --enhance rhea` or `--enhance rhea-xl`.

Proteus parameters are `--deblur`, `--denoise`, `--detail`, `--dehalo`, `--sharpen` and `--fix-compression`, each ranging from -100 to 100. `--auto` lets the parameter model choose them per frame; manual values are ignored. Interpolation uses `--factor`, `--sensitivity` and `--rdt`.

Common options:

| Option | Description |
|---|---|
| `--provider auto / cuda / tensorrt / dml / openvino / cpu` | Inference backend; `auto` (default) uses TensorRT when it is installed, else CUDA |
| `--device <id>` | Device index, or OpenVINO `GPU.0` / `GPU.1` / `NPU` / `CPU` |
| `--video-device sw / cuda / qsv` | Video decoder: software, NVDEC or Quick Sync |
| `--encoder <id>` | Encoder from `gopaz encoders`; auto by default |
| `--quality`, `--rate-control`, `--bitrate`, `--qp` | Encoding quality and rate control |
| `--fps <N>` | Output frame rate, e.g. 60, 90, 120 (1–240); 0 = same as source. Frames are resampled with the ffmpeg fps filter and duration is kept |
| `--vmaf-target <n>` | AV1 SVT-AV1 CQ target VMAF, 50–100 (default 95); Gopaz searches the CRF with the smallest file that meets it |
| `--av1-preset <n>` | SVT-AV1 preset 4, 6 or 8 (default 8; lower is slower and smaller) |
| `--scale 1 / 2 / 4` | Output scale for enhance models (Rhea/Rhea XL: 1x/2x resize the native 4x result) |
| `--width`, `--height` | Custom output size for `upscale` in pixels; 0 = auto, one side derives the other from the aspect ratio, values must be even |
| `--start`, `--end` | Process a frame range |
| `--ffmpeg`, `--ffprobe` | Override tool paths |

Run `gopaz help` for the full list, including threads, workers, VRAM limits, tiling overlap and audio options.

With `--provider auto`, TensorRT is used when its libraries are installed. The first run of a model and tile shape builds a TensorRT engine, which can take minutes (the GUI shows a compile state). Engines are cached in `cache/tensorrt/`. Use `--provider cuda` to skip the build.

Output files are named `<input>_<model tag>` by default, for example `_prob4`, `_ghq5`, `_gcg5`, `_apo8`, `_aion1` or `_chf3`. Existing files get a `(N)` suffix.

## Configuration

`config.json` is created next to the executable on first run.

| Option | Default | Description |
|---|---|---|
| `saveState` | `true` | Persist UI state |
| `restoreVideo` | `true` | Reload the last video on startup |
| `previewDuration` | `2` | Last preview length chosen in the UI (2, 10, 20 or 30 source seconds) |
| `port` | `8765` | Web port; `--port` overrides it |

The `state` object stores the current model, backend and device, encoder, output settings, language, per-model parameters, and the log panel's open state. Use the UI settings; manual editing is not required.

Environment variables:

| Variable | Description |
|---|---|
| `GOPAZ_MODEL_DIR` | Model directory |
| `GOPAZ_ORT_DLL` | Path to `onnxruntime.dll` / `libonnxruntime.so` |
| `GOPAZ_RUNTIME_DIR` | External runtime root with the `NVIDIA/...` layout (used by the AppImage and auto-discovery) |
| `GOPAZ_CACHE_DIR` | Cache directory; relative paths use the working directory |
| `GOPAZ_CONFIG` | Override the `config.json` path |
| `GOPAZ_CUDNN_ALGO` | cuDNN convolution algorithm: `exhaustive`, `heuristic` or `default` |
| `GOPAZ_DEBUG=1` | Diagnostic logs |
| `GOPAZ_PROGRESS=json` | JSON-lines logs and progress |
| `GOPAZ_UPDATE_DISABLE=1` | Disable the automatic update check at startup |
| `GOPAZ_UPDATE_API` | Override the GitHub API base URL for update checks (testing) |

TensorRT engines and OpenVINO compiled models are cached under `cache/tensorrt/` and `cache/openvino/`. The first run for a model and tile shape can take minutes; later runs reuse the cache. Delete `cache/` to rebuild. Preview videos live in `cache/preview/` and are cleared when the web UI starts.

## Building from source

```bash
git clone https://github.com/brodrigos/rhea-linux.git
cd rhea-linux/gopaz
go build -ldflags="-s -w" .                          # pure Go, web UI
go test ./...

# Linux native window (GTK3 + WebKit2GTK 4.1 development packages, cgo)
CGO_ENABLED=1 go build -tags desktop -ldflags="-s -w" .

# AppImage (run from the repository root; needs gcc, pkg-config, gtk+-3.0, webkit2gtk-4.1,
# python3, curl, tar, xz and a host ffmpeg)
packaging/build-appimage.sh                          # -> dist/Gopaz-<version>-x86_64.AppImage

# Release: tests, AppImage build, tag, push, GitHub release, asset upload and
# digest check. Reads the version from gopaz/main.go; needs GH_TOKEN or
# GITHUB_TOKEN with write access to the repository.
packaging/release.sh --notes-file notes.md           # options: packaging/release.sh --help
```

The web UI is embedded with `//go:embed`; no Node.js or separate frontend build is needed. Without the `desktop` build tag the binary stays pure Go and uses the web UI. Optional end-to-end tests need ffmpeg, model files and ONNX Runtime:

```bash
GOPAZ_E2E=1 go test . -run E2E -v
```

## Limitations

- Linux x86_64 is the platform tested by this fork (CLI, CUDA, native window and AppImage). The AppImage requires glibc 2.44 or newer and a graphical X11/Wayland desktop (base libraries such as X11, Wayland, GL and fontconfig come from the host); it may not start on older distributions. Windows x64 remains the upstream platform.
- Automatic updates apply to the AppImage build only, need a writable AppImage folder and network access to GitHub, and require a restart to apply the installed version. Checksums are verified only when the GitHub release asset includes a SHA-256 digest.
- Rhea/Rhea XL 1x and 2x output is a Lanczos-3 downscale of the native 4x result, not a separate model.
- The pipeline is RGB24 end to end; 10-bit and YUV output are not implemented.
- Apollo 10/12/16 subframe reuse and exact Topaz duplicate-frame boundaries are approximations.
- TensorRT enhancement runs one session per worker; TensorRT interpolation and DirectML use one session and one worker; OpenVINO supports concurrent runs.
- Performance depends on the GPU, driver, runtime version and model size.

See [ARCHITECTURE.md](ARCHITECTURE.md) for backends, tiling, color handling, failure modes and known limits.

## License

Code is released under the [MIT License](LICENSE).

Gopaz is not affiliated with Topaz Labs. Model files, including `.tz` files and `.onnx` files produced by `gopaz prepare`, belong to Topaz and are not covered by this license; use them only on your own machine and do not redistribute them.
