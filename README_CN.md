# Gopaz

用纯 Go 逆向实现 Topaz Video AI 的本地推理。

[English](README.md) | 中文

> **Fork 说明** — 本分支新增 **Rhea / Rhea XL**（可选 **1x / 2x / 4x** 输出与自定义输出分辨率）、**Linux 移植**、**Linux 原生桌面 AppImage**（GTK3 + WebKit2GTK 窗口，无需浏览器），以及 **应用内自动更新**（从 GitHub Releases 下载）。Rhea / Rhea XL 已与 Topaz Video AI 输出对比验证（原生 4x，30 帧平均 **42.4 dB PSNR**）。详见 [STATUS.md](STATUS.md)。原项目 © [zyoung11](https://github.com/zyoung11/Gopaz)，MIT 许可；本分支沿用同一许可。

<p align="center">
  <img src="images/web-ui.jpg" alt="Gopaz Web 界面的 Aion 10x 左右对比" width="100%">
</p>
<p align="center"><sub>Aion 10x 慢放，左右对比和实时日志</sub></p>

Gopaz 在 Windows 本地运行 Topaz Video AI 模型。核心是纯 Go，无 cgo、无 C 编译器、无 Python；ONNX Runtime C API 通过 `syscall` 直接调用，视频读写交给 ffmpeg 子进程。

## 功能

- **本地界面** — Linux 下打开原生桌面窗口（GTK3/WebKit2GTK，无需浏览器），其他平台使用内置 Web 界面（`http://127.0.0.1:8765`）。导入视频、预览当前播放位置的一小段、原画与处理后左右或分割线对比、循环播放，并查看速度、剩余时间和实时日志。
- **增强** — Proteus 和 Nyx 提供 6 个参数和逐帧自动参数估计；Gaia 和 Gaia-CG 分别面向实拍和 CG 内容；Nyx Fast 用于快速去噪；Rhea 和 Rhea XL 用于时域增强。支持 1x、2x、4x。
- **分辨率控制** — Rhea / Rhea XL 以原生 4x 推理并可输出 1x、2x 或 4x；所有增强模型都支持自定义输出分辨率（`--width`/`--height` 或界面中的 Width/Height）。
- **插帧** — Apollo、Aion 和 Chronos Fast，支持 2x 到 16x 慢放，包含场景切换感知和重复帧替换。
- **后端** — CUDA、TensorRT、DirectML 使用 GPU，OpenVINO 支持 GPU/NPU，另有 CPU 回退。推理后端和视频编码器互相独立。
- **编码** — NVIDIA NVENC 和 Intel Quick Sync 的 H.264/H.265，以及软件 H.264、VP9、FFV1 和 AV1 SVT-AV1 10-bit（`av1-svt-10bit`）；音频支持 copy、AAC、AC3、PCM、Vorbis，慢放音频自动变速。AV1 SVT-AV1 在 CQ 模式下按 VMAF 目标（`--vmaf-target`，默认 95）自动选 CRF，预设 8、6 或 4（`--av1-preset`）：用 ffmpeg 内置的 `libvmaf` 对处理后的视频最多 3 段无损采样打分，最终编码采用满足目标且文件最小的最高 CRF，无需其他软件。
- **便携** — 一个可执行文件加可选的运行时和模型包。缺少的后端和模型不会显示在 UI 中，放好对应文件夹后刷新即可。
- **状态保存** — 模型、每个模型各自的参数、后端、编码器、输出选项和日志面板状态都会从 `config.json` 恢复。
- **预设** — 侧栏可把当前模型、参数和输出设置保存为命名预设（不包含输入视频、输出目录、文件名和计算设备）。选择预设即可应用，修改设置后自动回到自定义设置。预设保存在 `config.json` 中，可删除，也可导出为 JSON 文件共享：**导出**生成 `{"format":"gopaz-preset","version":1,"presets":[...]}`（桌面窗口用系统保存对话框，其他情况由浏览器下载）；**导入**支持该格式、单个预设或预设数组（桌面窗口用系统打开对话框，其他情况用文件选择器）。导入同名预设时保留两者，新预设自动改名为 `名称 (2)`。导入文件中未知的模型或非法值会被拒绝并提示，或修正到有效范围。
- **队列** — **开始** 按钮旁的 **加入队列** 会把当前视频和全部当前设置（模型、参数、编码器、输出目录和文件名、计算设备）保存为一个队列条目。右侧面板的 **队列** 标签页（与 **设置** 并列）列出每个条目的文件、设置摘要、输出文件名、状态和进度。**开始队列** 按顺序逐个处理，主进度条和日志面板显示当前文件；某个条目失败会被标记，其余条目继续。**取消** / **停止队列** 会停止当前文件并保留剩余条目，再次点击 **开始队列** 即可继续；已完成条目可单独移除或清除；失败或已取消的条目有 **重试** 按钮，复用已保存的快照，重新校验输入和输出，把条目放回队列并启动队列，该条目和其他等待中的条目按列表顺序运行。队列保存在 `config.json` 中（每个条目带有请求快照），打开应用时恢复；刷新或关闭页面不会丢失列表，关闭时正在运行的条目会回到等待状态，可用 **开始队列** 再次运行。
- **自动更新** — AppImage 版本启动时会检查 GitHub Releases，在后台下载新版本，校验大小和 SHA-256，然后原子替换当前 AppImage。顶栏显示进度和 **重启以更新** 按钮；点击版本号可手动检查。

## 模型

| 模型 | 类型 | 倍率或倍数 | 说明 |
|---|---|---|---|
| Proteus | 增强 | 1x / 2x / 4x | 6 个参数，支持 Auto 参数估计 |
| Gaia | 增强 | 1x / 2x / 4x | 高质量，适合实拍 |
| Gaia-CG | 增强 | 1x / 2x / 4x | 适合 CG 内容 |
| Nyx | 增强 | 1x / 2x | 6 个参数，支持 Auto，强噪声和颗粒去除 |
| Nyx Fast | 增强 | 1x | Nyx 的快速版本 |
| Rhea | 增强 | 1x / 2x / 4x | 时域（3 帧），6 参数 + Recover Original Detail，prap 自动，keep-color；原生 4x，1x/2x 用 Lanczos 缩放（fork） |
| Rhea XL | 增强 | 1x / 2x / 4x | 更大的 Rhea 变体，6 参数 + Recover Original Detail；原生 4x，1x/2x 用 Lanczos 缩放（fork） |
| Apollo | 插帧 | 2x–16x | 每次推理最多 8 个子帧 |
| Aion | 插帧 | 2x–16x | 16 个子帧，两级推理 |
| Chronos Fast | 插帧 | 2x–16x | 每次推理输入两帧加时间 t，输出 1 个中间帧 |

Gopaz 共实现这 10 个模型，暂不支持 Iris、Theia、Artemis。推理管线细节见 [ARCHITECTURE.md](ARCHITECTURE.md)。

## 下载

### Linux AppImage（fork）

到本分支的 [Releases](https://github.com/brodrigos/rhea-linux/releases/latest) 下载 `Gopaz-v0.3.10-x86_64.AppImage`：

```bash
chmod +x Gopaz-v0.3.10-x86_64.AppImage
./Gopaz-v0.3.10-x86_64.AppImage
```

它打开原生桌面窗口（GTK3 + WebKit2GTK），不启动浏览器。AppImage 内置 ffmpeg、GStreamer 插件、WebKitGTK 库及辅助进程（打过补丁的 `libwebkit2gtk` 从 `/tmp/.gopaz-webkit-4.1` 加载，该链接指向包内目录）、schema、图标和 CPU 版 ONNX Runtime。需要带有常见基础库的 X11/Wayland 桌面（glibc、libstdc++、X11/Wayland、GL、fontconfig 不打包），并且 **glibc ≥ 2.44**（在 Arch Linux 上构建并测试）。模型不随包分发（Topaz 许可）：放到 `~/.local/share/Gopaz/models`、`~/Applications/Gopaz/models`、`$PWD/models` 或设置 `GOPAZ_MODEL_DIR`。CUDA 可选：位于 `~/.local/share/Gopaz/runtime`、`~/Applications/Gopaz/runtime`、`$PWD/runtime` 或 `GOPAZ_RUNTIME_DIR` 的外部运行时（`NVIDIA/CUDA`、`NVIDIA/Compute`）会被自动检测；否则使用内置 CPU 运行时。

### Windows（上游）

到 [Releases](https://github.com/zyoung11/Gopaz/releases/latest) 下载 `gopaz.exe` 和需要的资源。没有安装程序，按下面的目录放好即可使用。

| 资源 | 位置 | 用途 |
|---|---|---|
| `gopaz.exe` | Gopaz 根目录 | 必需 |
| `ffmpeg.zip` | Gopaz 根目录 | 必需 |
| `CUDA.zip` | `runtime/NVIDIA/` | CUDA、TensorRT、CPU |
| `Compute.zip` | `runtime/NVIDIA/` | CUDA / TensorRT；系统已装 CUDA Toolkit + cuDNN 时可省 |
| `TensorRT.zip` | `runtime/NVIDIA/` | TensorRT；系统已装 TensorRT 时可省 |
| `DirectML.zip` | `runtime/` | DirectML |
| `OpenVINO.zip` | `runtime/` | OpenVINO |
| `proteus.zip` | `models/` | Proteus |
| `nyx.zip` | `models/` | Nyx |
| `nyx-fast.zip` | `models/` | Nyx Fast |
| `gaia-1.zip` | `models/` | Gaia-CG |
| `gaia-2.zip` | `models/` | Gaia |
| `apollo-1.zip`、`apollo-2.zip` | `models/` | Apollo；两个包合起来覆盖全部块尺寸 |
| `aion.zip` | `models/` | Aion |
| `chf-v3-fp16-<H>x<W>-ox.tz` | `models/` | Chronos Fast；CDN `veai-models.topazlabs.com` 上的块文件（fork） |

CUDA 还需要 NVIDIA 驱动。`CUDA.zip` 包含带 CUDA/TensorRT 插件的 ONNX Runtime，`Compute.zip` 包含 CUDA 数学库和 cuDNN；TensorRT、DirectML、OpenVINO 各自再加一个运行时目录。CPU 后端可以使用其中任意一套 ONNX Runtime。

解压后的目录结构：

```
Gopaz/
├─ gopaz.exe
├─ config.json              首次运行自动生成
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
└─ cache/                   自动生成，可删除
```

## 快速开始

1. 新建一个空文件夹，放入 `gopaz.exe` 并解压 `ffmpeg.zip`
2. 加入运行时，例如把 `CUDA.zip` 和 `Compute.zip` 解压到 `runtime/NVIDIA/`
3. 把要用的模型包解压到 `models/`
4. 运行 `gopaz.exe`，浏览器会打开 `http://127.0.0.1:8765`

选择视频、模型和设置后开始处理。**Preview** 会从当前播放位置渲染一小段，旁边的 **Preview length** 可选 2、10、20 或 30 秒；**Logs** 查看实时日志。

## 使用

### Web 界面

```bash
gopaz
gopaz serve --port 9000 --no-open
```

界面支持原生文件和文件夹选择、每个模型的参数、编码器和音频选项、帧范围、取消任务、速度/剩余时间、实时日志以及预览和对比。一次只运行一个任务，CLI 仍然可用。

设置、每个模型的参数和日志面板状态保存在 `gopaz.exe` 旁的 `config.json`，下次启动自动恢复；重新选中某个模型时会恢复该模型上次的参数。

### 自动更新

以 AppImage 运行时，Gopaz 会在启动约一秒后检查 `brodrigos/rhea-linux` 的最新 Release，并在保持打开期间每 30 分钟再次检查。如果有更新的正式版本并提供 x86_64 AppImage 资源，它会在后台下载，校验大小、ELF 头和 SHA-256（Release 提供时），然后原子替换 AppImage 文件（先写同目录临时文件再重命名）。当前进程继续运行旧版本，直到点击顶栏的 **重启以更新**；重启后以相同参数启动新版本。点击版本号可立即检查更新。

只有从可写的 AppImage 文件运行时（AppRun 只在 AppImage 运行时挂载了自己的 AppDir 时导出自身路径）才会自动替换。桌面模式和 `serve --no-open` 都会检查；CLI 命令（`gopaz upscale` 等）不会检查。本地更新 API：`GET /api/update`、`POST /api/update/check`、`POST /api/update/install`、`POST /api/update/restart`。Release 需使用纯 `vX.Y.Z` 标签（跳过 draft 和 pre-release），并附带形如 `Gopaz-vX.Y.Z-x86_64.AppImage` 的资源。GitHub API 无需令牌（每次启动、定时或手动检查一次请求，在未认证速率限制内）。设置 `GOPAZ_UPDATE_DISABLE=1` 可关闭自动检查；`GOPAZ_UPDATE_API` 可覆盖 GitHub API 地址供测试使用。

### 命令行

| 命令 | 用途 |
|---|---|
| `gopaz upscale` | 超分或修复视频 |
| `gopaz interpolate` | 慢放或插帧 |
| `gopaz prepare` | 把 `.tz` 模型转换成明文 `.onnx` |
| `gopaz models` | 列出已安装的模型 |
| `gopaz encoders` | 列出可用编码器 |
| `gopaz devices` | 列出 CUDA、DirectML 和 OpenVINO 设备 |
| `gopaz help` | 显示全部选项 |
| `gopaz -v` | 显示版本 |

示例：

```bash
gopaz upscale -i input.mp4 -o output.mp4 --model proteus --scale 2 --encoder h264-main-sw
gopaz upscale -i input.mp4 -o output.mp4 --model rhea --scale 1 --width 1280 --provider cuda
gopaz upscale -i input.mp4 -o output.mp4 --model rhea --scale 2 --fps 60
gopaz upscale -i input.mp4 -o output.mkv --model rhea --scale 2 --encoder av1-svt-10bit --vmaf-target 95 --av1-preset 8
gopaz interpolate -i input.mp4 -o output.mp4 --model aion --factor 4 --sensitivity 65
```

Rhea 和 Rhea XL 接受 `--scale 1`、`2` 或 `4`；它们始终以原生 4x 推理，1x/2x 结果用 Lanczos-3 缩放。它们还接受 `--recover-original-detail <0-100>`（默认 0）：把该百分比的原始输入帧混入增强输出，对应 Topaz 的 Recover Original Detail（`tvai_up` 的 `blend`，范围 0..1）。Topaz Rhea 的默认值是 20。`--auto` 不会改变它。该参数适用于 `upscale` 和 `interpolate --enhance rhea`/`rhea-xl`。

Proteus 参数是 `--deblur`、`--denoise`、`--detail`、`--dehalo`、`--sharpen`、`--fix-compression`，范围 -100 到 100；`--auto` 让参数模型逐帧自动选择，手动参数会被忽略。插帧使用 `--factor`、`--sensitivity` 和 `--rdt`。

常用选项：

| 选项 | 说明 |
|---|---|
| `--provider auto / cuda / tensorrt / dml / openvino / cpu` | 推理后端；`auto`（默认）在已安装 TensorRT 时使用 TensorRT，否则使用 CUDA |
| `--device <id>` | 设备索引，或 OpenVINO 的 `GPU.0` / `GPU.1` / `NPU` / `CPU` |
| `--video-device sw / cuda / qsv` | 视频解码：软件、NVDEC 或 Quick Sync |
| `--encoder <id>` | `gopaz encoders` 中的编码器，默认自动选择 |
| `--quality`、`--rate-control`、`--bitrate`、`--qp` | 编码质量和码率控制 |
| `--fps <N>` | 输出帧率，例如 60、90、120（1–240）；0 = 与源相同。用 ffmpeg fps 滤镜重采样帧，时长保持不变 |
| `--vmaf-target <n>` | AV1 SVT-AV1 CQ 的 VMAF 目标，50–100（默认 95）；Gopaz 搜索满足目标且文件最小的 CRF |
| `--av1-preset <n>` | SVT-AV1 预设 4、6 或 8（默认 8；越小越慢、文件越小） |
| `--scale 1 / 2 / 4` | 增强模型的输出倍率（Rhea/Rhea XL 的 1x/2x 由原生 4x 缩放） |
| `--width`、`--height` | `upscale` 的自定义输出像素尺寸；0 = 自动，只填一边时按宽高比推算另一边，数值必须为偶数 |
| `--start`、`--end` | 只处理指定帧范围 |
| `--ffmpeg`、`--ffprobe` | 指定工具路径 |

`gopaz help` 里还有线程、worker、显存上限、分块重叠和音频等完整选项。

`--provider auto` 在已安装 TensorRT 库时使用 TensorRT。某个模型和分块形状首次运行会构建 TensorRT 引擎，可能需要几分钟（界面会显示编译状态）；引擎缓存在 `cache/tensorrt/`。可用 `--provider cuda` 跳过构建。

输出文件名默认为 `<输入名>_<模型标签>`，例如 `_prob4`、`_ghq5`、`_gcg5`、`_apo8`、`_aion1`、`_chf3`；重名时自动追加 `(N)`。

## 配置

首次运行会在可执行文件旁生成 `config.json`。

| 选项 | 默认值 | 说明 |
|---|---|---|
| `saveState` | `true` | 是否持久化 UI 状态 |
| `restoreVideo` | `true` | 启动时自动加载上次的视频 |
| `previewDuration` | `2` | UI 上次选择的预览长度（源视频 2、10、20 或 30 秒） |
| `port` | `8765` | Web 端口；`--port` 优先 |

`state` 保存当前模型、后端和设备、编码器、输出选项、语言、每个模型各自的参数，以及日志面板的开关。日常使用直接操作界面即可，不需要手改。

环境变量：

| 变量 | 说明 |
|---|---|
| `GOPAZ_MODEL_DIR` | 模型目录 |
| `GOPAZ_ORT_DLL` | `onnxruntime.dll` / `libonnxruntime.so` 路径 |
| `GOPAZ_RUNTIME_DIR` | 外部运行时根目录（`NVIDIA/...` 布局，AppImage 与自动检测使用） |
| `GOPAZ_CACHE_DIR` | 缓存目录；相对路径相对于当前工作目录 |
| `GOPAZ_CONFIG` | 覆盖 `config.json` 路径 |
| `GOPAZ_CUDNN_ALGO` | cuDNN 卷积算法：`exhaustive`、`heuristic`、`default` |
| `GOPAZ_DEBUG=1` | 输出诊断日志 |
| `GOPAZ_PROGRESS=json` | 以 JSON 行输出日志和进度 |
| `GOPAZ_UPDATE_DISABLE=1` | 关闭启动时的自动更新检查 |
| `GOPAZ_UPDATE_API` | 覆盖更新检查使用的 GitHub API 地址（测试用） |

TensorRT engine 和 OpenVINO 编译结果缓存在 `cache/tensorrt/` 和 `cache/openvino/`。模型和分块尺寸首次运行可能要几分钟，之后复用缓存；删除 `cache/` 会重新构建。预览视频在 `cache/preview/`，每次启动 Web 界面时清空。

## 从源码构建

```bash
git clone https://github.com/brodrigos/rhea-linux.git
cd rhea-linux/gopaz
go build -ldflags="-s -w" .                          # 纯 Go，Web 界面
go test ./...

# Linux 原生窗口（需要 GTK3 + WebKit2GTK 4.1 开发包和 cgo）
CGO_ENABLED=1 go build -tags desktop -ldflags="-s -w" .

# AppImage（在仓库根目录运行；需要 gcc、pkg-config、gtk+-3.0、webkit2gtk-4.1、
# python3、curl、tar、xz 和宿主 ffmpeg）
packaging/build-appimage.sh                          # -> dist/Gopaz-<version>-x86_64.AppImage

# 发布：运行测试、构建 AppImage、打标签、推送、创建 GitHub Release、上传资源并校验摘要。
# 版本读取自 gopaz/main.go；需要具有写权限的 GH_TOKEN 或 GITHUB_TOKEN。
packaging/release.sh --notes-file notes.md           # 选项见 packaging/release.sh --help
```

前端通过 `//go:embed` 打包，不需要 Node.js 或单独的前端构建。不加 `desktop` tag 时二进制保持纯 Go 并使用 Web 界面。可选的端到端测试需要 ffmpeg、模型文件和 ONNX Runtime：

```bash
GOPAZ_E2E=1 go test . -run E2E -v
```

## 已知限制

- Linux x86_64 是本分支测试的平台（CLI、CUDA、原生窗口和 AppImage）。AppImage 需要 glibc 2.44 或更新版本以及图形化 X11/Wayland 桌面（X11、Wayland、GL、fontconfig 等基础库来自系统），旧发行版可能无法启动。Windows x64 仍是上游平台。
- 自动更新仅适用于 AppImage 版本，需要 AppImage 所在目录可写且能访问 GitHub，安装后需重启才能生效。只有 Release 资源带 SHA-256 摘要时才会校验收到的文件。
- Rhea/Rhea XL 的 1x、2x 输出是对原生 4x 结果的 Lanczos-3 缩放，并非独立模型。
- 全程 RGB24，尚未实现 10bit 和 YUV 输出
- Apollo 的 10/12/16 子帧复用和 Topaz 的重复帧边界是近似实现
- TensorRT 和 DirectML 强制单会话单 worker；OpenVINO 支持并发
- 实际性能取决于 GPU、驱动、运行时版本和模型尺寸

后端、分块、颜色处理、失败模式和更多限制见 [ARCHITECTURE.md](ARCHITECTURE.md)。

## 许可证

代码使用 [MIT License](LICENSE)。

Gopaz 与 Topaz Labs 没有关联。模型文件（包括 `.tz` 和用 `gopaz prepare` 转换出的 `.onnx`）归 Topaz 所有，不适用 MIT 许可证；请只在自己的机器上使用，不要分发。
