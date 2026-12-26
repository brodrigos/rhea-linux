# Rhea-Linux — Status do port

Última atualização: 2026-12-26 (v0.3.10: fila persistida em `config.json` e restaurada ao abrir; v0.3.9: Retry na fila, presets e fila de processamento na GUI; v0.3.7: provider default `auto` → TensorRT quando instalado; v0.3.6: Recover Original Detail no Rhea/Rhea XL, medição contra o ficheiro Windows; v0.3.5: Chronos Fast, pipeline Rhea+chf num passe, otimizações e revisão; v0.3.4: AV1 SVT-AV1 10-bit com busca de CRF por VMAF; v0.3.3: pipeline de enhance com buffers reaproveitados, keepColor fundido e --fps / campo Frame rate)

## Ambiente
- **Host**: Linux, RTX 3070 Ti 8 GB, driver 620.85.02
- **Go**: 1.27.5 em `~/.local/go` (`export PATH="$HOME/.local/go/bin:$PATH"`)
- **Repo**: `/dados/AI/Rhea-Linux` (Gopaz @ 814cd4e, fork adaptado)
- **Código**: `/dados/AI/Rhea-Linux/gopaz` — build `go build -ldflags="-s -w" .`
- **Modelos**: `/dados/AI/Rhea-Linux/models` (flat; `GOPAZ_MODEL_DIR`)
- **ORT**: o binário seleciona a lib por `GOPAZ_ORT_DLL` ou auto-descoberta (`runtime/NVIDIA/CUDA/libonnxruntime.so` neste checkout, inclusive p/ `--provider cpu`; cópia CPU em `gopaz/ort-dll/libonnxruntime.so.1.32.0` como fallback/override). `GOPAZ_ORT_SO` **não** é lido pelo binário — só pelo `TestLinuxORT` (que o converte em `GOPAZ_ORT_DLL`).
- **Libs CUDA**: `gopaz/runtime/NVIDIA/Compute` (symlinks p/ `runtime/pip-libs/nvidia/*/lib`: cublas, cublasLt, curand, cudart, cudnn 9, nvrtc). **Obrigatório** no `LD_LIBRARY_PATH` p/ CUDA (sem ele: `libcublasLt.so.12: cannot open shared object file`).
- **ffmpeg do sistema**: `/usr/bin/ffmpeg` (n 9.1) — tem `h264_nvenc`, `hevc_nvenc`, `av1_nvenc`, `libx264`
- **Python venv** (inspeção ONNX): `/tmp/opencode/venv/bin/python`
- **Atenção**: `/tmp` é tmpfs (16 GB) — some no reboot. Artefatos de teste em `/tmp/opencode` (lista abaixo); o que precisa ficar deve ir para `/dados/AI/Rhea-Linux`.

## Descobertas-chave
- **Rhea 4x obrigatório**: Rhea/Rhea XL só têm pesos 4x (todos os tiles do registry são 4x; o grafo ONNX recebe `lr_*` fp16 e `hr_prev` [1,4H,4W,3] fp16); 1x/2x no código = rodar 4x e baixar com Lanczos-3. Não há como forçar o multiplicador escolhido nativamente sem pesos novos; a única alternativa seria mover o downscale para um nó Resize no grafo ONNX (mesmo compute, saída diferente) — não feito.
1. Os `.tz` `rt806-8500` do Model Manager do TVAI são **engines TensorRT** — inúteis aqui.
2. As variantes **`-ox` (ONNX)** estão na CDN plana `https://veai-models.topazlabs.com/<nome>.tz`:
   - `rhea-v1-fgnet-fp16-<HxW>-4x-ox.tz` (9 tiles, ~221 MB cada)
   - `rxl-v1-fgnet-fp16-<HxW>-4x-ox.tz` (Rhea XL)
3. Tiles (HxW no nome): 256x352, 288x288, 384x480, 384x672, 448x576, 480x384, 576x384, 576x416, 576x672 — casam exatamente com `enhanceTiles` ({W,H} no código).
4. Grafo ONNX Rhea fp16: opset 16, inputs `lr_prev, lr_curr, lr_next, params[1,6,1,1], hr_prev[1,4H,4W,3]` (elem FLOAT), output `out` dinâmico.
5. Rhea = 6 params, mesma ordem do Proteus: `preBlur(-1..1), noise, details, halo, blur, compression (0..1)`; JSON order = tensor order. No registry: `deblur` (-1..1), os outros 5 (0..1) — `rheaParams()`.
6. `keepColor: 1`, `frames: 3`, auto model `prap-v3-fp32-ox` (roda na CPU dentro do mesmo runtime ORT, inclusive com a lib CUDA).
7. Parâmetros TVAI (`tvai_up=model=rhea-1:...`): UI 0–100 ÷ 100; preblur −100..100 ÷ 100.
8. Rhea e Rhea XL só têm modelo nativo **4x** (Topaz só distribui tiles 4x). No v0.2.0, `--scale 1/2` e a UI rodam o modelo 4x e redimensionam a saída com Lanczos-3; qualquer modelo aceita `--width/--height`.
9. **GPU**: teste passou com ~5,7 GB livres na GPU (baseline ~2,5 GB de apps gráficos: kwin_wayland, plasmashell, Xwayland, opencode-desktop, orca-slicer, WebKitWebProcess; `strata-poly` PID 2621 está rodando mas não aparece em uso de VRAM). `-vram 4` funcionou em 320x240; em 720p com `-vram` auto (limite teórico 6,9 GB p/ tile 672x384) o processo usou pico de ~2,2 GB (total GPU 5037 MiB) e a memória volta ao baseline ao fim. Antes falhava (OOM) com 636 MiB livres.
10. **Encoder default**: o ffmpeg 9.1 rejeita `-spatial_aq` (underscore) — o nome virou `-spatial-aq` (hífen). **Corrigido** (`ffmpegopts.go`): `BuildArgs` sonda o help do encoder (`-h encoder=X`) e escolhe a grafia por binário; funciona nos dois NVENC do ffmpeg 9.1. Encode NVENC default testado: HEVC Main 1280x960, EXIT 0.
11. **Frame range quebrado no ffmpeg 9.1**: `--start/--end` → `decoder produced no frames ... ffmpeg: Unrecognized option 'vsync'` (EXIT 1). **Corrigido** (`ffmpegopts.go`): `-fps_mode passthrough` quando o binário aceita, senão `-vsync 0`. Testado: `--start 2 --end 5` → 4 frames, EXIT 0.
12. `gopaz devices` no Linux mostra `(NVIDIA driver (nvcuda.dll) not found)`: `cudadev_other.go` retorna `nil` e a mensagem em `main.go:342` é fixa do Windows. Só cosmético — a inferência CUDA funciona com `--provider cuda`.

## Alterações no código

### Rodada 2026-12-26 (Fila persistida em config.json: sobrevive a recarregar/fechar)
- **Pedido**: fazer a fila sobreviver a recarregar ou fechar a página: guardar os itens (com o snapshot de cada um) em `config.json` e restaurá-los ao abrir o Gopaz.
- **Versão v0.3.10**: a versão sobe para `v0.3.10` (`gopaz/main.go`, fallback do `packaging/build-appimage.sh`, README/README_CN com `Gopaz-v0.3.10-x86_64.AppImage`) para o asset publicado incluir a persistência da fila.
- **Commits**: `163c2f4` `feat(gui): persist processing queue in config.json` (queue.go, queue_test.go, config.go, serve.go, app.js, index.html, docs, STATUS); `ca2e849` `chore(release): bump version to v0.3.10`; `docs(status): record v0.3.10 release` (este registo).
- **Release v0.3.10**: publicado com `packaging/release.sh --notes-file` (rc=0; `go test ./...` ok; `main` e tag `v0.3.10` em `ca2e849` enviados para `origin`; release criada; `Gopaz-v0.3.10-x86_64.AppImage` 182.073.848 bytes, sha256 `693b9b0db00c92b54ce751c63cd6d457716fcc5605d472ea9ccf74363533aeb1`, verificada `uploaded` com digest igual): https://github.com/brodrigos/rhea-linux/releases/tag/v0.3.10 (release v0.3.9 e asset `63c62e0b…` intactos). Asset conferido localmente: `-v` → `gopaz v0.3.10`; extraído e servido com config novo → `version: v0.3.10`, `app` sem `queue` (fila vazia), `/api/queue` → `{"items":[]}`; `/app.js` com `queueSaveSoon`, `restoreQueue` e `sendBeacon`.
- **Código** (servidor + frontend):

| Arquivo | Mudança |
|---|---|
| `queue.go` (novo) | `QueueItem` (`id`, `input`, `name`, `request` = snapshot do `jobRequest`, `outputName`, `status`, `pct`, `output`, `error`); `normalizeQueueItems` (máx. 200 itens, `request.input` obrigatório, ids/nomes preenchidos e sem ids repetidos, estado desconhecido → `queued`, `running` → `queued`, `done` → `pct` 100, erro só em `error`); `sanitizeStoredQueue`; `saveQueue`/`storedQueue` (escrevem/leem `queue` em `config.json` sob `appCfgMu`, preservando o resto do config); `handleQueue`: `GET /api/queue` → `{items}`, `POST /api/queue {items}` substitui a fila (400 em JSON inválido, corpo sem `items` ou item sem input; 405 para outros métodos) |
| `queue_test.go` (novo) | `TestNormalizeQueueItems` (normalização), `TestQueueHandlers` (GET/POST/erros/limpar), `TestQueueSurvivesOtherConfigSaves` (fila preservada por `saveAppState`/`savePreset`, config antigo sem `queue`, item `running` em disco lido como `queued`) |
| `config.go` | `AppConfig.Queue []QueueItem` (`json:"queue,omitempty"`); `loadAppConfig` aplica `sanitizeStoredQueue` à fila lida do disco; `/api/config` devolve-a em `app.queue` |
| `serve.go` | rota `/api/queue` → `handleQueue` |
| `web/app.js` | `restoreQueue(cfg.app.queue)` no `loadConfig` (itens inválidos ignorados, `running` → `queued`, ids em falta/repetidos gerados, `pct` 0/100, erro só em `error`); `queueForStorage()`; `saveQueueSoon()` (debounce 120 ms) + `flushQueueSave()` (flags `queueSaving`/`queueDirty`, reenvia se a fila mudou durante o pedido, sem loop em erro); chamadas em `addQueueItem`, `removeQueueItem`, `clearFinishedQueue`, `retryQueueItem` (sucesso e erro) e `startQueue` (erro de criação, cancelar, `done`/`cancelled`/`error` por item, `finally`); `beforeunload` envia a fila com `navigator.sendBeacon("/api/queue", ...)`; `queue.note` en/zh atualizado |
| `web/index.html` | texto por omissão de `.queue-note` atualizado (fila guardada e restaurada) |
| `README.md`, `README_CN.md`, `ARCHITECTURE.md` | persistência da fila em `config.json`, `/api/queue`, normalização e limitação do job que continua no servidor após reload |

- **Verificado** (`go test -count=1 ./...` ok; `node --check gopaz/web/app.js` ok; builds desktop `-tags desktop` e Windows amd64 ok; servidor local `--no-open --port 8793` com `GOPAZ_RUNTIME_DIR=dist/rt`, `LD_LIBRARY_PATH=~/Applications/Gopaz/runtime/NVIDIA/Compute`, provider `cuda`, clipes em `/tmp/gopaz_queue_test`): 3 itens adicionados (clip-a Rhea 2x, clip-b e clip-c Rhea 1x; `h264-main-sw`, MKV, Low) → `config.json` com `queue` de 3 itens e o snapshot completo (`input`, `outputDir`, `model`, `scale`, `encoder`, `container`, `quality`, `provider: cuda`, `device`, parâmetros); reload → 3 itens `queued` restaurados com modelo/encoder/saída, badge 3, "3 in queue", Start queue ativo, empty escondido; com clip-c apagado, Start queue → A e B `done`, C `error` ("Queue finished: 2 done, 1 failed"), `config.json` com `done`/100/`output` e `error` com a mensagem; reload → A/B `done` com saída e C `error` com Retry, "All items finished", Start desativado, Clear finished ativo; clip-c reposto e Retry após reload → "Queued again: clip-c.mp4", fila 1/1, C `done` (`out/clip-c_rhea1.mkv`); Clear finished → lista vazia, `config.json` sem `queue`; reload → fila vazia, empty visível, "Ready", Start desativado. Nesta ronda: config sem `queue` → API `{"items":[]}`; adicionar clip-a e clip-b → 2 `queued` com `outputName`; `POST /api/queue` com 2 itens `running` (pct 42/7) → devolve ambos `queued` sem `pct` (item `running` em disco também é lido como `queued` pelo `TestQueueSurvivesOtherConfigSaves`); item extra `persist1` adicionado com o timer do debounce cancelado e `beforeunload` disparado → `sendBeacon` gravou a fila com `running` → `queued` e pct 0; reload → 3 `queued` (clip-a, clip-b, clip-c), badge 3; Start queue de clip-a+clip-b → 2 `done`; clip-long (40 s, 640x360) + clip-b → Start queue → `clip-long` `running`, `clip-b` `queued`; Stop queue → `clip-long` `cancelled` (com Retry), `clip-b` `queued`, label "Queue stopped: 0 done, 0 failed", `config.json` com `cancelled`/`queued`; reload → `cancelled` com Retry e `queued`, badge 1, "1 in queue", Start ativo; remover o cancelado e Start queue → `clip-b` `done` (`out/clip-b(2)_rhea1.mkv`), "Queue finished: 1 done, 0 failed"; Clear finished → `config.json` sem `queue` e API `{"items":[]}`; reload → vazia (empty visível, "Ready", Start desativado).
- **Limitações conhecidas**: recarregar a página não para um job que ainda corra no servidor; até ele terminar, o item restaurado (`queued`) pode falhar ao arrancar e é preciso Retry. O resumo do rodapé (`queueResult`) não é persistido: após reload o label fica "Ready" e o estado de cada item vem de `config.json`.
- **Não verificado**: captura de ecrã (janela de preview não desenhada nesta sessão; UI conferida por DOM/estado) e aspeto no AppImage desktop.

### Rodada 2026-12-26 (Retry na fila: tentar de novo itens com erro ou cancelados)
- **Pedido**: itens com erro ou cancelados só podiam ser removidos e adicionados de novo; adicionar um botão para tentar de novo esses itens, reutilizando o snapshot guardado.
- **Versão v0.3.9**: a versão sobe para `v0.3.9` (`gopaz/main.go`, fallback do `packaging/build-appimage.sh`, README/README_CN com `Gopaz-v0.3.9-x86_64.AppImage`) para o asset publicado incluir o Retry na fila, além dos presets e da fila.
- **Commits**: `9dc78f2` `feat(gui): add Retry button for failed and cancelled queue items` (Retry + docs + STATUS); `67eae7a` `chore(release): bump version to v0.3.9`; `docs(status): record v0.3.9 release` (este registo).
- **Release v0.3.9**: publicado com `packaging/release.sh --notes-file` (rc=0; `go test ./...` ok; `main` e tag `v0.3.9` em `67eae7a` enviados para `origin`; release criada; `Gopaz-v0.3.9-x86_64.AppImage` 182.069.752 bytes, sha256 `63c62e0be3c89f47a54229c9289a9eeeb9988a9afa9b77c620df7ff670186814`, verificada `uploaded` com digest igual): https://github.com/brodrigos/rhea-linux/releases/tag/v0.3.9 (release v0.3.8 e asset `eec4a449…` intactos). Asset conferido localmente: `-v` → `gopaz v0.3.9`; extraído e servido com config novo → `version: v0.3.9`, providers `auto`/`cpu`/`cuda`/`tensorrt`, `/` com `presetSelect`, `tabQueue`, `queuePanel`, `queueStartButton` e `addQueueButton` antes de `startButton`; `/app.js` com `retryQueueItem` e `isRetryable`.
- **Código** (só frontend; servidor inalterado):

| Arquivo | Mudança |
|---|---|
| `web/app.js` | `retryQueueItem(id)`: valida de novo `item.request` (snapshot guardado) com `POST /api/preview-output` (atualiza o nome de saída previsto), limpa erro/percentagem/saída e repõe o item como `queued`; em seguida chama `startQueue()` (com a fila parada arranca logo; com uma tarefa em curso mostra `toast.taskRunning` e não altera nada). Se a validação falhar (ex.: input ainda em falta), o item fica `error` com a nova mensagem e mostra toast de erro. `renderQueue` cria `.queue-item-actions` com o botão `.queue-retry` (só em `error`/`cancelled`, `title` e `aria-label` com o nome do ficheiro, `data-action="retry"`); o listener de `#queueList` trata `.queue-retry` e `.queue-remove`; i18n en/zh `queue.retry`, `queue.retryHint`, `queue.queued` |
| `web/style.css` | `.queue-item-actions` (linha horizontal retry + ×) e `.queue-retry` (botão compacto de 22 px, borda, hover com acento) |
| `README.md`, `README_CN.md`, `ARCHITECTURE.md` | botão Retry em itens falhados/cancelados, revalidação do snapshot e arranque automático da fila |

- **Verificado** (servidor local `--no-open --port 8793` com `GOPAZ_RUNTIME_DIR=dist/rt`, `LD_LIBRARY_PATH=~/Applications/Gopaz/runtime/NVIDIA/Compute`, provider `cuda`, clipes em `/tmp/gopaz_queue_test`): `node --check gopaz/web/app.js` ok. Na UI (Chromium): itens `done` não mostram Retry, item `error` ("input video does not exist or is not accessible", input apagado) e item `cancelled` (Stop queue) mostram "Retry"; Retry no item em erro com o input ainda apagado → continua `error` com a mesma mensagem, toast de erro, a fila não arranca; com o input reposto e as definições atuais alteradas (outro vídeo, 2x, outra pasta de saída) → Retry usou o snapshot (Rhea 1x, clip-c, pasta `out`), re-enfileirou ("Queued again: clip-c.mp4") e arrancou a fila (`Queue 1/1 · clip-c.mp4`), item `done` (`out/clip-c_rhea1.mkv`, 96×64; pasta `other` vazia); Retry num item `cancelled` → re-enfileira e arranca a fila correndo também o item `queued` restante (`Queue 1/2 …`, `2/2 …`), ambos `done` (`clip-a(1)_rhea1.mkv` 192×128, `clip-b(1)_rhea1.mkv` 96×64; resumo "Queue finished: 2 done, 0 failed"); clicar Retry num item `error` durante a execução → toast "A job is running. Wait for it to finish or cancel it.", item inalterado, fila continua; troca 中文/EN → botão "重试", title "使用保存的设置重试", aria "重试: clip-f.mp4"; linha `error` ocupa 271 px sem transbordar (ações 66 px, sem sobreposição com o nome).
- **Ajustes após revisão**: durante a validação do Retry o item fica com `retrying` (botão mostra "…" e fica desativado; ×, `Clear finished` e `Start queue` desativados); depois do `await` o retry verifica se o item ainda está em `state.queue` e ignora o resultado se entretanto foi removido (evita toast e arranque da fila para item inexistente); helper `isRetryable`; docs esclarecem que o Retry arranca a fila e corre o item e os restantes `queued` pela ordem da lista, e que durante a execução só mostra `toast.taskRunning` (sem alterar o item). Verificado com atraso artificial no `POST /api/preview-output` (900 ms): Retry → botão "…" desativado, ×/Clear/Start desativados, segundo clique ignorado (1 só POST); `clearFinishedQueue()` forçado durante a validação → após o preview resolver o item sai da lista sem toast "Queued again" e sem arrancar a fila; retry normal com o input reposto → `done`.
- **Não verificado**: captura de ecrã (janela de preview não desenhada nesta sessão; layout conferido por DOM/geometria) e aspeto no AppImage desktop.

### Rodada 2026-12-26 (Fila de processamento na GUI: Add queue + aba Queue)
- **Pedido**: fila para processar vários ficheiros, numa aba nova para não poluir o visual, com um botão "Add queue" ao lado de Start.
- **Versão v0.3.8**: a versão sobe para `v0.3.8` (`gopaz/main.go`, fallback do `packaging/build-appimage.sh`, README/README_CN com `Gopaz-v0.3.8-x86_64.AppImage`) para o asset publicado incluir os presets e a fila.
- **Commits**: `81d7e0c` `feat(gui): add presets and processing queue` (presets + fila + docs + STATUS); `5c0d6a6` `chore(release): bump version to v0.3.8`; `docs(status): record v0.3.8 release` (este registo).
- **Release v0.3.8**: publicado com `packaging/release.sh --notes-file` (rc=0; `go test ./...` ok; `main` e tag `v0.3.8` em `5c0d6a6` enviados para `origin`; release criada; `Gopaz-v0.3.8-x86_64.AppImage` 182.069.752 bytes, sha256 `eec4a4490c7aed7793eafdf01e84c15e4df5ebb0acf7832e6bd1ed380bd55863`, verificada `uploaded` com digest igual): https://github.com/brodrigos/rhea-linux/releases/tag/v0.3.8 (release v0.3.7 e asset `04c73755…` intactos). Asset conferido localmente: `-v` → `gopaz v0.3.8`; extraído e servido com config novo → `version: v0.3.8`, providers `auto`/`cpu`/`cuda`/`tensorrt`, `/` com `presetSelect`, `tabQueue`, `queuePanel`, `queueStartButton` e `addQueueButton` imediatamente antes de `startButton`.
- **Código** (só frontend; servidor inalterado, continua com um job ativo de cada vez):

| Arquivo | Mudança |
|---|---|
| `web/index.html` | barra de abas no inspetor (`#tabSettings`/`#tabQueue` com badge `#queueCount` e `#modelBadge` à direita); conteúdo de definições em `#settingsPanel`; novo `#queuePanel` (resumo, `Clear finished`, lista `#queueList`, `Start queue`/`Stop queue`, nota); botão `#addQueueButton` ("Add queue") imediatamente à esquerda de `#startButton` no rodapé |
| `web/style.css` | estilos das abas (barra sticky), badge de contagem, painel da fila (linhas com ponto de estado, nome, resumo do modelo/encoder/contentor, ficheiro de saída previsto, estado/percentagem, barra de progresso fina, botão remover), estados queued/running/done/error/cancelled, botões e estado vazio |
| `web/app.js` | estado `queue`, `queueRunning`, `queueActiveInfo`, `inspectorTab`; `setInspectorTab`, `addQueueItem` (valida via `/api/preview-output` e guarda snapshot completo do `jobRequest`, incluindo input, outputDir, outputName, provider/device/GPU), `removeQueueItem`, `clearFinishedQueue`, `startQueue` (corre os itens `queued` em série: `POST /api/jobs`, polling `GET /api/jobs/{id}` a cada 400 ms, progresso no rodapé/logs com prefixo `Queue i/n · ficheiro`, atualização da linha, erro continua, cancelar para a fila), `createQueueJob` (retenta 409 durante ~4 s), `renderQueue`/`updateQueueRow`/`updateQueueControls`, `queueStatusText`, `queueItemSummary`; `fetchJSON` guarda `err.status`; i18n en/zh (`tabs.*`, `queue.*`); `applyI18n`/`updateStartState` atualizam a fila; `renderJob` usa o prefixo da fila |
| `presets_test.go`, `presets.go` etc. | sem alterações nesta rodada |
| `README.md`, `README_CN.md`, `ARCHITECTURE.md` | funcionalidade da fila, limitações (sessão da página) e fluxo cliente |

- **Comportamento**: `Add queue` exige um vídeo carregado e nenhuma tarefa em curso; o nome de saída previsto é calculado já com deduplicação (`nome(1)_modelo.ext`); cada item guarda as definições do momento em que foi adicionado. `Start queue` processa por ordem de chegada; itens `done`/`error`/`cancelled` ficam na lista até serem removidos (×) ou com `Clear finished`; o resumo no rodapé mostra `Queue finished: X done, Y failed` ou `Queue stopped: X done, Y failed`; estado do servidor fica Done/Failed/Ready. Fechar/recarregar a página perde a fila (não persistida em `config.json`).
- **Ajustes após revisão**: o polling da fila trata `404` (job perdido, ex.: servidor reiniciado) ou 15 falhas seguidas marcando o item como `error` e seguindo para o próximo (não prende a fila); `Stop queue` funciona também entre itens ou enquanto o `POST /api/jobs` está em voo (cancela o job recém-criado); o resumo final (`Queue finished/stopped`) mantém-se ao trocar de idioma; abas com navegação por setas (padrão ARIA tabs) e `aria-label` do botão remover com o nome do ficheiro; com itens concluídos e falhados a barra fica cheia (classe `done` só sem falhas). Verificado na UI: `Stop queue` durante o 1.º item → item 1 `cancelled`, item 2 `queued`; retomar → item 2 done; troca 中文/EN preserva o resumo e traduz linhas/estado; simulação de job perdido (`GET /api/jobs/{id}` → 404) → item `error` "job not found", `Queue finished: 0 done, 1 failed`, botões reativados; setas ←/→ alternam abas e foco; remover tem `aria-label` "Remove from queue: clip-a.mp4".
- **Verificado** (servidor local `--no-open --port 8793` com `GOPAZ_RUNTIME_DIR=dist/rt`, `LD_LIBRARY_PATH=~/Applications/Gopaz/runtime/NVIDIA/Compute`, provider `cuda`, modelos do repo e clipes de teste pequenos em `/tmp`): `node --check gopaz/web/app.js` ok. Na UI (Chromium): botão `Add queue` desativado sem vídeo; adicionar 3 itens com definições diferentes (Rhea 2x MKV, Rhea 1x MKV, Rhea 2x MKV) → badge 1/2/3, resumo `N in queue`, linhas com nome/modelo/encoder/contentor/saída/`Queued`; `Start queue` → itens 1 e 2 concluídos no GPU (ficheiros `clip-a_rhea1.mkv` 192×128 e `clip-b_rhea1.mkv` 96×64, 2× e 1× de 96×64) e item 3 (ficheiro de entrada apagado antes de correr) marcado `error` sem parar a fila → `Queue finished: 2 done, 1 failed`, estado Failed, badge escondido, `All items finished`, `Clear finished` ativo; `Clear finished` esvazia a lista e mostra o estado vazio; remover item (×) funciona; nomes de saída previstos com deduplicação (`clip-a(1)_rhea1.mkv`); cancelar durante o 1.º item (diálogo de confirmação) → `Queue stopped: 0 done, 0 failed`, item 1 `cancelled`, item 2 `queued`, estado Ready, `Start queue` reativado; retomar → item 1 ignorado, item 2 concluído (`Queue finished: 1 done, 0 failed`, ficheiro `clip-b(1)_rhea1.mkv` criado); abas Settings/Queue alternam e mostram/escondem os painéis; idioma 中文/EN traduz abas, botões, estados e resumo; `Start` normal (fora da fila) continua a funcionar (job concluído, preview carregado, botão `Open output location` visível) e não mexe na fila. Logs de consola sem erros de JS durante os testes (só `ERR_CONNECTION_REFUSED` de reinícios do servidor de teste).
- **Não verificado**: captura de ecrã da nova aba (a janela de preview não estava a ser desenhada nesta sessão; layout verificado por DOM/geometria: abas cabem nos 300 px do inspetor, badge e botões presentes) e aspeto visual no AppImage desktop.

### Rodada 2026-12-26 (Presets na GUI: salvar, importar e exportar)
- **Código**:

| Arquivo | Mudança |
|---|---|
| `presets.go` (novo) | `PresetSettings`/`Preset`/`presetFile`; `normalizePresetName`, `defaultPresetSettings`, `normalizePresetSettings`, `parsePresetSettings`, `parsePresetFile`, `parsePresetItems`, `updatePresets`, `savePreset`, `deletePreset`, `findPreset`, `uniquePresetName`, `exportPresetBytes`, `writePresetFile`, `importPresetBytes`; handlers `handlePresetSave/Delete/Export/Import` |
| `config.go` | `AppConfig.Presets []Preset` (`json:"presets,omitempty"`); `saveAppState` e a migração de schema preservam presets |
| `serve.go` | rotas `POST /api/presets/save`, `/delete`, `/export`, `/import`; `configResponse.NativeDialogs` (`json:"nativeDialogs"`) |
| `desktop_gtk_linux.go` | C: `GopazPick` com `mode` (vídeo, pasta, abrir/salvar preset), filtro `*.json`, `gtk_file_chooser_set_current_name` e confirmação de substituição; `gopaz_pick_dialog`, `gopaz_pick_preset`; Go: `pickPresetFile`, `pickPresetSave`, `nativeDialogsAvailable` |
| `picker_other.go`, `picker_windows.go` | stubs `pickPresetFile`/`pickPresetSave` (erro "native file dialogs are not available") e `nativeDialogsAvailable() false` (frontend usa input de ficheiro e download) |
| `web/index.html` | secção `PRESETS` na sidebar (select `#presetSelect`, botões Save/Import/Export/Delete, `#presetFileInput` escondido) e modal `#presetModal` (nome) |
| `web/style.css` | estilos `.preset-select`, `.preset-actions`, `.text-button.danger-text`, `.modal-input`, botões desativados |
| `web/app.js` | estado `presets`/`preset`; `renderPresetSelect`, `updatePresetButtons`, `clearActivePreset`, `presetRelevantTarget`, `onUserEdit`, `currentPresetSettings`, `applyPreset`, `presetNameDialog`, `savePresetFlow`, `deletePresetFlow`, `exportPresetFlow`, `applyPresetImport`, `importPresetContent`, `importPresetFlow`, `presetFileChosen`; i18n en/zh; `selectModel(key)` e edições manuais limpam o preset ativo; `loadConfig`/`applyI18n` renderizam a lista |
| `presets_test.go` (novo) | nomes, normalização (rhea/interp, encoder/container/rate control, defaults em import mínimo), gravação/substituição/remoção + persistência + `saveAppState` + migração, round-trip export/import, conflito `(2)`/`(3)`, formatos aceites, erros (json/format/versão/modelo/nome), handlers httptest |
| `README.md`, `README_CN.md`, `ARCHITECTURE.md` | funcionalidade de presets, formato do ficheiro, endpoints e fallback do browser |

- **Formato**: exportado `{"format":"gopaz-preset","version":1,"presets":[{name, settings}]}` (`.json` acrescentado se o caminho não tiver extensão); import aceita esse envelope, `{name, settings}` isolado ou array. Campos: model, scale, width, height, factor, sensitivity, auto, params (unidades GUI), encoder, container, quality, rateControl, bitrate, fps, vmafTarget, av1Preset, qp, audioCodec, audioBitrate, kcolor, sceneThreshold, startFrame, endFrame, threads, workers, vram, gpuVram, overlap, instances, rdt. Fora: input, outputDir/outputName/customName, provider/device/videoDevice/gpu, previewDuration, logOpen, lang. Normalização: modelo desconhecido → erro; encoder desconhecido → default; restantes valores limitados ou repostos nos defaults; import com nome existente → `Nome (2)`, `Nome (3)`; salvar com nome existente substitui; máximo 200 presets, nome 1–64 runas sem caracteres inválidos de ficheiro, ficheiro até 1 MiB.
- **Verificado**: `gofmt` nos ficheiros alterados, `CGO_ENABLED=0 go test ./...` ok (inclui `presets_test.go`), `node --check gopaz/web/app.js` ok, `CGO_ENABLED=1 go build -tags desktop` ok (C GTK compila), `GOOS=windows GOARCH=amd64 CGO_ENABLED=0 go build` ok. Servidor local (`--no-open --port 8791`, config/modelos em `/tmp` e `models/`): `/api/config` → `nativeDialogs: false`; UI no browser (Chromium): salvar "Teste UI" (Rhea 4x, h264-main-sw, MKV, Mid, deblur 35) → `config.json` com preset; editar Quality → volta a "Custom settings" e Export/Delete desativados; selecionar preset → campos repostos; trocar de modelo → limpa; importar ficheiro (Apollo 8x, AV1 SVT 10-bit, MKV, VMAF 90, preset 6) → cria "Teste UI (2)" e aplica (campos VMAF/AV1 visíveis); importar preset com modelo `proteus` ausente → erro "The model proteus of this preset is not available" e preset guardado; Export → download (toast); Delete → confirmação e remoção; modal: nome vazio/`a/b` rejeitado sem fechar, Escape fecha; 中文/EN traduzem; recarregar página → presets persistidos. Diálogos GTK nativos (export/import no desktop) não foram abertos numa janela — só compilados e revistos; export via API sem desktop devolve erro claro e o frontend usa download.
- **Correções após auditoria**: `applyPreset` renderiza a lista quando o modelo do preset importado não existe (o preset aparece no seletor); fator de interpolação fora da lista da GUI é normalizado para 2 no servidor; salvar com o nome de outro preset existente pede confirmação (`presets.overwriteTitle`/`overwriteConfirm`); `presetFileChosen` rejeita ficheiros > 1 MiB com mensagem traduzida; `findPreset` lê o config sem efeitos secundários; normalização limpa (campos só do enhance/interp, bitrate/audio bitrate). Revisto no browser: cancelar a substituição mantém o preset original, confirmar substitui-o; import com `proteus` ausente mostra "Future" no seletor com erro; preset com fator 5 aplica 2x (botão 2x ativo, CLI `--factor 2`); ficheiro > 1 MiB rejeitado sem alterar presets. `go test ./...`, `node --check` e builds desktop/Windows ok.
- **Nota**: alterações não commitadas (esta rodada não pediu commit/push).

### Rodada 2026-12-26 (GUI lenta vs TVAI no Windows: CUDA em vez de TensorRT)
- **Análise**: o job da GUI (upscale Rhea 1x, 749 q 630×480, 2 workers) correu com `--provider cuda`: 10:51:59 → 10:59:39 = 7 min 41 s (~0,60 s/q). O TVAI no Windows usa TensorRT. No Gopaz instalado (`~/Applications/Gopaz`): `runtime/NVIDIA/` só tinha `Compute` e `CUDA` (sem `TensorRT`), logo `hasTensorRTRuntime()` era falso, `ProviderAvailable(ProviderTensorRT)` era falso (a GUI nem listava TensorRT) e o default era `cuda` (CLI, `defaultAppConfig`, `app.js`, `defaultJobRequest`). Benchmark exclusivo (`dist/trt/results.txt`): 60 q Rhea CUDA 39,9 s vs TRT 10,0 s (~0,61 vs 0,11 s/q, ~4×); pipeline completo com TRT 155–163 s ≈ Windows 162,2 s.
- **Instalado (sem rebuild do AppImage)**:
  - libs TensorRT de `dist/rt/NVIDIA/TensorRT/tensorrt_libs/` (1,9 GB) copiadas para `~/Applications/Gopaz/runtime/NVIDIA/TensorRT/tensorrt_libs/`;
  - engines em cache `rhea-v1-fgnet-fp16-480x384-4x-ox_…sm86.engine`, `chf-v3-fp16-480x384-ox_…sm86.engine` e timing cache (394 MB) copiados para `~/Applications/Gopaz/cache/tensorrt/`;
  - `~/Applications/Gopaz/config.json`: `state.provider` `cuda` → `tensorrt` (backup `config.json.bak`); a GUI aberta (PID 42343, iniciada 10:50) só lista TensorRT depois de reiniciar.
  - Launcher instalado com os args do job do utilizador: `--provider tensorrt` → "TensorRT session ready in 3.5s" (cache), 10 q 7,0 s / 60 q 15,7 s; `--provider cuda` 60 q falhou no encoder (`CUDA_ERROR_OUT_OF_MEMORY`) porque o job CUDA da GUI (PID 45227, teste2 AV1) ocupava 3,3 GB da GPU — não é regressão do TRT. O job teste2 (Rhea + AV1 SVT 10-bit com busca VMAF, 749 q) foi lançado às 11:04, antes da instalação das libs, com `--provider cuda`: 11:04:17 → 11:18 (≈13,7 min). Para usar TRT tem de ser relançado depois de reiniciar a GUI.
- **Código** (default `auto` → TensorRT quando `hasTensorRTRuntime() && ProviderAvailable(ProviderTensorRT)`, senão CUDA):

| Arquivo | Mudança |
|---|---|
| `provider.go` | `autoProvider()`; `normalizeProvider("" / "auto")` usa-o |
| `main.go` | `--provider` default `auto` em `upscale`/`interpolate` + help |
| `config.go` | `defaultAppConfig` → `Provider: "auto"`; `AppConfig.Schema` (=2); `loadAppConfig` migra configs antigos (sem `schema`) com provider `""`/`cuda` para `auto` e grava; escolhas explícitas (`tensorrt`, `cpu`, …) mantêm-se |
| `jobs.go` | `defaultJobRequest`: `Provider: "auto"` |
| `runner.go` | `LoadRunner` → `loadRunner(cfg, forced)`; se `auto` resolveu para TRT e a sessão TRT falha, tenta CUDA uma vez (warning) |
| `serve.go` | `/api/config` lista `Auto` (id `auto`, GPUs) primeiro quando há GPU e runtime CUDA/TensorRT |
| `web/app.js` | `state.provider: "auto"`; hint CLI omite `--provider` quando `auto` |
| `provider_test.go`, `config_test.go`, `jobs_test.go` | `TestNormalizeProvider`/`TestProviderRuntimeDirEnv` herméticos + `auto`/`""` → TRT com runtime TRT, `cuda` explícito mantém-se; default do config `auto`; `TestAppConfigMigratesLegacyCudaToAuto`; `TestBuildJobArgsAutoProvider` |
| `README.md`, `README_CN.md`, `ARCHITECTURE.md` | `--provider auto` (default), resolução TensorRT/CUDA |

- **Verificado**: `gofmt` limpo, `CGO_ENABLED=0 go test ./...` ok, `node --check gopaz/web/app.js` ok; binário do repo sem `--provider` com o runtime instalado → "TensorRT session ready in 3.0s", 10 q 6,3 s (com GPU partilhada); `/api/config` lista `Auto` primeiro; `TestProviderRuntimeDirEnv`/`TestAppConfigMigratesLegacyCudaToAuto`/`TestBuildJobArgsAutoProvider` cobrem `auto`→TRT, migração e args do job; auditoria externa feita (migração de configs antigos, fallback auto→CUDA, teste dos args adicionados).
- **Commit e build local**: commit `feat(provider): default to auto and pick TensorRT when installed` (código, testes, docs, este STATUS; sem push/release). AppImage reconstruído localmente (`dist/Gopaz-v0.3.6-x86_64.AppImage`, sha256 `d7909d9b…`, v0.3.6) e instalado em `~/Applications/Gopaz/Gopaz.AppImage`; backup `Gopaz.AppImage.v0.3.6` = asset publicado (`7ad3893c…`); cópia local do asset em `dist/Gopaz-v0.3.6-x86_64.AppImage.release`. `config.json` instalado: `schema: 2`, `state.provider: "auto"` (backups `config.json.bak`, `config.json.pre-auto.bak`).
- **Verificado no instalado**: `-v` → `gopaz v0.3.6`; `/api/config` → `version: v0.3.6`, providers `auto` (1 GPU), `cpu`, `cuda`, `tensorrt`, `app.schema: 2`, `app.state.provider: auto`; `upscale` sem `--provider` → "TensorRT session ready in 2.5s" (4 q, 630×480).
- **Versão v0.3.7 e AppImage**: a versão sobe para `v0.3.7` (`gopaz/main.go`, fallback do build, README/README_CN com `Gopaz-v0.3.7-x86_64.AppImage`) para o asset publicado sair com `Auto`/TensorRT; o asset v0.3.6 (`7ad3893c…`) e o build local (`d7909d9b…`) ficam como backups (`dist/Gopaz-v0.3.6-x86_64.AppImage.release`, `dist/Gopaz-v0.3.6-x86_64.AppImage`, `~/Applications/Gopaz/Gopaz.AppImage.v0.3.6`). Uma janela v0.3.6 antiga aberta durante a instalação podia regravar `provider: cuda` sem `schema` ao fechar; o app v0.3.7 migra `cuda` → `auto` ao abrir. O `Auto` no seletor da GUI v0.3.7 não foi visto numa janela (verificado por `/api/config` e CLI).
- **Release v0.3.7**: publicado com `packaging/release.sh --notes-file` (rc=0; `go test ./...` ok; `main` e tag `v0.3.7` em `79400f4` enviados para `origin`; release criada; `Gopaz-v0.3.7-x86_64.AppImage` 182.045.176 bytes, sha256 `04c73755eb453d1824d22d33d5d59a965d35489527e600763d21fa345d4f8b49`, verificada `uploaded` com digest igual): https://github.com/brodrigos/rhea-linux/releases/tag/v0.3.7 (release v0.3.6 e asset `7ad3893c…` intactos). Asset descarregado do GitHub e testado: sha256 igual, `-v` → `gopaz v0.3.7`; `/api/config` com config novo → providers `auto` (1 GPU), `cpu`, `cuda`, `tensorrt`, `app.schema: 2`, `app.state.provider: auto`, `config.json` com `provider: auto`; `upscale` sem `--provider` → "TensorRT session ready in 2.4s" (3 q 630×480). Instalado o asset oficial em `~/Applications/Gopaz/Gopaz.AppImage` (`04c73755…`; backup do build local em `Gopaz.AppImage.v0.3.6-local` = `d7909d9b…`).

### Rodada 2026-12-26 (Recover Original Detail no Rhea / Rhea XL)
- **Investigação (TVAI)**: `Recover Original Detail` é o `blend` do `tvai_up` (0..1; slider 0–100 → 20 = 0,2): mistura linear `out = (1−w)·enhanced + w·original`; doc developer.topazlabs (Rhea `recoverOriginalDetailValue` 0.0–1.0, "Reintroduces source detail into the output"), confirmação Topaz ("blends the input into the model's output", 0% AI puro, 100% original). A tag `VIDEOAI` do ficheiro Windows tem `recover original detail at 20`; nota de versão Topaz 5.2.0.2.rhea citada na investigação: "Recover Original Details disabled for Rhea".
- **O ficheiro Windows não mostra blend de 20%**: regressão de `W−O` sobre `U−O` (RGB, 18 quadros com movimento, U = fonte redimensionada Lanczos): **α ≈ 0,05** (mediana 0,025) em todas as bandas (r=0..16); PSNR(U,W) 28,71 ≈ PSNR(U,O) 28,83; HF W/O = 0,996 (U/O = 0,423); P(W) fica pior com 20% (P@0 39,61 → P@.2 37,72 dB RGB); `R_est=(W−0.2U)/0.8` afasta-se de O (35,78 dB) e fica mais sharp (HF 1,97 vs 1,58). A render Windows parece não ter o blend aplicado (ou ignorá-lo), apesar do 20 na tag.
- **Implementação**:

| Arquivo | Mudança |
|---|---|
| `model.go` | const `RecoverOriginalDetailKey = "recover-original-detail"`; 7ª entrada em `rheaParams()` (partilhado por rhea e rhea-xl): GUI "Recover Original Detail", `Tensor: -1` (não vai para o tensor `params[1,6,1,1]`), Min 0, Max 1 (espaço modelo; CLI/UI em 0–100 ÷ 100); `tensorParamSlots(m)` (nº de floats do tensor, fallback 6; rhea/rhea-xl = 6) |
| `runner.go` | `LoadRunner` usa `tensorParamSlots`; loop de carga salta `Tensor < 0`; `autoParams` indexa por `p.Tensor` e salta `Tensor < 0` |
| `enhance_state.go` | `enhancePipeline.detail/origFrame/origRS`; `recoverOriginalDetailWeight(model, params)` (0 em modelos sem o param); `finishFrame` chama `blendOriginal` depois do resize+keepColor e antes do pad; `blendOriginal` redimensiona o frame `center` (input do Rhea, 630×480; no pipeline um-passo é o quadro chf) para `outW×outH` com o mesmo Lanczos-3; `blendOriginalDetailInto`: `out = round((1−w)·out + w·origByte)`, clamp [0,1], `w = valor/100` |
| `main.go` | flag `--recover-original-detail <0-100>` (default 0), help, `validate()` 0..100 em `upscale` e `interpolate`; `ef.params(m)` inclui a chave e remove-a se o modelo não a declarar (`upscale` e `interpolate --enhance rhea`) |
| `serve.go` | `paramInfo` com `tensor`, `min`, `max` (JSON) preenchidos em `handleConfig` |
| `web/app.js` | `renderModelSettings` usa `min`/`max` do param para o slider e mostra params `tensor < 0` sempre (mesmo em auto); tooltip en/zh; notas de rhea/rhea-xl ("6 params + original detail") |
| `model_test.go`, `main_test.go`, `enhance_state_test.go`, `jobs_test.go` | `TestRheaRecoverOriginalDetail`, `TestEnhanceFlagsRecoverOriginalDetail`, `TestBlendOriginalDetailInto`, `TestFinishFrameRecoverOriginalDetail`, `TestBuildJobArgsRheaRecoverOriginalDetail` |
| `README.md`, `README_CN.md`, `ARCHITECTURE.md` | `--recover-original-detail` (0–100, default 0, default Topaz 20), blend pós-processo `Tensor: -1`, `upscale` e `interpolate --enhance rhea`, `--auto` não o altera |

- **Verificação**: `gofmt` nos ficheiros alterados OK; `CGO_ENABLED=0 go test ./...` verde; `node --check gopaz/web/app.js` OK; build `gopaz/gopaz` OK; `upscale --recover-original-detail 101` → `must be between 0 and 100`; clipe 0–59 com 20% vs 0%: diferença de saída = 0,20–0,24 da diferença entre o output 0% e a fonte redimensionada Lanczos (RGB, q 10/60/100) → blend de 1/5 confirmado.
- **Medição — run completo com 20%** (`dist/trt/chf/full_trt_v035_rod20.mkv`, log `full_trt_v035_rod20.log`; mesmo comando do v0.3.5 + `--recover-original-detail 20`; 155,8 s, 1497 q, 26,75 MB vs 28,04 MB do baseline; o tamanho desce ~4,6%): PSNR Y10 1080p alinhado contra o Windows (mesmo protocolo: 100 amostras 50 par/50 ímpar, melhor quadro vizinho, dx=+1): **43,68 dB** (mediana 44,90, p10 37,07, mín 35,11, máx 49,41; par 44,44 / ímpar 42,91) vs baseline **43,68 dB** (44,51 / 42,85) — **Δ médio −0,004 dB** (mediana +0,067; p10 −0,389; p90 +0,295; 56 ganhos / 38 perdas / 6 empates com ±0,05 dB; par −0,070 / ímpar +0,061). Sem shift (dx=0): 39,50 vs 39,23 dB; low-pass par: 46,67 vs 46,62. PSNR entre o output 0% e 20% (mesmo conteúdo, Y10): 53,20 dB médio (par 53,51 / ímpar 52,88). O mapa de alinhamento foi recalculado por conteúdo nesta rodada: o baseline dá 43,68 em vez dos 43,61 registados antes (mesmas amostras; alguns quadros mudam k em ±1), por isso a comparação válida é 43,68 vs 43,68.
- **Curva de pesos** (segmento `--start 300 --end 359`, 115 quadros interiores, Y10 alinhado; os quadros do segmento correspondem aos quadros 601–719 do Windows, k≈jp+600,5, como no clipe completo):

| w (%) | PSNR vs Windows | Δ vs w=0 | PSNR vs w=0 (Y10) |
|---|---|---|---|
| 0 | 38,86 | — | — |
| 5 | 38,93 | +0,07 | 51,97 |
| 10 | 38,99 | +0,13 | 51,19 |
| 20 | 39,00 | +0,15 | 49,15 |
| 30 | 38,91 | +0,06 | 46,91 |
| 50 | 38,49 | −0,37 | 43,44 |

- **Conclusão**: o blend de 20% do quadro original **não melhora o PSNR contra o ficheiro Windows** (médio −0,004 dB no clipe; ganho só em quadros de movimento, máximo ~+0,15 dB entre 10 e 20%, negativo a 50%); é consistente com o ficheiro Windows quase sem blend (α≈0,05). O parâmetro fica com default 0 (para reproduzir o TVAI, `--recover-original-detail 20`); não altera o tensor do modelo nem o `--auto`.
- **Versão v0.3.6 e AppImage**: a versão sobe para `v0.3.6` (`gopaz/main.go`, fallback do build, README/README_CN com `Gopaz-v0.3.6-x86_64.AppImage`) porque o asset do release v0.3.5 já tem outro hash (`eb5b60e1…`). `dist/Gopaz-v0.3.6-x86_64.AppImage`: 182.045.176 bytes, sha256 `7ad3893c594831d377a485ec01b503807fa271dbc7096e4fe28efd089f59b1e0` (build 9 s); verificado `-v` → `gopaz v0.3.6`, `help` com `--recover-original-detail`, valor 101 rejeitado. Backups preservados: `dist/Gopaz-v0.3.5-x86_64.AppImage.bak` (original do release, `eb5b60e1…`), `dist/Gopaz-v0.3.5-x86_64.AppImage` e `~/Applications/Gopaz/Gopaz.AppImage` (rebuild com o parâmetro, `167c5640…`), `~/Applications/Gopaz/Gopaz.AppImage.v0.3.5` (`eb5b60e1…`). No build v0.3.5 (instalado): `upscale --model rhea --scale 1 --recover-original-detail 20 --provider cpu --end 0` → 1 quadro 630×480 em 9 s (rc=0).
- **Release v0.3.6**: publicado com `packaging/release.sh --skip-build` (rc=0; `go test ./...` ok; `main` e tag `v0.3.6` em `1dc1412` enviados para `origin`; release criada; `Gopaz-v0.3.6-x86_64.AppImage` 182.045.176 bytes, sha256 `7ad3893c594831d377a485ec01b503807fa271dbc7096e4fe28efd089f59b1e0` verificada `uploaded` com digest igual): https://github.com/brodrigos/rhea-linux/releases/tag/v0.3.6 (o release v0.3.5 e o seu asset `eb5b60e1…` ficam intactos).

### Rodada 2026-12-26 (v0.3.5 — revisão, AppImage, comparação com o Windows, release)
- **Revisão/simplificação** (sem mudar a saída: framemd5 decodificado `4ade9250…` idêntico ao v4): `interpWorker.runMain` partilhado; `processInterpInterval`/`processTimestepInterval` unificadas (tipo `interpMergeJob` removido, ~70 linhas menos); `hasHRPrev` pré-calculado no sink; `hasNaNView`; `enhanceFlags`/`addEnhanceFlags` partilhados entre `cmdUpscale` e `cmdInterpolate` (descrições das flags uniformizadas); `gofmt` em `pipeline_test.go`.
- **Versão v0.3.5**: `gopaz/main.go` e fallback de `packaging/build-appimage.sh`; README/README_CN com `Gopaz-v0.3.5-x86_64.AppImage`. `go test ./...` verde; `go vet` só pré-existentes de `ort.go`.
- **AppImage**: `dist/Gopaz-v0.3.5-x86_64.AppImage`, 182.045.176 bytes, sha256 `eb5b60e17268b7776b9c3814de2f35845e82bec0c8e78aa2e269820084d66ec2`; `-v` → `gopaz v0.3.5` (FUSE e `APPIMAGE_EXTRACT_AND_RUN=1`).
- **Teste final** (sem `--start/--end`, 749 q fonte → 1497 q, 59,94 fps, 1920×1080, HEVC Main10 yuv420p10le, NVENC QP 17): **164,1 s wall**, TIMING 163,4 s (chf 11,8 + other 151,6), vídeo 28,03 MB / 8,98 Mb/s (container 28,04 MB, `--audio-codec none`, PTS 0–24,958 s); framemd5 decodificado `4ade9250…` = v4. Windows (`…_1_chf3_rhea1-windows.mkv`): 162,2 s para 1498 q, **60,000 fps** (`60/1`, PTS 0,050–25,050 s), vídeo 36,74 MB / 11,77 Mb/s (container 37,17 MB com AAC+ASS), HEVC Main10 1920×1080 yuv420p10le. Diferença: **+1,9 s (+1,2%)**, 1497 vs 1498 q.
- **Investigação do PSNR 30,8 dB vs Windows (2026-12-26)**
  - **Parâmetros TVAI** (tag `VIDEOAI` do ficheiro do Windows): `Framerate changed to 60 using chf-3. Enhanced using rhea-1; mode: manual; revert compression at 41.915; recover details at 10; sharpen at 20; reduce noise at 2.86974; dehalo at 8.24502; anti-alias/deblur at -20; focus fix Off; and recover original detail at 20. Changed resolution to 1920x1080`. Os 6 parâmetros do modelo coincidem (deblur -20, denoise 2.86974, detail 10, dehalo 8.24502, sharpen 20, fix-compression 41.915). **Falta o `recover original detail` 20**: o Rhea do Gopaz só tem 6 tensores `params[1,6,1,1]`, sem esse blend; o TVAI aplica-o em geral (doc/community Topaz: mistura detalhe do original na saída). **Atualização (rodada Recover Original Detail)**: o parâmetro foi implementado e o ficheiro Windows não mostra esse blend de 20% (α≈0,05; ver rodada acima).
  - **Tempo/fps**: TVAI a **60,000 fps** (`60/1`, 1498 q, PTS 0,050–25,050 s, deltas finais irregulares 33/50 ms; razão 60/29,97 = 2,002 → fase de interpolação a deslizar) vs Gopaz 2× exato a **59,94 fps** (`19001/317`, 1497 q, PTS 0–24,958 s); o PTS inicial de 0,050 s = ~3 q a 60 fps. A comparação índice-a-índice emparelha quadros desfasados ~2–4 q (em movimento o PSNR cai a 24–30 dB).
  - **Geometria**: ambos 1920×1080 com barras laterais (conteúdo 1418×1080), mas há **1 px de desvio horizontal**: nosso conteúdo em x=251–1668, Windows em x=250–1667 (`pipeline.go`: `x0 = (1920-1418)/2 = 251`; o TVAI coloca em 250).
  - **PSNR alinhado (Y10 1080p, 100 amostras 50 par/50 ímpar, melhor quadro vizinho)**: sem o shift dx=1 → 39,23 dB (par 39,67 / ímpar 38,80); **com dx=1 (nosso deslocado 1 px) → 43,61 dB médio** (mediana 44,76, p10 36,81, mín 34,74, máx 49,81; par/fonte 44,55, ímpar/interp 42,68; low-pass par 46,63). A 480×270 o alinhamento por conteúdo dava 41,18 vs 32,23 dB índice, mas o crop usado (x=251) deixava 1 px do Windows de fora.
  - **Conclusão**: os 30,79 dB/0,9550 são artefacto do emparelhamento por índice (fps/PTS) + 1 px; a qualidade real alinhada é **~43,6 dB**, ao nível do teste Rhea limpo da v0.3.4 (42,4 dB, noutro clipe e só Rhea 4× nativo). O que resta: fase de interpolação TVAI (q 300–800; ímpar 42,7 vs par 44,6), `recover original detail 20` (medido na rodada Recover Original Detail: Δ −0,004 dB; o ficheiro Windows não mostra o blend) e encode (vídeo Windows 36,74 MB / 11,77 Mb/s `Lavf61.7.100`, sem SEI x265, vs nosso 28,03 MB / 8,98 Mb/s NVENC QP 17; container Windows 37,17 MB com AAC+ASS vs 28,04 MB com `--audio-codec none`). O bitrate não explica o 30,8 dB. Tags de cor: TVAI herdou smpte170m/smpte170m (transfer bt709); Gopaz escreve bt709 (não muda o PSNR em YUV, só a interpretação num player).
- **Release**: `v0.3.5` publicado com `packaging/release.sh --skip-build` (rc=0; `go test ./...` ok; `main` e tag `v0.3.5` em `18aad01` enviados para `origin`; release criada; `Gopaz-v0.3.5-x86_64.AppImage` 182.045.176 bytes, sha256 `eb5b60e17268b7776b9c3814de2f35845e82bec0c8e78aa2e269820084d66ec2` verificada `uploaded` com digest igual): https://github.com/brodrigos/rhea-linux/releases/tag/v0.3.5

### Rodada 2026-12-26 (Chronos Fast chf-v3 portado)
| Arquivo | Mudança |
|---|---|
| `model.go` | registro `chronos-fast` (Dir `chf`, Short `chf`, Version 3, KindInterp, Display "Chronos Fast", `chfTiles` = 10 tiles do `chf-3.json`, FilePrefix `chf-v3`, `OutFrames: 8`, novo campo `Timestep: true`); `ModelKeys()` + `chronos-fast` |
| `interp_worker.go` | `runTimestep(window, tiles, t)`: input único `[b,th,tw,7]` fp32 = frame A (`window[1]`), frame B (`window[2]`) e t constante; saída `[b,th,tw,3]` (1 frame); `fillTileRowsTimestep`; `exec(window, tiles, t)` |
| `interpolate.go` | `processTimestepInterval`: uma inferência por subframe único k com `t=(k+1)/OutFrames` (8 passos), merge stride 3 e k=0; `interpBanner`, `interpOutputElems`; `probeInterp`/`warmupInterp` usam `exec` e a contagem certa de elementos |
| `runner.go` | `BatchLimit()` olha o primeiro input (shape fixo batch 1 → 1 tile por batch), não só `in0` |
| `main.go` | help de models: `apollo, aion, chronos-fast` |
| `model_test.go`, `jobs_test.go`, `interpolate_test.go` | contador 9→10, tiles/path do chronos-fast, tag `chf3`, `fillTileRowsTimestep`, `interpOutputElems` |
| `README.md`, `README_CN.md`, `ARCHITECTURE.md` | Chronos Fast nas tabelas de modelos, inputs ONNX, tiles, subframes por timestep e tags de saída |

**Formato do chf-v3** (`models/chf-v3-fp16-480x384-ox.tz` da CDN; ONNX extraído em `/tmp/chf/chf-v3-fp16-480x384.onnx`, 136.577.696 bytes, 975 nós, 227 initializers): entrada `tfinetr2_input:0[1,480,384,7]` float32, saída `tfinetr2/m_train[1,480,384,3]` (Cast final fp16→fp32; `PatchOutputFp16` devolve fp16). Sonda no ORT/CUDA com frames sintéticos: canais 0–2 = frame A, 3–5 = frame B, 6 = t; t=0 → A (MAE 0,0008), t=1 → B (MAE 0,0008), t=0,5 → intermediário (~blend).

**Validação (2026-12-26):**
- [x] `go vet` sem avisos novos (só os pré-existentes de `unsafe.Pointer` em `ort.go`); `go test` focado (model/jobs/interpolate/provider/dynamic) verde
- [x] `gopaz interpolate -model chronos-fast -factor 2 --provider cuda --device 0` em `Star.Trek.Voyager.S07E08.Nightingale.mkv` (630×480): frames 300–309 → 19 quadros (10,2 s; inferência 0,5 s; tile 384×480, 2 tiles, batch 1); frames 300–359 → 119 quadros (11,9 s; inferência 3,1 s; other 8,7 s — overhead fixo de ~9 s, igual em 10 e 60 quadros); FFV1 10-bit 4:4:4, 29,97 fps; rdt padrão substituiu 7 quadros duplicados
- [x] **Chronos Fast TensorRT** (mesmo clipe 300–359, 119 quadros): 1º run build do engine 52,9 s (cache `dist/trt/cache/tensorrt/chf-v3-fp16-480x384-ox_..._fp16_sm86.engine`, 141 MB); em cache sessão 1,9 s, warmup 0,1 s, **inferência 0,9 s** (vs 3,1 s CUDA), total 12,1 s (vs 12,0 s CUDA — o overhead fixo de ~11 s domina 60 q); PSNR TRT vs CUDA: avg **68,66 dB** (y 66,78, u 70,25, v 69,83, min 63,98). TRT interp roda 1 sessão/1 worker (limite atual); em escala o chf TRT é ~1,7× mais rápido (1496 inf: ~11 s vs ~19,5 s CUDA 2 workers)
- [x] **Pipeline Rhea+chf num passe só** (`interpolate --enhance rhea --width 1920 --height 1080`; `pipeline.go`: `combinedOutputSize` + `enhanceSink`; `RunInterpolate` com enhance: fps de saída = fps×factor (59,94) sem `-vf fps`, áudio em velocidade 1, encode do canvas com pad; 1º run com range 0–748 = 749 q fonte → **1497 quadros, 1920×1080 59,94 fps, yuv420p10le NVENC QP 17, 188,8 s (3:09)**; chf 11,1 s (6%), other 177,0 s (Rhea 2 tiles 384×480 + resize 1418×1080 + pad + encode); PSNR/qualidade não medida; sem range o container informa 801 quadros (fonte real 749) e o loop gera 104 quadros repetidos no fim (1601 q, 200,5 s) — bug pré-existente do total sem range
  - Meta Topaz Windows: 162,2 s (2:42) para 1498 q → ainda **+26,6 s (+16%)**; o chf TRT (11 s) e o overhead (~6 s) estão medidos; o Rhea TRT (level 1, 2 workers, 0,111 s/q = ~166 s) é o gargalo: o Windows faz ~99 ms/q; GPU a ~65% → a CPU por quadro (finishFrame serial: resize Lanczos 2520×1920→1418×1080 + keepColor + RGB24; blend) e o interp TRT com 1 worker restam como alavancas
- [x] **Otimização do pipeline (2026-12-26)** — CPU profile real (30 q, Total 19,8 s wall, 52,9 s CPU): `Extract` dos .tz (crc32 byte-a-byte, 1 thread) = **8,75 s de startup**; `finishFrame` (resize Lanczos 8,5 ms + LabToRGBInto 13,1 ms ≈ 20 ms/q serial no caminho crítico), `processFrame` CPU 18,5 ms/q, normalize 3,4 ms/q; encode NVENC isolado = 10,5 s para 1497 q (swscale 3,4 s) → não é gargalo. Alavancas aplicadas: (1) tabela CRC32 em `tz.go` (Extract ~0,3 s), (2) `finishFrame`+pad+WriteRGB numa goroutine `runFinisher` no `enhanceSink` (overlap com o próximo processFrame; o canvas de idx-2 espera 2 fins; `stop()` fecha no fim/erro). Testado e **revertido**: chf TRT com 2 sessões/2 workers (inferência 20,7 s vs 11,8 s com 1 sessão — contenção de 2 contextos TRT; total igual). **Arquivo inteiro (--start 0 --end 748, TRT, NVENC QP 17): 163,2 s wall (2:43), TIMING total 162,5 s (chf 11,8 s + other 150,7 s), 1497 q 1920×1080 59,94 fps, 1497 pacotes; framemd5 decodificado idêntico ao anterior (4ade9250…)** vs Windows 162,2 s (1498 q) → **+1,0 s (+0,6%)**. Gargalo agora: Rhea TRT ~100 ms/q; GPU util (clipe 59 q, inclui startup) média 42%, max 85%, VRAM 2,1 GiB; restam tile 672×576 (1 tile/frame), normalize serial (3,4 ms/q) e LabToRGB (13 ms/q no finisher a competir com os workers)
- [x] **Review do finisher + total sem --start/--end (2026-12-26)**: `stop()` idempotente (guard `stopped`) e chamado também no ramo `dec.Frames()==0` antes de `writer.Close()` (evita WriteRGB em canal fechado). Finisher revisto: canvas reutilizado só após 2 fins concluídos; slot do ring não é sobrescrito antes de o finisher de idx ter terminado (push(k+4) corre após process(k+2) esperar fin(k)); ordem FIFO; `finDone`/`stopped` só no goroutine principal. **Total**: `ProbeVideo` passa `-count_packets` e usa `nb_read_packets` quando `nb_frames` falta (antes o fallback usava o `format=duration` 26,74 s × 29,97 = 801 → 104 quadros repetidos no fim; corrige interp e upscale). Sem range: "Input ... 749 frames" → 1497 q (`nb_read_packets=1497`); pipeline completo 163,2 s, 1497 q 1920×1080 59,94 fps, framemd5 idêntico ao run `--start 0 --end 748` (4ade9250…); teste `TestProbeVideoFrameCount`
- [x] **ProbeVideo em 2 passos + tile 672×576 (2026-12-26)**: `-count_packets` medido num filme de 2h50 (mkv 5,7 GB, sem nb_frames): ffprobe 0,055 s sem / 4,22 s com count (310188 pacotes); ProbeVideo agora só conta quando falta `nb_frames` — 3,3 s nesse filme, 0,165 s no Star Trek (749 q); container com `nb_frames` (mp4) faz só a 1ª chamada (0,056 s). A tag DURATION do stream do mkv não serve (753 vs 749 reais no Star Trek). **Tile 672×576 no Rhea** (override temporário `GOPAZ_ENHANCE_TILE`, revertido): full 1497 q = **180,9 s** (engine 268 MB em cache) vs 163,2 s com 384×480 — pior, 1 tile deixa só 1 worker ativo; clipe 59 q: 13,6 s (384×480) vs 13,75 s (672×576). Mantém-se 384×480: 163,2 s vs 162,2 s do Windows (+1,0 s)
- [x] `gopaz interpolate` com `--enhance` (flags novas: `--enhance <model>`, `--width/--height` (fit+pad), `--kcolor`, `--scene-threshold`, `--auto`, parâmetros do enhance)
- [x] PSNR contra a referência TVAI (`_1_chf3_rhea1-windows.mkv`): 30,79 dB índice-a-índice; 43,61 dB alinhado (melhor quadro vizinho + correção do desvio de 1 px; ver investigação na rodada v0.3.5 acima); com `--recover-original-detail 20`: 43,68 dB com o mapa recalculado (Δ −0,004 dB vs baseline; ver rodada Recover Original Detail acima)
- [ ] Não testado: fatores 3/4/6/8/10/12/16 do chf, CPU, UI; pipeline com CUDA (Rhea CUDA ~0,66 s/q, não rodado)

### Rodada 2026-12-25 (script de release `packaging/release.sh`)
| Arquivo | Mudança |
|---|---|
| `packaging/release.sh` (novo) | Automatiza o processo da v0.3.4: lê a versão de `gopaz/main.go` (exige `vX.Y.Z`, o formato aceito pelo updater), confere árvore limpa, branch `main`, `origin/main` ancestral de HEAD, tag `vX.Y.Z` (local/remota) ausente ou em HEAD e token (`GH_TOKEN`/`GITHUB_TOKEN`; `GET /repos` valida acesso e `permissions.push`); roda `go test` (`CGO_ENABLED=0`; `node --check gopaz/web/app.js` se houver node), chama `packaging/build-appimage.sh` (ou reusa com `--skip-build`) e valida `AppImage -v` com `NO_COLOR=1` (fallback `APPIMAGE_EXTRACT_AND_RUN=1`); cria a tag leve `vX.Y.Z` em HEAD e envia `main` e a tag (askpass temporário com o token em `mktemp -d`, removido por trap; o token não vai para args nem disco); cria a release via API com `target_commitish=HEAD`, `draft:false`, `prerelease:false`, `make_latest:"true"`, título/notas padrão ou `--title`/`--notes`/`--notes-file`; envia `Gopaz-<versão>-x86_64.AppImage` pelo `upload_url` retornado; verifica via API `state=uploaded`, tamanho e `digest` `sha256:...` == sha256 local, e `/releases/latest` == versão; retomada reusa tag/release/asset já existentes e idênticos (falha com orientação se o asset existente divergir); opções `--skip-tests`, `--skip-build`, `--dry-run`; variáveis `RELEASE_REPO`, `GITHUB_API_URL`, `DIST`, `RELEASE_UPLOAD_TIMEOUT` |
| `README.md`, `README_CN.md` | Exemplo de `packaging/release.sh --notes-file notes.md` na seção de build |

**Validação (2026-12-25):**
- [x] `bash -n packaging/release.sh` OK; `--help`; `--bogus` e `--notes`+`--notes-file` rejeitados; `--dry-run` sem token imprime o plano e não cria tag local/remota; árvore suja, token ausente, token errado (401), token sem `push`, tag existente em outro commit → exit 1 com mensagem clara (sem mutação nos casos anteriores à tag)
- [x] Askpass extraído do script: `git credential fill` devolve `username=x-access-token` e o token como password
- [x] E2E em sandbox (clone local com remoto bare + API GitHub simulada em Python; AppImage v0.3.4 real, `--skip-build`, `go test` rodado no run 1): exit 0; `-v` conferido (achado e corrigido no teste: `-v` emite códigos ANSI; a checagem usa `NO_COLOR=1`); tag `v0.3.4` em HEAD no local e no remoto; POST da release com `tag_name`, `name`, `body` (notas de `--notes-file` relativo a outro cwd), `draft:false`, `prerelease:false`, `make_latest:"true"`, `target_commitish==HEAD`; upload de 182.020.600 bytes com `Content-Type: application/octet-stream` e sha256 do corpo recebido pelo mock igual ao do AppImage (`24718a43…1866c84`); resumo final com URL/sha; corpo padrão (sem `--notes`/`--title`) gera `Gopaz v0.3.4` com asset, sha256 e commit
- [x] Segunda execução no mesmo sandbox (`--skip-tests --skip-build`): exit 0, reusa tag e release, "already uploaded with matching size and digest; skipping upload"; mock registrou 1 POST de release e 1 upload no total
- [x] Digest divergente (mock devolve `sha256:000…`): exit 1 com "asset digest mismatch: GitHub reports '…', local file is '…'" (tag/push/release/upload já tinham sido feitos, como esperado)
- [~] Não testado contra o GitHub real: o script não publicou nada nesta rodada (v0.3.4 já estava publicada); o passo de build dentro do script não foi reexecutado (usou-se `--skip-build` com o AppImage v0.3.4 real; `build-appimage.sh` e o push autenticado por askpass são os mesmos validados na v0.3.4)

### Rodada 2026-12-25 (v0.3.4 — AV1 SVT-AV1 10-bit com busca de CRF por VMAF)
| Arquivo | Mudança |
|---|---|
| `encode.go` | encoder `av1-svt-10bit` (`libsvtav1`, `yuv420p10le`, mkv/webm/mp4, `AutoVMAF`, só CQ); `EncodeOptions.VMAFTarget/AV1Preset/AV1CRF`; `BuildArgs` adiciona `-preset 4/6/8` (padrão 8), `-crf` inteiro 1–63 (0 e negativos rejeitados: no libsvtav1 do ffmpeg, 0 = não definido → CRF padrão 35) e tags de cor bt709 |
| `av1search.go` (novo) | planeja até 3 amostras de ~5 s de saída dentro do range (span fonte dividido pelo fator na interpolação); renderiza amostras lossless FFV1 10-bit 4:2:0 do vídeo processado; codifica candidatos com o mesmo `BuildArgs` e mede VMAF com `libvmaf` embutido no ffmpeg (`vmaf_v0.6.1`, `vmaf_4k_v0.6.1` ≥ 4K, `n_threads`); média ponderada por frames; busca binária em CRF inteiro 1–63; alvo inatingível → avisa e usa CRF 1 (maior qualidade); pasta temp `.gopaz-av1-*` dentro da pasta de saída, apagada ao fim |
| `upscale.go`, `interpolate.go` | antes do encode final, com `av1-svt-10bit` + CQ, gera as amostras chamando o próprio pipeline (mesmo modelo/resolução/`--fps`, áudio none) via `av1SampleJob` e aplica o CRF encontrado |
| `main.go` | flags `--vmaf-target` (padrão 95) e `--av1-preset` (padrão 8) em `upscale`/`interpolate` e no help |
| `jobs.go`, `serve.go`, `config.go` | `jobRequest`/`AppState` ganham `vmafTarget`/`av1Preset` (padrões 95/8); validação de alvo 50–100 e preset 4/6/8; `buildJobArgs` repassa as flags; `/api/config` expõe `encoders[].autoVmaf` e `defaults.vmafTarget/av1Preset` |
| `web/index.html`, `web/app.js` | campos "VMAF target" e "AV1 preset" (8/6/4) no grupo Output, visíveis só com encoder autoVMAF + CQ; i18n EN/ZH; `buildRequest`/`buildSettings`/`applySettings` e dica de CLI |
| `encode_test.go`, `av1search_test.go` (novo), `jobs_test.go`, `config_test.go` | testes de `BuildArgs` SVT-AV1, janelas de amostra, busca binária (alvo exato, refinamento, topo 63, inatingível, curva plana, erros), orquestração com pesos/limpeza, validação no `resolveOutput`, flags do job e persistência |

**Validação (2026-12-25, host x86_64, RTX 3070 Ti, ffmpeg n9.1 do host — mesmo build empacotado no AppImage, com `libsvtav1` 4.3.0 e `libvmaf`):**
- [x] `CGO_ENABLED=0 go test -count=1 ./...` verde; `node --check gopaz/web/app.js` OK; `go vet` só com os avisos pré-existentes de `unsafe.Pointer` em `ort.go`
- [x] Auditoria (`freebuff-auditor`, 1x): apontou que `-crf` do libsvtav1 é inteiro 1–63 e que 0/≤0,5 viram o CRF padrão 35 (confirmado no ffmpeg do host: 0→35,00; 1→1,00; 42→42,00); corrigido: busca inteira 1–63 (sem grade 0,25 nem tolerância +0,05), `BuildArgs` exige inteiro 1–63, fallback em CRF 1 em vez de 0, `av1SampleJob` removeu a duplicação nos pipelines, guarda em `encoderById` no JS; testes e docs ajustados
- [x] Busca unitária: CRF 1 é encontrado quando só ele atinge o alvo; alvo inatingível devolve CRF 1; CRF 0/-1/64 rejeitados em `BuildArgs`
- [x] E2E Rhea/CUDA, clipe 320×240 30 fps 30 frames H.264+AAC, `--scale 2 --encoder av1-svt-10bit --vmaf-target 95 --av1-preset 8`: 1 amostra (frames 0–29), 6 avaliações inteiras → **CRF 42, VMAF 95,40**; saída AV1 Main `yuv420p10le` 640×480 + AAC, 30 frames, 1,044 s, 53.489 bytes; sem pasta `.gopaz-av1-*` restante
- [x] E2E alvo inatingível (`--vmaf-target 100 --av1-preset 8`): 6 avaliações (CRF 32→1, nenhuma ≥ 100), aviso "CRF 1 reaches VMAF 96.73, below target 100.00; using CRF 1"; saída 1.312.453 bytes (CRF 1 real; antes do fix, CRF 0 virava 35 e gerava 77.476 bytes)
- [x] E2E clipe longo 160×90 30 fps 480 frames 16 s H.264+AAC, `--scale 1 --av1-preset 6 --vmaf-target 95`: **3 amostras** (frames 5–154, 165–314, 325–474), 6 avaliações → **CRF 38, VMAF 95,28**; saída AV1 10-bit 160×90 480 frames 16,045 s + AAC, 350.889 bytes; 2m32s
- [x] Job pela API (`POST /api/jobs`, preset 4, alvo 96): `--vmaf-target 96 --av1-preset 4` no comando, log "AV1 VMAF target 96.0, preset 4", 6 avaliações → **CRF 42, VMAF 96,07**, saída AV1 10-bit 640×480 + AAC, 44.732 bytes, `done`
- [x] `/api/config`: `av1-svt-10bit` com `autoVmaf: true`, `hasCqp: false`, `rateControl: false`, extensões mkv/webm/mp4; `defaults.vmafTarget/av1Preset` = 95/8; `POST /api/settings` persiste 96.5/4 no `config.json`
- [x] Validação: `--vmaf-target 120` → "VMAF target must be between 50 and 100, got 120" (exit 1); `--av1-preset 5` → "AV1 preset must be 4, 6 or 8, got 5" (exit 1)
- [~] `interpolate` com AV1: janelas e integração cobertas por testes unitários; E2E não rodado (Apollo/Aion sem pesos neste host)
- [~] UI: HTML/JS conferidos por `node --check`, `/api/config` e job pela API; a janela nativa não foi aberta nesta rodada
- [x] AppImage v0.3.4 (`dist/Gopaz-v0.3.4-x86_64.AppImage`, 182.020.600 bytes, sha256 `24718a43b792abc3fd3631172be8e8bee206b6d50613c48cca4222e6a1866c84`): `-v` → `gopaz v0.3.4`, help com `--vmaf-target`/`--av1-preset`; ffmpeg embutido tem `libvmaf` e `libsvtav1`; E2E no AppDir extraído sem `--ffmpeg` (alvo 95/preset 8): CRF 42, VMAF 95,40, AV1 10-bit 640×480 + AAC, 53.489 bytes
- [x] Release `v0.3.4` publicada em `brodrigos/rhea-linux` (`https://github.com/brodrigos/rhea-linux/releases/tag/v0.3.4`, id 497689813, latest) com asset `Gopaz-v0.3.4-x86_64.AppImage` (182.020.600 bytes, digest `sha256:24718a43…1866c84`); commit `f78ae6c` e tag `v0.3.4` enviados ao `origin`
- [x] Instalado em `~/Applications/Gopaz`: `Gopaz.AppImage` trocado pelo v0.3.4 (sha256 `24718a43…1866c84`, 0755) via cópia + `mv` atômico; v0.3.3 preservado em `Gopaz.AppImage.v0.3.3` (sha256 `aaf8fe77…e2f8`); launcher e desktop entry mantidos, `gopaz -v` → `v0.3.4`
- [x] CLI pela versão instalada (launcher, sem `--ffmpeg`): Rhea/CUDA, clipe 320×240 30 fps 30 frames H.264+AAC → busca CRF 42 (VMAF 95,40), saída AV1 10-bit 640×480 + AAC, 1,044 s, 53.489 bytes
- [x] Servidor headless da versão instalada: `/api/config` → `version: v0.3.4`, `av1-svt-10bit` com `autoVmaf: true`, `defaults.vmafTarget/av1Preset` 95/8, providers cpu/cuda; HTML com `#vmafInput`, `#av1PresetSelect` e `data-i18n="settings.vmafTarget"`; `POST /api/update/check` → `state: up-to-date`, `current`/`latest: v0.3.4`; job pela API (preset 6, alvo 96) → CRF 41, VMAF 96,14, AV1 10-bit + AAC, `done`. A janela nativa não foi aberta nesta rodada.

### Rodada 2026-12-25 (v0.3.3 — pipeline de enhance: buffers reaproveitados, keepColor fundido e --fps)
| Arquivo | Mudança |
|---|---|
| `enhance_state.go` (novo) | `enhancePipeline` por job: 2 canvases nativos alternados (o anterior fica intacto como `hr_prev`), scratch por worker (`tileScratch`: buffers fp16/fp32/dims reutilizados), `rgbBufferPool` (writer devolve o buffer), `finishFrame` com resize em frame reaproveitado + `LabToRGBInto` (keepColor e RGB24 numa passada, sem clonar o frame 8K), `blendTileOutput` direto da view fp16/fp32 (`addWeightedTileF16/F32`) |
| `runner.go` | `prepareEnhanceTile` extrai tiles direto para fp16 (`fillTileF16`), params/scalar em buffers reutilizáveis e `hr_prev` no scratch; `execEnhanceTile` usa `NewTensorRef` (entradas sem cópia para o ORT); `ProcessTile` reescrito sobre as mesmas funções; removidos `frameTensor`/`runEnhance`/`paramTensor`/`scalarTensor`/`tensorToFrameTyped` |
| `frame.go`, `f16.go`, `color.go`, `resize.go`, `enhance_plan.go`, `stream.go` | `FromRGB24Into`/`ToRGB24Into`/`ExtractTileInto`/`fillTileF16`/`zeroFrame`; `f32SliceToF16Into`; `labTransferParams` + `LabToRGBInto`; `resampler` (taps + tmp em cache, `resizeInto`); `addWeightedTileF16`; leitor com pool de frames (`startFrameReaderPooled`/`Release`, `so+1` frames para não travar o leitor) |
| `upscale.go` | usa o pipeline, o leitor pooled e `WriteRGB`; remove `processFrame` antiga |
| `encode.go`, `jobs.go`, `main.go`, `interpolate.go`, `config.go` | `--fps <N>` (1–240, 0 = taxa da fonte): `BuildArgs` adiciona `-vf fps=N` (não `-r`, que duplica frames no downscale); `buildJobArgs` repassa `--fps`; `AppState.FPS`; relatório de frames/duração ajustado |
| `web/index.html`, `web/app.js` | campo "Frame rate" no grupo Output, i18n EN/ZH, `buildRequest`/`buildSettings`/`applySettings` e dica de CLI |
| `enhance_bench_test.go`, `enhance_state_test.go` (novos), `encode_test.go`, `jobs_test.go` | benchmark permanente do glue 4x/1x/4x sem keepColor; testes de equivalência bit a bit (prepare, blend, pipeline completo f16/f32 × keepColor × resize, 2 frames); testes de `--fps` |

**Benchmark do glue de enhance** (`go test -run '^$' -bench BenchmarkEnhanceGlue -benchtime 3x -benchmem`, Ryzen 9 3900X, 1920×1080 Rhea, 6 tiles 672×576 → 7680×4320, 2 workers, executora fake sem ORT):

| Caso | Antes (3x) | Depois (3x) | Depois em regime (20x/40x) |
|---|---|---|---|
| 4x + keepColor | 533 ms, 2,136 GB, 3520 allocs | 301 ms, 328 MB, 1933 allocs | 296 ms, ~0,15 MB/frame |
| 1x + keepColor | 320 ms, 1,770 GB | 184 ms, 339 MB | 177 ms (20x) |
| 4x sem keepColor | 277 ms, 1,738 GB | 146 ms, 328 MB | 138 ms (20x) |

Os 328 MB/op em 3x (e 24,8 MB/op em 40x) são a alocação única do 1º frame (2 canvases 8K ~796 MB, 1 buffer RGB24 ~100 MB, scratch fp16 ~89 MB); em regime o pipeline não aloca por frame. A medição anterior no binário real dava ~2,4 GB/frame porque incluía as cópias de entrada no ORT (~264 MB/frame), também eliminadas com `NewTensorRef`.

**AppImage v0.3.3** (`dist/Gopaz-v0.3.3-x86_64.AppImage`, 181.864.952 bytes, 174 MiB, sha256 `aaf8fe77b7881db5bdb3e8729aa1d48755b5e01b635de69c381ad633f333e2f8`).

**Validação (2026-12-25):**
- [x] `CGO_ENABLED=0 go test -count=1 ./...` verde (rodado em `gopaz/`); `node --check gopaz/web/app.js` OK; `go vet` sem avisos novos (só os pré-existentes de `unsafe.Pointer` em `ort.go`); AppImage (`-tags desktop`) gerado com exit 0
- [x] AppImage v0.3.3: `-v` → `gopaz v0.3.3`; `upscale -h` lista `--fps <N>`
- [x] E2E Rhea CPU (clipe 320×240, 4 frames, FFV1 10-bit 4:4:4): framemd5 idêntico ao binário v0.3.2 em 4x+keepColor, 1x+keepColor e 4x sem keepColor (bit-exato)
- [x] `--fps` no clipe (4 frames, 30 fps, 0,133 s): 60 → 8 frames/60 fps; 90 → 12/90; 120 → 16/120; 15 → 2/15; duração ~0,133–0,134 s; `--fps 300` rejeitado ("output frame rate must be between 1 and 240")
- [x] `go test -race` no pipeline (inclui `TestEnhancePipelineMultiWorker`, 2 workers em tiles sem sobreposição, comparado ao resultado de 1 worker) e no benchmark 4x: sem data races (o `tileScratch` de cada worker é criado antes de iniciar as goroutines)
- [x] AppImage v0.3.3 instalado em `~/Applications/Gopaz`: servidor headless com `/api/config` `version: v0.3.3` (providers cpu/cuda) e checagem do updater (`POST /api/update/check`) → `state: up-to-date`, `current`/`latest: v0.3.3`; HTML com `#fpsInput` e `app.js` com handlers e `--fps` na dica; job pela API com `fps: 60` → 8 frames/60 fps (640×480, 11,0 s); CLI com `--fps 60` → 8 frames/60 fps
- [x] `--fps` com áudio (AppImage v0.3.3 instalado, Rhea/CUDA, `h264-main-sw`; clipe 320×240, 5,000 s, 150 frames, 30 fps, H.264 + AAC 48 kHz estéreo; saídas MKV e MP4): áudio copiado bit a bit (MD5 `d31aaa53…` igual à fonte; 5,000 s decodificados; tom 440 Hz mantido) em `--fps 15`, `24` e `60`; vídeo com 75, 120 e 300 frames em 15, 24 e 60 fps; MP4 `--fps 60` com 5,000 s em vídeo e áudio; MKV com 5,034 s no container (fim do pacote AAC, igual à base sem `--fps`); frames do `--fps 60` correspondem aos da base (PSNR médio 43,2 dB)
- [x] `interpolate --fps` (Apollo/CUDA, `--factor 2 --sensitivity 0`; modelo ox `apo-v8-fp16-256x352-ox.tz` baixado de `https://veai-models.topazlabs.com/apo-v8-fp16-256x352-ox.tz` para `/tmp/gopaz-interp-models` e preparado): base 299 frames/30 fps; `--fps 30` → 299/30; `--fps 60` → 598/60; `--fps 24` → 239/24; container 10,003 s (MKV, tag de áudio) igual à base e vídeo 9,966–9,967 s (9,959 s em `--fps 24`); áudio AAC ≈2× (atempo 0.5, tom mantido; 9,981 s decodificados = 1,996×) com MD5 idêntico em todas as variantes (com e sem `--fps`); bipes em 1,0 s e 2,5 s aparecem em 2,0 s e 5,0 s; MP4 `--fps 60`: 598 frames, vídeo 9,967 s, áudio 9,981 s
- [ ] Não testado: janela nativa com o campo Frame rate (só o servidor headless foi testado)

### Rodada 2026-12-25 (v0.3.2 — preview em 2/10/20/30 s e correção do flicker)
| Arquivo | Mudança |
|---|---|
| `config.go` | `AppState.PreviewDuration` (`state.previewDuration`); `saveAppState` sincroniza com o `previewDuration` de topo |
| `jobs.go` | `jobRequest.PreviewDuration`; `previewSeconds(req)` usa o valor do request, senão o config, senão 2 s |
| `desktop_gtk_linux.go` | `WebKitWebView` criada com `WebKitWebsitePolicies` `autoplay=WEBKIT_AUTOPLAY_ALLOW` — o WebKitGTK 2.54 rejeitava/pausava `videoOriginal.play()` após o preview (`NotAllowedError`), deixando o original parado e sendo reposicionado por seek (flicker) |
| `web/index.html`, `web/app.js`, `web/style.css` | Seletor "Preview length" (2s/10s/20s/30s) na taskbar, persistido em `state.previewDuration`; `buildRequest`/`buildSettings`/`applySettings`; player usa `playSafe`, `resetFrameTime` após seeks, `pausePlayback` quando o autoplay é bloqueado (não deixa vídeo pausado sendo sincronizado), limiar de seek do slave ≥0,2 s e frame step pela taxa real do vídeo (rVFC do WebKitGTK variava o step e causava seeks repetidos) |
| `config_test.go`, `jobs_test.go` | Testes de persistência do `previewDuration` e de `previewSeconds` (request > config > 2 s) |
| `README.md`, `README_CN.md`, `ARCHITECTURE.md` | Documentação do seletor de duração do preview |
| `main.go`, `packaging/build-appimage.sh`, `README.md`, `README_CN.md` | Versão `v0.3.2` e nome do AppImage |

**AppImage v0.3.2** (`dist/Gopaz-v0.3.2-x86_64.AppImage`, 181.860.856 bytes, 174 MiB, sha256 `f19e1e678f931818d878f22c6d4bafae1878f72a9777ab58fbb99fac475cfb4a`).

**Validação v0.3.2 (2026-12-25):**
- [x] `CGO_ENABLED=0 go test -count=1 ./...` verde; `node --check gopaz/web/app.js` OK; AppImage (`-tags desktop`) gerado com exit 0
- [x] WebKitGTK real (janela 1400x900 sob Xvfb): fluxo real do botão Preview (clipe de teste 2 s/50 frames, job concluído em 10,4 s) — original e processado tocam juntos em divider; o loop alinha os dois com um seek cada; a troca para Original mantém o original tocando (sem `play-err`); seeks só no alinhamento inicial, loop e troca de modo
- [x] Seletor da UI: opções 2/10/20/30; config antigo sem `state.previewDuration` carrega em 2 s; escolha de 10 s persiste em `state.previewDuration` e no `previewDuration` de topo
- [x] Backend/servidor: preview pedido com 20 s → 20,000 s (500 frames); pedido sem duração usando config 10 s → 10,000 s (250 frames, `5.00s-15.00s`); pedido de 30 s perto do fim → limitado a `2.00s-32.00s` (30,000 s, 750 frames)
- [x] AppImage v0.3.2: `-v` → `gopaz v0.3.2`; binário linka `webkit_website_policies_new_with_policies`; servidor headless com `/api/config` `version: v0.3.2`, HTML com seletor 2/10/20/30, `app.js` com `playSafe`/`resetFrameTime`/`compareMode`; preview real de 10 s pelo AppImage (`previewStart=5`) → `5.00s-15.00s`, 10,000 s, 250 frames (CUDA/Rhea 2x)
- [ ] Não testado: janela nativa do AppImage v0.3.2 sob Xvfb (Xvfb não está instalado no host; a janela desktop foi testada com o build desktop e o WebKitGTK 2.54.5 do host, mesma versão empacotada)

### Rodada 2026-12-25 (v0.3.1 — desempenho, preview e GridSample na GPU)
| Arquivo | Mudança |
|---|---|
| `video.go` | `VideoInfo.StartTime` (stream `start_time` do ffprobe), `VideoInfo.VFR` (aviso quando `avg_frame_rate` difere de `r_frame_rate` em >1%) e `DecoderOptions`; `NewVideoDecoder` usa `-ss` antes de `-i` (com `start_time`) e `-frames:v` para ranges em CFR, caindo no `select` antigo para VFR ou fps desconhecido; 60 frames do preview decodificam em ~0,37 s |
| `onnxpatch.go` | **Novo** `PatchGridSampleFp32`: insere Cast fp16→fp32 nas entradas e fp32→fp16 na saída (só quando o provedor é CUDA/TensorRT, modo bilinear, padding zeros/border) para o `GridSample` do Rhea sair da CPU |
| `runner.go` | Aplica o patch GridSample só em enhance com provedor CUDA; usa `autoWorkerCount` (2 workers automáticos para enhance quando há ≥6 GB livres de VRAM; 12 GB para os outros provedores) e avisa no log quando a VRAM livre limita a 1 worker |
| `provider.go` | `autoWorkersNeedFreeGB` e `autoWorkerCount` isolados para teste |
| `f16.go`, `frame.go`, `enhance_plan.go` | `f32SliceToF16`, `tensorToFrameTyped` (fp16→f32), `ExtractTile` (fast path com `copy` + índices clamp pré-computados) e `addWeightedTile` (linhas em paralelo) paralelizados |
| `main.go`, `packaging/build-appimage.sh`, `README.md`, `README_CN.md` | Versão `v0.3.1` e nome do AppImage |
| `video_test.go`, `frame_test.go`, `provider_test.go`, `onnxpatch_test.go` | Testes permanentes de seek de range, `ExtractTile`/`addWeightedTile` contra referência escalar, política de workers e patch GridSample (idempotência, tipos e filtros) |

**AppImage v0.3.1** (`dist/Gopaz-v0.3.1-x86_64.AppImage`, 181.860.856 bytes, 174 MiB, sha256 `56a6ea1fe93251887efaf48dc1c16b2d188ec8512d231a3ce64de7b89fa0fa08`).

**Validação v0.3.1 (2026-12-25):**
- [x] `CGO_ENABLED=0 go test -count=1 ./...` verde (inclui os novos testes); build da AppImage (`-tags desktop`) OK
- [x] Seek do decoder no filme real (Gremlins, `start_time=0.1`, frames 52128–52132): 5 frames idênticos byte a byte ao decode antigo por `select`; 60 frames do preview (52130–52189) decodificam em 0,37 s
- [x] GridSample CPU vs CUDA: diferença máxima 2,95e-6; patch aplicado e idempotente no `rhea-v1-fgnet-fp16-576x384-4x-ox.onnx`; PSNR da saída final do clipe de 4 frames vs baseline = 54,6 dB (diferença de arredondamento, não bit-idêntica)
- [x] Benchmark do clipe de 4 frames 1998x1080 (Rhea 1x, mesmos parâmetros do preview, com o jogo `dirttown.exe` usando ~3 GB de VRAM e ~60% da GPU): baseline 37,1 s → 33,8 s → 32,2 s (~13% mais rápido); log avisou `Only 4.0 GB VRAM free ... using 1 worker`. O ganho de 2 workers (~22% medido em rodada anterior) não foi remedido porque não havia 6 GB livres
- [x] AppImage v0.3.1: `-v` → `gopaz v0.3.1`; upscale de range 1–2 e 2–3 com Rhea/CUDA (320x240) → 2 frames, exit 0
- [ ] Não testado: preview de 60 frames ponta a ponta pela janela (inferência completa ainda leva minutos); 2 workers automáticos em condição real de ≥6 GB livres

### Rodada 2026-12-24 (v0.3.0 — atualização automática no AppImage)
| Arquivo | Mudança |
|---|---|
| `update.go` | **Novo**: updater embutido — consulta `GET /repos/brodrigos/rhea-linux/releases?per_page=30` (sem token; timeout 20 s; `GOPAZ_UPDATE_API` para testes), seleciona release publicado (não draft/pre-release) com tag `vX.Y.Z` e asset `*x86_64.AppImage`; baixa em background com progresso, valida tamanho, magic ELF e digest (presente mas inválido/não-sha256 → rejeita), timeout ocioso de 60 s e teto de 1 GiB sem tamanho informado, descarta `.part` com mais de 24 h, grava em `.gopaz-update-*.part` no mesmo diretório e troca com `os.Rename` atômico (`chmod 0755`); estados `idle/checking/up-to-date/available/downloading/installing/ready/restarting/error`; alvo = `GOPAZ_APPIMAGE` (nunca o `APPIMAGE` herdado), arquivo regular em diretório gravável; auto-check ~0,9 s após subir o servidor e a cada 30 min, auto-instalando; `POST /api/update/restart` marca `restarting` sob lock, inicia o AppImage novo destacado (`Setsid`, preservando `os.Args[1:]`; sleep de 1 s via `sh` no modo headless para liberar a porta) e encerra o atual; `GOPAZ_UPDATE_DISABLE=1` desliga o check automático |
| `update_restart_linux.go` / `update_restart_other.go` | **Novos**: `detachProcess` (`Setsid` no Linux) |
| `serve.go` | Rotas `/api/update`, `/api/update/check`, `/api/update/install`, `/api/update/restart`; `startAutoUpdate()` no `cmdServe` (só roda com alvo AppImage válido); hook de saída para restart (`closeDesktopWindow` no desktop; shutdown do servidor no headless) |
| `packaging/AppRun` | Exporta `GOPAZ_APPIMAGE="$APPIMAGE"` somente quando `APPDIR == HERE` e o arquivo existe; senão faz `unset GOPAZ_APPIMAGE` (ignora `APPIMAGE`/`APPDIR` herdados de outro AppImage, ex.: Freebuff) |
| `desktop_gtk_linux.go` | `gopaz_close_window` (`g_idle_add` → destroy/quit) e `closeDesktopWindow()` para fechar a janela ao reiniciar |
| `desktop_stub.go` | `closeDesktopWindow()` no-op |
| `main.go` | `version = "v0.3.0"` |
| `web/index.html`, `web/app.js`, `web/style.css` | Versão no topo vira botão de checar atualização; botão `#updateButton` no topbar com estados (Update/Updating %/Installing/Restart to update/Retry/vX available), polling `/api/update` a cada 2,5 s, toasts, i18n EN/ZH; reiniciar chama `/api/update/restart` e restaura o botão com toast se o servidor continuar vivo após erro |
| `update_test.go` | **Novo**: testes de `parseVersion`, seleção de release/asset, fluxo check+download+verify+replace atômico, up-to-date, digest (errado/malformado/unsupported)/tamanho/ELF inválidos, sem alvo, `APPIMAGE` herdado ignorado, restart e handlers |
| `packaging/build-appimage.sh` | fallback de versão `v0.3.0` |
| `README.md`, `README_CN.md` | Seção de atualização automática, requisitos/limitações, variáveis `GOPAZ_UPDATE_DISABLE`/`GOPAZ_UPDATE_API`, nomes v0.3.0 |

**AppImage v0.3.0** (`dist/Gopaz-v0.3.0-x86_64.AppImage`, 174 MiB, sha256 `c75e7075270380dffa85d697c4de8685fc8e20a4316ca7c8c8d278ed155d7b78`).

**Validação v0.3.0 (2026-12-24) — pós-auditoria:**
- [x] `go test -race ./...` verde (inclui `update_test.go`); `CGO_ENABLED=1 go test -tags desktop -run 'TestUpdate|TestParseVersion'` verde; `CGO_ENABLED=1 go build -tags desktop` OK; `node --check gopaz/web/app.js`, `sh -n packaging/AppRun`, `bash -n packaging/build-appimage.sh` OK
- [x] Regressão do bug crítico da auditoria: binário puro com `APPIMAGE=/tmp/victim.AppImage` herdado (sem `GOPAZ_APPIMAGE`) → auto-check não roda (`state: idle`), check manual → `available: true, canSelfUpdate: false`, vítima intacta
- [x] Auto-update E2E com API GitHub mock local: AppImage v0.3.0 copiado para `/tmp`, sem chamada manual, baixou asset ELF com digest SHA-256, substituiu o próprio AppImage atomicamente (`chmod 755`), `/api/update` → `state: ready`, `restartRequired: true`, `progress: 100`; `POST /api/update/restart` encerrou o processo antigo e o alvo novo recebeu exatamente os args originais (`serve --no-open --port 18999`)
- [x] AppImage real de 174 MiB (mock servindo o próprio v0.3.0): auto-update substituiu atomicamente (novo inode, sha256 preservado, 181.848.568 bytes); restart reabriu o servidor na mesma porta com nova PID (`v0.3.0`)
- [x] GUI AppImage sob Xvfb com API mock: topbar mostra `v0.3.0`, botão `Restart to update` e toast `Gopaz v99.0.0 installed. Restart to apply.`; clique real no botão (xdotool) fechou a janela/processo antigo e iniciou o alvo novo sem args
- [x] `POST /api/update/check` contra a API real do GitHub (release atual v0.2.0 < v0.3.0): `state: up-to-date`, `available: false`
- [ ] Não testado: download real de 174 MiB pela rede do GitHub (E2E usou API mock local); espera de 30 min do check periódico; falha de rede/limite de taxa no meio do download; instalação automática fora do AppImage (só mostra `vX available`)

### Rodada 2026-12-24 (v0.2.0 — escala 1x/2x/4x, resolução, desktop nativo e AppImage)
| Arquivo | Mudança |
|---|---|
| `model.go` | `Scales []int{1,2,4}`, `NativeScale: 4` para Rhea/Rhea XL; `NativeScaleFor` (default = maior scale) |
| `outputsize.go` | **Novo**: `resolveOutputSize` (auto pelo scale/aspecto; um lado deriva o outro; exige pares) e `evenRound` |
| `resize.go` | **Novo**: Lanczos-3 (`buildResampleTaps`, `lanczos3`, `Frame.ResizeLanczos`, clamp [0,1]) |
| `upscale.go` | `UpscaleJob.Width/Height`; saída via `resolveOutputSize`; resize + keepColor; `ResetTemporal` em nativeW/H; `probeEnhance` usa `NativeScale()` |
| `runner.go` | `nativeScale` usado em tiles, `TZPath`, autoGB de VRAM e `enhancePlan`; `Runner.NativeScale()` |
| `jobs.go` | `Width/Height` em `jobRequest` (validação par/não-negativo), `planJob`/`planPreview`, flags `--width/--height` em `buildJobArgs` |
| `main.go` | `version = "v0.2.0"`; flags `--width/--height`; help de `--scale/--width/--height` |
| `web/app.js` | i18n EN/ZH de resolução; campos Width/Height; `resolutionGroup()` em `renderModelSettings`; `state.settings.width/height`; buildRequest/buildSettings/applySettings/renderCliHint |
| `desktop_gtk_linux.go` | **Novo** (build tag `linux && desktop && cgo`): janela GTK3 + WebKit2GTK 4.1, título Gopaz, ícone, Ctrl+Q/W, F11, file picker GTK (`pickVideoFile`/`pickOutputFolder` via `g_idle_add`); `desktopWindowActive` faz o picker retornar erro imediato sem janela (`serve --no-open`) em vez de travar |
| `desktop_stub.go` / `picker_other.go` | Stub sem cgo/desktop; build normal continua Go puro (web UI) |
| `serve.go` | `cmdServe` usa `desktopUIAvailable()`/`showDesktopWindow(localURL)` e encerra o servidor ao fechar a janela |
| `ortinit.go` | `GOPAZ_RUNTIME_DIR` (root externo com layout `NVIDIA/...`) em `ortDllCandidates`/`providerPaths`/`hasTensorRTRuntime`; CUDA/TensorRT só disponíveis com `libonnxruntime_providers_cuda.so` ao lado do ORT; DML/OpenVINO não pegam mais o ORT CPU genérico de `ort-dll/` |
| `packaging/AppRun` | `HERE` resolvido pelo próprio script (ignora `APPDIR` herdado de outro AppImage); cria `/tmp/.gopaz-webkit-4.1` → `$HERE/usr/lib/webkit2gtk-4.1` (valida que o symlink aponta para o bundle antes de iniciar); detecta runtime CUDA externo (`$HERE/usr/lib/gopaz/runtime`, `$PWD/runtime`, `~/.local/share/Gopaz/runtime`, `~/Applications/Gopaz/runtime`, `GOPAZ_RUNTIME_DIR`) e exporta `GOPAZ_RUNTIME_DIR` + `LD_LIBRARY_PATH`; sem runtime usa o ORT CPU bundled em `usr/bin/ort-dll`; config em `~/.config/gopaz`, cache em `~/.cache/gopaz`, modelos em `~/.local/share/Gopaz/models`/`~/Applications/Gopaz/models`/`$PWD/models`; `GOPAZ_ICON`; nunca abre browser |
| `packaging/build-appimage.sh` | Build do binário `-tags desktop`, copia ffmpeg/ffprobe do host + ORT CPU, WebKit helpers/GStreamer/schemas/ícones, `collect-libs.py`, patcheia em `libwebkit2gtk` o caminho fixo `/usr/lib/webkit2gtk-4.1` → `/tmp/.gopaz-webkit-4.1` (mesmo tamanho, padding NUL), appimagetool → `dist/Gopaz-v0.2.0-x86_64.AppImage` |
| `packaging/collect-libs.py` | **Novo**: coleta closure de libs (exclui libc/GL/driver/etc.), cria symlinks SONAME |
| `packaging/gopaz.desktop`, `packaging/gopaz.png` | Desktop entry e ícone 256x256 |
| `resize_test.go`, `model_test.go`, `provider_test.go` | Testes de Lanczos/tamanho de saída, escalas Rhea 1/2/4, `GOPAZ_RUNTIME_DIR`/providers CUDA vs CPU |

**AppImage** (`dist/Gopaz-v0.2.0-x86_64.AppImage`, 174 MiB, sha256 `cc89d1ee1d60fccd79af3fd9258fb8e3c1536fe8f6426841d8c5427d6bd677a0`): inclui GTK3/WebKit2GTK 4.1 (libs + helpers `WebKitWebProcess`/`WebKitNetworkProcess`, caminho patcheado para `/tmp/.gopaz-webkit-4.1` → bundle), GStreamer + plugins, ícones/schemas, ffmpeg do host (libs iguais às do GStreamer; o build BtbN master tem os mesmos SONAMEs `libavcodec.so.63`/`libavfilter.so.12` com ABI diferente e quebrava os dois — descartado), ORT CPU 1.32. Sem modelos (licença Topaz) e sem runtime CUDA (~13 GB). **Requisitos do host**: glibc ≥ 2.44 e desktop X11/Wayland com libs base (glibc, libstdc++, X11/Wayland, GL, fontconfig ficam no host). Build no Arch/glibc 2.44.

**Validação v0.2.0 (2026-12-24):**
- [x] `go test ./...` verde; `go build` puro e `CGO_ENABLED=1 go build -tags desktop` OK; `node --check gopaz/web/app.js` OK
- [x] CLI CUDA (build com desktop): Rhea `-scale 1` → 320x240, `-scale 2` → 640x480, `-scale 4` → 1280x960, `-scale 1 --width 1280 --height 720` → 1280x720; 6 frames cada, EXIT 0
- [x] GUI nativa sob Xvfb (build `-tags desktop`): UI completa, Rhea com 1x/2x/4x e campos Width/Height, vídeo original no preview
- [x] AppImage CLI CUDA (runtime externo auto-detectado em `~/Applications/Gopaz/runtime` e modelos em `~/Applications/Gopaz/models`): Rhea `-scale 1`, 6 frames, 320x240, EXIT 0
- [x] AppImage GUI (runtime externo): janela nativa renderiza a UI, preview GStreamer OK, `/api/config` → providers `['cpu','cuda']`, models `rhea`/`rhea-xl` com escalas `[1,2,4]`
- [x] AppImage sem runtime externo (`HOME` vazio): `/api/config` → providers `['cpu']`; GUI renderiza; CLI CPU `-scale 1` → 2 frames 320x240, EXIT 0 (ORT CPU bundled + ffmpeg bundled)
- [x] AppImage Rhea XL CUDA `-scale 2 -width 800`: 800x600, 2 frames, EXIT 0
- [x] AppImage extraído sob `bwrap` com `/usr/lib/webkit2gtk-4.1` e `/usr/lib/glycin-loaders` escondidos (tmpfs): janela renderiza, `/api/config` OK, helpers `WebKitWebProcess`/`WebKitNetworkProcess` rodam de `/tmp/.gopaz-webkit-4.1/...` (bundle)
- [x] `serve --no-open` no build desktop/AppImage: `POST /api/pick/file` retorna erro JSON em <1 s (sem travar o handler)
- [ ] Não testado: outra distro/glibc < 2.44 (AppImage exige glibc ≥ 2.44), Rhea XL 1x/2x visual vs TVAI, TensorRT/DML/OpenVINO no AppImage; job real Start/Preview pela janela (só CLI + pickers)

### Rodada 2026-12-24 (encoder/frame-range)
| Arquivo | Mudança |
|---|---|
| `ffmpegopts.go` | **Novo**: sonda por binário ffmpeg — grafia `-spatial_aq` vs `-spatial-aq` (via `-h encoder=X`) e `-fps_mode passthrough` vs `-vsync 0`; caches em memória |
| `encode.go` | `EncodeOptions.Ffmpeg`; `BuildArgs` troca a grafia de `-spatial_aq` conforme o probe; helpers `nvencEncoderID`/`replaceArg` |
| `video.go` | `NewVideoDecoder` usa `ffmpegFPSArgs(ffmpeg)` em vez de `-vsync 0` fixo |
| `upscale.go`/`interpolate.go` | Passam `job.Ffmpeg` para `job.Encode` antes de `BuildArgs` |

Validação: `go build` + `go test ./...` verdes; NVENC default → HEVC Main OK; `--start 2 --end 5` → 4 frames OK; Rhea XL CPU 320x240→1280x960 8f ~23 s, PSNR 28.4 dB vs lanczos (params 50) — plausível.

### Rodadas anteriores

| Arquivo | Mudança (rodadas anteriores) |
|---|---|
| `model.go` | Registro `rhea` + `rhea-xl` (Scales [4], Temporal 3, CenterIdx 1, KeepColor, AutoFile prap-v3, FilePrefix `rhea-v1-fgnet`/`rxl-v1-fgnet`); `rheaParams()`; `ModelKeys()` + rhea, rhea-xl |
| `runner.go` | `runEnhance`: branch `HasInput("lr_next")`; `paramVec` tamanho = `len(m.Params)`; `autoParams` clamp por `p.Min/p.Max` |
| `main.go` | Help: rhea/rhea-xl na lista de enhancement |
| `model_test.go` | Contador de modelos 7 → 9 |
| `web/app.js` | i18n: `model.note.rhea/rheaxl` + tooltips (EN/ZH) — UI/CLI são registry-driven, sem outra mudança |
| `ort-dll/` | Cópia da lib ORT CPU p/ testes |

## Validação
- [x] `go build` + `go test ./...` verdes (revalidado 2026-12-24: `ok gopaz 0.057s`)
- [x] `gopaz prepare` extrai `.tz` (zip) → `.onnx` — entrada `rhea-v1-fgnet-fp16-<tile>.onnx` dentro do `.tz`
- [x] Smoke test ORT (`TestLinuxORT`, add.onnx opset 13, usa `GOPAZ_ORT_SO`): **PASS** (purego → libonnxruntime 1.32)
- [x] Inferência Rhea CPU: 320x240→1280x960, 8 frames, tile 352x256, ~18 s (FFV1) / ~21 s (h264) — usa o EP CPU da lib em `runtime/NVIDIA/CUDA` via auto-descoberta
- [x] Modo `-auto` (prap): OK (CPU e CUDA)
- [x] Rhea + Rhea XL: 9+9 tiles ox baixados e extraídos; ambos listados em `gopaz models`
- [x] **Rhea em CUDA** (2026-12-24, 320x240→1280x960, 8 frames, tile 352x256, `-vram 4`, EXIT 0):
  - params 50 (denoise/detail/dehalo/sharpen/fix-compression; deblur 0), FFV1 10-bit 4:4:4: **4 s** (CPU: 18 s)
  - defaults (sem params), h264-main-sw: **3 s**
  - `-auto` (prap): **4 s**; PSNR auto vs manual 44,5 dB (difere como esperado)
  - **PSNR CPU vs CUDA (FFV1 lossless)**: manual **68,2 dB** médio (y 68,2; min 67,7; max 68,5); auto **67,1 dB** (min 66,6). CUDA ≈ CPU (só arredondamento fp16).
- [x] **Rhea XL em CUDA** (mesmo clipe, tile 352x256, `-vram 4`, EXIT 0):
  - params 50, FFV1: **5 s** (CPU: 17 s); `-auto`: **3 s** (CPU: 17 s)
  - **PSNR CPU vs CUDA**: manual **61,4 dB** médio (min 58,9); auto **62,7 dB** médio (min 60,3); auto vs manual 42,9 dB
- [x] **Multi-tile CUDA 720p**: clipe sintético 1280x720, 4 frames, 30 fps (`testsrc2`), saída 5120x2880, tile 672x384, `-vram` auto, FFV1, EXIT 0:
  - Rhea: **13 s**; Rhea XL: **14 s**; pico de VRAM do processo ≈ 2,2 GB (total GPU 5037 MiB); 4 frames cada.
- [x] Logs de debug (`GOPAZ_DEBUG=1`): `onnxruntime: .../runtime/NVIDIA/CUDA/libonnxruntime.so (cuda)`, `CUDAExecutionProvider` ativo no grafo; apenas avisos informativos de constant folding/Memcpy nodes.
- [~] **PSNR vs TVAI**: bloqueado neste host — TVAI/Topaz é Windows e não há referência Topaz no workspace. Além disso o protocolo §9 usa 2x, mas Rhea só tem 4x; adaptar para 4x (720p, 30 frames, defaults, `kcolor=1`, FFV1 10-bit 4:4:4 nos dois lados) quando houver a saída de referência do Topaz. Por enquanto, a validação numérica é o PSNR CPU-vs-CUDA acima.

## Artefatos do teste GPU (`/tmp/opencode`, tmpfs — somem no reboot)
- Entradas: `test-rhea.mp4` (320x240, 8 frames, 30 fps, FFV1, sem áudio), `test-720p.mkv` (1280x720, 4 frames, 30 fps, FFV1 testsrc2; comando em "Comandos úteis")
- Saídas CUDA: `rhea-cuda.mp4` (h264), `rhea-cuda-ffv1.mkv`, `rhea-cuda-auto.mkv`, `rhea-xl-cuda.mkv`, `rhea-xl-cuda-auto.mkv`, `rhea-720p-cuda.mkv`, `rhea-xl-720p-cuda.mkv`, `rhea-cuda-debug.mp4` (defaults)
- Saídas CPU (comparação): `rhea-cpu-ffv1.mkv`, `rhea-cpu-auto.mkv`, `rhea-xl-cpu-ffv1.mkv`, `rhea-xl-cpu-auto.mkv`
- Logs: `rhea-*.log` (inclui `rhea-cuda-debug.log` com providers ORT e `rhea-cuda-deflt.log` com o erro do encoder default)
- Obs.: o aviso `audio mux failed` é esperado nos clipes de teste (sem faixa de áudio).

## Instalação no desktop (`~/Applications/Gopaz`) — AppImage v0.3.4 (2026-12-25)

- `Gopaz.AppImage` substituído pelo `dist/Gopaz-v0.3.4-x86_64.AppImage` (182.020.600 bytes, 174 MiB, sha256 `24718a43b792abc3fd3631172be8e8bee206b6d50613c48cca4222e6a1866c84`) via arquivo temporário + `mv` atômico (0755); o v0.3.3 ficou preservado em `Gopaz.AppImage.v0.3.3` (sha256 `aaf8fe77b7881db5bdb3e8729aa1d48755b5e01b635de69c381ad633f333e2f8`). Nenhum processo do Gopaz estava em execução na troca.
- Launcher `~/Applications/Gopaz/gopaz` e desktop entry mantidos; verificado `~/Applications/Gopaz/gopaz -v` → `gopaz v0.3.4` e `upscale -h` lista `--vmaf-target <n>` e `--av1-preset <n>`.
- CLI pelo AppImage instalado (Rhea/CUDA, clipe 320×240/30 fps/30 frames H.264+AAC, `--scale 2 --encoder av1-svt-10bit --vmaf-target 95 --av1-preset 8`, sem `--ffmpeg`): exit 0, 6 avaliações inteiras → CRF 42, VMAF 95,40; saída AV1 Main `yuv420p10le` 640×480 + AAC, 30 frames, 1,044 s, 53.489 bytes.
- Servidor headless do AppImage instalado (config/cache temporários, runtime CUDA e modelos de `~/Applications/Gopaz` detectados pelo AppRun): `/api/config` → `version: v0.3.4`, `av1-svt-10bit` (`autoVmaf: true`, `hasCqp: false`, `rateControl: false`, mkv/webm/mp4), `defaults.vmafTarget/av1Preset` = 95/8, providers `cpu, cuda`; HTML com `#vmafInput`, `#av1PresetSelect` e `data-i18n="settings.vmafTarget"`; `app.js` com `updateVMAFState`; checagem do updater (`POST /api/update/check` + `GET /api/update`) → `state: up-to-date`, `current: v0.3.4`, `latest: v0.3.4`, `canSelfUpdate: true`; job pela API (preset 6, alvo 96) → CRF 41, VMAF 96,14, AV1 10-bit + AAC, `done`. A janela nativa não foi aberta nesta rodada.
- Release `v0.3.4` publicada em `brodrigos/rhea-linux` (`https://github.com/brodrigos/rhea-linux/releases/tag/v0.3.4`) com o asset `Gopaz-v0.3.4-x86_64.AppImage` (182.020.600 bytes, digest `sha256:24718a43b792abc3fd3631172be8e8bee206b6d50613c48cca4222e6a1866c84`); commit `f78ae6c` e tag `v0.3.4` enviados ao `origin`; o updater passa a reconhecê-la como versão atual.

## Instalação anterior (`~/Applications/Gopaz`) — AppImage v0.3.3 (2026-12-25)

- `Gopaz.AppImage` substituído pelo `dist/Gopaz-v0.3.3-x86_64.AppImage` (181.864.952 bytes, 174 MiB, sha256 `aaf8fe77b7881db5bdb3e8729aa1d48755b5e01b635de69c381ad633f333e2f8`) via arquivo temporário + `mv` atômico (0755); o v0.3.2 ficou preservado em `Gopaz.AppImage.v0.3.2` (sha256 `f19e1e67…`). Nenhum processo do Gopaz estava em execução na troca.
- Launcher `~/Applications/Gopaz/gopaz` mantido; verificado `~/Applications/Gopaz/gopaz -v` → `gopaz v0.3.3` e `upscale -h` lista `--fps <N>`.
- CLI pelo AppImage instalado (Rhea CPU, clipe 320×240/4 frames/30 fps, `--fps 60`, FFV1 10-bit 4:4:4): exit 0, 640×480, 8 frames, 60 fps; o aviso de `audio mux failed` é esperado (clipe sem áudio).
- Servidor headless do AppImage instalado (config/cache temporários, runtime CUDA e modelos de `~/Applications/Gopaz` detectados pelo AppRun): `/api/config` → `version: v0.3.3`, `providers: cpu, cuda`; HTML com `#fpsInput` ("Frame rate") e `app.js` com handlers de `#fpsInput` e `--fps` na dica de CLI; job pela API com `fps: 60` → `done` em 11,0 s, comando com `--fps 60`, log "Output frame rate: 60.000 fps", 8 frames/60 fps (640×480). Checagem do updater (`POST /api/update/check`) contra o GitHub → `state: up-to-date`, `current: v0.3.3`, `latest: v0.3.3`, `canSelfUpdate: true`. A janela nativa não foi aberta nesta rodada.
- Release `v0.3.3` publicada em `brodrigos/rhea-linux` (`https://github.com/brodrigos/rhea-linux/releases/tag/v0.3.3`) com o asset `Gopaz-v0.3.3-x86_64.AppImage` (181.864.952 bytes, digest `sha256:aaf8fe77b7881db5bdb3e8729aa1d48755b5e01b635de69c381ad633f333e2f8`); commit `301e8db` e tag `v0.3.3` enviados ao `origin`; o updater do AppImage passa a reconhecê-la como versão atual.

## Instalação anterior (`~/Applications/Gopaz`) — AppImage v0.3.2 (2026-12-25)

- `Gopaz.AppImage` substituído pelo `dist/Gopaz-v0.3.2-x86_64.AppImage` (181.860.856 bytes, 174 MiB, sha256 `f19e1e678f931818d878f22c6d4bafae1878f72a9777ab58fbb99fac475cfb4a`) via arquivo temporário + `mv` atômico (0755); o v0.3.1 ficou preservado em `Gopaz.AppImage.v0.3.1` (sha256 `56a6ea1f…`). Nenhum processo do Gopaz estava em execução na troca.
- Launcher `~/Applications/Gopaz/gopaz` mantido; verificado `~/Applications/Gopaz/gopaz -v` → `gopaz v0.3.2`.
- Servidor headless do AppImage instalado (config/cache temporários, runtime CUDA e modelos de `~/Applications/Gopaz` detectados pelo AppRun): `/api/config` → `version: v0.3.2`, `providers: cpu, cuda (RTX 3070 Ti)`, seletor 2/10/20/30 no HTML; preview real de 2 s (`previewStart=3`, Rhea 2x/CUDA) → `3.00s-5.00s`, 50 frames, 2,000 s, job `done` em 14,2 s. A janela nativa do AppImage não foi aberta sob Xvfb nesta rodada (Xvfb não instalado no host).
- Release `v0.3.2` publicada em `brodrigos/rhea-linux` com o asset `Gopaz-v0.3.2-x86_64.AppImage`; o updater do AppImage passa a reconhecê-la como versão atual.

## Instalação anterior (`~/Applications/Gopaz`) — AppImage v0.3.1 (2026-12-25)

- `dist/Gopaz-v0.3.1-x86_64.AppImage` (181.860.856 bytes, sha256 `56a6ea1fe93251887efaf48dc1c16b2d188ec8512d231a3ce64de7b89fa0fa08`) instalado em `~/Applications/Gopaz/Gopaz.AppImage` (0755); a versão anterior ficou preservada em `Gopaz.AppImage.v0.3.0`.
- Launcher `~/Applications/Gopaz/gopaz` mantido (sem mudanças). Verificado: `~/Applications/Gopaz/gopaz -v` → `gopaz v0.3.1`; upscale de range 2–3 com Rhea/CUDA (320x240) pelo launcher → 2 frames, exit 0.
- Release `v0.3.1` publicada em `brodrigos/rhea-linux` com o asset `Gopaz-v0.3.1-x86_64.AppImage`; o updater do AppImage passa a reconhecê-la como versão atual.

## Instalação anterior (`~/Applications/Gopaz`) — AppImage v0.3.0 (2026-12-24)

- `Gopaz.AppImage` (v0.3.0, 181.848.568 bytes, sha256 `c75e7075270380dffa85d697c4de8685fc8e20a4316ca7c8c8d278ed155d7b78`) baixado da release `v0.3.0` do GitHub e instalado em `~/Applications/Gopaz/Gopaz.AppImage` (0755).
- Launcher `~/Applications/Gopaz/gopaz` agora exporta `GOPAZ_CONFIG=$DIR/config.json`, `GOPAZ_CACHE_DIR=$DIR/cache`, `GOPAZ_MODEL_DIR=$DIR/models` (se existir) e `GOPAZ_RUNTIME_DIR=$DIR/runtime` (se houver `NVIDIA/CUDA/libonnxruntime_providers_cuda.so`) e executa `"$DIR/Gopaz.AppImage" "$@"`. Launcher antigo preservado em `gopaz.launcher.v0.2`; `gopaz.bin`, `gopaz.bin.upstream`, `config.json`, `models/` (symlinks), `runtime/` e `cache/` mantidos.
- Verificação: `~/Applications/Gopaz/gopaz -v` → `gopaz v0.3.0`; `serve --no-open` pelo launcher com o `config.json` real → `/api/config` `version: v0.3.0`, models `proteus/rhea/rhea-xl`, providers `cpu/cuda`; auto-check contra a API real do GitHub → `state: up-to-date`, `latest: v0.3.0`, `canSelfUpdate: true`. Processo antigo headless (PID 12246) encerrado antes da troca.
- A partir desta versão o próprio AppImage baixa e substitui `Gopaz.AppImage` quando uma release `vX.Y.Z` mais nova com asset `Gopaz-v*-x86_64.AppImage` for publicada; reiniciar pelo botão do topo para aplicar.

## Instalação anterior (`~/Applications/Gopaz`) — fork no ar (2026-12-24)

Release upstream do Gopaz (v0.1.0, `gopaz.bin` 8,1 MB) instalada em `~/Applications/Gopaz/` com launcher `gopaz` (exporta `LD_LIBRARY_PATH=runtime/NVIDIA/*`), `config.json` (estado do web UI, porta 8765), `models/proteus/` e `runtime/NVIDIA/`. Executa via desktop entry `gopaz.desktop` → unidade transient systemd (`app-gopaz@<hash>.service`, criada pelo launcher do Plasma — some ao parar).

**Troca para o fork:**
- `gopaz.bin` ← binário do fork (`/dados/AI/Rhea-Linux/gopaz`, build `go build -ldflags="-s -w"`, 8,65 MB); upstream preservado em `gopaz.bin.upstream` (rollback = `mv`).
- Modelos Rhea via **symlinks** em `~/Applications/Gopaz/models/` → `/dados/AI/Rhea-Linux/models/`: 18 ox onnx (rhea + rxl) + `prap-v3-fp32-ox.onnx` + manifests `rhea-1.json`/`rxl-1.json`. `resolveModelDir()` acha `models/` ao lado do executável; `modelPathNamed` busca `models/<dir>/` e `models/` flat — os symlinks planos bastam. `rhea-xl` usa `Dir: "rhea"` (mesmo subdir).
- `gopaz models` no binário instalado lista **proteus, rhea, rhea-xl** ✅.
- Smoke test CUDA: 4 frames rhea 4x pelo launcher → 8,5 s; frame 1 vs `clean-mine/f01.png` do run de validação: **51,5 dB, max diff 1 LSB** — mesmo pipeline.
- `config.json`/`cache/` intocados (fork lê o mesmo formato; campos novos default).
- Restart: `setsid nohup ~/Applications/Gopaz/gopaz &` (ou pelo menu — recria a unidade transient).

## Pendências
1. ~~**Encoder default (NVENC)**~~: **corrigido** (`ffmpegopts.go`, 2026-12-24) — probe por binário; NVENC default testado (HEVC Main OK).
2. ~~**Frame ranges (`--start/--end`)**~~: **corrigido** (`ffmpegopts.go` + `video.go`) — `-fps_mode passthrough` com fallback `-vsync 0`; testado, 4 frames.
3. ~~**PSNR vs TVAI**~~: **VALIDADO — 42,39 dB médio (30 frames, min 41,17) contra referência TVAI limpa (Rhea só, 2520x1920 nativo, sem interpolação). Ver seção "PSNR vs TVAI — VALIDADO".**
4. ~~**Cosmético**: `gopaz devices`~~: **corrigido** (`cudadev_other.go` — lista via `nvidia-smi` em vez de retornar vazio; mensagem do fallback ainda fala `nvcuda.dll` mas só aparece quando não há GPU NVIDIA).
5. **Outros modelos**: em `models/` só existem `.onnx` ox de Rhea/Rhea XL + `prap-v3-fp32-ox.onnx` e o `chf-v3-fp16-480x384-ox.tz` (portado como `chronos-fast`, ver rodada 2026-12-26). Proteus/Gaia/Nyx/Apollo/Aion não foram testados em CUDA neste host.
6. **TensorRT**: runtime não montado (`runtime/NVIDIA/TensorRT` não existe); não testado.

## Comandos úteis
```bash
cd /dados/AI/Rhea-Linux/gopaz
export PATH="$HOME/.local/go/bin:$PATH"
export GOPAZ_MODEL_DIR=/dados/AI/Rhea-Linux/models
go build -ldflags="-s -w" .
go test ./...
# Smoke ORT: GOPAZ_ORT_SO=/dados/AI/Rhea-Linux/gopaz/ort-dll/libonnxruntime.so.1.32.0 go test . -run TestLinuxORT -v

# --- CUDA ---
# Auto-descoberta acha runtime/NVIDIA/CUDA/libonnxruntime.so; Compute precisa estar no LD_LIBRARY_PATH:
export LD_LIBRARY_PATH=/dados/AI/Rhea-Linux/gopaz/runtime/NVIDIA/Compute
./gopaz upscale -i /tmp/opencode/test-rhea.mp4 -o /tmp/opencode/rhea-cuda-ffv1.mkv -model rhea -scale 4 -provider cuda \
  -vram 4 -denoise 50 -detail 50 -dehalo 50 -sharpen 50 -fix-compression 50 -encoder ffv1-10bit-444
# Rhea XL: -model rhea-xl ; auto: -auto (remover os params)

# --- CPU ---
# Sem GOPAZ_ORT_DLL o provider cpu também carrega runtime/NVIDIA/CUDA/libonnxruntime.so (EP CPU funciona).
# Para forçar a cópia de ort-dll: export GOPAZ_ORT_DLL=/dados/AI/Rhea-Linux/gopaz/ort-dll/libonnxruntime.so.1.32.0
./gopaz upscale -i /tmp/opencode/test-rhea.mp4 -o /tmp/opencode/rhea-cpu-ffv1.mkv -model rhea -scale 4 -provider cpu \
  -denoise 50 -detail 50 -dehalo 50 -sharpen 50 -fix-compression 50 -encoder ffv1-10bit-444

# --- Clipe 720p p/ multi-tile ---
ffmpeg -hide_banner -loglevel error -y -f lavfi -i testsrc2=s=1280x720:r=30 -frames:v 4 -c:v ffv1 /tmp/opencode/test-720p.mkv
./gopaz upscale -i /tmp/opencode/test-720p.mkv -o /tmp/opencode/rhea-720p-cuda.mkv -model rhea -scale 4 -provider cuda -encoder ffv1-10bit-444
# Rhea XL 720p: -model rhea-xl -o /tmp/opencode/rhea-xl-720p-cuda.mkv

# --- PSNR CPU vs CUDA ---
ffmpeg -hide_banner -i /tmp/opencode/rhea-cpu-ffv1.mkv -i /tmp/opencode/rhea-cuda-ffv1.mkv -lavfi psnr -f null -

# Prepare / listagem
./gopaz prepare -model-dir /dados/AI/Rhea-Linux/models
./gopaz models
```

## PSNR vs TVAI — VALIDADO ✅ (2026-12-24)

**Teste limpo**: referência `Star.Trek.Voyager.S07E12.Repentance_2_chf3_rhea1.mkv` — clipe 30 s do TVAI (minuto 6:00), Rhea **sem interpolação**, export **nativo 2520×1920** HEVC Main10 (o duration 2213 s no container é bug; PTS real 0–30 s). Mesmo trecho do source (frames 10789+) → gopaz rhea 4x, mesmos params TVAI, FFV1 10-bit 4:4:4 (`rhea-clean.mkv`, 2m51s na GPU).

**Resultado (30 frames, rgb48 PNG dos dois lados):**
| Métrica | Valor |
|---|---|
| **PSNR médio** | **42,39 dB** |
| min / max / mediana | 41,17 / 42,96 / 42,36 |
| Alinhamento (scan ±3) | pico afiado no offset 0 (26 dB em ±1) |
| Bias por canal | R +0,76 / G −0,28 / B +0,23 (de 255) |

**Leitura**: 42,4 dB contra uma referência **HEVC lossy** (~20 Mbps) + conversão 10→8 bit nos dois lados é excelente — o teto aqui é a perda do HEVC da referência, não o port. (CPU vs CUDA lossless deu 61–68 dB.) **Port do Rhea validado contra TVAI.**

**Arquivos** (`psnr/`): `src6m.mkv` (30f source), `rhea-clean.mkv` (meu 4x FFV1, 198f), `clean-mine/` + `clean-tvai/` (36 PNGs rgb48 cada), `venv/` (numpy+pillow), scripts `psnr.py`/`scan2d.py`.

---

## PSNR vs TVAI (1ª tentativa, c/ interpolação 60 fps) — forense

Referência antiga: `..._1_chf3_rhea1.mkv` (1920×1080, 60 fps, HEVC Main10). Rhea + chfr → não é teste limpo (rhea do Topaz rodou sobre frames interpolados). PSNR bruto 28,2 dB / low-pass σ4 32,8 / σ16 36,9 — resíduo do contexto temporal + scaler do TVAI. Mas a forense valeu:

**Descobertas (metodologia):**
1. **Alinhamento temporal**: TVAI retimeia 29.97→60 como **2.000×** exato (não 2.002). Frame par do TVAI (`2k`) = frame `k` do source. `-ss` igual nos dois arquivos desloca ~4 frames no fim de 2 min. Varredura 2D de thumbnails (`psnr/scan2d.py`) confirmou a diagonal.
2. **Geometria**: TVAI faz 4x (2520×1920) → downscale uniforme para **1417×1080** (mantém AR 4:3 do source) → **pillarbox** para 1920×1080 (barras ~251 px). Reprodução: `scale=1417:1080:flags=lanczos,pad=1920:1080:251:0:black` → corr 0.989 (vs 0.13 sem).
3. Fade-in do episódio: primeiros ~30 frames são pretos (PSNR 58 dB de "preto vs preto" — cuidado).
4. Arquivos TVAI do usuário podem ter duration de container bugada (2213 s p/ 30 s de conteúdo) — `-ss` perto do fim retorna 0 frames; confiar no PTS dos packets.
