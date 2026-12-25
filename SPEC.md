# `clip-auto-translate` — Especificação Técnica e de Produto

> **Status:** Rascunho para revisão (pré-M0)  
> **Stack:** Rust + GPUI (`0.3`) + CLI headless (`clap`)  
> **Inspiração arquitetural:** Estúdio desktop GPUI + runtime Vulkan efêmero & [`YaoFANGUK/video-subtitle-remover`](https://github.com/YaoFANGUK/video-subtitle-remover)

---

## 1. Visão Geral & Objetivos

**`clip-auto-translate`** é um estúdio desktop nativo em **Rust + GPUI** (com modo **CLI headless** no mesmo binário) para localizar clipes da web para **Português do Brasil (PT-BR)** com qualidade profissional.

O fluxo completo permite:
1. **Ingerir** qualquer clipe compatível com `yt-dlp` (com suporte a cookies do navegador e `--impersonate`) ou abrir um vídeo local.
2. **Extrair** legendas hardcoded via OCR (preservando texto, timestamps e **bounding-boxes em pixels**) ou aproveitar legendas soft/embutidas quando disponíveis.
3. **Remover** legendas hardcoded do vídeo com pipeline inspirado em `YaoFANGUK/video-subtitle-remover` (inpainting neural ONNX ou tarja vetorial ASS instantânea).
4. **Traduzir / Localizar para PT-BR** via LLM local em formato **GGUF** (compatível com **Gemma 4** e **Qwen 3 / 3.5 / 4**, com visão opcional via `mmproj`), combinando **3–5 keyframes proporcionais**, metadados do vídeo e roteiro completo — entregando tradução séria, natural e fiel à intenção original (nem tradução seca linha-a-linha, nem liberdade poética excessiva).
5. **Refinar interativamente** em um estúdio fluido estilo VS Code / Obsidian: scrubbing suave no canvas, edição de texto/tempos, tipografia, paletas, desenhos vetoriais e transições do formato **ASS**, além de enquadramento (reframe/crop).
6. **Exportar** o vídeo final via `ffmpeg` do sistema.

### Princípios Arquiteturais
- **AppImage `x86_64` leve e agnóstico de hardware:** binário Rust enxuto sem acoplamento a Python, PyTorch, CUDA ou bibliotecas C-FFI frágeis de mídia no pacote principal.
- **Ferramentas do sistema no `PATH`:** `ffmpeg`, `ffprobe` e `yt-dlp` são providos pelo host e validados na inicialização com diagnóstico amigável na UI.
- **Runtimes e pesos sob demanda (e reaproveitáveis):** `llama-server` (Vulkan x64 + fallback CPU), ONNX Runtime e modelos `.gguf`/`.onnx` são baixados sob demanda para o diretório de dados do usuário — ou apontados diretamente no disco para economizar SSD.
- **Zero retenção de VRAM/RAM ociosa:** cada etapa de IA (OCR/VSR ONNX ou LLM `llama-server`) roda em ciclo de vida efêmero com guarda RAII que libera **100% da VRAM/RAM** ao concluir, garantindo operação estável em GPUs de 6 GB de VRAM.
- **UI 100% não-bloqueante:** decodificação de vídeo, download, OCR, inpainting, inferência LLM e exportação rodam em workers assíncronos fora da thread de renderização do GPUI.

---

## 2. Ambiente-Alvo, Distribuição & CI (`gh` CLI)

### 2.1 Repositório e Automação
- Repositório **privado** no GitHub criado e gerenciado exclusivamente via **`gh` CLI**.
- Workflow `.github/workflows/release.yml` disparado por tags `v*` e `workflow_dispatch`:
  - **Artefato primário obrigatório:** **Linux AppImage `x86_64`** compilado em `ubuntu-22.04` (garantindo compatibilidade ampla de `glibc`, desde distros LTS até distros rolling Linux).
  - Suporte nativo a **Wayland e X11** (`gpui_platform` com features `wayland`, `x11`), renderização **Vulkan** com fallback gracioso para CPU nos workers de IA.
  - Passo de verificação com `ldd` no binário empacotado para impedir acoplamento acidental a bibliotecas exclusivas de uma distro específica.
  - Publicação de checksum `.sha256` junto ao AppImage.
  - Estrutura do workflow preparada para habilitar um job opcional de **Windows portable `.exe`** no futuro (espelhando `LRC-Kara`), sem bloquear o artefato Linux principal.

### 2.2 Dependências Externas no `PATH`
Verificadas no startup (com aviso acionável na UI caso alguma falte):
- `ffmpeg` (decodificação de frames, extração de áudio, preview ASS 1:1 via `libass` embutido, e exportação final)
- `ffprobe` (inspeção de streams, duração, FPS, dimensões e trilhas de legenda)
- `yt-dlp` (download de clipes, metadados JSON, cookies de navegador e `--impersonate`)

### 2.3 Armazenamento Persistente e Cache de Sessão
- **Dados persistentes** (`~/.local/share/clip-auto-translate/`):
  - `models/gguf/` — modelos `.gguf` e projetores multimodais `.mmproj` baixados sob demanda.
  - `models/onnx/` — pesos `PP-OCR` (`det`/`rec`/dicionários) e modelos de inpainting (`STTN`, `LaMa`).
  - `runtime/` — binário oficial `llama-server` Vulkan x64 e biblioteca dinâmica ONNX Runtime.
  - `presets/` — presets de estilo ASS, paletas e enquadramento em JSON.
  - `config.json` — preferências do usuário, último caminho de `.gguf`, browser padrão de cookies, etc.
  - **Reaproveitamento de SSD:** o app detecta automaticamente modelos e `llama-server` já instalados em `~/.local/share/lrc-kara/` (oferecendo uso direto sem copiar ou baixar novamente), além de permitir abrir qualquer `.gguf`/`.mmproj` em qualquer diretório via diálogo nativo (`rfd`).
- **Cache efêmero de sessão** (RAM + checkpoint em `/tmp/clip-auto-translate/<job-id>/`):
  - `metadata.json` — metadados completos do `yt-dlp` / `ffprobe`.
  - `ocr_cache.yml` — texto extraído, timestamps e `bbox_px: [xmin, ymin, xmax, ymax]` por evento (também mantido em RAM no `ProjectState`).
  - `audio.wav` — trilha PCM/WAV temporária para playback sincronizado no `rodio`.
  - `keyframes/` — 3 a 5 frames proporcionais extraídos para contexto multimodal do LLM.
  - `clean.mp4` — vídeo intermediário pós-inpainting (quando modo AI estiver ativo).
  - Limpeza automática ao encerrar ou iniciar novo projeto (com opção em `config.json` para reter o cache da sessão atual).

---

## 3. Fontes de Entrada & Escopo

### v1 (Escopo Inicial)
1. **URL compatível com `yt-dlp` com hardsubs:** pipeline completo (Download + Metadados → OCR + BBox → Remoção/Backdrop → Tradução Contextual → Estúdio ASS → Export).
2. **URL com legendas soft/auto no `yt-dlp`:** detectadas via `--dump-json`; o usuário pode importá-las com 1 clique e pular OCR/inpainting.
3. **Arquivo de vídeo local** (+ importação opcional de `.srt` ou `.ass` existente).

### v1.5 / Extensão Prevista na Arquitetura
- **Clipes somente com áudio falado (sem legenda):** ASR local via `whisper.cpp` (Vulkan efêmero sob demanda, mesmo padrão do `llama-server`).
- A v1 já abstrai a origem de legendas através do trait `SubtitleSource` (`OcrHardsub`, `YtDlpSoftSub`, `LocalSubFile`, e futuramente `WhisperAsr`), permitindo plugar ASR sem refatorar o restante do pipeline.

---

## 4. Arquitetura do Pipeline (6 Estágios Assíncronos)

```mermaid
flowchart TD
    A["1. Ingestão (yt-dlp / Vídeo Local)"] --> B["metadata.json + vídeo + audio.wav"]
    B --> C{"Possui legenda soft?"}
    C -- "Sim (usar soft)" --> F["4. Tradução Contextual (GGUF / llama-server Vulkan)"]
    C -- "Não / Hardsub" --> D["3A. OCR + BBox (PP-OCR ONNX + ROI)"]
    D --> E["ocr_cache.yml (RAM + /tmp)"]
    E --> G["3B. Limpeza (STTN / LaMa ONNX ou Backdrop ASS)"]
    E --> F
    B --> F
    G --> H["5. Estúdio GPUI (Canvas + Tipografia + Paletas + ASS + Reframe)"]
    F --> H
    H --> I["6. Exportação Final (ffmpeg + .ass)"]
```

### Estágio 1 — Ingestão (`yt-dlp` / Local)
- Campo de URL com botão rápido de colar do clipboard e validação imediata.
- **Cookies do navegador (controle segmentado/radial):** `Nenhum | Firefox | Chrome | Chromium | Brave | Edge | Opera | Vivaldi` → `--cookies-from-browser <browser>`.
- **Impersonate (`--impersonate`):** seletor `Auto | Chrome | Desligado`, inspirado diretamente no fluxo `yt-dlp --impersonate chrome --cookies-from-browser firefox` (útil para Reddit, Cloudflare e sites com TLS fingerprinting).
- Extração prévia/paralela de `--dump-json` capturando título, descrição, uploader/canal, tags, duração, dimensões, FPS e lista de legendas disponíveis.
- Download em melhor stream compatível (com barra de progresso assíncrona parseada do stdout do `yt-dlp` e botão cancelar).

### Estágio 2 — Canvas Assíncrono & Playback Sincronizado
- **Decodificador assíncrono dedicado:** worker `ffmpeg` em thread separada usando canal *latest-request-wins* — durante arraste (drag) do mouse na timeline, requisições de seek obsoletas são descartadas imediatamente, mantendo a UI GPUI travada em 60–120 FPS.
- **Cache LRU em RAM:** armazena frames recentes e miniaturas de scrubbing para resposta imediata ao arrastar.
- **Áudio sincronizado:** Play/Pause com reprodução de `audio.wav` via `rodio`, sincronizada ao relógio de apresentação dos frames no canvas.
- **Preview WYSIWYG em duas camadas:**
  - *Camada Interativa Instantânea:* durante drag de timeline ou sliders de estilo/enquadramento, renderiza tipografia, sombras, contornos, ROI e bounding-boxes em tempo real via `cosmic-text` + `tiny-skia`.
  - *Preview ASS 1:1 (`libass`):* toggle/atualização debounced ao pausar que renderiza o frame atual via `ffmpeg -vf ass=...`, garantindo fidelidade exata de 100% com o export final (desenhos vetoriais `\p1`, transições `\fad`/`\t`/`\move`, kerning e fontes do sistema).

### Estágio 3 — OCR, Bounding-Boxes & Remoção de Hardsubs (`YaoFANGUK/video-subtitle-remover`)
Estratégia **ONNX-First Efêmera** (sem Python/PyTorch no AppImage): runtime ONNX + modelos baixados sob demanda (~250–350 MB) com descarga explícita de VRAM via guarda RAII ao término da etapa.

#### 3A. Detecção OCR + Bounding-Boxes (`PP-OCRv4/v5`)
- **Modelos:** `det.onnx` + `rec.onnx` com seletor/auto-detecção de pack de script:
  - `Latim (EN/ES/PT/FR/DE)` — padrão leve;
  - `CJK (JP/ZH/KO)` — pack sob demanda;
  - `Cirílico` — pack sob demanda.
- **ROI Interativa no Canvas:** o usuário pode desenhar/ajustar retângulos de **inclusão** (faixa das legendas) e **exclusão** (marcas d'água, placares, letreiros fixos).
- **Consolidação Temporal:** amostragem inteligente (2–5 fps com detecção de mudança visual na ROI + busca binária nos limites de entrada/saída) consolidando eventos estruturados em RAM e `/tmp/clip-auto-translate/<job-id>/ocr_cache.yml`:
  ```yaml
  events:
    - id: 1
      start_ms: 1240
      end_ms: 3820
      raw_text: "I can't believe it actually worked."
      confidence: 0.96
      bbox_px: [142, 860, 938, 948] # [xmin, ymin, xmax, ymax]
  ```

#### 3B. Remoção / Cobertura de Hardsubs (3 Modos)
1. **Inpainting AI — STTN (ONNX)** *(padrão para vídeo)*: reconstrução espaço-temporal sobre as máscaras das bounding-boxes (com dilatação configurável em px), evitando flicker entre quadros.
2. **Inpainting AI — LaMa (ONNX):** reconstrução quadro-a-quadro com alta fidelidade estrutural (ótimo para fundos complexos/estáticos ou clipes curtos).
3. **Backdrop / Tarja Vetorial ASS (`\p1`):** não exige inpainting nem re-encode intermediário; desenha uma caixa vetorial ASS estilizada (opaca, translúcida ou com cantos arredondados) cobrindo exatamente `bbox_px` — instantâneo e ideal para fundos sólidos ou prévia rápida.

> *Extensão opcional documentada:* backend plugável via worker `uv` (Python 3.11 isolado sob demanda) para executar o repositório upstream `YaoFANGUK/video-subtitle-remover` com **ProPainter** em clipes de câmera altamente dinâmica.

### Estágio 4 — Tradução Contextual Localizadora (GGUF Local)
- **Runtime:** binário oficial `llama-server` **Vulkan x64** (`~30 MB`, obtido das releases do `ggml-org/llama.cpp`) com fallback automático para CPU (`-ngl 0`). Encapsulado em `EphemeralServer` (RAII): sobe em porta local efêmera, comunica via `/v1/chat/completions` e encerra no `Drop`, liberando **100% da VRAM/RAM**.
- **Picker de Modelos (economia de SSD):**
  - Presets curados sob demanda compatíveis com **Gemma 4** e **Qwen 3 / 3.5 / 4**:
    - `Qwen3.5-4B` (`Q4_K_M`, ~2.7 GB — recomendado para GPUs de 6 GB)
    - `Gemma-4-E2B` / `Gemma-4-E4B` (`Q4_K_M` + `mmproj` opcional para visão)
    - `Qwen3.5-2B` (`Q4_K_M`, ~1.3 GB — leve / CPU)
  - **Abrir `.gguf` local (`rfd`):** aponta para qualquer arquivo existente no SSD sem duplicar nada; detecta automaticamente `mmproj*.gguf` no mesmo diretório (ou permite selecionar manualmente).
  - **Atalho de reaproveitamento:** detecta modelos já existentes em `~/.local/share/lrc-kara/models/`.

#### Metodologia de Tradução Profissional (2 Passes)
- **Passe 1 — Context Brief (Análise Global):**
  - Quando há `mmproj` disponível, extrai **3 a 5 keyframes proporcionais** da duração do vídeo (ex.: 10%, 30%, 50%, 75%, 90%, redimensionados para orçamento enxuto de tokens visuais).
  - Combina keyframes + metadados do `yt-dlp` (título, descrição, uploader, tags) + roteiro OCR completo.
  - Gera um **Briefing de Contexto & Glossário** estruturado: tema, quem fala, registro/tom (técnico, formal, casual, irônico, jornalístico), contexto visual relevante e glossário de termos/nomes próprios.
  - O Context Brief é **exibido e editável na UI** antes ou depois da tradução, permitindo ao usuário ajustar pronomes, gírias ou nomes e re-traduzir com precisão.
  - Sem `mmproj` (modelo só-texto), faz fallback limpo para metadados + roteiro completo.
- **Passe 2 — Localização Estruturada em Janelas:**
  - Envia blocos com sobreposição de contexto (falas anteriores e posteriores) + Context Brief + restrições de espaço/tempo (limite sugerido de caracteres/CPS derivado de `bbox_px` e duração).
  - **Diretrizes editoriais rígidas:** localizar para **PT-BR natural, sério e preciso**, preservando fielmente a intenção, ênfase e registro do original — **proibindo** tradução literal robótica linha-a-linha e **proibindo** invenção ou liberdade poética excessiva.
  - Saída estritamente em JSON (`[{ "id": 1, "text": "..." }]`) com validação de integridade dos IDs e retry cirúrgico apenas nos itens inválidos.

#### Máquina de Estados de VRAM (Exclusividade Mútua)
Para operar com folga em GPUs de 6 GB de VRAM, VSR e LLM nunca coexistem na VRAM:

```mermaid
stateDiagram-v2
    [*] --> Idle
    Idle --> VsrOnnx: "Iniciar OCR / Inpainting"
    VsrOnnx --> Idle: "Drop sessão ONNX (VRAM 0%)"
    Idle --> LlmVulkan: "Iniciar Tradução GGUF"
    LlmVulkan --> Idle: "Drop EphemeralServer (VRAM 0%)"
    Idle --> FfmpegExport: "Exportar Vídeo"
    FfmpegExport --> Idle: "Finalizar / Cancelar"
```

### Estágio 5 — Estúdio de Tipografia, Paletas, ASS & Enquadramento
- **Editor de Legendas Sincronizado:** lista clicável com Original ↔ PT-BR, edição inline de texto e timestamps (`start_ms`/`end_ms`), busca, split/merge de eventos e override individual de estilo/posição.
- **Tipografia & Paletas (ASS):**
  - Fontes instaladas no sistema (via fontconfig/`cosmic-text`), peso, tamanho, espaçamento, alinhamento (`\an1`–`\an9`), margens e posicionamento vinculado ao `bbox_px` original ou posição global.
  - Paletas curadas + customização completa de cor primária, contorno (outline), sombra e opacidade/alfa.
- **Recursos Avançados ASS:**
  - Desenhos vetoriais (`\p1`): caixas de backdrop com cantos arredondados, badges, divisores.
  - Transições suaves: `\fad`, `\t`, escala/pop sutil, deslocamento `\move`.
  - Campo de override de tags ASS raw por linha (recolhido em seção *Avançado*).
- **Enquadramento (Reframe / Crop):**
  - Presets de proporção: **Original**, **9:16** (Reels/Shorts/TikTok), **1:1**, **16:9** e **Custom**.
  - Ajuste direto no canvas (pan/zoom e alças de crop) + modo de preenchimento (*Crop/Fill*, *Blur-Fill* com fundo desfocado, *Cor sólida*).

### Estágio 6 — Exportação Final (`ffmpeg`)
- Gera o arquivo `.ass` completo com `PlayResX`/`PlayResY` alinhados à resolução final de saída.
- Monta o grafo de filtros `ffmpeg` (reframe + `ass=<caminho>` para burn-in) sobre `clean.mp4` (ou sobre o vídeo original nos modos Backdrop ASS / Soft-sub).
- **Formatos e Presets:**
  - **MP4 (H.264 `libx264` + AAC, `yuv420p`, `+faststart`)** — padrão universal para WhatsApp, Telegram, Reddit, X e Instagram.
  - Opções adicionais: **H.265**, **WebM VP9**, controle de **CRF**, detecção opcional de encoders de hardware (`h264_nvenc` / `h264_vaapi`) com `libx264` sempre disponível como fallback garantido.
  - **Soft-sub (MKV/MP4):** embutir a trilha `.ass` sem queimar no vídeo.
  - **Exportar somente legenda:** salvar `.ass` ou `.srt`.
- Progresso em tempo real via `-progress pipe:1` com botão de cancelamento limpo.

---

## 5. Design System & Arquitetura de UI/UX

### 5.1 Arquitetura de 4 Game-Scenes (Wizard Guiado + Stepper Superior)
Para evitar sobrecarga visual e oferecer um fluxo intuitivo tanto para usuários leigos quanto avançados, cada fase do workflow possui sua própria **Scene dedicada** (análoga a game-scenes), conectada por um **Stepper superior (`44px`)** com navegação livre entre etapas destravadas:

1. **Scene 1 — `Ingestão`:** tela inicial limpa e centralizada (sem sidebars irrelevantes) para colar URL `yt-dlp` (cookies + `--impersonate`) ou abrir vídeo local, com seletor **Passo a Passo** vs. **Modo Expresso (1 Clique)**. Nunca auto-injeta `--write-auto-subs` no canvas: o vídeo abre 100% limpo na etapa seguinte.
2. **Scene 2 — `Detecção & Limpeza (VSR)`:** canvas amplo mostrando o vídeo original limpo (sem sobreposição prematura de texto) + painel lateral dedicado para ROI interativa (com precisão de pixel via `on_children_prepainted`), detecção **Multi-Bloco / Multi-BBox** (separando títulos/caixas de falas simultâneas, estimando `estimated_font_px` e detectando `has_box_bg`), revisão com toggle `✓/✕` para descartar falsos positivos e remoção de hardsubs (`STTN Temporal`, `LaMa`, `Backdrop ASS`, `Rápido CPU`).
3. **Scene 3 — `Localização IA`:** mini-player + **tira visual dos 3–5 keyframes proporcionais** + picker GGUF/`mmproj` + **Briefing de Contexto & Glossário editável** à esquerda, e tabela limpa lado a lado **`Original` → `PT-BR`** à direita.
4. **Scene 4 — `Estúdio & Export`:** layout estilo VS Code / Obsidian com Activity Bars `48×48px` colapsadas por padrão (`Texto` + `Export` na esquerda; `Estilo` com auto-escala proporcional por BBox + `ASS FX` na direita), canvas amplo com quebra de linha automática em `9:16` e **Preview 1:1 `libass`**.
- **Status Bar no Rodapé (`26px` fixa em todas as scenes):**
  - Esquerda/Centro: **texto explicativo em amarelo de alto contraste (`#F5D565`)** descrevendo a função e atalho de qualquer elemento UI sob hover (`HoverHelp` global).
  - Direita: indicadores discretos de estado (`VRAM: Livre / VSR / LLM`, resolução/FPS do clipe).

### 5.2 Diretrizes Anti-Monotonia & Anti-Ambiguidade Visual
Para evitar a uniformidade excessiva entre containers, botões e campos (problema conhecido em interfaces dark de baixo contraste):

1. **Quatro níveis claros de luminância (elevação real):**
   - `L0 Canvas Well` (`#0A0B0E`) — fundo neutro quase preto para o vídeo e as legendas saltarem na tela.
   - `L1 Activity Rail & Status Bar` (`#12141A`) — moldura estrutural calma; ícones `48px` inativos **não têm borda de botão** (respiram com espaço negativo), enquanto o ícone ativo recebe barra lateral nítida (`3px`) e realce de fundo.
   - `L2 Drawer / Painel` (`#181B22`) — separado por divisória clara (`#2B303C`), com padding generoso (`16px` externo, `12–16px` entre grupos).
   - `L3 Superfície Interativa Elevada` (`#222733`, borda `#363E4F`) — claramente distinta dos **inputs rebaixados/inset** (`#0E1015`, borda `#30384A`, anel de foco nítido).
2. **Gramática visual inconfundível por classe semântica:**
   - **CTA Primário** (*Baixar*, *Extrair & Limpar*, *Traduzir*, *Exportar*): preenchimento sólido saturado com texto de alto contraste — no máximo **1 CTA primário por painel**.
   - **Ação Secundária:** contorno nítido com fundo transparente/elevado; nunca idêntica a um toggle.
   - **Toggles / Radios / Segmented Controls:** trilho segmentado ou switch explícito com estado ON/OFF inequívoco por contraste + marcador visual.
   - **Inputs de Texto / Números:** superfície mais escura que o painel (inset) + foco claro.
   - **Badges / Status somente-leitura:** sem borda de botão e sem efeito hover — nunca parecem clicáveis.
   - **Ações Destrutivas:** cor semântica dedicada (coral/vermelho com contraste AA).
3. **Espaço Negativo & Progressive Disclosure:**
   - No máximo 1–2 controles por linha dentro de um drawer; rótulos de seção em caixa alta discreta com separação vertical real (`16–20px`).
   - Parâmetros técnicos finos (dilatação de máscara em px, overrides raw de ASS, temperatura/contexto do LLM, flags extras do `yt-dlp`) ficam recolhidos em acordeões **`Avançado`** por padrão.

---

## 6. CLI Headless & Estrutura de Módulos Rust

### 6.1 Interface CLI (`clap`)
O mesmo binário abre a GUI (com pré-carga opcional) ou executa etapas headless para automação e testes:

```bash
# Abrir GUI (opcionalmente pré-carregando URL ou vídeo local)
clip-auto-translate
clip-auto-translate --url "https://..." --cookies firefox --impersonate chrome
clip-auto-translate --video clipe.mp4 --sub legendas.ass

# Subcomandos headless
clip-auto-translate download --url "https://..." --cookies firefox --impersonate chrome --out trabalho/
clip-auto-translate ocr --video clipe.mp4 --script latin --out ocr_cache.yml
clip-auto-translate clean --video clipe.mp4 --ocr ocr_cache.yml --method sttn --out clean.mp4
clip-auto-translate translate --ocr ocr_cache.yml --meta metadata.json --video clipe.mp4 --model qwen35-4b --lang pt-br --out ptbr.ass
clip-auto-translate export --video clean.mp4 --ass ptbr.ass --reframe 9:16 --out final.mp4
clip-auto-translate pipeline --url "https://..." --cookies firefox --model qwen35-4b --out final.mp4
```

### 6.2 Mapa de Módulos (`src/`)
```text
src/
├── main.rs            # Entrypoint clap (GUI vs subcomandos headless)
├── model.rs           # ProjectState, Config, SubtitleEvent, BBox, StyleConfig, ReframeConfig
├── ingest.rs          # yt-dlp (cookies, --impersonate, --dump-json, download, soft-subs)
├── video.rs           # Worker assíncrono ffmpeg (seek latest-request-wins, LRU frames, keyframes)
├── audio.rs           # Extração WAV temporária + playback sincronizado via rodio
├── subtitles.rs       # Trait SubtitleSource, parser/writer SRT & ocr_cache.yml
├── ocr.rs             # PP-OCR ONNX (det + rec, packs de script, ROI, consolidação temporal)
├── inpaint.rs         # STTN / LaMa ONNX + descarga RAII de VRAM (e gancho opcional uv/VSR)
├── llm.rs             # llama-server Vulkan efêmero (RAII), picker GGUF/mmproj, tradução 2-passes
├── ass.rs             # Gerador completo de .ass (estilos, \pos, \p1 vetorial, \fad/\t/\move)
├── exporter.rs        # Grafo de filtros ffmpeg, -progress pipe:1, burn-in / soft-sub / .ass
└── ui/
    ├── mod.rs         # Janela principal GPUI e roteamento de ações
    ├── theme.rs       # Tokens de cor (L0–L3), tipografia e espaçamentos
    ├── widgets.rs     # Componentes com gramática semântica distinta + with_hover_hint
    ├── canvas.rs      # Viewport de vídeo, overlay interativo, ROI, alças de crop e timeline
    ├── left_panels.rs # Drawers da Activity Bar esquerda (Fonte, OCR/VSR, IA, Legendas, Export)
    ├── right_panels.rs# Drawers da Activity Bar direita (Estilo & Tipografia, Reframe & ASS FX)
    ├── status_bar.rs  # Rodapé 26px com texto explicativo amarelo e telemetria de GPU/VRAM
    └── state.rs       # Estado reativo da UI, canais com workers e controle de hover
```

---

## 7. Roadmap por Marcos & Critérios de Aceitação

| Marco | Entregáveis Principais | Critério de Aceitação |
| :--- | :--- | :--- |
| **M0 — Fundação & CI** | Repo criado via `gh`; scaffold Cargo + GPUI `0.3`; `.github/workflows/release.yml` (`ubuntu-22.04` AppImage `x86_64`). | `cargo build --release` local e AppImage gerado no GitHub Actions executam abrindo janela vazia no Wayland/X11. |
| **M1 — Shell UI & Ingestão** | Layout VS Code/Obsidian (sidebars colapsadas, ícones `48px`), Design System (L0–L3), status bar amarela (`HoverHelp`), painel Fonte (`yt-dlp` + cookies + `--impersonate` + metadados). | Colar URL do Reddit/YouTube baixa clipe e exibe metadados sem travar a UI; hover em qualquer controle atualiza a status bar amarela. |
| **M2 — Canvas Fluido & Áudio** | Worker assíncrono `ffmpeg` com *latest-request-wins* + cache LRU, playback sincronizado `rodio`, preview instantâneo + Preview ASS 1:1 (`libass`). | Arrastar o mouse na timeline mantém scrubbing suave sem travamentos; Play/Pause sincronizado com áudio; preview 1:1 bate com `ffmpeg`. |
| **M3 — OCR + BBox + Limpeza** | `PP-OCR` ONNX sob demanda + cache `ocr_cache.yml` + ROI no canvas + 3 modos de limpeza (STTN ONNX, LaMa ONNX, Backdrop ASS `\p1`) com RAII de VRAM. | Clipe com hardsub gera eventos com `bbox_px` corretos, remove hardsubs sem flicker no modo STTN e zera VRAM ao concluir. |
| **M4 — GGUF & Tradução 2-Passes** | `llama-server` Vulkan efêmero (RAII), picker GGUF/`mmproj` (+ reaproveitamento de `lrc-kara`/disco), Passe 1 (3–5 keyframes + Context Brief editável) e Passe 2 (localização PT-BR). | Tradução preserva intenção e contexto em PT-BR natural com Gemma 4 / Qwen 3.5; processo encerra e VRAM volta a 0 MB após concluir. |
| **M5 — Estúdio ASS, Reframe & Export** | Editor de legendas, paletas/fontes, vetores `\p1`, transições `\fad`/`\t`, enquadramento (`9:16`, `1:1`, `16:9`, Blur-Fill), export `ffmpeg` + CLI headless. | Exportação MP4 H.264/AAC reproduz com fidelidade 1:1 ao preview; subcomando `pipeline` funciona 100% headless via CLI. |
| **M6 — Validação End-to-End** | Teste completo de ponta a ponta em ambiente Linux Wayland (GPU de 6 GB de VRAM) e validação do AppImage baixado do GitHub Actions. | Pipeline completo (URL → OCR → STTN → GGUF → ASS → MP4) conclui sem OOM de VRAM e o AppImage roda limpo fora do ambiente de build. |
