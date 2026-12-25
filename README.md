<div align="center">

<img src="assets/clip-auto-translate.svg" width="84" alt="clip-auto-translate" />

# clip-auto-translate

**Estúdio desktop nativo em Rust + GPUI (`0.3`) e servidor MCP para localizar clipes da web para PT-BR — `yt-dlp`, OCR/inpainting ONNX, tradução multimodal local via GGUF e exportação `libass`/FFmpeg.**

[![Release](https://img.shields.io/github/v/release/whithil/clip-auto-translate?style=flat-square&color=2F81F7&label=release)](https://github.com/whithil/clip-auto-translate/releases/latest)
[![CI](https://img.shields.io/github/actions/workflow/status/whithil/clip-auto-translate/ci.yml?style=flat-square&label=CI)](https://github.com/whithil/clip-auto-translate/actions/workflows/ci.yml)
[![Platform](https://img.shields.io/badge/Linux-x86__64%20AppImage-181B22?style=flat-square&logo=linux&logoColor=white)](https://github.com/whithil/clip-auto-translate/releases/latest)
[![Stack](https://img.shields.io/badge/Rust-GPUI%200.3%20%C2%B7%20MCP-181B22?style=flat-square&logo=rust&logoColor=white)](#build-local)

</div>

<p align="center">
  <img src="docs/preview-studio.png" alt="Clip Auto-Translate — Estúdio & Exportação" width="100%" />
</p>

## Download & Uso Rápido (Linux)

Baixe a última AppImage portátil (`x86_64`) na aba [**Releases**](https://github.com/whithil/clip-auto-translate/releases/latest):

```bash
chmod +x Clip-Auto-Translate-*-x86_64.AppImage
./Clip-Auto-Translate-*-x86_64.AppImage
```

**Dependências no `PATH`:** `ffmpeg`, `ffprobe` e `yt-dlp` (Wayland ou X11 + Vulkan; fallback automático para CPU nos workers de IA).  
Os modelos baixados sob demanda ficam em `~/.local/share/clip-auto-translate/` (reaproveita automaticamente modelos/runtime em `~/.local/share/lrc-kara/` quando presentes).

## Fluxo em 4 Etapas

| Etapa | O que faz | Motor |
|---|---|---|
| **1. Ingestão** | Cola qualquer URL compatível com `yt-dlp` (cookies do navegador + anti-bloqueio TLS) ou abre vídeo local; modo *Passo a Passo* ou *Expresso (1 Clique)* | `yt-dlp` · `ffmpeg` |
| **2. Detecção & Limpeza** | OCR multi-bloco, ROIs de inclusão/exclusão, triagem híbrida de estampas/marcas d'água e remoção de hardsubs por contorno justo | `PP-OCR` · `MI-GAN` / `LaMa` / `PatchMatch` (ONNX) |
| **3. Localização IA** | Tradução contextual em 2 passes com keyframes visuais (`mmproj`), glossário e briefing editável | `llama-server` Vulkan (`Gemma 4`, `Qwen 3.5/4` GGUF) |
| **4. Estúdio & Export** | Preview fluido + `libass` 1:1, tipografia, alinhamento, Safe-Zone 9:16, FX vetoriais `\p1` e render final | `GPUI 0.3` · `libass` · `ffmpeg` |

## Destaques Técnicos

- **VRAM efêmera (amigável a GPUs de 6 GB):** cada worker (ONNX OCR, MI-GAN/LaMa, `llama-server` Vulkan, FFmpeg) encerra e libera 100% da VRAM/RAM antes da etapa seguinte.
- **Triagem híbrida em 2 camadas:** combina estabilidade temporal de pixels nas letras (MAD) e detecção de família digital repetitiva com comparação visual par-a-par em zoom 3× (`mmproj`) para ignorar estampas de roupa/ruído sem jamais deletar blocos, além de restaurar espaços colados pelo OCR antes da tradução.
- **Etiqueta editorial Short-Form (`9:16`):** perfis editoriais (`Short-form 9:16`, `Espelho 1:1`, `Cinema`), quebra balanceada sem palavras órfãs, piso mínimo de legibilidade mobile, alinhamento explícito (`Esquerda`, `Centro`, `Direita`, `Justificado`) e curadoria direta clicando ou arrastando caixas no vídeo.
- **Modelos GGUF flexíveis:** download sob demanda de presets (`Qwen 3.5`, `Gemma 4` com visão `mmproj` automática) ou seletor de `.gguf` local para economizar espaço em disco.
- **Interface sem atrito:** edição nativa em campos de texto, botão primário persistente com progresso embutido, modais guardrail antes de pular limpeza/tradução e ajuda visual instantânea via `F1`.

## CLI Headless

O mesmo binário funciona tanto como aplicativo desktop quanto em linha de comando:

```bash
# Abrir GUI pré-carregando URL ou vídeo local
clip-auto-translate --url "https://..." --cookies firefox --impersonate auto
clip-auto-translate --video clipe.mp4 --sub legendas.ass

# Subcomandos headless
clip-auto-translate download --url "https://..." --cookies firefox --out trabalho/
clip-auto-translate ocr --video clipe.mp4 --script latin --out ocr_cache.yml
clip-auto-translate clean --video clipe.mp4 --ocr ocr_cache.yml --method migan --out clean.mp4
clip-auto-translate translate --ocr ocr_cache.yml --video clipe.mp4 --model qwen35-4b --lang pt-br --out ptbr.ass
clip-auto-translate export --video clean.mp4 --ass ptbr.ass --reframe 9:16 --out final.mp4
clip-auto-translate pipeline --url "https://..." --cookies firefox --model qwen35-4b --out final.mp4
```

## Servidor MCP (Agentes de IA)

Servidor **Model Context Protocol** (JSON-RPC 2.0 sobre `stdio`) nativo com 14 tools, 4 resources (`project://state`, `project://events`, `project://ass`, `project://models`) e retorno direto de frames `image/png` (`render_preview_frame`).

```json
{
  "mcpServers": {
    "clip-auto-translate": {
      "command": "/caminho/para/clip-auto-translate",
      "args": ["mcp"]
    }
  }
}
```

Use `"args": ["mcp", "--attach"]` para controlar ao vivo uma janela desktop já aberta via socket Unix local (permissão `0600`, zero portas TCP).

## Build Local

```bash
cargo test --locked
cargo build --release --locked
```
