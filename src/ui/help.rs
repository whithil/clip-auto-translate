use crate::dubbing::tts_engine::TtsPreset;
use crate::llm::{ModelPreset, TargetLang};
use crate::model::{
    AppScene, AspectPreset, BrowserCookieChoice, CleanMethod, EditorialProfile, ExportFormat,
    FillMode, ImpersonateMode, OcrScriptPack, PalettePreset, PositionMode, TextAlign,
    VideoEncoderChoice, WorkflowMode,
};
use crate::ui::state::StudioApp;
use crate::ui::theme::*;
use gpui::{div, prelude::*, px, rgb, rgba, Context, IntoElement, MouseButton};

/// Strongly-typed help identifier attached to EVERY interactive widget in the app.
/// Guarantees at compile time that every button, toggle, input, and enum option has:
/// 1. A unique, plain-Portuguese 1-line yellow status bar tip (`status_hint`).
/// 2. A rich, visual Wii-style `F1` explanation card (`card`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HelpTopic {
    Scene(AppScene),
    WorkflowMode(WorkflowMode),
    CookieBrowser(BrowserCookieChoice),
    Impersonate(ImpersonateMode),
    OcrScript(OcrScriptPack),
    CleanMethod(CleanMethod),
    ModelPreset(ModelPreset),
    TargetLang(TargetLang),
    EditorialProfile(EditorialProfile),
    Palette(PalettePreset),
    PositionMode(PositionMode),
    TextAlign(TextAlign),
    Aspect(AspectPreset),
    FillMode(FillMode),
    ExportFormat(ExportFormat),
    VideoEncoder(VideoEncoderChoice),

    // Scene 1: Ingest
    UrlInput,
    PasteUrl,
    OpenLocalVideo,
    DownloadCta,
    CancelJob,
    ContinueCurrentVideo,
    AdvancedIngest,
    ExtraYtDlpArgs,

    // Scene 2: Detect & Clean
    ImportSoftSub,
    RoiInclude,
    RoiExclude,
    RoiClear,
    OcrDetectCta,
    BlockSeek,
    BlockToggle,
    CleanHardsubsCta,
    AdvancedOcr,
    OcrFps,
    MaskDilation,
    ImportManualSub,
    NextToTranslate,

    // Scene 3: Translate AI
    MiniPlayer,
    DownloadPresetGguf,
    PickLocalGguf,
    ContextBrief,
    TranslateCta,
    NextToDubbing,
    NextToStudio,
    TranslationRowEdit,
    TranslationRowSelect,

    // Scene 4: Expressive PT-BR Dubbing (Optional)
    DubTtsPreset(TtsPreset),
    DubLocalGguf,
    DubKittenEmotions,
    DubPreserveBg,
    DubBgVolume,
    DubVoiceMode,
    DubGenerateCta,
    DubAuditionBlock,
    DubRegenBlock,
    DubScriptEdit,
    DubToggleBlock,
    DubAudioAbSwitch,

    // Scene 5: Studio & Canvas
    StudioRailSubtitles,
    StudioRailExport,
    StudioRailStyle,
    StudioRailAssFx,
    CloseDrawer,
    CanvasBeforeAfter,
    CanvasBboxes,
    CanvasPreview1to1,
    CanvasStageDetect,
    CanvasStageStudio,
    CanvasStageGeneric,
    TimelineScrubber,
    TransportPlay,
    TransportStepFrame,

    // Subtitles drawer
    SubAddLine,
    SubToggleActive,
    SubPerBlockScale,
    SubResetPos,
    SubTiming,
    SubRawText,
    SubTransText,
    SubDelete,
    SubSelectRow,

    // Style & Reframe/ASS FX drawers
    FontFamily,
    FontSize,
    AutoScaleBbox,
    MatchOrigTypo,
    ReplaceOrigBoxBg,
    SafeZoneGuide,
    ToggleBold,
    ToggleItalic,
    OutlineWidth,
    SaveStylePreset,
    LoadStylePreset,
    CustomResolution,
    VectorBackdrop,
    SubtlePop,
    AssFade,
    AdvancedAssFx,
    GlobalAssTags,

    // Export drawer
    ExportCrf,
    ExportAudio,
    ExportCta,
}

#[derive(Debug, Clone, Copy)]
pub enum HelpDiagram {
    WorkflowSteps {
        active_step: u8,
    },
    IngestFlow {
        focus: &'static str,
    },
    RoiVisual,
    CleanComparison {
        method: CleanMethod,
    },
    ModelMeters {
        vram: &'static str,
        size: &'static str,
        speed_pct: f32,
        quality_pct: f32,
        vision: bool,
    },
    EditorialComparison {
        profile: EditorialProfile,
    },
    ReframeVisual {
        aspect_label: &'static str,
        fill_label: &'static str,
    },
    QualityScale {
        highlight: &'static str,
    },
    ImpactCompare {
        bad_label: &'static str,
        bad_desc: &'static str,
        good_label: &'static str,
        good_desc: &'static str,
    },
}

#[derive(Debug, Clone, Copy)]
pub struct HelpCard {
    pub category: &'static str,
    pub title: &'static str,
    pub summary: &'static str,
    pub do_points: &'static [&'static str],
    pub avoid_points: &'static [&'static str],
    pub takeaway: &'static str,
    pub diagram: HelpDiagram,
}

impl HelpTopic {
    /// Parse a topic name from `--control-dir` for automated visual inspection.
    pub fn from_control_str(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "migan" => Self::CleanMethod(CleanMethod::MiganTight),
            "lama" => Self::CleanMethod(CleanMethod::TemporalLama),
            "patchmatch" => Self::CleanMethod(CleanMethod::PatchMatch),
            "backdrop" => Self::CleanMethod(CleanMethod::AssBackdrop),
            "shortform" => Self::EditorialProfile(EditorialProfile::ShortFormMobile),
            "qwen4b" => Self::ModelPreset(ModelPreset::Qwen35_4B),
            "roi" => Self::RoiExclude,
            "crf" => Self::ExportCrf,
            _ => Self::Scene(AppScene::DetectClean),
        }
    }

    /// Plain-Portuguese 1-line yellow status bar explanation (zero unexplained acronyms!).
    pub fn status_hint(self) -> &'static str {
        match self {
            // Scenes
            Self::Scene(AppScene::Ingest) => {
                "Etapa 1: Cole o link de um vídeo da web ou abra um arquivo salvo no computador."
            }
            Self::Scene(AppScene::DetectClean) => {
                "Etapa 2: Encontre os textos gravados na imagem, escolha quais manter e apague os originais."
            }
            Self::Scene(AppScene::TranslateAi) => {
                "Etapa 3: Traduza as falas e títulos para português natural usando IA local (gratuita e offline)."
            }
            Self::Scene(AppScene::DubbingAi) => {
                "Etapa 4 (Opcional): Gere dublagem expressiva em português com clonagem de voz e emoções detectadas do áudio original, ou pule direto para o Estúdio."
            }
            Self::Scene(AppScene::StudioExport) => {
                "Etapa 5: Ajuste visual, fonte, trilha de áudio e formato (9:16, 1:1, 16:9) e salve o vídeo final pronto para postar."
            }

            // Workflow modes
            Self::WorkflowMode(WorkflowMode::StepByStep) => {
                "Passo a Passo: você revisa cada etapa (apagar texto, escolher o que traduzir, ajustar estilo) antes de salvar."
            }
            Self::WorkflowMode(WorkflowMode::ExpressAuto) => {
                "Modo Expresso (1 Clique): baixa, encontra e apaga legendas e traduz tudo automaticamente até abrir o Estúdio."
            }

            // Cookies
            Self::CookieBrowser(BrowserCookieChoice::None) => {
                "Sem cookies: baixa como visitante anônimo. Funciona em vídeos públicos, mas sites como Reddit/Instagram podem bloquear."
            }
            Self::CookieBrowser(BrowserCookieChoice::Firefox) => {
                "Cookies do Firefox: usa seu login local do Firefox para baixar vídeos que exigem conta (Reddit, Instagram, +18). Nada sai do PC."
            }
            Self::CookieBrowser(BrowserCookieChoice::Chrome) => {
                "Cookies do Chrome: usa seu login local do Google Chrome para desbloquear links privados ou protegidos."
            }
            Self::CookieBrowser(BrowserCookieChoice::Chromium) => {
                "Cookies do Chromium: usa a sessão do navegador Chromium instalada no seu sistema."
            }
            Self::CookieBrowser(BrowserCookieChoice::Brave) => {
                "Cookies do Brave: aproveita seu login salvo no navegador Brave para baixar links restritos."
            }
            Self::CookieBrowser(BrowserCookieChoice::Edge) => {
                "Cookies do Edge: aproveita seu login salvo no Microsoft Edge para baixar links restritos."
            }
            Self::CookieBrowser(BrowserCookieChoice::Opera) => {
                "Cookies do Opera: aproveita seu login salvo no navegador Opera para baixar links restritos."
            }
            Self::CookieBrowser(BrowserCookieChoice::Vivaldi) => {
                "Cookies do Vivaldi: aproveita seu login salvo no navegador Vivaldi para baixar links restritos."
            }

            // Impersonate
            Self::Impersonate(ImpersonateMode::Auto) => {
                "Recomendado: disfarça o download como navegador comum só em sites que bloqueiam robôs (Reddit, TikTok, Instagram, X)."
            }
            Self::Impersonate(ImpersonateMode::Chrome) => {
                "Força o download a se passar pelo Google Chrome em qualquer site — útil se um link der erro 403 ou bloqueio."
            }
            Self::Impersonate(ImpersonateMode::Off) => {
                "Desliga o disfarce de navegador: ligeiramente mais rápido no YouTube e sites abertos que não bloqueiam downloads."
            }

            // OCR Script
            Self::OcrScript(OcrScriptPack::Latin) => {
                "Idiomas Ocidentais (Inglês, Espanhol, Português, Francês): mais rápido e mais preciso para alfabeto latino."
            }
            Self::OcrScript(OcrScriptPack::CjkMultilingual) => {
                "Japonês, Chinês, Coreano + Inglês: use quando o vídeo tiver legendas em kanjis, hanzi ou hangul."
            }

            // Clean methods — EVERY SINGLE ONE DISTINCT AND PLAIN PORTUGUESE!
            Self::CleanMethod(CleanMethod::MiganTight) => {
                "Recomendado: IA leve (28 MB) que apaga só o contorno das letras e reconstrói o fundo, preservando mãos e rosto."
            }
            Self::CleanMethod(CleanMethod::TemporalLama) => {
                "IA mais pesada (208 MB): mais lenta, mas preenche melhor fundos complexos ou texturas grandes quando o MI-GAN deixa manchas."
            }
            Self::CleanMethod(CleanMethod::LamaPerFrame) => {
                "LaMa quadro a quadro: recalcula cada frame isoladamente. Mais lento, útil quando o texto ou a câmera mexem o tempo todo."
            }
            Self::CleanMethod(CleanMethod::PatchMatch) => {
                "Rápido e 100% na CPU (sem baixar IA): copia pixels vizinhos. Bom em fundos lisos, mas pode borrar mãos ou rostos."
            }
            Self::CleanMethod(CleanMethod::AssBackdrop) => {
                "Instantâneo (não altera o vídeo): cobre a legenda original com uma tarja escura sólida e escreve a tradução por cima."
            }
            Self::CleanMethod(CleanMethod::UpstreamVsrUv) => {
                "Avançado (ProPainter externo via Python/uv): bem mais lento, focado em cenas com câmera em movimento forte."
            }

            // Model presets — EVERY SINGLE ONE DISTINCT!
            Self::ModelPreset(ModelPreset::Qwen35_4B) => {
                "Recomendado (2,7 GB): excelente equilíbrio entre velocidade e português natural; cabe com folga em placas de 6 GB."
            }
            Self::ModelPreset(ModelPreset::Gemma4_E2B) => {
                "Gemma 4 compacto (3,1 GB): rápido e com suporte a visão (mmproj) para entender piadas visuais e contexto da cena."
            }
            Self::ModelPreset(ModelPreset::Gemma4_E4B) => {
                "Alta precisão (5,0 GB): traduções muito refinadas em português, mas exige mais memória de vídeo (8 GB+ recomendado)."
            }
            Self::ModelPreset(ModelPreset::Qwen35_2B) => {
                "Ultra leve (1,3 GB): baixa rápido e roda bem até só no processador (CPU), ideal para máquinas sem placa de vídeo."
            }

            // Target Lang
            Self::TargetLang(TargetLang::PtBr) => {
                "Traduz e adapta expressões, gírias e humor para Português do Brasil natural."
            }
            Self::TargetLang(TargetLang::En) => {
                "Traduz e localiza as legendas do clipe para Inglês natural."
            }
            Self::TargetLang(TargetLang::Es) => {
                "Traduz e localiza as legendas do clipe para Espanhol natural."
            }

            // Editorial Profiles
            Self::EditorialProfile(EditorialProfile::ShortFormMobile) => {
                "Short-form 9:16 (Recomendado): tradução enxuta para ler rápido no celular, linhas equilibradas e fonte sempre legível."
            }
            Self::EditorialProfile(EditorialProfile::FaithfulMirror) => {
                "Espelho 1:1: traduz de forma mais completa e imita posição, largura, cor e tamanho originais de cada bloco."
            }
            Self::EditorialProfile(EditorialProfile::ClassicCinema) => {
                "Cinema: ignora a bagunça visual do vídeo original e padroniza todas as legendas limpas na parte de baixo."
            }

            // Palettes — EVERY SINGLE ONE DISTINCT!
            Self::Palette(PalettePreset::CinemaAmber) => {
                "Cinema Âmbar: branco levemente quente com contorno escuro suave — muito agradável aos olhos em vídeos longos."
            }
            Self::Palette(PalettePreset::CleanWhite) => {
                "Branco Limpo: branco puro de alto contraste com contorno preto firme — estilo clássico de TikTok e Reels."
            }
            Self::Palette(PalettePreset::BroadcastBox) => {
                "Broadcast Box: texto branco dentro de uma caixa escura arredondada — garante leitura até sobre fundos muito claros."
            }
            Self::Palette(PalettePreset::NeonCyan) => {
                "Ciano Studio: branco azulado com borda azul-escura — visual moderno para vídeos de tecnologia e games."
            }
            Self::Palette(PalettePreset::EditorialWarm) => {
                "Editorial: creme elegante sobre tarja escura sutil — visual de documentário, entrevista ou corte de podcast."
            }
            Self::Palette(PalettePreset::HighContrastYellow) => {
                "Amarelo Clássico: legenda amarela estilo cinema antigo — se destaca facilmente sobre roupas brancas e céu claro."
            }

            // Position mode
            Self::PositionMode(PositionMode::FollowOriginalBBox) => {
                "Coloca cada legenda traduzida exatamente no lugar onde estava o texto original no vídeo."
            }
            Self::PositionMode(PositionMode::GlobalAligned) => {
                "Alinha todas as legendas juntas em uma posição fixa na tela (por exemplo, sempre centralizadas embaixo)."
            }

            // Text alignment
            Self::TextAlign(TextAlign::Left) => {
                "Alinha todas as linhas do texto à esquerda (útil em blocos de lista ou cantos esquerdos)."
            }
            Self::TextAlign(TextAlign::Center) => {
                "Centraliza todas as linhas do texto (padrão clássico e mais legível para legendas)."
            }
            Self::TextAlign(TextAlign::Right) => {
                "Alinha todas as linhas do texto à direita (útil para textos encostados na lateral direita)."
            }
            Self::TextAlign(TextAlign::Justify) => {
                "Justifica o bloco de texto nas duas margens na prévia e centraliza equilibradamente no .ASS final."
            }

            // Aspect ratios — EVERY SINGLE ONE DISTINCT!
            Self::Aspect(AspectPreset::Original) => {
                "Mantém o formato e a resolução originais do vídeo sem cortar nem adicionar bordas."
            }
            Self::Aspect(AspectPreset::Portrait9x16) => {
                "Vertical 9:16 (1080×1920): formato padrão tela cheia para TikTok, Instagram Reels e YouTube Shorts."
            }
            Self::Aspect(AspectPreset::Square1x1) => {
                "Quadrado 1:1 (1080×1080): formato clássico para feed do Instagram, LinkedIn e X."
            }
            Self::Aspect(AspectPreset::Landscape16x9) => {
                "Horizontal 16:9 (1920×1080): formato widescreen padrão para YouTube, TV e apresentações."
            }
            Self::Aspect(AspectPreset::Custom) => {
                "Personalizado: digite exatamente a largura e altura em pixels que você precisa."
            }

            // Fill modes — EVERY SINGLE ONE DISTINCT!
            Self::FillMode(FillMode::Crop) => {
                "Recortar (Crop): amplia o vídeo para preencher a tela inteira sem bordas (corta as laterais ou topo/base)."
            }
            Self::FillMode(FillMode::BlurFill) => {
                "Fundo Desfocado (Blur-Fill): mostra o vídeo inteiro sem cortar nada e preenche o espaço vazio com fundo borrado."
            }
            Self::FillMode(FillMode::SolidColor) => {
                "Barras Sólidas: mantém o vídeo inteiro sem cortar e preenche as sobras com barras pretas limpas."
            }

            // Export formats — EVERY SINGLE ONE DISTINCT!
            Self::ExportFormat(ExportFormat::Mp4H264) => {
                "MP4 H.264 (Recomendado): abre em literalmente qualquer celular, WhatsApp, Instagram, TikTok, TV ou navegador."
            }
            Self::ExportFormat(ExportFormat::Mp4H265) => {
                "MP4 H.265 (HEVC): arquivos ~35% menores com a mesma qualidade, mas alguns navegadores antigos não reproduzem."
            }
            Self::ExportFormat(ExportFormat::WebmVp9) => {
                "WebM VP9: formato aberto otimizado para web e Discord; demora um pouco mais para salvar."
            }
            Self::ExportFormat(ExportFormat::SoftSubMkv) => {
                "MKV com Legenda Selecionável: embute a legenda sem 'queimar' na imagem (dá para ligar/desligar no VLC/MPV)."
            }
            Self::ExportFormat(ExportFormat::AssOnly) => {
                "Salva apenas o arquivo de legenda estilizada (.ASS) sem recodificar o vídeo — instantâneo."
            }
            Self::ExportFormat(ExportFormat::SrtOnly) => {
                "Salva apenas a legenda simples em texto puro (.SRT) para enviar ao YouTube ou editores como Premiere/DaVinci."
            }

            // Video encoders — EVERY SINGLE ONE DISTINCT!
            Self::VideoEncoder(VideoEncoderChoice::CpuX264) => {
                "Processador (CPU): máxima qualidade e compatibilidade garantida em qualquer computador."
            }
            Self::VideoEncoder(VideoEncoderChoice::Nvenc) => {
                "Placa NVIDIA (NVENC): exporta bem mais rápido usando o chip de vídeo NVIDIA (requer GPU NVIDIA)."
            }
            Self::VideoEncoder(VideoEncoderChoice::Vaapi) => {
                "Aceleração Linux (VA-API): exporta mais rápido em GPUs Intel ou AMD no Linux."
            }

            // Scene 1 actions
            Self::UrlInput => {
                "Clique aqui para digitar ou colar (Ctrl+V) o link de um vídeo do Reddit, TikTok, YouTube, Instagram ou X."
            }
            Self::PasteUrl => {
                "Cola imediatamente o link que você acabou de copiar (Ctrl+C) no navegador."
            }
            Self::OpenLocalVideo => {
                "Abre um vídeo que já está salvo no seu computador (MP4, MKV, WebM ou MOV) sem precisar baixar nada."
            }
            Self::DownloadCta => {
                "Baixa o vídeo da internet junto com o título e informações do post, e avança para a próxima etapa."
            }
            Self::CancelJob => {
                "Interrompe com segurança a tarefa atual e devolve toda a memória do computador."
            }
            Self::ContinueCurrentVideo => {
                "Volta para a etapa de edição mantendo o vídeo que você já carregou."
            }
            Self::AdvancedIngest => {
                "Opções extras para usuários avançados (proxy, flags do yt-dlp e verificação de ferramentas instaladas)."
            }
            Self::ExtraYtDlpArgs => {
                "Argumentos extras enviados direto ao yt-dlp (ex.: --proxy ou --limit-rate). Deixe vazio no uso normal."
            }

            // Scene 2 actions
            Self::ImportSoftSub => {
                "O site já trouxe legendas prontas em texto. Clique para usá-las direto e pular a leitura automática na imagem."
            }
            Self::RoiInclude => {
                "Área Verde (Incluir): arraste no vídeo para dizer 'só procure legendas dentro deste quadrado'."
            }
            Self::RoiExclude => {
                "Área Vermelha (Ignorar): arraste sobre marcas d'água, logos ou estampas de camiseta para nunca traduzir aquilo."
            }
            Self::RoiClear => {
                "Apaga todas as áreas verdes e vermelhas desenhadas sobre o vídeo."
            }
            Self::OcrDetectCta => {
                "Escaneia o vídeo automaticamente para localizar todos os textos gravados na imagem (títulos, caixas e falas)."
            }
            Self::BlockSeek => {
                "Clique para pular o vídeo direto para o momento exato em que este texto aparece na tela."
            }
            Self::BlockToggle => {
                "Liga (✓) ou ignora (✕) este bloco — ótimo para descartar textos de camiseta, placas ou marcas d'água."
            }
            Self::CleanHardsubsCta => {
                "Apaga do vídeo os textos marcados como ativos (✓) usando o método escolhido acima."
            }
            Self::AdvancedOcr => {
                "Ajustes finos de leitura (quantos quadros por segundo analisar, margem de limpeza ou importar .SRT manual)."
            }
            Self::OcrFps => {
                "Quantas vezes por segundo o app lê o vídeo. 2.0 é ideal; aumente se houver legendas que piscam muito rápido."
            }
            Self::MaskDilation => {
                "Aumenta ou reduz a folga em pixels ao redor das letras apagadas (use maior se sobrar sombra do texto antigo)."
            }
            Self::ImportManualSub => {
                "Carrega um arquivo de legenda (.SRT, .ASS ou .VTT) que você já tem pronto no computador."
            }
            Self::NextToTranslate => {
                "Avança para a Etapa 3 para traduzir os blocos selecionados para português com IA local."
            }

            // Scene 3 actions
            Self::MiniPlayer => {
                "Prévia rápida do vídeo: clique para pausar/tocar ou clique em qualquer linha à direita para ver aquele momento."
            }
            Self::DownloadPresetGguf => {
                "Baixa este modelo de IA uma única vez para o seu computador (depois funciona 100% offline e de graça)."
            }
            Self::PickLocalGguf => {
                "Escolhe um arquivo .GGUF já salvo no SSD (se houver mmproj na mesma pasta, a visão ativa sozinha)."
            }
            Self::ContextBrief => {
                "Resumo do assunto, tom de voz e termos fixos do vídeo. Você pode editar antes de traduzir para guiar a IA."
            }
            Self::TranslateCta => {
                "Traduz todas as legendas ativas olhando o vídeo e o contexto inteiro (visão automática nos modelos compatíveis; 100% da GPU liberada ao fim)."
            }
            Self::NextToStudio => {
                "Avança para o Estúdio final para ajustar fonte, cores, formato (9:16) e exportar o vídeo."
            }
            Self::TranslationRowEdit => {
                "Edite livremente o texto traduzido em português desta linha e aperte Enter para confirmar."
            }
            Self::TranslationRowSelect => {
                "Clique para selecionar esta fala, revisar/editar a tradução acima e ver o momento exato no vídeo."
            }

            // Scene 4 & Canvas
            Self::StudioRailSubtitles => {
                "Abre o editor de texto e tempos das legendas (permite ajustar cada fala, escala e posição individualmente)."
            }
            Self::StudioRailExport => {
                "Abre as opções de exportação para salvar o vídeo final em MP4, WebM, MKV ou apenas a legenda."
            }
            Self::StudioRailStyle => {
                "Abre o painel de Estilo: perfil editorial (9:16/Cinema), cores prontas, fonte, tamanho e contorno."
            }
            Self::StudioRailAssFx => {
                "Abre Enquadramento & Efeitos: mudar proporção (9:16, 1:1, 16:9), tarja arredondada e fade suave."
            }
            Self::CloseDrawer => {
                "Recolhe este painel lateral para deixar o vídeo maior na tela."
            }
            Self::CanvasBeforeAfter => {
                "Alterna entre o vídeo original e o vídeo já limpo (sem as legendas antigas) para você comparar."
            }
            Self::CanvasBboxes => {
                "Mostra ou esconde as caixas coloridas ao redor de cada texto detectado no vídeo."
            }
            Self::CanvasPreview1to1 => {
                "Mostra o quadro exatamente como ficará no vídeo exportado final (usa o mesmo renderizador do export)."
            }
            Self::CanvasStageDetect => {
                "Clique direto em qualquer caixa no vídeo para ativar/ignorar aquele bloco, ou clique fora para Play/Pause."
            }
            Self::CanvasStageStudio => {
                "Arraste uma legenda no vídeo para mudar de lugar, clique direito para ignorar, ou clique fora para Play/Pause."
            }
            Self::CanvasStageGeneric => {
                "Prévia do vídeo: clique para tocar/pausar ou arraste a barra de tempo abaixo."
            }
            Self::TimelineScrubber => {
                "Clique ou arraste para navegar pelo vídeo (barras amarelas = texto original; verdes = já traduzido)."
            }
            Self::TransportPlay => {
                "Toca ou pausa o vídeo com som sincronizado (atalho: Barra de Espaço)."
            }
            Self::TransportStepFrame => {
                "Avança ou volta exatamente 1 quadro do vídeo para conferir sincronia perfeita (atalho: Setas ← / →)."
            }

            // Subtitles drawer
            Self::SubAddLine => {
                "Cria uma nova legenda manual exatamente no segundo atual do vídeo."
            }
            Self::SubToggleActive => {
                "Ativa (✓) ou esconde (✕) apenas este bloco no vídeo final sem precisar apagá-lo."
            }
            Self::SubPerBlockScale => {
                "Aumenta ou diminui o tamanho da fonte SOMENTE desta legenda, sem mexer nas outras."
            }
            Self::SubResetPos => {
                "Devolve esta legenda arrastada para a sua posição original automática."
            }
            Self::SubTiming => {
                "Define exatamente em qual segundo esta legenda entra e sai da tela."
            }
            Self::SubRawText => {
                "Texto original lido do vídeo (serve como referência para a tradução)."
            }
            Self::SubTransText => {
                "Texto final em português que vai aparecer no vídeo exportado."
            }
            Self::SubDelete => {
                "Remove definitivamente este bloco de legenda da lista."
            }
            Self::SubSelectRow => {
                "Seleciona esta legenda para editar acima e pula o vídeo para o instante exato dela."
            }

            // Style & Reframe/ASS FX
            Self::FontFamily => {
                "Troca a família da fonte usando qualquer fonte instalada no seu computador."
            }
            Self::FontSize => {
                "Ajusta o tamanho geral de todas as legendas do vídeo."
            }
            Self::AutoScaleBbox => {
                "Mantém títulos grandes e falas menores automaticamente, respeitando a hierarquia do vídeo original."
            }
            Self::MatchOrigTypo => {
                "Imita automaticamente a cor e o negrito de cada bloco original do vídeo."
            }
            Self::ReplaceOrigBoxBg => {
                "Quando o original tem tarja preta atrás do texto, apaga a tarja antiga e desenha uma nova no tamanho certo do PT-BR."
            }
            Self::SafeZoneGuide => {
                "Mostra na prévia onde ficam os botões do TikTok/Reels para sua legenda não ficar tampada (não sai no vídeo final)."
            }
            Self::ToggleBold => {
                "Deixa as letras mais grossas (negrito) para facilitar a leitura em telas pequenas."
            }
            Self::ToggleItalic => {
                "Inclina as letras em itálico (útil para pensamentos, citações ou narração)."
            }
            Self::OutlineWidth => {
                "Engrossa ou afina a borda escura ao redor das letras — borda mais forte melhora leitura em fundos claros."
            }
            Self::SaveStylePreset => {
                "Salva sua combinação atual de fonte, cores e efeitos para reutilizar nos próximos vídeos."
            }
            Self::LoadStylePreset => {
                "Aplica rapidamente o estilo visual que você salvou anteriormente."
            }
            Self::CustomResolution => {
                "Define manualmente largura e altura finais em pixels (sempre arredondado para número par)."
            }
            Self::VectorBackdrop => {
                "Coloca uma caixinha escura arredondada atrás de todas as legendas para máxima legibilidade."
            }
            Self::SubtlePop => {
                "Adiciona uma entrada suave e discreta (leve zoom) quando cada legenda aparece na tela."
            }
            Self::AssFade => {
                "Controla o tempo de surgimento e desaparecimento suave das legendas (0ms = corte seco instantâneo)."
            }
            Self::AdvancedAssFx => {
                "Opções extras para quem conhece tags manuais do formato .ASS (ex.: desfoque de borda)."
            }
            Self::GlobalAssTags => {
                "Tags avançadas do formato .ASS aplicadas a todas as legendas (deixe vazio se não precisar)."
            }

            // Export
            Self::ExportCrf => {
                "Qualidade do vídeo (menor = melhor qualidade e arquivo maior). 18 = excelente, 23 = leve para WhatsApp."
            }
            Self::ExportAudio => {
                "Escolhe qual trilha de áudio entra no vídeo final: Dublado PT-BR (da Etapa 4), Áudio Original ou Sem áudio."
            }
            Self::ExportCta => {
                "Escolhe onde salvar e gera o vídeo final pronto para compartilhar."
            }

            // Scene 4: Expressive PT-BR Dubbing (Optional)
            Self::NextToDubbing => {
                "Avança para a Etapa 4 (Dublagem IA opcional em PT-BR). Se quiser só legendas, basta clicar em Pular lá."
            }
            Self::DubTtsPreset(TtsPreset::Qwen3Tts17B) => {
                "Qwen3-TTS 1.7B (Recomendado): ótimo PT-BR e clonagem fiel do falante original usando apenas ~1,5 GB."
            }
            Self::DubTtsPreset(TtsPreset::Zonos3Mini) => {
                "ZONOS3-Mini: síntese rápida (~2,0 GB) com ajuste fino de velocidade e intensidade (volume) conforme a emoção."
            }
            Self::DubTtsPreset(TtsPreset::FishS2Pro) => {
                "Fish Audio S2 Pro: máxima expressividade (~6,3 GB), entende tags de atuação como [risada], [sussurro], [raiva] e [suspiro]."
            }
            Self::DubLocalGguf => {
                "Abre um modelo TTS .gguf já baixado no seu disco (detecta automaticamente o mmproj na mesma pasta)."
            }
            Self::DubKittenEmotions => {
                "Analisa o áudio original com Kitten-ASR ONNX para captar emoções, sussurros, risadas e ênfases só para dirigir a dublagem (nunca suja as legendas)."
            }
            Self::DubPreserveBg => {
                "Mantém música de fundo e efeitos sonoros do vídeo original com redução automática (auto-ducking) quando a voz dublada entra."
            }
            Self::DubBgVolume => {
                "Controla o volume da música/fundo por baixo da dublagem PT-BR (35% costuma ser o ponto ideal)."
            }
            Self::DubVoiceMode => {
                "Clona automaticamente a voz do falante original do vídeo, ou usa um arquivo WAV/MP3 seu como referência de timbre."
            }
            Self::DubGenerateCta => {
                "Extrai emoções (Kitten-ASR), sintetiza cada fala em PT-BR na GPU Vulkan e libera 100% da VRAM ao terminar."
            }
            Self::DubAuditionBlock => {
                "Ouve apenas esta fala dublada isoladamente para checar entonação, ritmo e pronúncia."
            }
            Self::DubRegenBlock => {
                "Regera somente esta fala (ótimo após ajustar pontuação ou reescrever uma palavra no roteiro falado)."
            }
            Self::DubScriptEdit => {
                "Edita o texto falado desta dublagem sem alterar o que aparece escrito na legenda do vídeo."
            }
            Self::DubToggleBlock => {
                "Liga ou desliga a voz dublada só para este bloco (títulos visuais como 'Jovens de 19 anos em 2005' são desmarcados automaticamente para não falar por cima da pessoa)."
            }
            Self::DubAudioAbSwitch => {
                "Alterna ao vivo entre o Áudio Original e a trilha Dublado PT-BR no mesmo instante do vídeo para comparar."
            }
        }
    }

    /// Rich, visual, Nintendo-Wii-inspired `F1` help card for plain-language deep clarity.
    pub fn card(self) -> HelpCard {
        match self {
            Self::CleanMethod(CleanMethod::MiganTight) => HelpCard {
                category: "LIMPEZA DE LEGENDAS",
                title: "MI-GAN IA — Apagador por Contorno (Recomendado)",
                summary: "Usa uma inteligência artificial leve (28 MB) que desenha uma máscara justa só em cima das letras antigas e recria o fundo atrás delas — sem criar borrões quadrados.",
                do_points: &[
                    "Melhor escolha padrão para TikTok, Reels, Shorts e clipes do Reddit.",
                    "Preserva mãos, dedos, rosto e roupas perto do texto original.",
                    "Baixa rápido (28 MB) e libera 100% da memória assim que termina.",
                ],
                avoid_points: &[
                    "Se sobrar uma borda muito larga em fundos complexos (ex.: parede de tijolos), teste o LaMa IA.",
                    "Leva alguns segundos a mais que o modo Backdrop ASS.",
                ],
                takeaway: "Na dúvida, deixe no MI-GAN IA: funciona muito bem em 90% dos clipes.",
                diagram: HelpDiagram::CleanComparison {
                    method: CleanMethod::MiganTight,
                },
            },
            Self::CleanMethod(CleanMethod::TemporalLama) => HelpCard {
                category: "LIMPEZA DE LEGENDAS",
                title: "LaMa IA — Preenchimento Neural Pesado",
                summary: "Uma rede neural maior (208 MB) especializada em reconstruir texturas grandes e complexas onde havia texto gravado na imagem.",
                do_points: &[
                    "Excelente quando o texto cobre áreas grandes com fundo detalhado (folhagens, estampa, objetos).",
                    "Reaproveita quadros limpos próximos para evitar piscadas.",
                ],
                avoid_points: &[
                    "Download inicial maior (208 MB) e processamento mais lento que o MI-GAN.",
                    "Desnecessário para legendas simples sobre fundos comuns.",
                ],
                takeaway: "Use o LaMa IA quando o MI-GAN deixar manchas visíveis em fundos difíceis.",
                diagram: HelpDiagram::CleanComparison {
                    method: CleanMethod::TemporalLama,
                },
            },
            Self::CleanMethod(CleanMethod::LamaPerFrame) => HelpCard {
                category: "LIMPEZA DE LEGENDAS",
                title: "LaMa Quadro a Quadro",
                summary: "Executa o modelo LaMa independentemente em cada quadro do vídeo, sem reaproveitar o preenchimento do quadro anterior.",
                do_points: &[
                    "Útil quando a câmera ou o personagem se movem muito rápido atrás da legenda.",
                ],
                avoid_points: &[
                    "É o modo local mais lento e pode ter leve tremulação entre quadros estáticos.",
                ],
                takeaway: "Prefira MI-GAN IA ou LaMa Contorno na maioria dos casos.",
                diagram: HelpDiagram::CleanComparison {
                    method: CleanMethod::LamaPerFrame,
                },
            },
            Self::CleanMethod(CleanMethod::PatchMatch) => HelpCard {
                category: "LIMPEZA DE LEGENDAS",
                title: "PatchMatch CPU — Rápido e Sem Baixar IA",
                summary: "Algoritmo clássico que roda 100% no processador copiando pedacinhos da imagem vizinha para tapar as letras originais.",
                do_points: &[
                    "Não precisa baixar nenhum modelo de IA nem ter placa de vídeo.",
                    "Muito bom em fundos lisos (paredes, céu, slides, tela de celular).",
                ],
                avoid_points: &[
                    "Pode borrar rostos, mãos ou objetos detalhados atrás do texto.",
                ],
                takeaway: "Ótimo quebra-galho offline/leve ou para vídeos de slides e fundo liso.",
                diagram: HelpDiagram::CleanComparison {
                    method: CleanMethod::PatchMatch,
                },
            },
            Self::CleanMethod(CleanMethod::AssBackdrop) => HelpCard {
                category: "LIMPEZA DE LEGENDAS",
                title: "Backdrop ASS — Tarja Escura Instantânea",
                summary: "Não modifica nem recodifica o vídeo original: simplesmente desenha uma tarja escura sólida por cima do texto antigo e escreve a tradução em cima.",
                do_points: &[
                    "Zero espera: termina em menos de 1 segundo.",
                    "Zero risco de artefatos de IA e ótima legibilidade em fundos caóticos.",
                ],
                avoid_points: &[
                    "Deixa uma faixa escura visível na tela mesmo que o original não tivesse caixa.",
                ],
                takeaway: "Escolha perfeita quando você quer velocidade máxima ou visual de tarja clássica.",
                diagram: HelpDiagram::CleanComparison {
                    method: CleanMethod::AssBackdrop,
                },
            },
            Self::CleanMethod(CleanMethod::UpstreamVsrUv) => HelpCard {
                category: "LIMPEZA DE LEGENDAS",
                title: "VSR uv (ProPainter Externo)",
                summary: "Aciona a ferramenta externa video-subtitle-remover (ProPainter) em Python via `uv` para vídeos com movimento intenso de câmera.",
                do_points: &[
                    "Usa fluxo óptico temporal para cenas difíceis com câmera mexendo muito.",
                ],
                avoid_points: &[
                    "Requer `uv` e ambiente Python configurado; bem mais lento e pesado que o MI-GAN nativo.",
                ],
                takeaway: "Modo especialista: só use se os métodos nativos acima não derem conta.",
                diagram: HelpDiagram::CleanComparison {
                    method: CleanMethod::UpstreamVsrUv,
                },
            },

            // Editorial Profiles
            Self::EditorialProfile(EditorialProfile::ShortFormMobile) => HelpCard {
                category: "ETIQUETA EDITORIAL",
                title: "Short-form 9:16 — Feito para Ler no Celular",
                summary: "Em vídeos curtos verticais (TikTok, Reels, Shorts), o espectador tem menos de 1,5 segundo para ler cada corte. Este perfil adapta o português para ser enxuto, grande e fácil de ler.",
                do_points: &[
                    "Pede à IA traduções naturais e concisas (±15% do tamanho original), evitando textão.",
                    "Equilibra as quebras de linha (sem deixar 1 palavra perdida na última linha).",
                    "Garante um tamanho mínimo legível e respeita a área dos botões do TikTok/Reels.",
                ],
                avoid_points: &[
                    "Pode encurtar um pouco frases muito longas para manter o ritmo de vídeo curto.",
                ],
                takeaway: "Perfil padrão ideal para quase todo clipe de redes sociais.",
                diagram: HelpDiagram::EditorialComparison {
                    profile: EditorialProfile::ShortFormMobile,
                },
            },
            Self::EditorialProfile(EditorialProfile::FaithfulMirror) => HelpCard {
                category: "ETIQUETA EDITORIAL",
                title: "Espelho 1:1 — Fidelidade Visual Máxima",
                summary: "Tenta replicar fielmente o layout original do clipe: posição exata, largura da caixa, cor e peso de cada bloco, com tradução mais completa.",
                do_points: &[
                    "Ideal para tutoriais, infográficos ou memes onde cada palavra precisa estar no lugar exato.",
                    "Preserva nuances técnicas sem enxugar o texto.",
                ],
                avoid_points: &[
                    "Como o português costuma ser 25% maior que o inglês, frases longas podem ocupar mais linhas.",
                ],
                takeaway: "Use quando fidelidade exata ao texto original importar mais que leitura rápida.",
                diagram: HelpDiagram::EditorialComparison {
                    profile: EditorialProfile::FaithfulMirror,
                },
            },
            Self::EditorialProfile(EditorialProfile::ClassicCinema) => HelpCard {
                category: "ETIQUETA EDITORIAL",
                title: "Cinema / Broadcast — Limpo na Parte de Baixo",
                summary: "Ignora cores, posições e fontes bagunçadas do vídeo original e padroniza todas as legendas limpas e centralizadas no terço inferior da tela.",
                do_points: &[
                    "Ótimo para entrevistas, documentários, trechos de filmes ou clipes com legendas originais feias.",
                    "Visual profissional uniforme do começo ao fim.",
                ],
                avoid_points: &[
                    "Não acompanha títulos flutuantes no meio ou topo da tela.",
                ],
                takeaway: "Escolha quando quiser padronizar tudo como legenda de filme/série.",
                diagram: HelpDiagram::EditorialComparison {
                    profile: EditorialProfile::ClassicCinema,
                },
            },

            // Models
            Self::ModelPreset(ModelPreset::Qwen35_4B) => HelpCard {
                category: "MODELO DE TRADUÇÃO IA",
                title: "Qwen3.5-4B (Recomendado · 2,74 GB)",
                summary: "Modelo local rápido e muito natural em Português do Brasil. Roda acelerado na sua placa de vídeo (Vulkan) e libera 100% da memória assim que termina.",
                do_points: &[
                    "Cabe tranquilamente em GPUs de 6 GB de VRAM.",
                    "Entende bem gírias, sarcasmo e ritmo de vídeos curtos.",
                ],
                avoid_points: &[
                    "Precisa baixar 2,74 GB na primeira vez (ou reaproveita automático se já tiver no LRC-Kara).",
                ],
                takeaway: "A escolha mais equilibrada para 95% dos usuários.",
                diagram: HelpDiagram::ModelMeters {
                    vram: "4–6 GB VRAM",
                    size: "2,74 GB",
                    speed_pct: 0.82,
                    quality_pct: 0.88,
                    vision: true,
                },
            },
            Self::ModelPreset(ModelPreset::Gemma4_E2B) => HelpCard {
                category: "MODELO DE TRADUÇÃO IA",
                title: "Gemma-4-E2B (Multimodal · 3,11 GB)",
                summary: "Modelo do Google com ótimo português e suporte nativo a visão (quando usado com mmproj) para olhar quadros do vídeo antes de traduzir.",
                do_points: &[
                    "Excelente para clipes com piadas visuais quando combinado com o arquivo mmproj.",
                    "Cabe em placas de vídeo de 6 GB.",
                ],
                avoid_points: &[
                    "Ligeiramente maior que o Qwen 4B quando inclui o módulo de visão.",
                ],
                takeaway: "Ótima alternativa ao Qwen quando o humor do vídeo depende do que aparece na imagem.",
                diagram: HelpDiagram::ModelMeters {
                    vram: "6 GB VRAM",
                    size: "3,11 GB",
                    speed_pct: 0.78,
                    quality_pct: 0.85,
                    vision: true,
                },
            },
            Self::ModelPreset(ModelPreset::Gemma4_E4B) => HelpCard {
                category: "MODELO DE TRADUÇÃO IA",
                title: "Gemma-4-E4B (Alta Precisão · 4,98 GB)",
                summary: "Versão maior do Gemma 4 voltada para traduções mais ricas e nuançadas em diálogos complexos, palestras e comédia sutil.",
                do_points: &[
                    "Maior precisão linguística e vocabulário mais natural em PT-BR.",
                ],
                avoid_points: &[
                    "Exige mais memória (recomendado 8 GB+ de VRAM; em placas de 6 GB pode ficar mais lento).",
                ],
                takeaway: "Use se tiver GPU de 8 GB+ e quiser qualidade máxima em diálogos difíceis.",
                diagram: HelpDiagram::ModelMeters {
                    vram: "8+ GB VRAM",
                    size: "4,98 GB",
                    speed_pct: 0.55,
                    quality_pct: 0.96,
                    vision: true,
                },
            },
            Self::ModelPreset(ModelPreset::Qwen35_2B) => HelpCard {
                category: "MODELO DE TRADUÇÃO IA",
                title: "Qwen3.5-2B (Ultra Leve · 1,28 GB)",
                summary: "Modelo compacto que baixa rápido e roda bem até sem placa de vídeo dedicada (só no processador).",
                do_points: &[
                    "Download pequeno (1,28 GB) e consumo mínimo de RAM.",
                    "Muito rápido para vídeos curtos e frases diretas.",
                ],
                avoid_points: &[
                    "Pode perder nuances em piadas muito sutis ou trocadilhos complexos.",
                ],
                takeaway: "Perfeito para notebooks leves ou computadores sem placa de vídeo.",
                diagram: HelpDiagram::ModelMeters {
                    vram: "CPU ou 2 GB",
                    size: "1,28 GB",
                    speed_pct: 0.96,
                    quality_pct: 0.72,
                    vision: false,
                },
            },

            // Cookies & Impersonate
            Self::CookieBrowser(_) => HelpCard {
                category: "DOWNLOAD & PRIVACIDADE",
                title: "Cookies do Navegador — Como Funciona?",
                summary: "Sites como Reddit, Instagram e X frequentemente bloqueiam downloads anônimos. Escolher seu navegador permite ao yt-dlp usar sua sessão local apenas para baixar o vídeo.",
                do_points: &[
                    "100% local: nenhuma senha ou cookie é enviado para terceiros.",
                    "Resolve quase todos os erros de 'Login required' ou conteúdo restrito.",
                ],
                avoid_points: &[
                    "Se você nunca usa aquele navegador, selecione 'Nenhum' ou o navegador onde costuma estar logado.",
                ],
                takeaway: "Deixe no navegador que você usa no dia a dia (ex.: Firefox).",
                diagram: HelpDiagram::IngestFlow { focus: "Cookies" },
            },
            Self::Impersonate(_) => HelpCard {
                category: "DOWNLOAD ANTI-BLOQUEIO",
                title: "Disfarce de Navegador (Impersonate TLS)",
                summary: "Alguns sites bloqueiam programas de download analisando a 'assinatura' da conexão. Esse recurso faz o download parecer um navegador comum abrindo a página.",
                do_points: &[
                    "Auto (Recomendado): ativa automaticamente só no Reddit, TikTok, Instagram, X e Bilibili.",
                    "Chrome: força o disfarce em qualquer site caso apareça erro 403.",
                ],
                avoid_points: &[
                    "Não precisa mexer se o modo Auto já estiver baixando seus links normalmente.",
                ],
                takeaway: "Mantenha em 'Auto' — ele só entra em ação quando o site exige.",
                diagram: HelpDiagram::IngestFlow {
                    focus: "Disfarce TLS",
                },
            },

            // ROI & Direct Canvas Curation
            Self::RoiInclude | Self::RoiExclude | Self::RoiClear | Self::BlockToggle | Self::CanvasStageDetect => HelpCard {
                category: "CURADORIA DE TEXTOS",
                title: "Escolhendo o que Traduzir (e o que Ignorar)",
                summary: "O leitor automático encontra qualquer texto na imagem — inclusive estampas de camiseta, placas ou marcas d'água. Você tem controle total em 1 clique.",
                do_points: &[
                    "Clique direto em qualquer caixa colorida no vídeo para ligar (✓) ou ignorar (✕) aquele texto.",
                    "Use '- Ignorar Zona' (vermelho) para excluir logos fixos do TikTok/Reels antes de escanear.",
                    "Blocos ignorados (marcados com X) NÃO são apagados nem traduzidos.",
                ],
                avoid_points: &[
                    "Evite rodar a limpeza antes de desmarcar estampas de roupa que você quer preservar.",
                ],
                takeaway: "Viu uma estampa de camiseta marcada? Um clique em cima da caixa e pronto: ela fica intacta!",
                diagram: HelpDiagram::RoiVisual,
            },

            // Reframe / Aspect / Fill
            Self::Aspect(asp) => HelpCard {
                category: "ENQUADRAMENTO",
                title: "Formato / Proporção do Vídeo Final",
                summary: "Permite transformar um vídeo horizontal (YouTube) em vertical (TikTok/Reels/Shorts), quadrado ou manter o formato original.",
                do_points: &[
                    "Original: mantém exatamente como foi baixado, sem cortes.",
                    "9:16: formato tela cheia ideal para celular (Reels, TikTok, Shorts).",
                ],
                avoid_points: &[
                    "Ao mudar de 16:9 para 9:16 com Crop, as laterais são cortadas — use Blur-Fill se quiser manter a cena inteira.",
                ],
                takeaway: "Para clipes que já são verticais, deixe em 'Original'.",
                diagram: HelpDiagram::ReframeVisual {
                    aspect_label: asp.label(),
                    fill_label: "Crop / Blur-Fill",
                },
            },
            Self::FillMode(fm) => HelpCard {
                category: "ENQUADRAMENTO",
                title: "Como Preencher o Espaço ao Mudar o Formato",
                summary: "Quando o formato final é diferente do vídeo original (ex.: vídeo largo virando vertical 9:16), escolha se prefere recortar ou preencher as sobras.",
                do_points: &[
                    "Crop: preenche toda a tela sem bordas (ótimo quando a ação está no centro).",
                    "Blur-Fill: mostra o vídeo inteiro sem cortar nada, com fundo desfocado elegante.",
                ],
                avoid_points: &[
                    "Evite Crop em vídeos onde há pessoas ou textos importantes perto das bordas laterais.",
                ],
                takeaway: "Blur-Fill é o mais seguro quando você não quer perder nada da imagem original.",
                diagram: HelpDiagram::ReframeVisual {
                    aspect_label: "16:9 → 9:16",
                    fill_label: fm.label(),
                },
            },

            // Scene 4: Expressive PT-BR Dubbing help cards
            Self::DubTtsPreset(preset) => {
                let (title, summary, vram, size, speed_pct, quality_pct, takeaway) = match preset {
                    TtsPreset::Qwen3Tts17B => (
                        "Qwen3-TTS 1.7B — Equilíbrio & Clonagem PT-BR",
                        "Modelo oficial ggml-org leve (~1,5 GB com vocoder) com ótimo sotaque brasileiro e clonagem zero-shot fiel ao falante original.",
                        "~2.5 GB",
                        "1.48 GB",
                        0.82,
                        0.88,
                        "Melhor escolha padrão para GPUs de 4 GB–8 GB.",
                    ),
                    TtsPreset::Zonos3Mini => (
                        "ZONOS3-Mini — Controle de Velocidade & Dinâmica",
                        "Arquitetura MoE rápida (~2,0 GB) que aceita comandos nativos de velocidade e loudness (LUFS) conforme a emoção detectada.",
                        "~3.0 GB",
                        "2.00 GB",
                        0.90,
                        0.82,
                        "Ideal quando há muitas falas rápidas ou variação de sussurro/grito.",
                    ),
                    TtsPreset::FishS2Pro => (
                        "Fish Audio S2 Pro — Máxima Expressividade Teatral",
                        "Modelo topo de linha (~6,3 GB, 44.1 kHz) que interpreta tags inline como [laughing], [whisper], [angry] e [sigh] extraídas pelo Kitten-ASR.",
                        "~7.5 GB",
                        "6.34 GB",
                        0.55,
                        0.98,
                        "Recomendado para GPUs com 8 GB+ de VRAM buscando dublagem cinematográfica.",
                    ),
                };
                HelpCard {
                    category: "MOTOR DE VOZ (TTS VULKAN)",
                    title,
                    summary,
                    do_points: &[
                        "Roda via llama-server Vulkan efêmero — fecha automaticamente e devolve 100% da VRAM.",
                        "Baixa uma única vez para ~/.local/share/clip-auto-translate/models/tts.",
                    ],
                    avoid_points: &[
                        "Evite Fish S2 Pro em GPUs abaixo de 8 GB (use Qwen3-TTS 1.7B ou ZONOS3-Mini).",
                    ],
                    takeaway,
                    diagram: HelpDiagram::ModelMeters {
                        vram,
                        size,
                        speed_pct,
                        quality_pct,
                        vision: false,
                    },
                }
            }
            Self::DubKittenEmotions => HelpCard {
                category: "DIREÇÃO EMOCIONAL (KITTEN-ASR)",
                title: "Extração de Emoções do Áudio Original",
                summary: "Usa o Kitten-ASR Enhanced ONNX (reaproveitando sua instalação local se existir) para detectar emoções, sussurros, risadas, suspiros e ênfases em cada fala.",
                do_points: &[
                    "Evita dublagens robóticas e monótonas preservando a intenção do locutor original.",
                    "As anotações ficam isoladas na dublagem — NUNCA aparecem escritas na legenda .ASS/.SRT.",
                ],
                avoid_points: &[
                    "Em vídeos sem fala humana (só música + texto na tela), você pode desligar para pular direto ao TTS.",
                ],
                takeaway: "Reuso zero-copy do modelo local (~1.2 GB) quando já instalado no sistema.",
                diagram: HelpDiagram::ImpactCompare {
                    bad_label: "Dublagem sem direção",
                    bad_desc: "Voz plana lendo texto seco sem emoção",
                    good_label: "Com Kitten-ASR",
                    good_desc: "Badges [Empolgado]/[Sussurro] dirigem o TTS",
                },
            },
            Self::DubPreserveBg | Self::DubBgVolume => HelpCard {
                category: "MIXAGEM & AUTO-DUCKING",
                title: "Preservar Música & Efeitos de Fundo",
                summary: "Atenua a banda vocal original para manter batida, trilha e SFX vivos por baixo da dublagem PT-BR, reduzindo o fundo automaticamente (sidechain) quando a voz entra.",
                do_points: &[
                    "30%–40% de volume de fundo mantém o clima original do clipe sem brigar com a voz.",
                    "Tudo é mixado localmente via FFmpeg em 44.1 kHz estéreo.",
                ],
                avoid_points: &[
                    "Se o vídeo original tiver apenas uma pessoa falando sem música, você pode desligar para voz 100% seca.",
                ],
                takeaway: "Auto-ducking garante clareza de rádio/estúdio automaticamente.",
                diagram: HelpDiagram::ImpactCompare {
                    bad_label: "Substituir áudio seco",
                    bad_desc: "Silêncio estranho entre falas, perde a música",
                    good_label: "Fundo + Auto-ducking",
                    good_desc: "Música respira nas pausas e abaixa na fala",
                },
            },
            Self::DubVoiceMode | Self::DubLocalGguf => HelpCard {
                category: "TIMBRE & MODELO LOCAL",
                title: "Clonagem Zero-Shot ou Amostra Personalizada",
                summary: "No modo padrão, o app escolhe automaticamente o trecho mais limpo (3–8s) da voz do clipe para clonar o timbre em português. Ou selecione qualquer WAV/MP3 seu.",
                do_points: &[
                    "Clonar Voz Original funciona muito bem em vlogs, tutoriais e memes narrados.",
                    "Você também pode apontar um arquivo .gguf de TTS já existente no seu computador.",
                ],
                avoid_points: &[
                    "Amostras com muita música alta podem deixar o timbre menos limpo; use um trecho curto e claro.",
                ],
                takeaway: "A referência de voz é enviada localmente ao llama-server e apagada ao fechar a sessão.",
                diagram: HelpDiagram::IngestFlow {
                    focus: "Amostra 3–8s → Clonagem PT-BR",
                },
            },
            Self::DubGenerateCta
            | Self::DubAuditionBlock
            | Self::DubRegenBlock
            | Self::DubScriptEdit
            | Self::DubToggleBlock
            | Self::DubAudioAbSwitch
            | Self::NextToDubbing => HelpCard {
                category: "FLUXO DE DUBLAGEM PT-BR",
                title: "Gerar, Comparar A/B e Ajustar Fala por Fala",
                summary: "Gere todas as falas em 1 clique com ajuste isócrono suave (atempo) para caber no tempo exato da cena. Depois ouça cada bloco (▶), edite pontuação e regere só o que quiser (↻).",
                do_points: &[
                    "Use 'Áudio Original | Dublado PT-BR' sobre o vídeo para comparar em tempo real.",
                    "Editar o roteiro falado na Etapa 4 NÃO altera a legenda visual da Etapa 3/5.",
                ],
                avoid_points: &[
                    "Não precisa esperar regerar o vídeo inteiro para corrigir uma única palavra — use ↻ no bloco.",
                ],
                takeaway: "Etapa 100% opcional: clique em 'Pular para Estúdio' se quiser exportar só legendado.",
                diagram: HelpDiagram::WorkflowSteps { active_step: 4 },
            },

            // Export CRF / Format / Encoder
            Self::ExportCrf | Self::ExportFormat(_) | Self::VideoEncoder(_) | Self::ExportCta => HelpCard {
                category: "EXPORTAÇÃO FINAL",
                title: "Qualidade (CRF), Formato e Velocidade ao Salvar",
                summary: "O CRF controla o equilíbrio entre nitidez e tamanho do arquivo: quanto MENOR o número, maior a qualidade (e maior o arquivo).",
                do_points: &[
                    "MP4 H.264 + CRF 19: funciona em qualquer celular, WhatsApp, Instagram e navegador com ótima nitidez.",
                    "NVENC (NVIDIA) ou VA-API (AMD/Intel) aceleram a exportação em vídeos mais longos.",
                ],
                avoid_points: &[
                    "CRF abaixo de 16 gera arquivos gigantes sem ganho visível no celular.",
                    "MKV Soft-Sub não funciona direto em WhatsApp/Instagram (use MP4 para redes sociais).",
                ],
                takeaway: "Receita infalível para redes sociais: MP4 H.264 · CRF 19 · Áudio ligado.",
                diagram: HelpDiagram::QualityScale {
                    highlight: "19 = Equilibrado ✓",
                },
            },

            // Scene Overviews
            Self::Scene(scene) => {
                let (title, summary, do_p, av_p, take) = match scene {
                    AppScene::Ingest => (
                        "Etapa 1 — Baixar ou Abrir Vídeo",
                        "Traz o clipe (da web ou do disco) e extrai título/metadados para contextualizar a tradução.",
                        &[
                            "Passo a Passo: revisa cada tela (recomendado para clipes com estampas ou texto complexo).",
                            "Modo Expresso: baixa, limpa e traduz tudo em 1 clique.",
                        ][..],
                        &[
                            "Se Reddit/Instagram bloquear, selecione o navegador onde você está logado em Cookies.",
                        ][..],
                        "Cole o link, clique em Baixar e o clipe abre limpo na Etapa 2.",
                    ),
                    AppScene::DetectClean => (
                        "Etapa 2 — Detectar & Apagar Legendas Originais",
                        "Lê os textos gravados na imagem, deixa você desmarcar estampas/logos e apaga os originais.",
                        &[
                            "Clique direto nas caixas no vídeo para ignorar estampas de camiseta antes de limpar.",
                            "Limpe sempre que houver hardsubs — senão o PT-BR fica escrito em cima do inglês.",
                        ][..],
                        &[
                            "Soft-sub do Reddit/TikTok costuma ser transcrição ASR ruim e NÃO apaga textos da imagem.",
                        ][..],
                        "Fluxo certo: Detectar → Desmarcar ruído → Limpar com MI-GAN IA.",
                    ),
                    AppScene::TranslateAi => (
                        "Etapa 3 — Localização Contextual (IA Local)",
                        "Traduz todos os blocos ativos entendendo o contexto do vídeo inteiro, 100% offline na GPU.",
                        &[
                            "Perfil Short-form 9:16 gera PT-BR enxuto que não encolhe a fonte no celular.",
                            "Clique em qualquer linha à direita para ajustar uma piada manualmente.",
                        ][..],
                        &[
                            "Gemma 4 E4B pede 8 GB+ de VRAM; em GPUs de 6 GB prefira Qwen3.5-4B.",
                        ][..],
                        "A VRAM é 100% liberada assim que a tradução termina.",
                    ),
                    AppScene::DubbingAi => (
                        "Etapa 4 — Dublagem Expressiva PT-BR (Opcional)",
                        "Combina emoções extraídas do áudio original (Kitten-ASR) com síntese neural Vulkan (Qwen3-TTS / ZONOS3 / Fish S2) e clonagem de voz.",
                        &[
                            "As tags de emoção ([raiva], [sussurro], [risada]) dirigem apenas a voz — suas legendas ficam 100% limpas.",
                            "Use o seletor Original | Dublado PT-BR acima do vídeo para comparar antes de exportar.",
                        ][..],
                        &[
                            "Quer entregar só vídeo legendado? Clique em 'Pular para Estúdio' sem nenhum bloqueio.",
                        ][..],
                        "Cada motor (Kitten-ASR e llama-server /tts) roda em sequência e libera 100% da VRAM.",
                    ),
                    AppScene::StudioExport => (
                        "Etapa 5 — Estúdio Visual & Export",
                        "Refina fonte, cores, formato (9:16/1:1/16:9), trilha de áudio (Dublado ou Original) e gera o MP4 final.",
                        &[
                            "Arraste qualquer legenda direto no vídeo para ajustar a posição só daquele bloco.",
                            "Ligue 'Preview 1:1 libass' para conferir a nitidez exata antes de exportar.",
                        ][..],
                        &[
                            "Evite texto sobre as faixas vermelhas do Safe-Zone (botões e legenda do TikTok/Reels).",
                        ][..],
                        "Padrão seguro para postar: MP4 H.264 · CRF 19 · trilha Dublado PT-BR ou Original.",
                    ),
                };
                HelpCard {
                    category: "ETAPA DO FLUXO",
                    title,
                    summary,
                    do_points: do_p,
                    avoid_points: av_p,
                    takeaway: take,
                    diagram: HelpDiagram::WorkflowSteps {
                        active_step: scene.step_number(),
                    },
                }
            }

            // Soft-sub honest warning
            Self::ImportSoftSub => HelpCard {
                category: "LEGENDA DA PLATAFORMA",
                title: "Importar Soft-Sub (Pular OCR)",
                summary: "Usa a legenda de texto embutida pelo site em vez de ler o texto gravado na imagem.",
                do_points: &[
                    "Útil no YouTube quando o criador enviou legenda humana revisada e NÃO há texto queimado no vídeo.",
                ],
                avoid_points: &[
                    "No Reddit/TikTok quase sempre é ASR automática cheia de erros (ex.: 'chat UPT') e NÃO apaga hardsubs.",
                ],
                takeaway: "Se o vídeo já tem texto gravado na imagem, ignore este botão e rode o OCR.",
                diagram: HelpDiagram::ImpactCompare {
                    bad_label: "✕ Soft-Sub sobre Hardsub",
                    bad_desc: "PT-BR escrito em cima do inglês + erros de ASR",
                    good_label: "✓ OCR + MI-GAN IA",
                    good_desc: "Apaga o texto original e posiciona o PT-BR limpo",
                },
            },

            // Preview 1:1 libass
            Self::CanvasPreview1to1 => HelpCard {
                category: "PRÉVIA EXATA",
                title: "Preview 1:1 libass",
                summary: "Renderiza o quadro atual com o mesmo motor do export final (ffmpeg + libass).",
                do_points: &[
                    "Mostra tamanho de fonte, contorno, sombra e tarja com 100% de fidelidade ao MP4.",
                ],
                avoid_points: &[
                    "Arrastar a timeline fica um pouco mais lento enquanto ligado — desligue para navegar rápido.",
                ],
                takeaway: "Deixe desligado editando e ligue no final para bater o olho antes de exportar.",
                diagram: HelpDiagram::ImpactCompare {
                    bad_label: "Prévia rápida",
                    bad_desc: "Scrubbing instantâneo (~60fps), leve diferença de fonte",
                    good_label: "✓ Preview 1:1 libass",
                    good_desc: "Idêntico pixel-a-pixel ao arquivo MP4 exportado",
                },
            },

            // Replace original pill box
            Self::ReplaceOrigBoxBg | Self::VectorBackdrop => HelpCard {
                category: "TARJA & FUNDO",
                title: "Tarja Vetorial PT-BR (\\p1)",
                summary: "Substitui a pílula/tarja antiga por uma caixa arredondada nova dimensionada exatamente para o português.",
                do_points: &[
                    "Evita que uma tradução um pouco mais longa vaze para fora da caixinha preta original.",
                    "Garante contraste alto mesmo sobre fundos claros ou agitados.",
                ],
                avoid_points: &[
                    "Em vídeos sem caixa atrás do texto, ligar 'Caixa vetorial' global adiciona tarja em todas as falas.",
                ],
                takeaway: "Deixe 'Substituir tarja' ligado; só ligue 'Caixa global' se o fundo dificultar leitura.",
                diagram: HelpDiagram::ImpactCompare {
                    bad_label: "✕ Tarja antiga fixa",
                    bad_desc: "Texto PT-BR vaza nas bordas da caixa em inglês",
                    good_label: "✓ Tarja ajustada ao PT-BR",
                    good_desc: "Caixa limpa sob medida para a tradução",
                },
            },

            // Safe-Zone guide
            Self::SafeZoneGuide => HelpCard {
                category: "SAFE-ZONE 9:16",
                title: "Guias de Área Segura (TikTok / Reels)",
                summary: "Exibe na prévia onde ficam os botões de curtir/comentar e a legenda da plataforma.",
                do_points: &[
                    "Evita que suas legendas fiquem escondidas atrás da interface do TikTok, Reels ou Shorts.",
                    "É apenas guia visual no Estúdio — nunca sai gravado no vídeo final.",
                ],
                avoid_points: &[
                    "Não tem efeito em vídeos horizontais 16:9.",
                ],
                takeaway: "Mantenha suas falas fora das faixas vermelhas translúcidas.",
                diagram: HelpDiagram::EditorialComparison {
                    profile: EditorialProfile::ShortFormMobile,
                },
            },

            // OCR FPS & Dilation
            Self::OcrFps | Self::MaskDilation => HelpCard {
                category: "AJUSTE FINO OCR / LIMPEZA",
                title: "FPS de Leitura & Folga da Máscara",
                summary: "Controla a frequência de leitura do OCR e a margem extra em pixels ao apagar as letras antigas.",
                do_points: &[
                    "FPS 2.0 pega quase toda legenda; suba para 3.0–4.0 só se o vídeo tiver cortes relâmpago.",
                    "Aumente a dilatação (+2px) se sobrar sombra/halo escuro das letras antigas.",
                ],
                avoid_points: &[
                    "Dilatação alta demais (18+ px) aumenta a área apagada e pode invadir mãos ou rosto.",
                ],
                takeaway: "Sweet spot: 2.0 FPS e dilatação entre 8–10 px.",
                diagram: HelpDiagram::CleanComparison {
                    method: CleanMethod::MiganTight,
                },
            },

            // Per-block studio fine tuning
            Self::SubPerBlockScale | Self::SubResetPos | Self::CanvasStageStudio => HelpCard {
                category: "AJUSTE POR BLOCO",
                title: "Mover e Escalar um Único Bloco",
                summary: "Permite reposicionar (arrastando no vídeo) ou aumentar/diminuir só uma legenda sem alterar as outras.",
                do_points: &[
                    "Ideal quando uma única piada ficou em cima do rosto ou pequena demais.",
                    "Clique direito em qualquer bloco no vídeo para escondê-lo na hora.",
                ],
                avoid_points: &[
                    "Para mudar o tamanho de todas as legendas juntas, use o painel 'Estilo' à direita.",
                ],
                takeaway: "Arraste no vídeo para mover · 'Reset Pos' volta ao automático.",
                diagram: HelpDiagram::RoiVisual,
            },

            // Typography & Palettes
            Self::Palette(_) | Self::FontFamily | Self::FontSize | Self::AutoScaleBbox | Self::MatchOrigTypo | Self::OutlineWidth | Self::ToggleBold | Self::ToggleItalic | Self::PositionMode(_) | Self::TextAlign(_) => HelpCard {
                category: "TIPOGRAFIA & LEGIBILIDADE",
                title: "Estilo Visual das Legendas",
                summary: self.status_hint(),
                do_points: &[
                    "Negrito + contorno escuro (2.2–3.0) garante leitura instantânea em telas de celular.",
                    "'Auto-escala' mantém títulos grandes e falas menores automaticamente.",
                ],
                avoid_points: &[
                    "Fontes muito finas ou sem contorno somem sobre roupas brancas e cenários claros.",
                ],
                takeaway: "Branco Limpo ou Cinema Âmbar + Bold + Contorno 2.6 nunca falham.",
                diagram: HelpDiagram::EditorialComparison {
                    profile: EditorialProfile::ShortFormMobile,
                },
            },

            // Workflow modes
            Self::WorkflowMode(mode) => HelpCard {
                category: "MODO DE TRABALHO",
                title: mode.label(),
                summary: self.status_hint(),
                do_points: &[
                    "Passo a Passo: ideal quando o vídeo tem estampas de camiseta ou exige revisão antes de limpar.",
                    "Modo Expresso: ótimo para clipes limpos onde você quer tudo pronto em 1 clique.",
                ],
                avoid_points: &[
                    "No Modo Expresso, estampas grandes podem ser traduzidas automaticamente até você desmarcá-las no Estúdio.",
                ],
                takeaway: "Use Passo a Passo para controle total; Expresso para velocidade máxima.",
                diagram: HelpDiagram::WorkflowSteps { active_step: 1 },
            },

            // Context Brief & Translation
            Self::ContextBrief | Self::TranslateCta | Self::TranslationRowEdit | Self::TranslationRowSelect => HelpCard {
                category: "TRADUÇÃO CONTEXTUAL",
                title: "Briefing & Tradução em 2 Passes",
                summary: self.status_hint(),
                do_points: &[
                    "Passe 1 entende tema, tom e piadas do vídeo inteiro; Passe 2 traduz cada bloco com consistência.",
                    "Edite o Briefing antes de traduzir para fixar gírias, nomes próprios ou tom (ex.: mais informal).",
                ],
                avoid_points: &[
                    "Traduzir sem desmarcar estampas/ruído faz a IA gastar tempo em texto irrelevante.",
                ],
                takeaway: "Um briefing curto de 2 linhas já eleva muito a naturalidade do PT-BR.",
                diagram: HelpDiagram::WorkflowSteps { active_step: 3 },
            },

            // All remaining direct controls (concise, high-signal, zero meta-fluff)
            other => HelpCard {
                category: "DETALHE DO CONTROLE",
                title: "Resumo Rápido",
                summary: other.status_hint(),
                do_points: &[
                    "O arquivo de vídeo original nunca é modificado — todas as alterações são reversíveis.",
                ],
                avoid_points: &[
                    "Ao cancelar uma tarefa pesada em andamento, aguarde 1s para a memória ser liberada.",
                ],
                takeaway: "Experimente e confira o resultado direto no canvas central.",
                diagram: HelpDiagram::ImpactCompare {
                    bad_label: "Original intacto",
                    bad_desc: "Seu vídeo fonte nunca é sobrescrito",
                    good_label: "✓ Edição não-destrutiva",
                    good_desc: "Ajuste à vontade antes de exportar",
                },
            },
        }
    }
}

/// Render the calm, zero-fluff Wii-Safety-inspired visual `F1` help modal.
pub fn render_help_modal(topic: HelpTopic, cx: &mut Context<StudioApp>) -> impl IntoElement {
    let card = topic.card();

    div()
        .id("help-modal-backdrop")
        .absolute()
        .inset_0()
        .bg(rgba(0x050608D8))
        .flex()
        .items_center()
        .justify_center()
        .p_6()
        .on_mouse_down(
            MouseButton::Left,
            cx.listener(|this, _, _, cx| {
                this.active_help_topic = None;
                cx.notify();
            }),
        )
        .child(
            div()
                .id("help-modal-card")
                .w(px(620.0))
                .max_h(px(640.0))
                .rounded_xl()
                .bg(rgb(L2_DRAWER))
                .border_1()
                .border_color(rgb(ACCENT))
                .p_5()
                .flex()
                .flex_col()
                .gap_3()
                .overflow_y_scroll()
                // Swallow clicks inside the card so only clicking outside closes it
                .on_mouse_down(MouseButton::Left, |_, _, cx| {
                    cx.stop_propagation();
                })
                // Header: Category pill + Title + single clean Esc close button
                .child(
                    div()
                        .flex()
                        .items_start()
                        .justify_between()
                        .gap_3()
                        .child(
                            div()
                                .flex()
                                .flex_col()
                                .items_start()
                                .gap_1()
                                .child(
                                    div()
                                        .px_2()
                                        .py(px(2.0))
                                        .rounded_sm()
                                        .bg(rgb(ACCENT_SOFT))
                                        .text_size(px(10.0))
                                        .font_weight(gpui::FontWeight::BOLD)
                                        .text_color(rgb(ACCENT))
                                        .child(card.category),
                                )
                                .child(
                                    div()
                                        .text_lg()
                                        .font_weight(gpui::FontWeight::BOLD)
                                        .text_color(rgb(TEXT_PRIMARY))
                                        .child(card.title),
                                ),
                        )
                        .child(
                            div()
                                .id("help-modal-close-x")
                                .px_2p5()
                                .py_1()
                                .rounded_md()
                                .cursor_pointer()
                                .bg(rgb(L3_SURFACE))
                                .border_1()
                                .border_color(rgb(BORDER_CONTROL))
                                .text_xs()
                                .text_color(rgb(TEXT_SECONDARY))
                                .hover(|s| s.bg(rgb(L3_SURFACE_HOVER)))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.active_help_topic = None;
                                    cx.notify();
                                }))
                                .child("✕ Esc"),
                        ),
                )
                // Visual Schematic Box
                .child(
                    div()
                        .w_full()
                        .p_3()
                        .rounded_lg()
                        .bg(rgb(L1_CHROME))
                        .border_1()
                        .border_color(rgb(BORDER_DIVIDER))
                        .child(render_help_diagram(card.diagram)),
                )
                // Punchy 1-line TL;DR
                .child(
                    div()
                        .text_sm()
                        .text_color(rgb(TEXT_PRIMARY))
                        .child(card.summary),
                )
                // Side-by-side Do (✓) vs Watch-out (✕) comparison cards
                .child(
                    div()
                        .w_full()
                        .flex()
                        .gap_3()
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .p_3()
                                .rounded_lg()
                                .bg(rgb(SUCCESS_BG))
                                .border_1()
                                .border_color(rgb(SUCCESS))
                                .flex()
                                .flex_col()
                                .gap_1p5()
                                .child(
                                    div()
                                        .text_xs()
                                        .font_weight(gpui::FontWeight::BOLD)
                                        .text_color(rgb(SUCCESS))
                                        .child("✓  Use quando"),
                                )
                                .children(card.do_points.iter().map(|pt| {
                                    div()
                                        .w_full()
                                        .text_xs()
                                        .text_color(rgb(TEXT_PRIMARY))
                                        .child(format!("• {}", pt))
                                })),
                        )
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .p_3()
                                .rounded_lg()
                                .bg(rgb(DANGER_BG))
                                .border_1()
                                .border_color(rgb(DANGER))
                                .flex()
                                .flex_col()
                                .gap_1p5()
                                .child(
                                    div()
                                        .text_xs()
                                        .font_weight(gpui::FontWeight::BOLD)
                                        .text_color(rgb(0xFF9E99))
                                        .child("✕  Evite se"),
                                )
                                .children(card.avoid_points.iter().map(|pt| {
                                    div()
                                        .w_full()
                                        .text_xs()
                                        .text_color(rgb(TEXT_PRIMARY))
                                        .child(format!("• {}", pt))
                                })),
                        ),
                )
                // Bright Cyan Wii-inspired Verdict Bar (zero footer clutter!)
                .child(
                    div()
                        .w_full()
                        .px_3()
                        .py_2p5()
                        .rounded_md()
                        .bg(rgba(0x123048DD))
                        .border_l_2()
                        .border_color(rgb(0x4FC3F7))
                        .text_sm()
                        .font_weight(gpui::FontWeight::SEMIBOLD)
                        .text_color(rgb(0x7FD8FF))
                        .child(card.takeaway),
                ),
        )
}

fn meter_row(label: &'static str, pct: f32, color: u32) -> gpui::Div {
    div()
        .w_full()
        .flex()
        .items_center()
        .gap_2()
        .child(
            div()
                .w(px(135.0))
                .text_xs()
                .text_color(rgb(TEXT_SECONDARY))
                .child(label),
        )
        .child(
            div()
                .flex_1()
                .h(px(8.0))
                .rounded_full()
                .bg(rgb(TRACK_BG))
                .overflow_hidden()
                .child(
                    div()
                        .h_full()
                        .w(gpui::relative(pct.clamp(0.08, 1.0)))
                        .rounded_full()
                        .bg(rgb(color)),
                ),
        )
}

fn render_help_diagram(diagram: HelpDiagram) -> gpui::Div {
    match diagram {
        HelpDiagram::CleanComparison { method } => {
            let (speed, quality, hands, mode_tag) = match method {
                CleanMethod::MiganTight => (0.78, 0.90, 0.96, "Máscara Justa · 28 MB"),
                CleanMethod::TemporalLama => (0.42, 0.94, 0.92, "Neural Pesada · 208 MB"),
                CleanMethod::LamaPerFrame => (0.28, 0.92, 0.90, "Quadro a Quadro · 208 MB"),
                CleanMethod::PatchMatch => (0.90, 0.58, 0.50, "100% CPU · 0 MB"),
                CleanMethod::AssBackdrop => (1.00, 0.80, 0.85, "Tarja Sólida · Instantâneo"),
                CleanMethod::UpstreamVsrUv => (0.22, 0.95, 0.92, "ProPainter Externo (uv)"),
            };
            div()
                .flex()
                .items_center()
                .gap_4()
                .child(
                    // Left visual mini-comparison (Wii-style ✕ vs ✓)
                    div()
                        .w(px(230.0))
                        .flex()
                        .gap_2()
                        .child(
                            div()
                                .flex_1()
                                .p_2()
                                .rounded_md()
                                .bg(rgb(L0_CANVAS))
                                .border_1()
                                .border_color(rgb(DANGER))
                                .flex()
                                .flex_col()
                                .items_center()
                                .gap_1()
                                .child(
                                    div()
                                        .text_xs()
                                        .font_weight(gpui::FontWeight::BOLD)
                                        .text_color(rgb(DANGER))
                                        .child("✕ Retângulo"),
                                )
                                .child(
                                    div()
                                        .w_full()
                                        .h(px(34.0))
                                        .rounded_sm()
                                        .bg(rgb(L3_SURFACE))
                                        .flex()
                                        .items_center()
                                        .justify_center()
                                        .text_size(px(10.0))
                                        .text_color(rgb(TEXT_MUTED))
                                        .child("borra mão/queixo"),
                                ),
                        )
                        .child(
                            div()
                                .flex_1()
                                .p_2()
                                .rounded_md()
                                .bg(rgb(L0_CANVAS))
                                .border_1()
                                .border_color(rgb(SUCCESS))
                                .flex()
                                .flex_col()
                                .items_center()
                                .gap_1()
                                .child(
                                    div()
                                        .text_xs()
                                        .font_weight(gpui::FontWeight::BOLD)
                                        .text_color(rgb(SUCCESS))
                                        .child("✓ Contorno"),
                                )
                                .child(
                                    div()
                                        .w_full()
                                        .h(px(34.0))
                                        .rounded_sm()
                                        .bg(rgb(SUCCESS_BG))
                                        .flex()
                                        .items_center()
                                        .justify_center()
                                        .text_size(px(10.0))
                                        .text_color(rgb(SUCCESS))
                                        .child("fundo limpo"),
                                ),
                        ),
                )
                .child(
                    div()
                        .flex_1()
                        .flex()
                        .flex_col()
                        .gap_1p5()
                        .child(
                            div()
                                .text_xs()
                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                .text_color(rgb(HINT_YELLOW))
                                .child(mode_tag),
                        )
                        .child(meter_row("Velocidade", speed, ACCENT))
                        .child(meter_row("Qualidade do fundo", quality, SUCCESS))
                        .child(meter_row("Preserva mãos/rosto", hands, 0x4FC3F7)),
                )
        }
        HelpDiagram::ModelMeters {
            vram,
            size,
            speed_pct,
            quality_pct,
            vision,
        } => div()
            .flex()
            .flex_col()
            .gap_2()
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap_2()
                    .child(
                        div()
                            .px_2()
                            .py_0p5()
                            .rounded_sm()
                            .bg(rgb(ACCENT_SOFT))
                            .text_xs()
                            .text_color(rgb(ACCENT))
                            .child(format!("Tamanho: {}", size)),
                    )
                    .child(
                        div()
                            .px_2()
                            .py_0p5()
                            .rounded_sm()
                            .bg(rgb(L3_SURFACE))
                            .text_xs()
                            .text_color(rgb(TEXT_PRIMARY))
                            .child(format!("Memória ideal: {}", vram)),
                    )
                    .child(
                        div()
                            .px_2()
                            .py_0p5()
                            .rounded_sm()
                            .bg(rgb(if vision { SUCCESS_BG } else { L3_SURFACE }))
                            .text_xs()
                            .text_color(rgb(if vision { SUCCESS } else { TEXT_MUTED }))
                            .child(if vision {
                                "✓ Suporta visão (mmproj)"
                            } else {
                                "Somente texto"
                            }),
                    ),
            )
            .child(meter_row("Velocidade", speed_pct, ACCENT))
            .child(meter_row("Naturalidade PT-BR", quality_pct, SUCCESS)),
        HelpDiagram::EditorialComparison { profile } => div()
            .flex()
            .items_center()
            .justify_between()
            .gap_3()
            .child(
                div()
                    .flex_1()
                    .p_2p5()
                    .rounded_md()
                    .bg(rgb(L0_CANVAS))
                    .border_1()
                    .border_color(rgb(if profile == EditorialProfile::ShortFormMobile {
                        SUCCESS
                    } else {
                        BORDER_DIVIDER
                    }))
                    .flex()
                    .flex_col()
                    .items_center()
                    .gap_1()
                    .child(
                        div()
                            .text_size(px(10.0))
                            .text_color(rgb(SUCCESS))
                            .child("✓ Short-form 9:16 (equilibrado)"),
                    )
                    .child(
                        div()
                            .px_3()
                            .py_1()
                            .rounded_md()
                            .bg(rgb(0x0B0C0E))
                            .text_xs()
                            .font_weight(gpui::FontWeight::BOLD)
                            .text_color(rgb(0xFFFFFF))
                            .child("Aos 19 anos em / 2025"),
                    ),
            )
            .child(
                div()
                    .flex_1()
                    .p_2p5()
                    .rounded_md()
                    .bg(rgb(L0_CANVAS))
                    .border_1()
                    .border_color(rgb(DANGER))
                    .flex()
                    .flex_col()
                    .items_center()
                    .gap_1()
                    .child(
                        div()
                            .text_size(px(10.0))
                            .text_color(rgb(DANGER))
                            .child("✕ Literal encolhido"),
                    )
                    .child(
                        div()
                            .text_size(px(10.0))
                            .text_color(rgb(TEXT_MUTED))
                            .child("Jovens de 19 anos / em 2025 (pequeno)"),
                    ),
            ),
        HelpDiagram::RoiVisual => div()
            .flex()
            .items_center()
            .justify_center()
            .gap_4()
            .child(
                div()
                    .px_3()
                    .py_2()
                    .rounded_md()
                    .bg(rgb(SUCCESS_BG))
                    .border_1()
                    .border_color(rgb(SUCCESS))
                    .text_xs()
                    .text_color(rgb(SUCCESS))
                    .child("✓ Caixa Ativa / Zona Verde → Traduz e limpa"),
            )
            .child(
                div()
                    .px_3()
                    .py_2()
                    .rounded_md()
                    .bg(rgb(DANGER_BG))
                    .border_1()
                    .border_color(rgb(DANGER))
                    .text_xs()
                    .text_color(rgb(0xFF9E99))
                    .child("✕ Clicou (X) / Zona Vermelha → Fica intacto"),
            ),
        HelpDiagram::IngestFlow { focus } => div()
            .flex()
            .items_center()
            .justify_between()
            .gap_2()
            .child(
                div()
                    .flex_1()
                    .p_2()
                    .rounded_md()
                    .bg(rgb(L0_CANVAS))
                    .text_xs()
                    .text_color(rgb(TEXT_SECONDARY))
                    .child("1. Link da Web\n(Reddit / TikTok / YT)"),
            )
            .child(div().text_xs().text_color(rgb(ACCENT)).child("→"))
            .child(
                div()
                    .flex_1()
                    .p_2()
                    .rounded_md()
                    .bg(rgb(ACCENT_SOFT))
                    .border_1()
                    .border_color(rgb(ACCENT))
                    .text_xs()
                    .font_weight(gpui::FontWeight::SEMIBOLD)
                    .text_color(rgb(CTA_TEXT))
                    .child(format!("2. {}\n(100% local no PC)", focus)),
            )
            .child(div().text_xs().text_color(rgb(ACCENT)).child("→"))
            .child(
                div()
                    .flex_1()
                    .p_2()
                    .rounded_md()
                    .bg(rgb(SUCCESS_BG))
                    .text_xs()
                    .text_color(rgb(SUCCESS))
                    .child("3. Vídeo Limpo\n+ Metadados"),
            ),
        HelpDiagram::ReframeVisual {
            aspect_label,
            fill_label,
        } => div()
            .flex()
            .items_center()
            .justify_center()
            .gap_4()
            .child(
                div()
                    .px_3()
                    .py_2()
                    .rounded_md()
                    .bg(rgb(L0_CANVAS))
                    .border_1()
                    .border_color(rgb(BORDER_CONTROL))
                    .text_xs()
                    .text_color(rgb(TEXT_SECONDARY))
                    .child("Original"),
            )
            .child(div().text_xs().text_color(rgb(ACCENT)).child("→"))
            .child(
                div()
                    .px_3()
                    .py_2()
                    .rounded_md()
                    .bg(rgb(ACCENT_SOFT))
                    .border_1()
                    .border_color(rgb(ACCENT))
                    .text_xs()
                    .text_color(rgb(CTA_TEXT))
                    .child(format!("{} · {}", aspect_label, fill_label)),
            ),
        HelpDiagram::QualityScale { highlight } => div()
            .flex()
            .items_center()
            .justify_between()
            .gap_2()
            .child(
                div()
                    .flex_1()
                    .p_2()
                    .rounded_md()
                    .bg(rgb(L0_CANVAS))
                    .text_xs()
                    .text_color(rgb(TEXT_MUTED))
                    .child("CRF 16 · Cinema\n(arquivo grande)"),
            )
            .child(
                div()
                    .flex_1()
                    .p_2()
                    .rounded_md()
                    .bg(rgb(SUCCESS_BG))
                    .border_1()
                    .border_color(rgb(SUCCESS))
                    .text_xs()
                    .font_weight(gpui::FontWeight::SEMIBOLD)
                    .text_color(rgb(SUCCESS))
                    .child(highlight),
            )
            .child(
                div()
                    .flex_1()
                    .p_2()
                    .rounded_md()
                    .bg(rgb(L0_CANVAS))
                    .text_xs()
                    .text_color(rgb(TEXT_MUTED))
                    .child("CRF 24+ · Leve\n(WhatsApp rápido)"),
            ),
        HelpDiagram::WorkflowSteps { active_step } => div()
            .flex()
            .items_center()
            .justify_between()
            .gap_2()
            .children(
                [
                    (1u8, "1. Baixar"),
                    (2, "2. Detectar"),
                    (3, "3. Traduzir"),
                    (4, "4. Dublar (Opc.)"),
                    (5, "5. Estúdio"),
                ]
                .into_iter()
                .map(|(n, lbl)| {
                    let is_cur = n == active_step;
                    div()
                        .flex_1()
                        .p_2()
                        .rounded_md()
                        .bg(rgb(if is_cur { ACCENT_SOFT } else { L0_CANVAS }))
                        .border_1()
                        .border_color(rgb(if is_cur { ACCENT } else { BORDER_DIVIDER }))
                        .text_xs()
                        .font_weight(if is_cur {
                            gpui::FontWeight::BOLD
                        } else {
                            gpui::FontWeight::NORMAL
                        })
                        .text_color(rgb(if is_cur { CTA_TEXT } else { TEXT_MUTED }))
                        .child(lbl)
                }),
            ),
        HelpDiagram::ImpactCompare {
            bad_label,
            bad_desc,
            good_label,
            good_desc,
        } => div()
            .w_full()
            .flex()
            .gap_3()
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .p_2p5()
                    .rounded_md()
                    .bg(rgb(L0_CANVAS))
                    .border_1()
                    .border_color(rgb(BORDER_DIVIDER))
                    .flex()
                    .flex_col()
                    .gap_1()
                    .child(
                        div()
                            .text_xs()
                            .font_weight(gpui::FontWeight::BOLD)
                            .text_color(rgb(TEXT_SECONDARY))
                            .child(bad_label),
                    )
                    .child(
                        div()
                            .w_full()
                            .text_size(px(11.0))
                            .text_color(rgb(TEXT_MUTED))
                            .child(bad_desc),
                    ),
            )
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .p_2p5()
                    .rounded_md()
                    .bg(rgb(L0_CANVAS))
                    .border_1()
                    .border_color(rgb(SUCCESS))
                    .flex()
                    .flex_col()
                    .gap_1()
                    .child(
                        div()
                            .text_xs()
                            .font_weight(gpui::FontWeight::BOLD)
                            .text_color(rgb(SUCCESS))
                            .child(good_label),
                    )
                    .child(
                        div()
                            .w_full()
                            .text_size(px(11.0))
                            .text_color(rgb(TEXT_PRIMARY))
                            .child(good_desc),
                    ),
            ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    fn assert_distinct_group(name: &str, topics: Vec<HelpTopic>) {
        let mut seen = HashSet::new();
        for t in topics {
            let hint = t.status_hint();
            assert!(!hint.trim().is_empty(), "{} has empty status_hint", name);
            assert!(
                !hint.contains("STTN"),
                "{} contains stale STTN reference: {}",
                name,
                hint
            );
            assert!(
                seen.insert(hint),
                "Duplicate status_hint inside {}: {}",
                name,
                hint
            );
            let card = t.card();
            assert!(!card.title.is_empty());
            assert!(!card.summary.is_empty());
            assert!(!card.do_points.is_empty());
            assert!(!card.avoid_points.is_empty());
            assert!(!card.takeaway.is_empty());
            for s in std::iter::once(card.summary)
                .chain(std::iter::once(card.takeaway))
                .chain(card.do_points.iter().copied())
                .chain(card.avoid_points.iter().copied())
            {
                let low = s.to_ascii_lowercase();
                assert!(
                    !low.contains("aperte f1") && !low.contains("passe o mouse"),
                    "Self-referential F1 fluff found in {}: {}",
                    name,
                    s
                );
            }
        }
    }

    #[test]
    fn test_all_enum_help_hints_are_distinct_and_clean() {
        assert_distinct_group(
            "AppScene",
            AppScene::ALL.iter().copied().map(HelpTopic::Scene).collect(),
        );
        assert_distinct_group(
            "WorkflowMode",
            WorkflowMode::ALL
                .iter()
                .copied()
                .map(HelpTopic::WorkflowMode)
                .collect(),
        );
        assert_distinct_group(
            "BrowserCookieChoice",
            BrowserCookieChoice::ALL
                .iter()
                .copied()
                .map(HelpTopic::CookieBrowser)
                .collect(),
        );
        assert_distinct_group(
            "ImpersonateMode",
            ImpersonateMode::ALL
                .iter()
                .copied()
                .map(HelpTopic::Impersonate)
                .collect(),
        );
        assert_distinct_group(
            "OcrScriptPack",
            OcrScriptPack::ALL
                .iter()
                .copied()
                .map(HelpTopic::OcrScript)
                .collect(),
        );
        assert_distinct_group(
            "CleanMethod",
            CleanMethod::ALL
                .iter()
                .copied()
                .map(HelpTopic::CleanMethod)
                .collect(),
        );
        assert_distinct_group(
            "ModelPreset",
            ModelPreset::ALL
                .iter()
                .copied()
                .map(HelpTopic::ModelPreset)
                .collect(),
        );
        assert_distinct_group(
            "TargetLang",
            TargetLang::ALL
                .iter()
                .copied()
                .map(HelpTopic::TargetLang)
                .collect(),
        );
        assert_distinct_group(
            "EditorialProfile",
            EditorialProfile::ALL
                .iter()
                .copied()
                .map(HelpTopic::EditorialProfile)
                .collect(),
        );
        assert_distinct_group(
            "PalettePreset",
            PalettePreset::ALL
                .iter()
                .copied()
                .map(HelpTopic::Palette)
                .collect(),
        );
        assert_distinct_group(
            "PositionMode",
            PositionMode::ALL
                .iter()
                .copied()
                .map(HelpTopic::PositionMode)
                .collect(),
        );
        assert_distinct_group(
            "TextAlign",
            TextAlign::ALL
                .iter()
                .copied()
                .map(HelpTopic::TextAlign)
                .collect(),
        );
        assert_distinct_group(
            "AspectPreset",
            AspectPreset::ALL
                .iter()
                .copied()
                .map(HelpTopic::Aspect)
                .collect(),
        );
        assert_distinct_group(
            "FillMode",
            FillMode::ALL
                .iter()
                .copied()
                .map(HelpTopic::FillMode)
                .collect(),
        );
        assert_distinct_group(
            "ExportFormat",
            ExportFormat::ALL
                .iter()
                .copied()
                .map(HelpTopic::ExportFormat)
                .collect(),
        );
        assert_distinct_group(
            "VideoEncoderChoice",
            VideoEncoderChoice::ALL
                .iter()
                .copied()
                .map(HelpTopic::VideoEncoder)
                .collect(),
        );
    }
}
