//! Mehrsprachigkeit (DE / EN / IT / FR) für CLI, Server-Meldungen, HTTP-Fehler und Monitor.
//!
//! Null externe Abhängigkeiten; Sprachauflösung über `--lang`, `IKARUS_LANG`,
//! Locale-Umgebungsvariablen (`LC_ALL`, `LC_MESSAGES`, `LANG`) sowie HTTP `Accept-Language`.

use std::sync::atomic::{AtomicU8, Ordering};

/// Unterstützte Sprachen in Ikarus (Deutsch, Englisch, Italienisch, Französisch).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum Lang {
    #[default]
    De = 0,
    En = 1,
    It = 2,
    Fr = 3,
}

/// Prozessweite Standardsprache (0 = noch nicht gesetzt → aus Umgebung ableiten, sonst 1..=4).
static DEFAULT_LANG: AtomicU8 = AtomicU8::new(0);

impl Lang {
    /// ISO-639-1-Sprachcode (`"de"`, `"en"`, `"it"`, `"fr"`).
    pub const fn code(self) -> &'static str {
        match self {
            Self::De => "de",
            Self::En => "en",
            Self::It => "it",
            Self::Fr => "fr",
        }
    }

    const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::De),
            1 => Some(Self::En),
            2 => Some(Self::It),
            3 => Some(Self::Fr),
            _ => None,
        }
    }

    /// Parst Sprach- oder Locale-Bezeichner wie `"de"`, `"de-CH"`, `"fr_CH.UTF-8"`, `"italiano"`.
    pub fn parse(raw: &str) -> Option<Self> {
        let s = raw.trim();
        if s.is_empty() {
            return None;
        }
        // Zeichensatz/Modifier abtrennen (z. B. `de_CH.UTF-8` → `de_CH`) und Primärsubtag prüfen.
        let base = s.split(['.', '@']).next().unwrap_or(s);
        let primary = base.split(['-', '_']).next().unwrap_or(base).to_ascii_lowercase();
        match primary.as_str() {
            "de" | "deu" | "ger" | "deutsch" | "german" => Some(Self::De),
            "en" | "eng" | "english" | "englisch" => Some(Self::En),
            "it" | "ita" | "italiano" | "italian" | "italienisch" => Some(Self::It),
            "fr" | "fra" | "fre" | "francais" | "français" | "french" | "franzoesisch" | "französisch" => Some(Self::Fr),
            _ => None,
        }
    }

    /// Ermittelt die Sprache aus `IKARUS_LANG`, `LC_ALL`, `LC_MESSAGES`, `LANG` (Fallback: `De`).
    pub fn from_env() -> Self {
        for key in ["IKARUS_LANG", "LC_ALL", "LC_MESSAGES", "LANG"] {
            if let Ok(val) = std::env::var(key)
                && let Some(lang) = Self::parse(&val)
            {
                return lang;
            }
        }
        Self::De
    }

    /// Wertet einen HTTP-`Accept-Language`-Header mit `q=`-Gewichten aus.
    pub fn from_accept_language(header: &str) -> Option<Self> {
        let mut best: Option<(f32, usize, Self)> = None;
        for (idx, part) in header.split(',').enumerate() {
            let mut segs = part.split(';');
            let tag = segs.next()?.trim();
            if tag.is_empty() || tag == "*" {
                continue;
            }
            let mut q = 1.0f32;
            for param in segs {
                if let Some((k, v)) = param.split_once('=')
                    && k.trim().eq_ignore_ascii_case("q")
                {
                    if let Ok(parsed) = v.trim().parse::<f32>() {
                        if parsed.is_finite() {
                            q = parsed.clamp(0.0, 1.0);
                        }
                    }
                }
            }
            if q <= 0.0 {
                continue;
            }
            if let Some(lang) = Self::parse(tag) {
                let better = match best {
                    None => true,
                    Some((bq, bidx, _)) => q > bq || (q == bq && idx < bidx),
                };
                if better {
                    best = Some((q, idx, lang));
                }
            }
        }
        best.map(|(_, _, lang)| lang)
    }
}

/// Setzt die prozessweite Standardsprache (typisch einmalig beim Start in `main.rs`).
pub fn set_default_lang(lang: Lang) {
    DEFAULT_LANG.store(lang as u8 + 1, Ordering::Release);
}

/// Liefert die aktive Standardsprache des Servers.
pub fn default_lang() -> Lang {
    match DEFAULT_LANG.load(Ordering::Acquire) {
        0 => Lang::from_env(),
        v => Lang::from_u8(v - 1).unwrap_or(Lang::De),
    }
}

/// Hilfetext für `ikarus-server --help`.
pub fn usage(lang: Lang) -> &'static str {
    match lang {
        Lang::De => "ikarus-server --serve <host:port> --gguf <shard1.gguf> [--tokenizer <dir>]
  [--lang de|en|it|fr] [--langfix <file.lfx>] [--slots 1..8] [--context N] [--chunk N] [--mode fast|exact]
  [--verify lookup|mtp] [--drafts 1..7] [--mtp-head <folder, Flash-Next>] [--no-turn-marks]
  [--mmproj <file.gguf>] [--image-max-tokens 64..16384] [--model <name>] [--api-key <key>] [--max-tokens N]

Turn-Marken sichern ab 256 Prompt-Token den Zustand im RAM (ca. 63 MB je Slot).
IKARUS_DEVICE=b70 (Vorgabe) oder b60 · IKARUS_LANG=de|en|it|fr
OpenAI:    POST /v1/chat/completions, /v1/completions, GET /v1/models
Anthropic: POST /v1/messages, /v1/messages/count_tokens (Claude Code)
Health:    GET /health
",
        Lang::En => "ikarus-server --serve <host:port> --gguf <shard1.gguf> [--tokenizer <dir>]
  [--lang de|en|it|fr] [--langfix <file.lfx>] [--slots 1..8] [--context N] [--chunk N] [--mode fast|exact]
  [--verify lookup|mtp] [--drafts 1..7] [--mtp-head <folder, Flash-Next>] [--no-turn-marks]
  [--mmproj <file.gguf>] [--image-max-tokens 64..16384] [--model <name>] [--api-key <key>] [--max-tokens N]

Turn marks save state in RAM from 256 prompt tokens onward (approx. 63 MB per slot).
IKARUS_DEVICE=b70 (default) or b60 · IKARUS_LANG=de|en|it|fr
OpenAI:    POST /v1/chat/completions, /v1/completions, GET /v1/models
Anthropic: POST /v1/messages, /v1/messages/count_tokens (Claude Code)
Health:    GET /health
",
        Lang::It => "ikarus-server --serve <host:port> --gguf <shard1.gguf> [--tokenizer <dir>]
  [--lang de|en|it|fr] [--langfix <file.lfx>] [--slots 1..8] [--context N] [--chunk N] [--mode fast|exact]
  [--verify lookup|mtp] [--drafts 1..7] [--mtp-head <folder, Flash-Next>] [--no-turn-marks]
  [--mmproj <file.gguf>] [--image-max-tokens 64..16384] [--model <name>] [--api-key <key>] [--max-tokens N]

I turn-mark salvano lo stato in RAM a partire da 256 token di prompt (circa 63 MB per slot).
IKARUS_DEVICE=b70 (predefinito) o b60 · IKARUS_LANG=de|en|it|fr
OpenAI:    POST /v1/chat/completions, /v1/completions, GET /v1/models
Anthropic: POST /v1/messages, /v1/messages/count_tokens (Claude Code)
Health:    GET /health
",
        Lang::Fr => "ikarus-server --serve <host:port> --gguf <shard1.gguf> [--tokenizer <dir>]
  [--lang de|en|it|fr] [--langfix <file.lfx>] [--slots 1..8] [--context N] [--chunk N] [--mode fast|exact]
  [--verify lookup|mtp] [--drafts 1..7] [--mtp-head <folder, Flash-Next>] [--no-turn-marks]
  [--mmproj <file.gguf>] [--image-max-tokens 64..16384] [--model <name>] [--api-key <key>] [--max-tokens N]

Les repères de tour sauvegardent l'état en RAM dès 256 jetons de prompt (env. 63 Mo par slot).
IKARUS_DEVICE=b70 (par défaut) ou b60 · IKARUS_LANG=de|en|it|fr
OpenAI:    POST /v1/chat/completions, /v1/completions, GET /v1/models
Anthropic: POST /v1/messages, /v1/messages/count_tokens (Claude Code)
Health:    GET /health
",
    }
}

/// Lokalisierte CLI- und Server-Meldungen.
pub mod cli {
    use super::Lang;

    pub fn missing_arg(lang: Lang, what: &str) -> String {
        match lang {
            Lang::De => format!("Argument für {what} fehlt"),
            Lang::En => format!("Missing argument for {what}"),
            Lang::It => format!("Argomento mancante per {what}"),
            Lang::Fr => format!("Argument manquant pour {what}"),
        }
    }

    pub fn invalid_lang(lang: Lang) -> &'static str {
        match lang {
            Lang::De => "--lang muss de, en, it oder fr sein",
            Lang::En => "--lang must be de, en, it, or fr",
            Lang::It => "--lang deve essere de, en, it o fr",
            Lang::Fr => "--lang doit être de, en, it ou fr",
        }
    }

    pub fn invalid_verify(lang: Lang) -> &'static str {
        match lang {
            Lang::De => "--verify muss lookup oder mtp sein",
            Lang::En => "--verify must be lookup or mtp",
            Lang::It => "--verify deve essere lookup o mtp",
            Lang::Fr => "--verify doit être lookup ou mtp",
        }
    }

    pub fn invalid_drafts(lang: Lang) -> &'static str {
        match lang {
            Lang::De => "ungültige Entwurfstiefe",
            Lang::En => "invalid draft depth",
            Lang::It => "profondità bozze non valida",
            Lang::Fr => "profondeur d'ébauche invalide",
        }
    }

    pub fn invalid_value(lang: Lang, flag: &str) -> String {
        match lang {
            Lang::De => format!("ungültiger Wert für {flag}"),
            Lang::En => format!("invalid value for {flag}"),
            Lang::It => format!("valore non valido per {flag}"),
            Lang::Fr => format!("valeur invalide pour {flag}"),
        }
    }

    pub fn unexpected_arg(lang: Lang, other: &str) -> String {
        match lang {
            Lang::De => format!("unerwartetes Argument {other}"),
            Lang::En => format!("unexpected argument {other}"),
            Lang::It => format!("argomento imprevisto {other}"),
            Lang::Fr => format!("argument inattendu {other}"),
        }
    }

    pub fn unknown_option(lang: Lang, other: &str) -> String {
        match lang {
            Lang::De => format!("unbekannte Option {other}\n{}", super::usage(lang)),
            Lang::En => format!("unknown option {other}\n{}", super::usage(lang)),
            Lang::It => format!("opzione sconosciuta {other}\n{}", super::usage(lang)),
            Lang::Fr => format!("option inconnue {other}\n{}", super::usage(lang)),
        }
    }

    pub fn missing_gguf(lang: Lang) -> String {
        match lang {
            Lang::De => format!("--gguf fehlt\n{}", super::usage(lang)),
            Lang::En => format!("--gguf is required\n{}", super::usage(lang)),
            Lang::It => format!("--gguf mancante\n{}", super::usage(lang)),
            Lang::Fr => format!("--gguf manquant\n{}", super::usage(lang)),
        }
    }

    pub fn slots_range(lang: Lang) -> &'static str {
        match lang {
            Lang::De => "--slots muss in 1..=8 liegen",
            Lang::En => "--slots must be in 1..=8",
            Lang::It => "--slots deve essere in 1..=8",
            Lang::Fr => "--slots doit être compris entre 1 et 8",
        }
    }

    pub fn context_range(lang: Lang) -> &'static str {
        match lang {
            Lang::De => "--context muss in 1..=262144 liegen",
            Lang::En => "--context must be in 1..=262144",
            Lang::It => "--context deve essere in 1..=262144",
            Lang::Fr => "--context doit être compris entre 1 et 262144",
        }
    }

    pub fn chunk_range(lang: Lang) -> &'static str {
        match lang {
            Lang::De => "--chunk muss in 1..=16384 liegen (über 4096 nur Flash-Next)",
            Lang::En => "--chunk must be in 1..=16384 (above 4096 only for Flash-Next)",
            Lang::It => "--chunk deve essere in 1..=16384 (oltre 4096 solo Flash-Next)",
            Lang::Fr => "--chunk doit être compris entre 1 et 16384 (au-delà de 4096 uniquement Flash-Next)",
        }
    }

    pub fn mode_values(lang: Lang) -> &'static str {
        match lang {
            Lang::De => "--mode muss fast oder exact sein",
            Lang::En => "--mode must be fast or exact",
            Lang::It => "--mode deve essere fast o exact",
            Lang::Fr => "--mode doit être fast ou exact",
        }
    }

    pub fn drafts_needs_verify(lang: Lang) -> &'static str {
        match lang {
            Lang::De => "--drafts benötigt --verify",
            Lang::En => "--drafts requires --verify",
            Lang::It => "--drafts richiede --verify",
            Lang::Fr => "--drafts nécessite --verify",
        }
    }

    pub fn verify_range(lang: Lang) -> &'static str {
        match lang {
            Lang::De => "Verify benötigt 1–7 Entwürfe, und mindestens zwei Zeilen",
            Lang::En => "Verify requires 1–7 drafts and at least two rows",
            Lang::It => "Verify richiede 1–7 bozze e almeno due righe",
            Lang::Fr => "Verify nécessite 1–7 ébauches et au moins deux lignes",
        }
    }

    pub fn tokenizer_load_failed(lang: Lang, e: &dyn std::fmt::Display) -> String {
        match lang {
            Lang::De => format!("Tokenizer konnte nicht geladen werden: {e}"),
            Lang::En => format!("Failed to load tokenizer: {e}"),
            Lang::It => format!("Impossibile caricare il tokenizer: {e}"),
            Lang::Fr => format!("Impossible de charger le tokenizer : {e}"),
        }
    }

    pub fn tokenizer_loaded(lang: Lang, vocab: usize, eos: u32) -> String {
        match lang {
            Lang::De => format!("Tokenizer geladen: {vocab} Token, eos={eos}"),
            Lang::En => format!("Tokenizer loaded: {vocab} tokens, eos={eos}"),
            Lang::It => format!("Tokenizer caricato: {vocab} token, eos={eos}"),
            Lang::Fr => format!("Tokenizer chargé : {vocab} jetons, eos={eos}"),
        }
    }

    pub fn tokenizer_missing_pad(lang: Lang, pad: &str) -> String {
        match lang {
            Lang::De => format!("Tokenizer ohne {pad}, --mmproj nicht möglich"),
            Lang::En => format!("Tokenizer missing {pad}, --mmproj not supported"),
            Lang::It => format!("Tokenizer privo di {pad}, --mmproj non disponibile"),
            Lang::Fr => format!("Tokenizer sans {pad}, --mmproj impossible"),
        }
    }

    pub fn nano_verify(lang: Lang) -> &'static str {
        match lang {
            Lang::De => "Mistral 5 Nano: --verify mtp mit --drafts 1 bis 3",
            Lang::En => "Mistral 5 Nano: use --verify mtp with --drafts 1 to 3",
            Lang::It => "Mistral 5 Nano: usare --verify mtp con --drafts da 1 a 3",
            Lang::Fr => "Mistral 5 Nano : utilisez --verify mtp avec --drafts de 1 à 3",
        }
    }

    pub fn nano_options(lang: Lang) -> &'static str {
        match lang {
            Lang::De => "Mistral 5 Nano: --langfix und --mtp-head gibt es nicht, --chunk ab 64 in Achterschritten",
            Lang::En => "Mistral 5 Nano: --langfix and --mtp-head are unsupported; --chunk must be >= 64 in multiples of 8",
            Lang::It => "Mistral 5 Nano: --langfix e --mtp-head non supportati; --chunk >= 64 a multipli di 8",
            Lang::Fr => "Mistral 5 Nano : --langfix et --mtp-head non pris en charge ; --chunk >= 64 par multiples de 8",
        }
    }

    pub fn backend_start_failed(lang: Lang, e: &dyn std::fmt::Display) -> String {
        match lang {
            Lang::De => format!("Backend-Start fehlgeschlagen: {e}"),
            Lang::En => format!("Backend startup failed: {e}"),
            Lang::It => format!("Avvio del backend non riuscito: {e}"),
            Lang::Fr => format!("Échec du démarrage du backend : {e}"),
        }
    }

    pub fn bind_failed(lang: Lang, bind: &str, e: &dyn std::fmt::Display) -> String {
        match lang {
            Lang::De => format!("Bind {bind} fehlgeschlagen: {e}"),
            Lang::En => format!("Failed to bind {bind}: {e}"),
            Lang::It => format!("Bind su {bind} non riuscito: {e}"),
            Lang::Fr => format!("Échec de l'écoute sur {bind} : {e}"),
        }
    }

    pub fn monitor_disabled_remote(lang: Lang, bind: &str) -> String {
        match lang {
            Lang::De => format!("Monitor aus: {bind} ist von außen erreichbar"),
            Lang::En => format!("Monitor disabled: {bind} is reachable externally"),
            Lang::It => format!("Monitor disattivato: {bind} è raggiungibile dall'esterno"),
            Lang::Fr => format!("Moniteur désactivé : {bind} est accessible depuis l'extérieur"),
        }
    }

    pub fn listening(lang: Lang, addr: &std::net::SocketAddr) -> String {
        match lang {
            Lang::De => format!("ikarus-server hört auf http://{addr}"),
            Lang::En => format!("ikarus-server listening on http://{addr}"),
            Lang::It => format!("ikarus-server in ascolto su http://{addr}"),
            Lang::Fr => format!("ikarus-server à l'écoute sur http://{addr}"),
        }
    }

    pub fn model_summary(lang: Lang, model: &str, slots: usize, context: usize, chunk: usize) -> String {
        match lang {
            Lang::De => format!("Modell: {model} · {slots} Slots · Kontext {context} · Chunk {chunk}"),
            Lang::En => format!("Model: {model} · {slots} slots · context {context} · chunk {chunk}"),
            Lang::It => format!("Modello: {model} · {slots} slot · contesto {context} · chunk {chunk}"),
            Lang::Fr => format!("Modèle : {model} · {slots} slots · contexte {context} · chunk {chunk}"),
        }
    }

    pub fn shutdown_signal(lang: Lang) -> &'static str {
        match lang {
            Lang::De => "ikarus-server: Shutdown-Signal empfangen — fahre sauber herunter...",
            Lang::En => "ikarus-server: shutdown signal received — shutting down cleanly...",
            Lang::It => "ikarus-server: segnale di arresto ricevuto — chiusura pulita in corso...",
            Lang::Fr => "ikarus-server : signal d'arrêt reçu — arrêt propre en cours...",
        }
    }

    pub fn backend_exited(lang: Lang) -> &'static str {
        match lang {
            Lang::De => "ikarus-server: Backend-Worker beendet — Prozess wird mit Exitcode 1 beendet.",
            Lang::En => "ikarus-server: backend worker exited — terminating with exit code 1.",
            Lang::It => "ikarus-server: worker backend terminato — uscita con codice 1.",
            Lang::Fr => "ikarus-server : worker backend arrêté — fin du processus avec le code 1.",
        }
    }
}

/// Lokalisierte HTTP-Fehlermeldungen (über `Accept-Language` oder Server-Standardsprache).
pub mod http {
    use super::Lang;

    pub fn request_timeout(lang: Lang) -> &'static str {
        match lang {
            Lang::De => "Request-Timeout überschritten",
            Lang::En => "Request timeout exceeded",
            Lang::It => "Timeout della richiesta superato",
            Lang::Fr => "Délai d'attente de la requête dépassé",
        }
    }

    pub fn read_error(lang: Lang, e: &dyn std::fmt::Display) -> String {
        match lang {
            Lang::De => format!("Lesefehler: {e}"),
            Lang::En => format!("Read error: {e}"),
            Lang::It => format!("Errore di lettura: {e}"),
            Lang::Fr => format!("Erreur de lecture : {e}"),
        }
    }

    pub fn header_too_large(lang: Lang) -> &'static str {
        match lang {
            Lang::De => "Request-Header zu groß",
            Lang::En => "Request headers too large",
            Lang::It => "Intestazioni della richiesta troppo grandi",
            Lang::Fr => "En-têtes de requête trop volumineux",
        }
    }

    pub fn closed_before_header(lang: Lang) -> &'static str {
        match lang {
            Lang::De => "Verbindung vor dem Header geschlossen",
            Lang::En => "Connection closed before headers",
            Lang::It => "Connessione chiusa prima delle intestazioni",
            Lang::Fr => "Connexion fermée avant les en-têtes",
        }
    }

    pub fn empty_request_line(lang: Lang) -> &'static str {
        match lang {
            Lang::De => "leere Request-Zeile",
            Lang::En => "empty request line",
            Lang::It => "riga di richiesta vuota",
            Lang::Fr => "ligne de requête vide",
        }
    }

    pub fn missing_method(lang: Lang) -> &'static str {
        match lang {
            Lang::De => "Methode fehlt",
            Lang::En => "missing HTTP method",
            Lang::It => "metodo HTTP mancante",
            Lang::Fr => "méthode HTTP manquante",
        }
    }

    pub fn missing_target(lang: Lang) -> &'static str {
        match lang {
            Lang::De => "Ziel fehlt",
            Lang::En => "missing request target",
            Lang::It => "destinazione della richiesta mancante",
            Lang::Fr => "cible de requête manquante",
        }
    }

    pub fn chunk_header_too_large(lang: Lang) -> &'static str {
        match lang {
            Lang::De => "Chunk-Headerzeile zu groß",
            Lang::En => "Chunk header line too large",
            Lang::It => "Riga di intestazione chunk troppo grande",
            Lang::Fr => "Ligne d'en-tête de chunk trop longue",
        }
    }

    pub fn chunked_body_incomplete(lang: Lang) -> &'static str {
        match lang {
            Lang::De => "Chunked-Body unvollständig",
            Lang::En => "Incomplete chunked body",
            Lang::It => "Corpo chunked incompleto",
            Lang::Fr => "Corps chunked incomplet",
        }
    }

    pub fn invalid_chunk_size(lang: Lang) -> &'static str {
        match lang {
            Lang::De => "ungültige Chunk-Größe",
            Lang::En => "invalid chunk size",
            Lang::It => "dimensione chunk non valida",
            Lang::Fr => "taille de chunk invalide",
        }
    }

    pub fn body_too_large(lang: Lang) -> &'static str {
        match lang {
            Lang::De => "Body zu groß",
            Lang::En => "Request body too large",
            Lang::It => "Corpo della richiesta troppo grande",
            Lang::Fr => "Corps de requête trop volumineux",
        }
    }

    pub fn chunk_too_large(lang: Lang) -> &'static str {
        match lang {
            Lang::De => "Chunk zu groß",
            Lang::En => "Chunk too large",
            Lang::It => "Chunk troppo grande",
            Lang::Fr => "Chunk trop volumineux",
        }
    }

    pub fn missing_chunk_delimiter(lang: Lang) -> &'static str {
        match lang {
            Lang::De => "Chunk-Trennzeichen fehlt",
            Lang::En => "Missing chunk delimiter",
            Lang::It => "Delimitatore chunk mancante",
            Lang::Fr => "Délimiteur de chunk manquant",
        }
    }

    pub fn invalid_content_length(lang: Lang) -> &'static str {
        match lang {
            Lang::De => "ungültige Content-Length",
            Lang::En => "invalid Content-Length",
            Lang::It => "Content-Length non valida",
            Lang::Fr => "en-tête Content-Length invalide",
        }
    }

    pub fn body_incomplete(lang: Lang) -> &'static str {
        match lang {
            Lang::De => "Body unvollständig",
            Lang::En => "Incomplete request body",
            Lang::It => "Corpo della richiesta incompleto",
            Lang::Fr => "Corps de requête incomplet",
        }
    }

    pub fn invalid_api_key(lang: Lang) -> &'static str {
        match lang {
            Lang::De => "ungültiger oder fehlender API-Schlüssel",
            Lang::En => "invalid or missing API key",
            Lang::It => "chiave API non valida o mancante",
            Lang::Fr => "clé API invalide ou manquante",
        }
    }

    pub fn unknown_route(lang: Lang) -> &'static str {
        match lang {
            Lang::De => "unbekannte Route",
            Lang::En => "unknown route",
            Lang::It => "percorso sconosciuto",
            Lang::Fr => "route inconnue",
        }
    }

    pub fn method_not_allowed(lang: Lang) -> &'static str {
        match lang {
            Lang::De => "Methode nicht erlaubt",
            Lang::En => "method not allowed",
            Lang::It => "metodo non consentito",
            Lang::Fr => "méthode non autorisée",
        }
    }

    pub fn invalid_json(lang: Lang, e: &dyn std::fmt::Display) -> String {
        match lang {
            Lang::De => format!("Ungültiges JSON: {e}"),
            Lang::En => format!("Invalid JSON: {e}"),
            Lang::It => format!("JSON non valido: {e}"),
            Lang::Fr => format!("JSON invalide : {e}"),
        }
    }

    pub fn server_overloaded(lang: Lang) -> &'static str {
        match lang {
            Lang::De => "Server überlastet (Verbindungslimit)",
            Lang::En => "Server overloaded (connection limit)",
            Lang::It => "Server sovraccarico (limite connessioni)",
            Lang::Fr => "Serveur surchargé (limite de connexions)",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_recognizes_all_four_languages_and_locales() {
        assert_eq!(Lang::parse("de"), Some(Lang::De));
        assert_eq!(Lang::parse("de-CH"), Some(Lang::De));
        assert_eq!(Lang::parse("de_DE.UTF-8"), Some(Lang::De));
        assert_eq!(Lang::parse("en"), Some(Lang::En));
        assert_eq!(Lang::parse("en-US"), Some(Lang::En));
        assert_eq!(Lang::parse("it"), Some(Lang::It));
        assert_eq!(Lang::parse("it_CH.UTF-8"), Some(Lang::It));
        assert_eq!(Lang::parse("fr"), Some(Lang::Fr));
        assert_eq!(Lang::parse("fr-CH"), Some(Lang::Fr));
        assert_eq!(Lang::parse("français"), Some(Lang::Fr));
        assert_eq!(Lang::parse("es"), None);
        assert_eq!(Lang::parse(""), None);
    }

    #[test]
    fn accept_language_picks_highest_supported_quality() {
        assert_eq!(
            Lang::from_accept_language("es-ES,fr-CH;q=0.8,en;q=0.9"),
            Some(Lang::En)
        );
        assert_eq!(
            Lang::from_accept_language("it-CH, it;q=0.9, de;q=0.8"),
            Some(Lang::It)
        );
        assert_eq!(
            Lang::from_accept_language("fr;q=0.0, de-CH;q=0.5"),
            Some(Lang::De)
        );
        assert_eq!(Lang::from_accept_language("ja, zh;q=0.8"), None);
    }

    #[test]
    fn all_languages_have_distinct_messages() {
        for lang in [Lang::De, Lang::En, Lang::It, Lang::Fr] {
            assert!(!usage(lang).is_empty());
            assert!(!cli::invalid_lang(lang).is_empty());
            assert!(!cli::shutdown_signal(lang).is_empty());
            assert!(!http::invalid_api_key(lang).is_empty());
            assert!(!http::unknown_route(lang).is_empty());
            assert!(!http::server_overloaded(lang).is_empty());
        }
        assert_ne!(http::invalid_api_key(Lang::De), http::invalid_api_key(Lang::En));
        assert_ne!(http::invalid_api_key(Lang::It), http::invalid_api_key(Lang::Fr));
    }
}
