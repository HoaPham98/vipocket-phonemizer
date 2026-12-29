//! ViPocket-TTS bilingual Vietnamese–English G2P phonemizer and VITS tokenizer.
//!
//! 1:1 Rust port of the ViPocket-TTS TypeScript frontend (`frontend.ts` & `normalize_text.ts`),
//! reading the `SEAP v2` binary dictionary (`sea_g2p.bin`) and emitting `vipocket-v1` token IDs.

pub mod dict;
pub mod normalize;
pub mod phonemizer;
#[cfg(feature = "python")]
mod python;
pub mod router;

pub use dict::{DictLookupResult, SeaDictionary, WordFlags};
pub use normalize::{
    english_integer, normalize_text_with_router, vietnamese_integer, NORMALIZER_REVISION,
};
pub use phonemizer::{
    adapt_phonemes, compound_reading, encode_phonemes_to_tokens, phonemize_chunks,
    phonemize_chunks_with_router, phonemize_chunks_with_telemetry, FrontendChunk, PhonemizeOutput,
    VocabConfig, FRONTEND_REVISION,
};
pub use router::{
    build_router_telemetry, CandidateType, MicroRouter, RouteLabel, RouteResult,
    RouterTelemetryDecision, RouterTelemetryHub, RouterTelemetryKind, RouterTelemetryRecord,
    SpanDecision, SpanInfo, TelemetrySink, EMBEDDED_ROUTER_V1_BYTES, PINNED_ROUTER_V1_SHA256,
    ROUTER_TELEMETRY_MAX_CHARS, ROUTER_TELEMETRY_SCHEMA_VERSION, SCHEMA_V1_SHA256,
};

use thiserror::Error;

/// Frozen `vipocket-v1` vocabulary JSON bundled with the crate.
pub const DEFAULT_VOCAB_JSON: &str = include_str!("../vocab.json");

#[derive(Debug, Error)]
pub enum PhonemizerError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("Invalid JSON: {0}")]
    Json(#[from] serde_json::Error),

    #[error("{0}")]
    InvalidDictionary(String),

    #[error("{0}")]
    InvalidRouter(String),

    #[error("{0}")]
    InvalidInput(String),

    #[error("{0}")]
    UnsupportedPhoneme(String),
}

pub type Result<T> = std::result::Result<T, PhonemizerError>;
