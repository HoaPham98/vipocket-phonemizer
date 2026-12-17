//! ViPocket-TTS bilingual Vietnamese–English G2P phonemizer and VITS tokenizer.
//!
//! 1:1 Rust port of the ViPocket-TTS TypeScript frontend (`frontend.ts` & `normalize_text.ts`),
//! reading the `SEAP v2` binary dictionary (`sea_g2p.bin`) and emitting `vipocket-v1` token IDs.

pub mod dict;
pub mod normalize;
pub mod phonemizer;

pub use dict::{DictLookupResult, SeaDictionary};
pub use normalize::{english_integer, vietnamese_integer, NORMALIZER_REVISION};
pub use phonemizer::{
    adapt_phonemes, compound_reading, encode_phonemes_to_tokens, phonemize_chunks, FrontendChunk,
    PhonemizeOutput, VocabConfig, FRONTEND_REVISION,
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
    InvalidInput(String),

    #[error("{0}")]
    UnsupportedPhoneme(String),
}

pub type Result<T> = std::result::Result<T, PhonemizerError>;
