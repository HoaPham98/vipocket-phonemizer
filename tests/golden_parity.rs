use std::path::{Path, PathBuf};

use serde::Deserialize;
use vipocket_phonemizer::{
    adapt_phonemes, phonemize_chunks, SeaDictionary, VocabConfig, FRONTEND_REVISION,
    NORMALIZER_REVISION,
};

#[derive(Debug, Deserialize)]
struct ExpectedChunk {
    text: String,
    phonemes: String,
    tokens: Vec<i64>,
}

#[derive(Debug, Deserialize)]
struct GoldenTestCase {
    id: String,
    text: String,
    #[serde(default)]
    must_contain_phonemes: Vec<String>,
    #[serde(default)]
    must_not_contain_phonemes: Vec<String>,
    min_chunks: Option<usize>,
    max_warnings: Option<usize>,
    expected_normalized: Option<String>,
    expected_chunks: Option<Vec<ExpectedChunk>>,
}

#[derive(Debug, Deserialize)]
struct GoldenTestFile {
    frontend_revision: String,
    normalizer_revision: String,
    cases: Vec<GoldenTestCase>,
}

fn locate_sea_g2p_bin() -> PathBuf {
    if let Ok(p) = std::env::var("SEA_G2P_BIN") {
        let path = PathBuf::from(p);
        if path.is_file() {
            return path;
        }
    }
    for cand in [
        "sea_g2p.bin",
        "../ViPocket-TTS/frontend/sea_g2p.bin",
        "../ViPocket-TTS/.venvs/sources/Lib/site-packages/sea_g2p/sea_g2p.bin",
    ] {
        let path = Path::new(cand);
        if path.is_file() {
            return path.to_path_buf();
        }
    }
    panic!("Could not find sea_g2p.bin; set SEA_G2P_BIN or place sea_g2p.bin in repo root.");
}

#[test]
fn golden_v2_parity() {
    let dict_path = locate_sea_g2p_bin();
    let dict = SeaDictionary::from_file(&dict_path).expect("load sea_g2p.bin");
    let vocab = VocabConfig::default_vipocket_v1().expect("load vocab.json");
    let suite: GoldenTestFile =
        serde_json::from_str(include_str!("../test_cases.json")).expect("parse test_cases.json");

    assert_eq!(suite.frontend_revision, FRONTEND_REVISION);
    assert_eq!(suite.normalizer_revision, NORMALIZER_REVISION);
    assert!(!suite.cases.is_empty(), "test_cases.json must not be empty");

    for tc in &suite.cases {
        let out = phonemize_chunks(&tc.text, &dict, &vocab)
            .unwrap_or_else(|e| panic!("Case {} failed: {e}", tc.id));

        if let Some(exp_norm) = &tc.expected_normalized {
            assert_eq!(
                &out.normalized, exp_norm,
                "[{}] normalized mismatch",
                tc.id
            );
        }
        if let Some(min_c) = tc.min_chunks {
            assert!(
                out.chunks.len() >= min_c,
                "[{}] chunks={} < min_chunks={min_c}",
                tc.id,
                out.chunks.len()
            );
        }
        if let Some(max_w) = tc.max_warnings {
            assert!(
                out.warnings.len() <= max_w,
                "[{}] warnings={:?} > max_warnings={max_w}",
                tc.id,
                out.warnings
            );
        }

        let full_phonemes = out
            .chunks
            .iter()
            .map(|c| c.phonemes.as_str())
            .collect::<Vec<_>>()
            .join(" ");

        for needle in &tc.must_contain_phonemes {
            assert!(
                full_phonemes.contains(needle),
                "[{}] missing phoneme {:?} in {:?}",
                tc.id,
                needle,
                full_phonemes
            );
        }
        for bad in &tc.must_not_contain_phonemes {
            assert!(
                !full_phonemes.contains(bad),
                "[{}] forbidden phoneme {:?} found in {:?}",
                tc.id,
                bad,
                full_phonemes
            );
        }

        if let Some(exp_chunks) = &tc.expected_chunks {
            assert_eq!(
                out.chunks.len(),
                exp_chunks.len(),
                "[{}] chunk count mismatch: got {} vs {}",
                tc.id,
                out.chunks.len(),
                exp_chunks.len()
            );
            for (idx, (got, exp)) in out.chunks.iter().zip(exp_chunks.iter()).enumerate() {
                assert_eq!(got.text, exp.text, "[{}] chunk[{idx}] text mismatch", tc.id);
                assert_eq!(
                    got.phonemes, exp.phonemes,
                    "[{}] chunk[{idx}] phonemes mismatch",
                    tc.id
                );
                assert_eq!(
                    got.tokens, exp.tokens,
                    "[{}] chunk[{idx}] tokens mismatch",
                    tc.id
                );
            }
        }
    }
    println!("Verified {}/{} golden parity cases!", suite.cases.len(), suite.cases.len());
}

#[test]
fn sea_g2p_single_emits_no_zero_occurrence_tokens() {
    let dict_path = locate_sea_g2p_bin();
    let dict = SeaDictionary::from_file(&dict_path).expect("load sea_g2p.bin");
    let vocab = VocabConfig::default_vipocket_v1().expect("load vocab.json");
    let forbidden = ['r', 'ç', 'ɬ', 'ʲ', '\u{0303}', 'ʰ', 'ɯ', 'ɤ', 'ʋ'];
    let mut key_buf = [0u8; 4];

    for entry in dict.iter_single() {
        let (word, raw) = entry.expect("valid lexicon entry");
        let adapted = adapt_phonemes(raw, word, raw.starts_with("<en>"));
        for ch in adapted.chars() {
            assert!(
                !forbidden.contains(&ch),
                "Forbidden 0-occurrence phoneme {ch:?} in {word} -> {adapted}"
            );
            let k = ch.encode_utf8(&mut key_buf);
            assert!(
                vocab.token_to_id.contains_key(k),
                "Unknown phoneme {ch:?} not in vocab.json for {word} -> {adapted}"
            );
        }
    }
}
