use std::path::{Path, PathBuf};

use serde::Deserialize;
use vipocket_phonemizer::router::{
    analyze_sentence, char_ngram_buckets, fnv1a_32, MAX_CHARS, N_HEAD_A, N_HEAD_B, NUM_FEATURES,
};
use vipocket_phonemizer::{
    MicroRouter, SeaDictionary, EMBEDDED_ROUTER_V1_BYTES, PINNED_ROUTER_V1_SHA256, SCHEMA_V1_SHA256,
};

fn locate_with_fallbacks(env_key: &str, candidates: &[&str]) -> PathBuf {
    if let Ok(p) = std::env::var(env_key) {
        let path = PathBuf::from(p);
        if path.is_file() {
            return path;
        }
    }
    for cand in candidates {
        let path = Path::new(cand);
        if path.is_file() {
            return path.to_path_buf();
        }
    }
    panic!(
        "Could not locate asset (env {env_key} unset/missing; tried {:?})",
        candidates
    );
}

fn locate_sea_g2p_bin() -> PathBuf {
    locate_with_fallbacks(
        "SEA_G2P_BIN",
        &[
            "sea_g2p.bin",
            "../ViPocket-TTS/frontend/sea_g2p.bin",
            "../ViPocket-TTS/.venvs/sources/Lib/site-packages/sea_g2p/sea_g2p.bin",
        ],
    )
}

fn locate_schema_v1() -> PathBuf {
    locate_with_fallbacks(
        "ROUTER_SCHEMA_V1",
        &[
            "schema_v1.json",
            "../ViPocket-TTS/data_pipeline/router/schema_v1.json",
        ],
    )
}

fn locate_parity_fixtures() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("ROUTER_PARITY_FIXTURES") {
        let path = PathBuf::from(p);
        if path.is_file() {
            return Some(path);
        }
    }
    for cand in [
        "parity_fixtures.json",
        "../ViPocket-TTS/outputs/router_v1/parity_fixtures.json",
    ] {
        let path = Path::new(cand);
        if path.is_file() {
            return Some(path.to_path_buf());
        }
    }
    None
}

#[derive(Debug, Deserialize)]
struct SchemaSpanFixture {
    text: String,
    start: usize,
    end: usize,
    cand_type: String,
    cand_index: Option<usize>,
    head: Option<String>,
    features: Vec<f32>,
    label_mask: Vec<u8>,
    fnv1a_32_lower: u32,
    char_ngram_buckets: Vec<usize>,
}

#[derive(Debug, Deserialize)]
struct SchemaSentenceFixture {
    text: String,
    num_candidates: usize,
    spans: Vec<SchemaSpanFixture>,
}

#[derive(Debug, Deserialize)]
struct SchemaV1 {
    golden_fixtures: Vec<SchemaSentenceFixture>,
}

#[derive(Debug, Deserialize)]
struct ParitySpanFixture {
    text: String,
    cand_type: String,
    word_id: usize,
    char_ids: Vec<usize>,
    char_mask: Vec<f32>,
    features: Vec<f32>,
    int8_logits_a: Vec<f32>,
    int8_logits_b: Vec<f32>,
    pred_label_int8: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ParitySentenceFixture {
    text: String,
    spans: Vec<ParitySpanFixture>,
}

#[derive(Debug, Deserialize)]
struct ParityFile {
    fixtures: Vec<ParitySentenceFixture>,
}

#[test]
fn schema_v1_feature_and_mask_parity() {
    let dict = SeaDictionary::from_file(&locate_sea_g2p_bin())
        .expect("load sea_g2p.bin");
    let schema_str = std::fs::read_to_string(locate_schema_v1())
        .expect("read schema_v1.json");
    let schema: SchemaV1 = serde_json::from_str(&schema_str).expect("parse schema_v1.json");

    for fx in &schema.golden_fixtures {
        let (nfc, got_spans) = analyze_sentence(&fx.text, Some(&dict));
        assert_eq!(got_spans.len(), fx.spans.len(), "span count mismatch for {:?}", fx.text);
        let got_cands = got_spans.iter().filter(|s| s.cand_index.is_some()).count();
        assert_eq!(got_cands, fx.num_candidates, "cand count mismatch for {:?}", fx.text);

        for (gs, es) in got_spans.iter().zip(fx.spans.iter()) {
            assert_eq!(gs.text, es.text, "surface mismatch in {:?}", fx.text);
            // Note: Python indices are char offsets, Rust are UTF-8 byte offsets.
            assert_eq!(&nfc[gs.start..gs.end], gs.text);
            let _ = (es.start, es.end);
            assert_eq!(gs.cand_type.as_str(), es.cand_type, "cand_type mismatch for {:?}", gs.text);
            assert_eq!(gs.cand_index, es.cand_index, "cand_index mismatch for {:?}", gs.text);
            assert_eq!(gs.head.map(|c| c.to_string()), es.head, "head mismatch for {:?}", gs.text);
            assert_eq!(gs.label_mask, es.label_mask, "mask mismatch for {:?}", gs.text);
            assert_eq!(
                fnv1a_32(&gs.text.to_lowercase()),
                es.fnv1a_32_lower,
                "fnv1a mismatch for {:?}",
                gs.text
            );
            assert_eq!(
                char_ngram_buckets(&gs.text, 8192),
                es.char_ngram_buckets,
                "char_ngram_buckets mismatch for {:?}",
                gs.text
            );
            assert_eq!(gs.features.len(), NUM_FEATURES);
            for (j, (&gf, &ef)) in gs.features.iter().zip(es.features.iter()).enumerate() {
                assert!(
                    (gf - ef).abs() < 1e-5,
                    "feat[{j}] mismatch for {:?} in {:?}: got {gf}, exp {ef}",
                    gs.text,
                    fx.text
                );
            }
        }
    }
}

#[test]
fn vprt_v1_logit_and_label_parity() {
    let dict = SeaDictionary::from_file(&locate_sea_g2p_bin())
        .expect("load sea_g2p.bin");
    let router = MicroRouter::from_embedded().expect("load embedded router_v1.bin");
    assert_eq!(router.schema_sha256, SCHEMA_V1_SHA256);
    assert_eq!(router.file_sha256, PINNED_ROUTER_V1_SHA256);
    assert_eq!(router.word_vocab_size, 13978);

    let Some(fx_path) = locate_parity_fixtures() else {
        println!("Skipping logit fixture comparison: parity_fixtures.json not found");
        return;
    };
    let fx_str = std::fs::read_to_string(fx_path)
        .expect("read parity_fixtures.json");
    let pf: ParityFile = serde_json::from_str(&fx_str).expect("parse parity_fixtures.json");

    let mut max_diff = 0.0f32;
    for fx in &pf.fixtures {
        let mut word_ids = Vec::with_capacity(fx.spans.len());
        let mut char_ids = Vec::with_capacity(fx.spans.len());
        let mut char_mask = Vec::with_capacity(fx.spans.len());
        let mut feats = Vec::with_capacity(fx.spans.len());

        for sp in &fx.spans {
            assert_eq!(router.lookup_word_id(&sp.text), sp.word_id, "word_id mismatch for {:?}", sp.text);
            word_ids.push(sp.word_id);
            let mut ci = [0usize; MAX_CHARS];
            let mut cm = [0.0f32; MAX_CHARS];
            for k in 0..MAX_CHARS {
                ci[k] = sp.char_ids[k];
                cm[k] = sp.char_mask[k];
            }
            char_ids.push(ci);
            char_mask.push(cm);
            let mut fv = [0.0f32; NUM_FEATURES];
            fv.copy_from_slice(&sp.features);
            feats.push(fv);
        }

        let (la, lb) = router.forward_raw(&word_ids, &char_ids, &char_mask, &feats);
        for (i, sp) in fx.spans.iter().enumerate() {
            for j in 0..N_HEAD_A {
                max_diff = max_diff.max((la[i][j] - sp.int8_logits_a[j]).abs());
            }
            for j in 0..N_HEAD_B {
                max_diff = max_diff.max((lb[i][j] - sp.int8_logits_b[j]).abs());
            }
        }

        // End-to-end route_sentence label check
        let rr = router.route_sentence(&fx.text, Some(&dict));
        let exp_cands: Vec<&ParitySpanFixture> = fx
            .spans
            .iter()
            .filter(|s| s.cand_type != "NONE")
            .collect();
        assert_eq!(rr.decisions.len(), exp_cands.len(), "cand len mismatch for {:?}", fx.text);
        for (got, exp) in rr.decisions.iter().zip(exp_cands.iter()) {
            assert_eq!(
                Some(got.label.as_str()),
                exp.pred_label_int8.as_deref(),
                "routed label mismatch for {:?} in {:?}",
                got.text,
                fx.text
            );
        }
    }

    println!("Rust<->Python VPRT v1 max_abs_logit_diff = {max_diff:.8}");
    assert!(
        max_diff < 1e-4,
        "max_abs_logit_diff {max_diff} >= 1e-4 tolerance"
    );

    // Fast-path check
    let fp = router.route_sentence("Bác sĩ bảo mẫu mã này khá bền.", Some(&dict));
    assert!(fp.is_fast_path());
    assert!(fp.decisions.is_empty());
}

#[test]
fn corrupted_vprt_and_schema_mismatch_rejected() {
    let raw = EMBEDDED_ROUTER_V1_BYTES.to_vec();
    let mut bad_payload = raw.clone();
    let last = bad_payload.len() - 1;
    bad_payload[last] ^= 0xFF;
    assert!(MicroRouter::from_bytes(bad_payload, Some(SCHEMA_V1_SHA256)).is_err());

    let bad_schema = "0".repeat(64);
    assert!(MicroRouter::from_bytes(raw, Some(&bad_schema)).is_err());
}
