//! Pure-Rust, zero-ML-dependency `VPRT v1` Micro-Router (`LexChar-BiGRU` Tier `M`).
//!
//! Matches `data_pipeline/router/features.py` (`schema_v1.json`) and
//! `training/router/verify_vprt.py` 1:1 with on-the-fly per-row INT8->`f32`
//! matvec dequantization, PyTorch `nn.GRU` `(r, z, n)` gate ordering,
//! separate `b_ih`/`b_hh`, `SiLU`, and compact FIPS-180-4 SHA-256 verification.

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::sync::LazyLock;

use fancy_regex::Regex;
use serde::{Deserialize, Serialize};
use unicode_normalization::UnicodeNormalization;

use crate::dict::{has_vi_diacritic, SeaDictionary};
use crate::{PhonemizerError, Result};

/// Pinned Phase 1 `router_v1.bin` (`v1.3`, Tier `M`, GO 8/8) file SHA-256 (informational).
pub const PINNED_ROUTER_V1_SHA256: &str =
    "059b8b2fd79828c3f6024c4eb697688dc211b2370ca5ca8b391fb0d2cc1134ab";
/// Bundled `VPRT v1` INT8 micro-router weights (`1.39 MB`).
pub const EMBEDDED_ROUTER_V1_BYTES: &[u8] = include_bytes!("../assets/router_v1.bin");
/// Frozen `data_pipeline/router/schema_v1.json` SHA-256 verified against `VPRT v1` header.
pub const SCHEMA_V1_SHA256: &str =
    "0232df3436db03ffda896e6e130163f61921ecaf0f349a43b797d2815bb1aeca";

pub const VPRT_MAGIC: &[u8; 4] = b"VPRT";
pub const VPRT_VERSION: u32 = 1;
pub const FLAG_PER_ROW_INT8: u32 = 1 << 0;
pub const FLAG_SILU_FEAT_PROJ: u32 = 1 << 1;

pub const FNV1A_32_OFFSET_BASIS: u32 = 0x811C_9DC5;
pub const FNV1A_32_PRIME: u32 = 0x0100_0193;
pub const CHAR_HASH_BUCKETS: usize = 8192;
pub const CHAR_NGRAM_MIN: usize = 2;
pub const CHAR_NGRAM_MAX: usize = 4;
pub const MAX_CHARS: usize = 16;
pub const NUM_FEATURES: usize = 32;
pub const N_HEAD_A: usize = 5;
pub const N_HEAD_B: usize = 13;

// ---------------------------------------------------------------------------
// Taxonomy & dual-head labels (exact order from schema_v1.json)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum CandidateType {
    None = 0,
    Homograph = 1,
    AcronymCaps = 2,
    RomanCand = 3,
    NumUnit = 4,
    SlashNum = 5,
    DotNum = 6,
    PlainNum = 7,
}

impl CandidateType {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "NONE",
            Self::Homograph => "HOMOGRAPH",
            Self::AcronymCaps => "ACRONYM_CAPS",
            Self::RomanCand => "ROMAN_CAND",
            Self::NumUnit => "NUM_UNIT",
            Self::SlashNum => "SLASH_NUM",
            Self::DotNum => "DOT_NUM",
            Self::PlainNum => "PLAIN_NUM",
        }
    }

    pub fn head(self) -> Option<char> {
        match self {
            Self::None => None,
            Self::Homograph | Self::AcronymCaps | Self::RomanCand => Some('A'),
            Self::NumUnit | Self::SlashNum | Self::DotNum | Self::PlainNum => Some('B'),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RouteLabel {
    // Head A (0..5)
    #[serde(rename = "VI")]
    Vi,
    #[serde(rename = "EN")]
    En,
    #[serde(rename = "SPELL_EN")]
    SpellEn,
    #[serde(rename = "ROMAN_VI")]
    RomanVi,
    #[serde(rename = "ROMAN_EN")]
    RomanEn,
    // Head B (0..13)
    #[serde(rename = "NUM_VI")]
    NumVi,
    #[serde(rename = "NUM_EN")]
    NumEn,
    #[serde(rename = "UNIT_VI")]
    UnitVi,
    #[serde(rename = "UNIT_EN")]
    UnitEn,
    #[serde(rename = "NOT_UNIT_VI")]
    NotUnitVi,
    #[serde(rename = "DATE_VI")]
    DateVi,
    #[serde(rename = "FRACTION_VI")]
    FractionVi,
    #[serde(rename = "SCORE_VI")]
    ScoreVi,
    #[serde(rename = "DECIMAL_VI")]
    DecimalVi,
    #[serde(rename = "THOUSAND_VI")]
    ThousandVi,
    #[serde(rename = "VERSION_VI")]
    VersionVi,
    #[serde(rename = "VERSION_EN")]
    VersionEn,
    #[serde(rename = "RANGE_VI")]
    RangeVi,
}

pub const HEAD_A_LABELS: [RouteLabel; N_HEAD_A] = [
    RouteLabel::Vi,
    RouteLabel::En,
    RouteLabel::SpellEn,
    RouteLabel::RomanVi,
    RouteLabel::RomanEn,
];

pub const HEAD_B_LABELS: [RouteLabel; N_HEAD_B] = [
    RouteLabel::NumVi,
    RouteLabel::NumEn,
    RouteLabel::UnitVi,
    RouteLabel::UnitEn,
    RouteLabel::NotUnitVi,
    RouteLabel::DateVi,
    RouteLabel::FractionVi,
    RouteLabel::ScoreVi,
    RouteLabel::DecimalVi,
    RouteLabel::ThousandVi,
    RouteLabel::VersionVi,
    RouteLabel::VersionEn,
    RouteLabel::RangeVi,
];

impl RouteLabel {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Vi => "VI",
            Self::En => "EN",
            Self::SpellEn => "SPELL_EN",
            Self::RomanVi => "ROMAN_VI",
            Self::RomanEn => "ROMAN_EN",
            Self::NumVi => "NUM_VI",
            Self::NumEn => "NUM_EN",
            Self::UnitVi => "UNIT_VI",
            Self::UnitEn => "UNIT_EN",
            Self::NotUnitVi => "NOT_UNIT_VI",
            Self::DateVi => "DATE_VI",
            Self::FractionVi => "FRACTION_VI",
            Self::ScoreVi => "SCORE_VI",
            Self::DecimalVi => "DECIMAL_VI",
            Self::ThousandVi => "THOUSAND_VI",
            Self::VersionVi => "VERSION_VI",
            Self::VersionEn => "VERSION_EN",
            Self::RangeVi => "RANGE_VI",
        }
    }
}

// ---------------------------------------------------------------------------
// Compact pure-Rust FIPS-180-4 SHA-256 (0 external crates)
// ---------------------------------------------------------------------------

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut buf = Vec::with_capacity(data.len() + 72);
    buf.extend_from_slice(data);
    buf.push(0x80);
    while (buf.len() % 64) != 56 {
        buf.push(0x00);
    }
    buf.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in buf.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = [0u8; 32];
    for (i, val) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&val.to_be_bytes());
    }
    out
}

pub fn bytes_to_hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

// ---------------------------------------------------------------------------
// Frozen schema_v1.json regexes & sets
// ---------------------------------------------------------------------------

fn rx(pat: &str) -> Regex {
    Regex::new(pat).expect("valid router schema_v1 regex")
}

const KNOWN_UNITS_ALT: &str = "Mbps|Gbps|kbps|km/h|kHz|MHz|GHz|m/s|km²|cm²|fps|Hz|KB|MB|GB|TB|PB|kb|mb|gb|tb|ms|ns|us|μs|m²|km|cm|mm|nm|kg|mg|ml|mL|dB|kW|MW|mA|mV|°C|°F|px|m|g|l|L|s|h|V|W|A|%|đ";

static RX_SPAN: LazyLock<Regex> = LazyLock::new(|| {
    rx(&format!(
        r"(?:https?://[^\s]+)|(?:\d{{1,4}}/\d{{1,2}}/\d{{2,4}})|(?:[$€£¥₫]\s*\d+(?:[.,]\d+)*)|(?:\d+(?:[.,]\d+)*\s*(?:{KNOWN_UNITS_ALT})(?![\w\p{{N}}\u00C0-\u024F\u1E00-\u1EFF]))|(?:\d+/\d+)|(?:\d+(?:\.\d+)+)|(?:\d+(?:,\d+)+)|(?:\d+\s*[-–]\s*\d+)|(?:\d+)|(?:[A-Za-z\u00C0-\u024F\u1E00-\u1EFF]+(?:['’-][A-Za-z\u00C0-\u024F\u1E00-\u1EFF]+)*)|(?:[^\s])"
    ))
});
static RX_URL: LazyLock<Regex> = LazyLock::new(|| rx(r"^https?://\S+$"));
static RX_DATE_3PART: LazyLock<Regex> = LazyLock::new(|| rx(r"^\d{1,4}/\d{1,2}/\d{2,4}$"));
static RX_SLASH_NUM: LazyLock<Regex> = LazyLock::new(|| rx(r"^(\d+)/(\d+)$"));
static RX_DOT_NUM: LazyLock<Regex> = LazyLock::new(|| rx(r"^(\d+(?:[.,]\d+)+)$"));
static RX_RANGE_NUM: LazyLock<Regex> = LazyLock::new(|| rx(r"^(\d+)\s*[-–]\s*(\d+)$"));
static RX_PLAIN_NUM: LazyLock<Regex> = LazyLock::new(|| rx(r"^\d+$"));
static RX_CURRENCY_NUM: LazyLock<Regex> = LazyLock::new(|| rx(r"^[$€£¥₫]\s*\d+(?:[.,]\d+)*$"));
static RX_NUM_UNIT: LazyLock<Regex> =
    LazyLock::new(|| rx(&format!(r"^(\d+(?:[.,]\d+)*)\s*({KNOWN_UNITS_ALT})$")));
static RX_ACRONYM_CAPS: LazyLock<Regex> = LazyLock::new(|| rx(r"^[A-Z]{2,6}$|^[A-Z]{2,5}s$"));
static RX_PLURAL_CAPS: LazyLock<Regex> = LazyLock::new(|| rx(r"^[A-Z]{2,5}s$"));
static RX_ROMAN_CAND: LazyLock<Regex> = LazyLock::new(|| rx(r"^[IVX]{1,6}$"));
static RX_HAS_FJWZ: LazyLock<Regex> = LazyLock::new(|| rx(r"[fjwzFJWZ]"));
static RX_VALID_VI_SYL: LazyLock<Regex> = LazyLock::new(|| {
    rx(r"(?i)^(?:ngh|ng|nh|ch|tr|th|ph|kh|gh|gi|qu|[bcdfghklmnpqrstvwxzđ])?[aeiouyăâêôơưàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ]{1,3}(?:ch|nh|ng|[cmnptiuoy])?$")
});
static RX_SENT_BREAK: LazyLock<Regex> = LazyLock::new(|| rx(r"^[.!?;…]$"));
static RX_PUNCT: LazyLock<Regex> =
    LazyLock::new(|| rx(r#"^[.,!?;:—…"“”‘’'()\[\]{}«»\-–/\\]+$"#));

static SPELLABLE_SHORT_HOMOGRAPHS: LazyLock<HashSet<&'static str>> = LazyLock::new(|| {
    HashSet::from([
        "ai", "aq", "ar", "cv", "eq", "eu", "hr", "id", "iq", "it", "os", "pr", "qa", "ui", "uk",
        "un", "us", "ux", "vc", "vr",
    ])
});

static ROMAN_1_30: LazyLock<HashSet<&'static str>> = LazyLock::new(|| {
    HashSet::from([
        "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV",
        "XV", "XVI", "XVII", "XVIII", "XIX", "XX", "XXI", "XXII", "XXIII", "XXIV", "XXV", "XXVI",
        "XXVII", "XXVIII", "XXIX", "XXX",
    ])
});

const DAYS_IN_MONTH: [u32; 13] = [0, 31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];

#[inline]
fn is_vi_vowel(c: char) -> bool {
    matches!(
        c,
        'a' | 'e' | 'i' | 'o' | 'u' | 'y'
            | 'ă' | 'â' | 'ê' | 'ô' | 'ơ' | 'ư'
            | 'à' | 'á' | 'ả' | 'ã' | 'ạ'
            | 'ằ' | 'ắ' | 'ẳ' | 'ẵ' | 'ặ'
            | 'ầ' | 'ấ' | 'ẩ' | 'ẫ' | 'ậ'
            | 'è' | 'é' | 'ẻ' | 'ẽ' | 'ẹ'
            | 'ề' | 'ế' | 'ể' | 'ễ' | 'ệ'
            | 'ì' | 'í' | 'ỉ' | 'ĩ' | 'ị'
            | 'ò' | 'ó' | 'ỏ' | 'õ' | 'ọ'
            | 'ồ' | 'ố' | 'ổ' | 'ỗ' | 'ộ'
            | 'ờ' | 'ớ' | 'ở' | 'ỡ' | 'ợ'
            | 'ù' | 'ú' | 'ủ' | 'ũ' | 'ụ'
            | 'ừ' | 'ứ' | 'ử' | 'ữ' | 'ự'
            | 'ỳ' | 'ý' | 'ỷ' | 'ỹ' | 'ỵ'
    )
}

pub fn fnv1a_32(text: &str) -> u32 {
    let mut h = FNV1A_32_OFFSET_BASIS;
    for &b in text.as_bytes() {
        h ^= b as u32;
        h = h.wrapping_mul(FNV1A_32_PRIME);
    }
    h
}

pub fn char_ngram_buckets(text: &str, num_buckets: usize) -> Vec<usize> {
    let norm: String = text.to_lowercase().nfc().collect();
    let padded = format!("<{norm}>");
    let chars: Vec<char> = padded.chars().collect();
    let n_chars = chars.len();
    let mut buckets = Vec::new();
    for n in CHAR_NGRAM_MIN..=CHAR_NGRAM_MAX {
        if n_chars < n {
            continue;
        }
        for i in 0..=(n_chars - n) {
            let sub: String = chars[i..i + n].iter().collect();
            buckets.push((fnv1a_32(&sub) as usize) % num_buckets);
        }
    }
    if buckets.is_empty() {
        buckets.push((fnv1a_32(&padded) as usize) % num_buckets);
    }
    buckets
}

pub fn is_valid_calendar_ddmm(text: &str) -> bool {
    let Ok(Some(caps)) = RX_SLASH_NUM.captures(text) else {
        return false;
    };
    let day: u32 = caps.get(1).and_then(|m| m.as_str().parse().ok()).unwrap_or(0);
    let month: u32 = caps.get(2).and_then(|m| m.as_str().parse().ok()).unwrap_or(0);
    if !(1..=12).contains(&month) {
        return false;
    }
    day >= 1 && day <= DAYS_IN_MONTH[month as usize]
}

pub fn has_3digit_group(text: &str) -> bool {
    let has_dot = text.contains('.');
    let has_comma = text.contains(',');
    if (!has_dot && !has_comma) || (has_dot && has_comma) {
        return false;
    }
    let sep = if has_dot { '.' } else { ',' };
    let parts: Vec<&str> = text.split(sep).collect();
    if parts.len() < 2 {
        return false;
    }
    let first = parts[0];
    if first.is_empty()
        || first.len() > 3
        || first.starts_with('0')
        || !first.bytes().all(|b| b.is_ascii_digit())
    {
        return false;
    }
    parts[1..]
        .iter()
        .all(|p| p.len() == 3 && p.bytes().all(|b| b.is_ascii_digit()))
}

pub fn is_plural_caps(text: &str) -> bool {
    RX_PLURAL_CAPS.is_match(text).unwrap_or(false)
}

pub fn is_range_num_span(text: &str) -> bool {
    RX_RANGE_NUM.is_match(text).unwrap_or(false)
}

pub fn split_num_unit_span(text: &str) -> Option<(String, String)> {
    if let Ok(Some(caps)) = RX_NUM_UNIT.captures(text) {
        let num = caps.get(1)?.as_str().to_string();
        let unit = caps.get(2)?.as_str().to_string();
        return Some((num, unit));
    }
    None
}

pub fn label_mask(cand_type: CandidateType, surface: &str) -> Vec<u8> {
    match cand_type {
        CandidateType::None => Vec::new(),
        CandidateType::Homograph => {
            let low = surface.to_lowercase();
            if SPELLABLE_SHORT_HOMOGRAPHS.contains(low.as_str()) {
                vec![1, 1, 1, 0, 0]
            } else {
                vec![1, 1, 0, 0, 0]
            }
        }
        CandidateType::AcronymCaps => vec![1, 1, 1, 0, 0],
        CandidateType::RomanCand => vec![1, 1, 1, 1, 1],
        CandidateType::NumUnit => {
            // [NUM_VI, NUM_EN, UNIT_VI, UNIT_EN, NOT_UNIT_VI, DATE_VI, FRACTION_VI, SCORE_VI, DECIMAL_VI, THOUSAND_VI, VERSION_VI, VERSION_EN, RANGE_VI]
            vec![0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0]
        }
        CandidateType::SlashNum => {
            let d = u8::from(is_valid_calendar_ddmm(surface));
            vec![0, 1, 0, 0, 0, d, 1, 1, 0, 0, 0, 0, 0]
        }
        CandidateType::DotNum => {
            let dec = u8::from(surface.matches('.').count() < 2);
            let thou = u8::from(has_3digit_group(surface));
            vec![0, 1, 0, 0, 0, 0, 0, 0, dec, thou, 1, 1, 0]
        }
        CandidateType::PlainNum => {
            if RX_RANGE_NUM.is_match(surface).unwrap_or(false) {
                vec![1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
            } else {
                vec![1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
            }
        }
    }
}

pub fn classify_candidate(surface: &str, sea_dict: Option<&SeaDictionary>) -> CandidateType {
    if surface.is_empty() || RX_PUNCT.is_match(surface).unwrap_or(false) {
        return CandidateType::None;
    }
    if RX_URL.is_match(surface).unwrap_or(false)
        || RX_DATE_3PART.is_match(surface).unwrap_or(false)
    {
        return CandidateType::None;
    }
    if RX_CURRENCY_NUM.is_match(surface).unwrap_or(false)
        || RX_NUM_UNIT.is_match(surface).unwrap_or(false)
    {
        return CandidateType::NumUnit;
    }
    if RX_SLASH_NUM.is_match(surface).unwrap_or(false) {
        return CandidateType::SlashNum;
    }
    if RX_DOT_NUM.is_match(surface).unwrap_or(false) {
        return CandidateType::DotNum;
    }
    if RX_RANGE_NUM.is_match(surface).unwrap_or(false)
        || RX_PLAIN_NUM.is_match(surface).unwrap_or(false)
    {
        return CandidateType::PlainNum;
    }
    if has_vi_diacritic(surface) {
        return CandidateType::None;
    }
    if RX_ROMAN_CAND.is_match(surface).unwrap_or(false) && ROMAN_1_30.contains(surface) {
        return CandidateType::RomanCand;
    }
    if RX_ACRONYM_CAPS.is_match(surface).unwrap_or(false) {
        return CandidateType::AcronymCaps;
    }
    let low = surface.to_lowercase();
    if crate::phonemizer::is_extra_homograph(&low) {
        return CandidateType::Homograph;
    }
    if let Some(sd) = sea_dict {
        if sd.is_true_level_homograph(&low).unwrap_or(false) {
            return CandidateType::Homograph;
        }
    }
    CandidateType::None
}

// ---------------------------------------------------------------------------
// Analyzed span & routing output types
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct SpanInfo {
    pub text: String,
    pub start: usize, // byte offset in NFC string
    pub end: usize,   // byte offset in NFC string
    pub cand_type: CandidateType,
    pub cand_index: Option<usize>,
    pub head: Option<char>,
    pub label_mask: Vec<u8>,
    pub features: [f32; NUM_FEATURES],
}

#[derive(Debug, Clone, Serialize)]
pub struct SpanDecision {
    pub text: String,
    pub start: usize,
    pub end: usize,
    pub cand_type: CandidateType,
    pub cand_index: usize,
    pub head: char,
    pub label: RouteLabel,
    pub confidence: f32,
}

#[derive(Debug, Clone)]
pub struct RouteResult {
    pub text: String,
    pub num_candidates: usize,
    pub decisions: Vec<SpanDecision>,
}

impl RouteResult {
    #[inline]
    pub fn is_fast_path(&self) -> bool {
        self.num_candidates == 0
    }
}

/// Mirror Python `round(x, 6)` for deterministic feature parity.
#[inline]
fn round6(x: f32) -> f32 {
    ((x as f64) * 1_000_000.0).round() as f32 / 1_000_000.0
}

pub fn analyze_sentence(text: &str, sea_dict: Option<&SeaDictionary>) -> (String, Vec<SpanInfo>) {
    let nfc: String = text.nfc().collect();
    let raw_spans: Vec<(&str, usize, usize)> = RX_SPAN
        .find_iter(&nfc)
        .filter_map(|m| m.ok().map(|mat| (mat.as_str(), mat.start(), mat.end())))
        .collect();

    let alpha_tokens: Vec<&str> = raw_spans
        .iter()
        .map(|(t, _, _)| *t)
        .filter(|t| t.chars().any(|c| c.is_alphabetic()))
        .collect();
    let sent_has_vi_diac = if alpha_tokens.iter().any(|t| has_vi_diacritic(t)) {
        1.0f32
    } else {
        0.0f32
    };
    let sent_all_caps_ratio = if !alpha_tokens.is_empty() {
        let caps = alpha_tokens
            .iter()
            .filter(|t| {
                t.chars().count() >= 2
                    && t.chars().all(|c| c.is_alphabetic())
                    && t.chars().all(|c| !c.is_alphabetic() || c.is_uppercase())
            })
            .count();
        (caps as f64 / alpha_tokens.len() as f64) as f32
    } else {
        0.0f32
    };

    let mut in_quote = false;
    let mut quote_flags = Vec::with_capacity(raw_spans.len());
    for (tok, _, _) in &raw_spans {
        if *tok == "\"" || *tok == "“" || *tok == "”" {
            quote_flags.push(1.0f32);
            if *tok == "“" {
                in_quote = true;
            } else if *tok == "”" {
                in_quote = false;
            } else {
                in_quote = !in_quote;
            }
        } else {
            quote_flags.push(if in_quote { 1.0 } else { 0.0 });
        }
    }

    let mut spans = Vec::with_capacity(raw_spans.len());
    let mut cand_counter = 0usize;

    for (idx, &(tok, start, end)) in raw_spans.iter().enumerate() {
        let mut cand_type = classify_candidate(tok, sea_dict);
        // Single-letter homograph hygiene: exclude `v` before versions (v2.1.3)
        // and single letters directly touching numeric spans (H2O, B2).
        if cand_type == CandidateType::Homograph && tok.chars().count() == 1 {
            let prev = if idx > 0 { Some(raw_spans[idx - 1]) } else { None };
            let next = raw_spans.get(idx + 1).copied();
            let adj_prev_digit = prev
                .is_some_and(|p| p.2 == start && p.0.chars().any(|c| c.is_ascii_digit()));
            let adj_next_digit = next
                .is_some_and(|n| n.1 == end && n.0.chars().any(|c| c.is_ascii_digit()));
            if (tok.eq_ignore_ascii_case("v") && adj_next_digit)
                || adj_prev_digit
                || adj_next_digit
            {
                cand_type = CandidateType::None;
            }
        }

        let (cand_index, head, lmask) = if cand_type != CandidateType::None {
            let ci = cand_counter;
            cand_counter += 1;
            (Some(ci), cand_type.head(), label_mask(cand_type, tok))
        } else {
            (None, None, Vec::new())
        };

        let is_punct = RX_PUNCT.is_match(tok).unwrap_or(false);
        let is_sent_brk = RX_SENT_BREAK.is_match(tok).unwrap_or(false);
        let low = tok.to_lowercase();

        let (in_vi, in_en, is_homo, is_oov) = if let Some(sd) = sea_dict {
            if !is_punct && tok.chars().any(|c| c.is_alphabetic()) {
                match sd.word_flags(&low) {
                    Ok(f) => (
                        f.in_vi_dict as u8 as f32,
                        f.in_en_dict as u8 as f32,
                        f.is_homograph as u8 as f32,
                        f.is_oov as u8 as f32,
                    ),
                    Err(_) => (0.0, 0.0, 0.0, 1.0),
                }
            } else {
                (
                    0.0,
                    0.0,
                    crate::phonemizer::is_extra_homograph(&low) as u8 as f32,
                    if is_punct { 0.0 } else { 1.0 },
                )
            }
        } else {
            (
                0.0,
                0.0,
                crate::phonemizer::is_extra_homograph(&low) as u8 as f32,
                if is_punct { 0.0 } else { 1.0 },
            )
        };

        let has_cased = tok.chars().any(|c| c.is_alphabetic());
        let is_lower = has_cased && tok.chars().filter(|c| c.is_alphabetic()).all(|c| c.is_lowercase());
        let is_upper = has_cased && tok.chars().filter(|c| c.is_alphabetic()).all(|c| c.is_uppercase());
        let mut ch_it = tok.chars();
        let first_upper = ch_it.next().is_some_and(|c| c.is_uppercase());
        let rest_chars: Vec<char> = ch_it.collect();
        let rest_lower = !rest_chars.is_empty()
            && rest_chars
                .iter()
                .filter(|c| c.is_alphabetic())
                .all(|c| c.is_lowercase())
            && rest_chars.iter().any(|c| c.is_alphabetic());
        let (c_low, c_title, c_up, c_other) = if is_lower {
            (1.0, 0.0, 0.0, 0.0)
        } else if is_upper {
            (0.0, 0.0, 1.0, 0.0)
        } else if first_upper && rest_lower {
            (0.0, 1.0, 0.0, 0.0)
        } else {
            (0.0, 0.0, 0.0, 1.0)
        };

        let length = tok.chars().count();
        let len_norm = ((length as f64) / 12.0).min(1.0) as f32;
        let vowels = low.chars().filter(|&c| is_vi_vowel(c)).count();
        let vowel_ratio = if length > 0 {
            (vowels as f64 / length as f64) as f32
        } else {
            0.0
        };
        let has_digit = tok.chars().any(|c| c.is_ascii_digit()) as u8 as f32;

        let mut feats = [0.0f32; NUM_FEATURES];
        feats[0] = has_vi_diacritic(tok) as u8 as f32;
        feats[1] = RX_HAS_FJWZ.is_match(tok).unwrap_or(false) as u8 as f32;
        feats[2] = in_vi;
        feats[3] = in_en;
        feats[4] = is_homo;
        feats[5] = RX_VALID_VI_SYL.is_match(&low).unwrap_or(false) as u8 as f32;
        feats[6] = is_oov;
        feats[7] = c_low;
        feats[8] = c_title;
        feats[9] = c_up;
        feats[10] = c_other;
        feats[11] = round6(len_norm);
        feats[12] = round6(vowel_ratio);
        feats[13] = has_digit;
        feats[14 + (cand_type as usize)] = 1.0;
        feats[22] = (cand_type == CandidateType::SlashNum && is_valid_calendar_ddmm(tok)) as u8 as f32;
        feats[23] = (cand_type == CandidateType::DotNum && has_3digit_group(tok)) as u8 as f32;
        feats[24] = is_plural_caps(tok) as u8 as f32;
        feats[25] = sent_has_vi_diac;
        feats[26] = round6(sent_all_caps_ratio);
        feats[27] = quote_flags[idx];
        feats[28] = is_punct as u8 as f32;
        feats[29] = is_sent_brk as u8 as f32;
        feats[30] = (idx == 0) as u8 as f32;
        feats[31] = (tok.matches('.').count() >= 2) as u8 as f32;

        spans.push(SpanInfo {
            text: tok.to_string(),
            start,
            end,
            cand_type,
            cand_index,
            head,
            label_mask: lmask,
            features: feats,
        });
    }

    (nfc, spans)
}

// ---------------------------------------------------------------------------
// VPRT v1 binary reader & zero-dependency per-row INT8 forward pass
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct TensorView {
    is_int8: bool,
    shape: Vec<usize>,
    data_offset: usize,
    scale_offset: usize, // only used when is_int8 == true
}

#[derive(Debug, Clone)]
struct DenseMat {
    cols: usize,
    w: Vec<f32>, // pre-dequantized contiguous row-major f32 (~1.14 MB total for all dense layers)
    b: Vec<f32>,
}

#[derive(Debug, Clone)]
struct GruLayerDense {
    w_ih: DenseMat,
    w_hh: DenseMat,
    w_ih_rev: DenseMat,
    w_hh_rev: DenseMat,
}

/// Pure-Rust `VPRT v1` Micro-Router (`LexChar-BiGRU` Tier `M`).
///
/// Large embedding tables stay packed as `int8` inside `bytes`; tiny dense GRU/Linear
/// layers (~1.14 MB total) are pre-dequantized once at load time for fast SIMD matvec.
#[derive(Debug, Clone)]
pub struct MicroRouter {
    bytes: Vec<u8>,
    pub flags: u32,
    pub word_vocab_size: usize,
    pub word_dim: usize,
    pub char_bkts: usize,
    pub char_dim: usize,
    pub feat_dim: usize,
    pub hidden_dim: usize,
    pub num_layers: usize,
    pub n_head_a: usize,
    pub n_head_b: usize,
    pub schema_sha256: String,
    pub payload_sha256: String,
    pub file_sha256: String,
    word_ranges: Vec<(usize, usize)>, // offsets inside `bytes`
    word_emb: TensorView,
    char_emb: TensorView,
    feat_proj: DenseMat,
    gru_layers: Vec<GruLayerDense>,
    res_proj: DenseMat,
    norm_w: Vec<f32>,
    norm_b: Vec<f32>,
    head_a: DenseMat,
    head_b: DenseMat,
}

#[inline]
fn read_u16_le(bytes: &[u8], pos: usize) -> Result<u16> {
    let end = pos + 2;
    if end > bytes.len() {
        return Err(PhonemizerError::InvalidRouter("Truncated VPRT u16.".into()));
    }
    Ok(u16::from_le_bytes([bytes[pos], bytes[pos + 1]]))
}

#[inline]
fn read_u32_le(bytes: &[u8], pos: usize) -> Result<u32> {
    let end = pos + 4;
    if end > bytes.len() {
        return Err(PhonemizerError::InvalidRouter("Truncated VPRT u32.".into()));
    }
    Ok(u32::from_le_bytes([
        bytes[pos],
        bytes[pos + 1],
        bytes[pos + 2],
        bytes[pos + 3],
    ]))
}

#[inline]
fn read_f32_le(bytes: &[u8], pos: usize) -> f32 {
    f32::from_le_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]])
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

impl MicroRouter {
    /// Load and verify the bundled `VPRT v1` router against [`SCHEMA_V1_SHA256`].
    pub fn from_embedded() -> Result<Self> {
        Self::from_bytes(EMBEDDED_ROUTER_V1_BYTES.to_vec(), Some(SCHEMA_V1_SHA256))
    }

    /// Load and verify a `VPRT v1` binary from disk against [`SCHEMA_V1_SHA256`].
    pub fn from_file(path: &Path) -> Result<Self> {
        let bytes = fs::read(path)?;
        Self::from_bytes(bytes, Some(SCHEMA_V1_SHA256))
    }

    /// Load and verify a `VPRT v1` binary from raw bytes.
    pub fn from_bytes(bytes: Vec<u8>, expected_schema_sha256: Option<&str>) -> Result<Self> {
        if bytes.len() < 112 {
            return Err(PhonemizerError::InvalidRouter(
                "Truncated VPRT v1 header.".into(),
            ));
        }
        if &bytes[0..4] != VPRT_MAGIC {
            return Err(PhonemizerError::InvalidRouter(
                "Invalid VPRT v1 magic header.".into(),
            ));
        }
        let version = read_u32_le(&bytes, 4)?;
        if version != VPRT_VERSION {
            return Err(PhonemizerError::InvalidRouter(format!(
                "Unsupported VPRT version {version}; expected {VPRT_VERSION}."
            )));
        }
        let flags = read_u32_le(&bytes, 8)?;
        let word_vocab_size = read_u32_le(&bytes, 12)? as usize;
        let word_dim = read_u32_le(&bytes, 16)? as usize;
        let char_bkts = read_u32_le(&bytes, 20)? as usize;
        let char_dim = read_u32_le(&bytes, 24)? as usize;
        let feat_dim = read_u32_le(&bytes, 28)? as usize;
        let hidden_dim = read_u32_le(&bytes, 32)? as usize;
        let num_layers = read_u32_le(&bytes, 36)? as usize;
        let n_head_a = read_u32_le(&bytes, 40)? as usize;
        let n_head_b = read_u32_le(&bytes, 44)? as usize;

        if n_head_a != N_HEAD_A || n_head_b != N_HEAD_B {
            return Err(PhonemizerError::InvalidRouter(format!(
                "Unexpected head dims ({n_head_a}, {n_head_b}); expected ({N_HEAD_A}, {N_HEAD_B})."
            )));
        }

        let schema_sha256 = bytes_to_hex(&bytes[48..80]);
        let payload_sha256 = bytes_to_hex(&bytes[80..112]);
        if let Some(exp) = expected_schema_sha256 {
            if schema_sha256 != exp {
                return Err(PhonemizerError::InvalidRouter(format!(
                    "VPRT v1 schema_sha256 mismatch: got {schema_sha256}, expected {exp}."
                )));
            }
        }
        let actual_payload_sha = bytes_to_hex(&sha256(&bytes[112..]));
        if actual_payload_sha != payload_sha256 {
            return Err(PhonemizerError::InvalidRouter(format!(
                "VPRT v1 payload_sha256 mismatch: got {actual_payload_sha}, expected {payload_sha256}."
            )));
        }
        let file_sha256 = bytes_to_hex(&sha256(&bytes));

        let mut pos = 112usize;
        let w_count = read_u32_le(&bytes, pos)? as usize;
        pos += 4;
        if w_count != word_vocab_size || w_count < 2 {
            return Err(PhonemizerError::InvalidRouter(
                "Invalid VPRT word table count.".into(),
            ));
        }
        let mut word_ranges = Vec::with_capacity(w_count);
        for _ in 0..w_count {
            let blen = read_u16_le(&bytes, pos)? as usize;
            pos += 2;
            let end = pos
                .checked_add(blen)
                .ok_or_else(|| PhonemizerError::InvalidRouter("Word offset overflow.".into()))?;
            if end > bytes.len() {
                return Err(PhonemizerError::InvalidRouter("Truncated word table.".into()));
            }
            word_ranges.push((pos, end));
            pos = end;
        }

        let mut tensors = HashMap::new();
        while pos < bytes.len() {
            let nlen = read_u16_le(&bytes, pos)? as usize;
            pos += 2;
            let name_end = pos
                .checked_add(nlen)
                .ok_or_else(|| PhonemizerError::InvalidRouter("Tensor name overflow.".into()))?;
            if name_end + 2 > bytes.len() {
                return Err(PhonemizerError::InvalidRouter("Truncated tensor header.".into()));
            }
            let name = std::str::from_utf8(&bytes[pos..name_end])
                .map_err(|_| PhonemizerError::InvalidRouter("Non-ASCII tensor name.".into()))?
                .to_string();
            pos = name_end;
            let dtype = bytes[pos];
            let ndim = bytes[pos + 1] as usize;
            pos += 2;
            let mut shape = Vec::with_capacity(ndim);
            let mut numel = 1usize;
            for _ in 0..ndim {
                let d = read_u32_le(&bytes, pos)? as usize;
                pos += 4;
                shape.push(d);
                numel = numel
                    .checked_mul(d)
                    .ok_or_else(|| PhonemizerError::InvalidRouter("Tensor shape overflow.".into()))?;
            }
            match dtype {
                1 => {
                    let data_offset = pos;
                    let data_end = data_offset
                        .checked_add(numel)
                        .ok_or_else(|| PhonemizerError::InvalidRouter("INT8 data overflow.".into()))?;
                    let last = *shape.last().unwrap_or(&1);
                    if last == 0 || numel % last != 0 {
                        return Err(PhonemizerError::InvalidRouter("Invalid INT8 tensor shape.".into()));
                    }
                    let rows = numel / last;
                    let scale_offset = data_end;
                    let scale_end = scale_offset
                        .checked_add(rows * 4)
                        .ok_or_else(|| PhonemizerError::InvalidRouter("INT8 scale overflow.".into()))?;
                    if scale_end > bytes.len() {
                        return Err(PhonemizerError::InvalidRouter("Truncated INT8 tensor.".into()));
                    }
                    pos = scale_end;
                    tensors.insert(
                        name,
                        TensorView {
                            is_int8: true,
                            shape,
                            data_offset,
                            scale_offset,
                        },
                    );
                }
                0 => {
                    let data_offset = pos;
                    let data_end = data_offset
                        .checked_add(numel * 4)
                        .ok_or_else(|| PhonemizerError::InvalidRouter("F32 data overflow.".into()))?;
                    if data_end > bytes.len() {
                        return Err(PhonemizerError::InvalidRouter("Truncated F32 tensor.".into()));
                    }
                    pos = data_end;
                    tensors.insert(
                        name,
                        TensorView {
                            is_int8: false,
                            shape,
                            data_offset,
                            scale_offset: 0,
                        },
                    );
                }
                other => {
                    return Err(PhonemizerError::InvalidRouter(format!(
                        "Unsupported tensor dtype {other} for {name}."
                    )));
                }
            }
        }

        let take = |map: &HashMap<String, TensorView>, name: &str| -> Result<TensorView> {
            map.get(name).cloned().ok_or_else(|| {
                PhonemizerError::InvalidRouter(format!("Missing required tensor '{name}' in VPRT v1."))
            })
        };

        let deq_vec = |bytes: &[u8], tv: &TensorView| -> Vec<f32> {
            let numel: usize = tv.shape.iter().product();
            if tv.is_int8 {
                let cols = *tv.shape.last().unwrap_or(&1);
                let rows = numel / cols;
                let mut out = vec![0.0f32; numel];
                for r in 0..rows {
                    let rs = read_f32_le(bytes, tv.scale_offset + r * 4);
                    let off = tv.data_offset + r * cols;
                    let dst = &mut out[r * cols..(r + 1) * cols];
                    let src = &bytes[off..off + cols];
                    for (d, &q) in dst.iter_mut().zip(src.iter()) {
                        *d = (q as i8 as f32) * rs;
                    }
                }
                out
            } else {
                let mut out = Vec::with_capacity(numel);
                let slice = &bytes[tv.data_offset..tv.data_offset + numel * 4];
                for ch in slice.chunks_exact(4) {
                    out.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
                }
                out
            }
        };

        let make_dense = |w_name: &str, b_name: &str| -> Result<DenseMat> {
            let wv = take(&tensors, w_name)?;
            let bv = take(&tensors, b_name)?;
            Ok(DenseMat {
                cols: wv.shape[1],
                w: deq_vec(&bytes, &wv),
                b: deq_vec(&bytes, &bv),
            })
        };

        let word_emb = take(&tensors, "word_emb.weight")?;
        let char_emb = take(&tensors, "char_emb.weight")?;
        let feat_proj = make_dense("feat_proj.weight", "feat_proj.bias")?;
        let res_proj = make_dense("res_proj.weight", "res_proj.bias")?;
        let norm_w = deq_vec(&bytes, &take(&tensors, "norm.weight")?);
        let norm_b = deq_vec(&bytes, &take(&tensors, "norm.bias")?);
        let head_a = make_dense("head_a.weight", "head_a.bias")?;
        let head_b = make_dense("head_b.weight", "head_b.bias")?;
        let mut gru_layers = Vec::with_capacity(num_layers);
        for layer in 0..num_layers {
            let w_ih = make_dense(
                &format!("gru.weight_ih_l{layer}"),
                &format!("gru.bias_ih_l{layer}"),
            )?;
            let w_hh = make_dense(
                &format!("gru.weight_hh_l{layer}"),
                &format!("gru.bias_hh_l{layer}"),
            )?;
            let w_ih_rev = make_dense(
                &format!("gru.weight_ih_l{layer}_reverse"),
                &format!("gru.bias_ih_l{layer}_reverse"),
            )?;
            let w_hh_rev = make_dense(
                &format!("gru.weight_hh_l{layer}_reverse"),
                &format!("gru.bias_hh_l{layer}_reverse"),
            )?;
            gru_layers.push(GruLayerDense {
                w_ih,
                w_hh,
                w_ih_rev,
                w_hh_rev,
            });
        }

        Ok(Self {
            bytes,
            flags,
            word_vocab_size,
            word_dim,
            char_bkts,
            char_dim,
            feat_dim,
            hidden_dim,
            num_layers,
            n_head_a,
            n_head_b,
            schema_sha256,
            payload_sha256,
            file_sha256,
            word_ranges,
            word_emb,
            char_emb,
            feat_proj,
            gru_layers,
            res_proj,
            norm_w,
            norm_b,
            head_a,
            head_b,
        })
    }

    /// UTF-8 byte-order binary search over `word_table[2..]` (OOV -> `1` `<unk>`).
    pub fn lookup_word_id(&self, word: &str) -> usize {
        let lower = word.to_lowercase();
        let target = lower.as_bytes();
        let real_len = self.word_ranges.len().saturating_sub(2);
        if real_len == 0 {
            return 1;
        }
        let mut lo = 0usize;
        let mut hi = real_len - 1;
        loop {
            let mid = lo + (hi - lo) / 2;
            let (s, e) = self.word_ranges[mid + 2];
            match self.bytes[s..e].cmp(target) {
                Ordering::Equal => return mid + 2,
                Ordering::Less => {
                    if mid == hi {
                        return 1;
                    }
                    lo = mid + 1;
                }
                Ordering::Greater => {
                    if mid == lo {
                        return 1;
                    }
                    hi = mid - 1;
                }
            }
        }
    }

    #[inline]
    fn add_row(&self, t: &TensorView, row: usize, dst: &mut [f32], scale_mul: f32) {
        let cols = t.shape[1];
        if t.is_int8 {
            let rs = read_f32_le(&self.bytes, t.scale_offset + row * 4) * scale_mul;
            let off = t.data_offset + row * cols;
            let qrow = &self.bytes[off..off + cols];
            for (d, &q) in dst.iter_mut().zip(qrow.iter()) {
                *d += (q as i8 as f32) * rs;
            }
        } else {
            let off = t.data_offset + row * cols * 4;
            let brow = &self.bytes[off..off + cols * 4];
            for (d, ch) in dst.iter_mut().zip(brow.chunks_exact(4)) {
                *d += f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]) * scale_mul;
            }
        }
    }

    #[inline]
    fn dot_f32(w_row: &[f32], x: &[f32]) -> f32 {
        #[cfg(target_arch = "aarch64")]
        {
            use std::arch::aarch64::*;
            unsafe {
                let mut acc0 = vdupq_n_f32(0.0);
                let mut acc1 = vdupq_n_f32(0.0);
                let mut i = 0usize;
                let n = w_row.len();
                while i + 8 <= n {
                    let w0 = vld1q_f32(w_row.as_ptr().add(i));
                    let x0 = vld1q_f32(x.as_ptr().add(i));
                    let w1 = vld1q_f32(w_row.as_ptr().add(i + 4));
                    let x1 = vld1q_f32(x.as_ptr().add(i + 4));
                    acc0 = vfmaq_f32(acc0, w0, x0);
                    acc1 = vfmaq_f32(acc1, w1, x1);
                    i += 8;
                }
                let mut sum = vaddvq_f32(vaddq_f32(acc0, acc1));
                while i < n {
                    sum += *w_row.get_unchecked(i) * *x.get_unchecked(i);
                    i += 1;
                }
                sum
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let mut a0 = 0.0f32;
            let mut a1 = 0.0f32;
            let mut a2 = 0.0f32;
            let mut a3 = 0.0f32;
            let mut wc = w_row.chunks_exact(4);
            let mut xc = x.chunks_exact(4);
            for (w4, x4) in wc.by_ref().zip(xc.by_ref()) {
                a0 += w4[0] * x4[0];
                a1 += w4[1] * x4[1];
                a2 += w4[2] * x4[2];
                a3 += w4[3] * x4[3];
            }
            let mut sum = (a0 + a1) + (a2 + a3);
            for (&wv, &xv) in wc.remainder().iter().zip(xc.remainder().iter()) {
                sum += wv * xv;
            }
            sum
        }
    }

    #[inline]
    fn dense_matvec(m: &DenseMat, x: &[f32], out: &mut [f32]) {
        let cols = m.cols;
        let rows = out.len();
        #[cfg(target_arch = "aarch64")]
        {
            use std::arch::aarch64::*;
            let mut r = 0usize;
            while r + 4 <= rows {
                let r0 = &m.w[r * cols..(r + 1) * cols];
                let r1 = &m.w[(r + 1) * cols..(r + 2) * cols];
                let r2 = &m.w[(r + 2) * cols..(r + 3) * cols];
                let r3 = &m.w[(r + 3) * cols..(r + 4) * cols];
                unsafe {
                    let mut a0 = vdupq_n_f32(0.0);
                    let mut a1 = vdupq_n_f32(0.0);
                    let mut a2 = vdupq_n_f32(0.0);
                    let mut a3 = vdupq_n_f32(0.0);
                    let mut i = 0usize;
                    while i + 4 <= cols {
                        let xv = vld1q_f32(x.as_ptr().add(i));
                        a0 = vfmaq_f32(a0, vld1q_f32(r0.as_ptr().add(i)), xv);
                        a1 = vfmaq_f32(a1, vld1q_f32(r1.as_ptr().add(i)), xv);
                        a2 = vfmaq_f32(a2, vld1q_f32(r2.as_ptr().add(i)), xv);
                        a3 = vfmaq_f32(a3, vld1q_f32(r3.as_ptr().add(i)), xv);
                        i += 4;
                    }
                    let mut s0 = vaddvq_f32(a0);
                    let mut s1 = vaddvq_f32(a1);
                    let mut s2 = vaddvq_f32(a2);
                    let mut s3 = vaddvq_f32(a3);
                    while i < cols {
                        let xv = *x.get_unchecked(i);
                        s0 += *r0.get_unchecked(i) * xv;
                        s1 += *r1.get_unchecked(i) * xv;
                        s2 += *r2.get_unchecked(i) * xv;
                        s3 += *r3.get_unchecked(i) * xv;
                        i += 1;
                    }
                    out[r] = s0 + m.b[r];
                    out[r + 1] = s1 + m.b[r + 1];
                    out[r + 2] = s2 + m.b[r + 2];
                    out[r + 3] = s3 + m.b[r + 3];
                }
                r += 4;
            }
            while r < rows {
                let row = &m.w[r * cols..(r + 1) * cols];
                out[r] = Self::dot_f32(row, x) + m.b[r];
                r += 1;
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            for r in 0..rows {
                let row = &m.w[r * cols..(r + 1) * cols];
                out[r] = Self::dot_f32(row, x) + m.b[r];
            }
        }
    }

    fn gru_layer(
        &self,
        input: &[f32],
        seq_len: usize,
        in_dim: usize,
        w_ih: &DenseMat,
        w_hh: &DenseMat,
        reverse: bool,
        dst: &mut [f32],
        dst_stride: usize,
        dst_col_offset: usize,
    ) {
        let h_dim = self.hidden_dim;
        let mut h = vec![0.0f32; h_dim];
        let mut gi = vec![0.0f32; 3 * h_dim];
        let mut gh = vec![0.0f32; 3 * h_dim];

        for step in 0..seq_len {
            let t = if reverse { seq_len - 1 - step } else { step };
            let x_t = &input[t * in_dim..(t + 1) * in_dim];
            Self::dense_matvec(w_ih, x_t, &mut gi);
            Self::dense_matvec(w_hh, &h, &mut gh);
            for j in 0..h_dim {
                let r = sigmoid(gi[j] + gh[j]);
                let z = sigmoid(gi[h_dim + j] + gh[h_dim + j]);
                let n = (gi[2 * h_dim + j] + r * gh[2 * h_dim + j]).tanh();
                h[j] = (1.0 - z) * n + z * h[j];
            }
            let out_s = t * dst_stride + dst_col_offset;
            dst[out_s..out_s + h_dim].copy_from_slice(&h);
        }
    }

    /// Run exact forward pass from precomputed IDs/features (used by parity tests).
    pub fn forward_raw(
        &self,
        word_ids: &[usize],
        char_ids: &[[usize; MAX_CHARS]],
        char_mask: &[[f32; MAX_CHARS]],
        features: &[[f32; NUM_FEATURES]],
    ) -> (Vec<[f32; N_HEAD_A]>, Vec<[f32; N_HEAD_B]>) {
        let seq_len = word_ids.len();
        let in_dim = self.word_dim + self.char_dim + self.feat_dim;
        let dim2 = self.hidden_dim * 2;

        let mut x = vec![0.0f32; seq_len * in_dim];
        let mut feat_buf = vec![0.0f32; self.feat_dim];
        for t in 0..seq_len {
            let row = &mut x[t * in_dim..(t + 1) * in_dim];
            self.add_row(&self.word_emb, word_ids[t], &mut row[..self.word_dim], 1.0);

            let mut denom = 0.0f32;
            let c_slice = &mut row[self.word_dim..self.word_dim + self.char_dim];
            for k in 0..MAX_CHARS {
                let m = char_mask[t][k];
                if m > 0.0 {
                    self.add_row(&self.char_emb, char_ids[t][k], c_slice, m);
                    denom += m;
                }
            }
            let inv_d = 1.0 / denom.max(1.0);
            for v in c_slice.iter_mut() {
                *v *= inv_d;
            }

            Self::dense_matvec(&self.feat_proj, &features[t], &mut feat_buf);
            let f_dst = &mut row[self.word_dim + self.char_dim..];
            for j in 0..self.feat_dim {
                f_dst[j] = silu(feat_buf[j]);
            }
        }

        let mut h_a = vec![0.0f32; seq_len * dim2];
        let mut h_b = vec![0.0f32; seq_len * dim2];
        for (layer_idx, gv) in self.gru_layers.iter().enumerate() {
            let (cur_in, cur_in_dim, dst) = if layer_idx == 0 {
                (x.as_slice(), in_dim, &mut h_a)
            } else if layer_idx % 2 == 1 {
                (h_a.as_slice(), dim2, &mut h_b)
            } else {
                (h_b.as_slice(), dim2, &mut h_a)
            };
            self.gru_layer(cur_in, seq_len, cur_in_dim, &gv.w_ih, &gv.w_hh, false, dst, dim2, 0);
            self.gru_layer(cur_in, seq_len, cur_in_dim, &gv.w_ih_rev, &gv.w_hh_rev, true, dst, dim2, self.hidden_dim);
        }
        let h_final = if self.num_layers % 2 == 1 { &h_a } else { &h_b };

        let mut res = vec![0.0f32; dim2];
        let mut normed = vec![0.0f32; dim2];
        let mut logits_a = Vec::with_capacity(seq_len);
        let mut logits_b = Vec::with_capacity(seq_len);

        for t in 0..seq_len {
            let x_t = &x[t * in_dim..(t + 1) * in_dim];
            let h_t = &h_final[t * dim2..(t + 1) * dim2];
            Self::dense_matvec(&self.res_proj, x_t, &mut res);
            let mut mean = 0.0f32;
            for j in 0..dim2 {
                res[j] += h_t[j];
                mean += res[j];
            }
            mean /= dim2 as f32;
            let mut var = 0.0f32;
            for j in 0..dim2 {
                let d = res[j] - mean;
                var += d * d;
            }
            var /= dim2 as f32;
            let inv_std = 1.0 / (var + 1e-5f32).sqrt();
            for j in 0..dim2 {
                normed[j] = (res[j] - mean) * inv_std * self.norm_w[j] + self.norm_b[j];
            }

            let mut la = [0.0f32; N_HEAD_A];
            let mut lb = [0.0f32; N_HEAD_B];
            Self::dense_matvec(&self.head_a, &normed, &mut la);
            Self::dense_matvec(&self.head_b, &normed, &mut lb);
            logits_a.push(la);
            logits_b.push(lb);
        }

        (logits_a, logits_b)
    }

    /// Run single-pass span analysis + masked dual-head routing with fast-path bypass.
    pub fn route_sentence(&self, text: &str, sea_dict: Option<&SeaDictionary>) -> RouteResult {
        let (nfc, spans) = analyze_sentence(text, sea_dict);
        let num_candidates = spans.iter().filter(|s| s.cand_index.is_some()).count();
        if num_candidates == 0 || spans.is_empty() {
            return RouteResult {
                text: nfc,
                num_candidates: 0,
                decisions: Vec::new(),
            };
        }

        let seq_len = spans.len();
        let mut word_ids = Vec::with_capacity(seq_len);
        let mut char_ids = Vec::with_capacity(seq_len);
        let mut char_mask = Vec::with_capacity(seq_len);
        let mut feats = Vec::with_capacity(seq_len);

        for sp in &spans {
            word_ids.push(self.lookup_word_id(&sp.text));
            let bks = char_ngram_buckets(&sp.text, self.char_bkts);
            let mut ci = [0usize; MAX_CHARS];
            let mut cm = [0.0f32; MAX_CHARS];
            for (k, &b) in bks.iter().take(MAX_CHARS).enumerate() {
                ci[k] = b;
                cm[k] = 1.0;
            }
            char_ids.push(ci);
            char_mask.push(cm);
            feats.push(sp.features);
        }

        let (la, lb) = self.forward_raw(&word_ids, &char_ids, &char_mask, &feats);
        let mut decisions = Vec::with_capacity(num_candidates);
        for (t, sp) in spans.iter().enumerate() {
            let (Some(cidx), Some(head)) = (sp.cand_index, sp.head) else {
                continue;
            };
            let (label, confidence) = if head == 'A' {
                let (pid, conf) = masked_argmax_probs(&la[t], &sp.label_mask);
                (HEAD_A_LABELS[pid], conf)
            } else {
                let (pid, conf) = masked_argmax_probs(&lb[t], &sp.label_mask);
                (HEAD_B_LABELS[pid], conf)
            };
            decisions.push(SpanDecision {
                text: sp.text.clone(),
                start: sp.start,
                end: sp.end,
                cand_type: sp.cand_type,
                cand_index: cidx,
                head,
                label,
                confidence,
            });
        }

        RouteResult {
            text: nfc,
            num_candidates,
            decisions,
        }
    }
}

pub fn masked_argmax_probs(logits: &[f32], mask: &[u8]) -> (usize, f32) {
    let mut max_l = f32::NEG_INFINITY;
    for (i, &l) in logits.iter().enumerate() {
        if mask.get(i).copied().unwrap_or(0) > 0 && l > max_l {
            max_l = l;
        }
    }
    let mut exps = [0.0f32; N_HEAD_B];
    let mut sum = 0.0f32;
    for (i, &l) in logits.iter().enumerate() {
        if mask.get(i).copied().unwrap_or(0) > 0 {
            let e = (l - max_l).exp();
            exps[i] = e;
            sum += e;
        }
    }
    let denom = sum.max(1e-12);
    let mut best_i = 0usize;
    let mut best_p = -1.0f32;
    for i in 0..logits.len() {
        if mask.get(i).copied().unwrap_or(0) > 0 {
            let p = exps[i] / denom;
            if p > best_p {
                best_p = p;
                best_i = i;
            }
        }
    }
    (best_i, best_p)
}

// ---------------------------------------------------------------------------
// Transport-agnostic Active Learning telemetry API (v1 JSONL, std-only)
// ---------------------------------------------------------------------------

/// Schema version for [`RouterTelemetryRecord`].
pub const ROUTER_TELEMETRY_SCHEMA_VERSION: u32 = 1;
/// Maximum UTF-8 character length retained for `text` and `norm` fields.
pub const ROUTER_TELEMETRY_MAX_CHARS: usize = 800;

/// Neutral kind marker distinguishing passive routed traces from explicit user flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RouterTelemetryKind {
    #[serde(rename = "trace")]
    Trace,
    #[serde(rename = "flag")]
    Flag,
}

impl RouterTelemetryKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Trace => "trace",
            Self::Flag => "flag",
        }
    }
}

/// Compact per-candidate decision entry inside a [`RouterTelemetryRecord`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RouterTelemetryDecision {
    /// Raw candidate surface span.
    pub t: String,
    /// Candidate type (`HOMOGRAPH`, `ACRONYM_CAPS`, ...).
    pub c: String,
    /// Predicted routing label (`VI`, `EN`, `SPELL_EN`, ...).
    pub l: String,
    /// Masked softmax confidence in `[0, 1]`.
    pub p: f32,
}

/// Canonical `v:1` transport-agnostic telemetry record emitted by `vipocket-phonemizer`.
///
/// Hosts own buffering, deduplication, timestamping (`ts`), and backend transport.
/// Producer records intentionally omit absolute file paths and book titles.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RouterTelemetryRecord {
    pub v: u32,
    pub kind: RouterTelemetryKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ts: Option<String>,
    pub router_sha: String,
    pub frontend_rev: String,
    pub text: String,
    pub norm: String,
    pub min_conf: f32,
    pub rule_disagree: bool,
    pub has_oov: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub phonemes: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub truncated: Option<bool>,
    pub decisions: Vec<RouterTelemetryDecision>,
}

impl RouterTelemetryRecord {
    /// Serialize this record as a single compact JSONL line (without trailing newline).
    pub fn to_jsonl(&self) -> String {
        serde_json::to_string(self).expect("RouterTelemetryRecord serialization is infallible")
    }
}

fn truncate_chars(s: &str, max_chars: usize) -> (String, bool) {
    let mut chars = s.chars();
    let prefix: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        (prefix, true)
    } else {
        (prefix, false)
    }
}

/// Build a canonical `v:1` [`RouterTelemetryRecord`] from a phonemization pass.
///
/// - For [`RouterTelemetryKind::Trace`], returns `None` when `route` is absent or fast-path
///   (`num_candidates == 0`) so zero-candidate utterances incur no rule comparison or logging.
/// - For [`RouterTelemetryKind::Flag`], always returns `Some(record)` (even on fast-path or
///   rule-fallback runs).
/// - When `route` is non-fast-path and `dict` is provided, computes `rule_disagree` by
///   comparing `output.normalized` against `normalize_text_with_router(raw_text, dict, None)`.
#[allow(clippy::too_many_arguments)]
pub fn build_router_telemetry(
    raw_text: &str,
    output: &crate::phonemizer::PhonemizeOutput,
    route: Option<&RouteResult>,
    router: Option<&MicroRouter>,
    dict: Option<&SeaDictionary>,
    kind: RouterTelemetryKind,
    include_phonemes: bool,
    note: Option<&str>,
) -> Option<RouterTelemetryRecord> {
    let is_routed = route.is_some_and(|rr| !rr.is_fast_path());
    if kind == RouterTelemetryKind::Trace && !is_routed {
        return None;
    }

    let router_sha = router
        .map(|r| {
            let s = r.file_sha256.as_str();
            s.chars().take(8).collect::<String>()
        })
        .unwrap_or_else(|| "none".to_string());

    let decisions: Vec<RouterTelemetryDecision> = route
        .map(|rr| {
            rr.decisions
                .iter()
                .map(|d| RouterTelemetryDecision {
                    t: d.text.clone(),
                    c: d.cand_type.as_str().to_string(),
                    l: d.label.as_str().to_string(),
                    p: d.confidence,
                })
                .collect()
        })
        .unwrap_or_default();

    let min_conf = decisions
        .iter()
        .map(|d| d.p)
        .fold(1.0f32, f32::min);

    let rule_disagree = if is_routed {
        if let Some(d) = dict {
            crate::normalize::normalize_text_with_router(raw_text, d, None)
                .map(|(norm_rule, _)| norm_rule != output.normalized)
                .unwrap_or(false)
        } else {
            false
        }
    } else {
        false
    };

    let has_oov = output
        .warnings
        .iter()
        .any(|w| w.starts_with("Spelled OOV token:"));

    let (text, text_trunc) = truncate_chars(raw_text, ROUTER_TELEMETRY_MAX_CHARS);
    let (norm, norm_trunc) = truncate_chars(&output.normalized, ROUTER_TELEMETRY_MAX_CHARS);
    let truncated = (text_trunc || norm_trunc).then_some(true);

    let phonemes = if include_phonemes {
        let joined = output
            .chunks
            .iter()
            .map(|c| c.phonemes.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        Some(joined)
    } else {
        None
    };

    Some(RouterTelemetryRecord {
        v: ROUTER_TELEMETRY_SCHEMA_VERSION,
        kind,
        ts: None,
        router_sha,
        frontend_rev: crate::phonemizer::FRONTEND_REVISION.to_string(),
        text,
        norm,
        min_conf,
        rule_disagree,
        has_oov,
        phonemes,
        note: note.map(ToOwned::to_owned),
        truncated,
        decisions,
    })
}

/// Transport-agnostic observer sink for [`RouterTelemetryRecord`] events.
///
/// Implementations SHOULD be non-blocking (e.g., push to a bounded queue or channel)
/// because [`RouterTelemetryHub::publish`] invokes sinks synchronously on the caller's thread.
pub trait TelemetrySink: Send + Sync {
    fn emit(&self, record: &RouterTelemetryRecord);
}

impl<F> TelemetrySink for F
where
    F: Fn(&RouterTelemetryRecord) + Send + Sync,
{
    fn emit(&self, record: &RouterTelemetryRecord) {
        self(record);
    }
}

struct HubInner {
    next_id: u64,
    subscribers: Vec<(u64, std::sync::Arc<dyn TelemetrySink>)>,
}

/// Thread-safe, instance-scoped pub/sub hub for router telemetry (zero global state).
///
/// Holds subscribers behind a `std::sync::Mutex` and releases the lock before invoking
/// sinks, so re-entrant `subscribe`/`unsubscribe` calls inside a sink will not deadlock.
#[derive(Default)]
pub struct RouterTelemetryHub {
    inner: std::sync::Mutex<Option<HubInner>>,
}

impl RouterTelemetryHub {
    pub fn new() -> Self {
        Self {
            inner: std::sync::Mutex::new(Some(HubInner {
                next_id: 1,
                subscribers: Vec::new(),
            })),
        }
    }

    /// Register a sink and return its subscription ID for later [`Self::unsubscribe`].
    pub fn subscribe(&self, sink: std::sync::Arc<dyn TelemetrySink>) -> u64 {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let inner = guard.get_or_insert(HubInner {
            next_id: 1,
            subscribers: Vec::new(),
        });
        let id = inner.next_id;
        inner.next_id = inner.next_id.wrapping_add(1);
        inner.subscribers.push((id, sink));
        id
    }

    /// Remove a previously registered subscriber. Returns `true` if found and removed.
    pub fn unsubscribe(&self, id: u64) -> bool {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let Some(inner) = guard.as_mut() else {
            return false;
        };
        if let Some(pos) = inner.subscribers.iter().position(|(sid, _)| *sid == id) {
            inner.subscribers.swap_remove(pos);
            true
        } else {
            false
        }
    }

    /// Current number of registered subscribers.
    pub fn subscriber_count(&self) -> usize {
        let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        guard.as_ref().map(|i| i.subscribers.len()).unwrap_or(0)
    }

    /// Fan out `record` to all current subscribers without holding the internal mutex.
    pub fn publish(&self, record: &RouterTelemetryRecord) {
        let snapshot: Vec<std::sync::Arc<dyn TelemetrySink>> = {
            let guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            match guard.as_ref() {
                Some(inner) => inner.subscribers.iter().map(|(_, s)| s.clone()).collect(),
                None => Vec::new(),
            }
        };
        for sink in snapshot {
            sink.emit(record);
        }
    }
}

impl TelemetrySink for RouterTelemetryHub {
    fn emit(&self, record: &RouterTelemetryRecord) {
        self.publish(record);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_known_vector() {
        assert_eq!(
            bytes_to_hex(&sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn fnv1a_32_matches_python_constant() {
        assert_eq!(fnv1a_32("bác"), 1046214622);
    }
}
