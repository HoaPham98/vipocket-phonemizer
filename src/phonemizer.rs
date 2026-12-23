use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::LazyLock;

use fancy_regex::Regex;
use serde::{Deserialize, Serialize};

use unicode_normalization::UnicodeNormalization;

use crate::dict::{has_vi_diacritic, SeaDictionary};
use crate::normalize::{normalize_text_with_dict, normalize_text_with_router};
use crate::router::{MicroRouter, RouteLabel, RouteResult};
use crate::{PhonemizerError, Result, DEFAULT_VOCAB_JSON};

pub const FRONTEND_REVISION: &str = "vipocket-frontend-v3.1.0";

#[derive(Debug, Clone, Deserialize)]
pub struct VocabConfig {
    pub version: String,
    pub sample_rate: u32,
    pub add_blank: bool,
    pub pad_id: i64,
    pub bos_id: i64,
    pub eos_id: i64,
    pub space_id: i64,
    pub max_chunk_phonemes: usize,
    pub max_chunk_chars: usize,
    pub vocab_size: usize,
    pub token_to_id: HashMap<String, i64>,
}

impl VocabConfig {
    /// Load the frozen `vipocket-v1` vocabulary bundled with the crate.
    pub fn default_vipocket_v1() -> Result<Self> {
        Self::from_json_str(DEFAULT_VOCAB_JSON)
    }

    /// Parse vocabulary config from a JSON string.
    pub fn from_json_str(json_str: &str) -> Result<Self> {
        Ok(serde_json::from_str(json_str)?)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrontendChunk {
    pub text: String,
    pub phonemes: String,
    pub tokens: Vec<i64>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PhonemizeOutput {
    pub normalized: String,
    pub chunks: Vec<FrontendChunk>,
    pub warnings: Vec<String>,
}

fn re(pat: &str) -> Regex {
    Regex::new(pat).expect("valid regex")
}

static RX_RAW_TOKEN: LazyLock<Regex> =
    LazyLock::new(|| re(r"[\p{L}\p{M}]+(?:['’-][\p{L}\p{M}]+)*|[^\s\p{L}\p{M}]"));
static RX_STARTS_LETTER: LazyLock<Regex> = LazyLock::new(|| re(r"^\p{L}"));
static RX_ALL_CAPS_ACRONYM: LazyLock<Regex> = LazyLock::new(|| re(r"^[A-Z]{2,5}$"));
static RX_PLURAL_ACRONYM: LazyLock<Regex> = LazyLock::new(|| re(r"^[A-Z]{2,5}s$"));
static RX_HAS_NON_VI_LATIN: LazyLock<Regex> = LazyLock::new(|| re(r"(?i)[fjwz]"));
static RX_SENTENCE_BREAK: LazyLock<Regex> = LazyLock::new(|| re(r"^[.!?;…]$"));
static RX_SILENT_DELIMITERS: LazyLock<Regex> = LazyLock::new(|| re(r#"^["“”()]+$"#));
static RX_ALLOWED_PUNCT: LazyLock<Regex> = LazyLock::new(|| re(r"^[.,!?;:—…]$"));
static RX_VI_S_ONSET: LazyLock<Regex> = LazyLock::new(|| re(r"^s(?![chklmnptw])"));
static RX_CAMEL_SPLIT: LazyLock<Regex> =
    LazyLock::new(|| re(r"(?<=\p{Ll})(?=\p{Lu})|(?<=\p{Lu})(?=\p{Lu}\p{Ll})"));
static RX_LOWER_ALPHA_6_28: LazyLock<Regex> = LazyLock::new(|| re(r"^[a-z]{6,28}$"));
static RX_SPACE_PUNCT: LazyLock<Regex> = LazyLock::new(|| re(r"\s+([.,!?;:…])"));
static RX_QUOTE_PUNCT: LazyLock<Regex> = LazyLock::new(|| re(r#"([.!?…])\s+(["”)])"#));
static RX_ANY_PUNCT_TOKEN: LazyLock<Regex> = LazyLock::new(|| re(r"^[.,!?;:—]$"));
static RX_STARTS_UPPER_LETTER: LazyLock<Regex> = LazyLock::new(|| re(r"^\p{Lu}"));
static RX_END_STRONG: LazyLock<Regex> = LazyLock::new(|| re(r"[.!?…]$"));
static RX_END_WEAK: LazyLock<Regex> = LazyLock::new(|| re(r"[,;:]$"));
static RX_END_TERMINAL: LazyLock<Regex> = LazyLock::new(|| re(r#"[.!?…]["”)]*$"#));
static RX_END_CLAUSE_PUNCT: LazyLock<Regex> = LazyLock::new(|| re(r"[,;:]+$"));

fn ensure_terminal_punct(s: String) -> String {
    if s.is_empty() || RX_END_TERMINAL.is_match(&s).unwrap_or(false) {
        return s;
    }
    if RX_END_CLAUSE_PUNCT.is_match(&s).unwrap_or(false) {
        return RX_END_CLAUSE_PUNCT.replace(&s, ".").into_owned();
    }
    format!("{s}.")
}

fn letter_pair(ch: char) -> Option<(&'static str, &'static str)> {
    Some(match ch {
        'a' => ("ˌeɪ", "ˈeɪ"),
        'b' => ("bˌiː", "bˈiː"),
        'c' => ("sˌiː", "sˈiː"),
        'd' => ("dˌiː", "dˈiː"),
        'e' => ("ˌiː", "ˈiː"),
        'f' => ("ˌɛf", "ˈɛf"),
        'g' => ("ʤˌiː", "ʤˈiː"),
        'h' => ("ˌeɪʧ", "ˈeɪʧ"),
        'i' => ("ˌaɪ", "ˈaɪ"),
        'j' => ("ʤˌeɪ", "ʤˈeɪ"),
        'k' => ("kˌeɪ", "kˈeɪ"),
        'l' => ("ˌɛl", "ˈɛl"),
        'm' => ("ˌɛm", "ˈɛm"),
        'n' => ("ˌɛn", "ˈɛn"),
        'o' => ("ˌoʊ", "ˈoʊ"),
        'p' => ("pˌiː", "pˈiː"),
        'q' => ("kjˌuː", "kjˈuː"),
        'r' => ("ˌɑːɹ", "ˈɑːɹ"),
        's' => ("ˌɛs", "ˈɛs"),
        't' => ("tˌiː", "tˈiː"),
        'u' => ("jˌuː", "jˈuː"),
        'v' => ("vˌiː", "vˈiː"),
        'w' => ("dˌʌbəljuː", "dˈʌbəljuː"),
        'x' => ("ˌɛks", "ˈɛks"),
        'y' => ("wˌaɪ", "wˈaɪ"),
        'z' => ("zˌiː", "zˈiː"),
        _ => return None,
    })
}

fn pronunciation_override(lower: &str) -> Option<&'static str> {
    Some(match lower {
        "onnx" => "<en>ˈɑːnɪks",
        "pytorch" => "<en>pˈaɪtɔːɹʧ",
        "kubernetes" => "<en>kˌuːbɚnˈɛtiːz",
        "langchain" => "<en>lˈæŋʧeɪn",
        "langgraph" => "<en>lˈæŋɡɹæf",
        "langfuse" => "<en>lˈæŋfjuːz",
        "supabase" => "<en>sˈuːpəbeɪs",
        "qwen" => "<en>kwˈɛn",
        "ollama" => "<en>oʊlˈɑːmə",
        "nemotron" => "<en>nˈɛmətɹɑːn",
        "groq" => "<en>ɡɹˈɑːk",
        "runpod" => "<en>ɹˈʌnpɑːd",
        "chatgpt" => "<en>ʧˈæt ʤˌiːpˌiːtˈiː",
        "dall-e" => "<en>dˈɑːli",
        "ios" => "<en>aɪ oʊ ˈɛs",
        "macos" => "<en>mˈæk oʊ ˈɛs",
        "wifi" | "wi-fi" => "<en>wˈaɪfaɪ",
        "json" => "<en>ʤˈeɪsən",
        "yaml" => "<en>jˈæməl",
        "toml" => "<en>tˈɑːməl",
        "oauth" => "<en>oʊ ˈɔːθ",
        "nginx" => "<en>ˈɛnʤɪn ˈɛks",
        "antigravity" => "<en>ˌæntiɡɹˈævɪti",
        "kokoro" => "<en>kˈoʊkəɹoʊ",
        "vieneu" => "<en>vˌiːˈɛn jˈuː",
        "vipocket" => "<en>vˌiːpˈɑːkɪt",
        "vocos" => "<en>vˈoʊkoʊs",
        "matcha" => "<en>mˈɑːʧə",
        "onnxruntime" => "<en>ˈɑːnɪks ɹˈʌntaɪm",
        "xnnpack" => "<en>ˌɛksˌɛnˈɛn pˈæk",
        "phonemizer" => "<en>fˈoʊnəmˌaɪzɚ",
        "vits" => "<en>vˈɪts",
        "vits2" => "<en>vˈɪts tˈuː",
        "ram" => "<en>ɹˈæm",
        "rom" => "<en>ɹˈɑːm",
        "sim" => "<en>sˈɪm",
        "tech" => "<en>tˈɛk",
        "app" => "<en>ˈæp",
        "ok" | "okay" => "<en>oʊkˈeɪ",
        _ => return None,
    })
}

static SPELLED_ACRONYMS: LazyLock<HashSet<&'static str>> = LazyLock::new(|| {
    HashSet::from([
        "cpu", "gpu", "npu", "xpu", "api", "sdk", "tts", "asr", "llm", "nlp", "vad", "wer", "cer",
        "rtf", "url", "sql", "html", "css", "http", "https", "aws", "gcp", "otp", "adk", "adlc",
        "apk", "ipa", "pcm", "wav", "fp", "vnd", "usd",
    ])
});

static UPPERCASE_SPELLED_ACRONYMS: LazyLock<HashSet<&'static str>> = LazyLock::new(|| {
    HashSet::from([
        "AI", "UI", "UX", "VC", "IDE", "ID", "INT", "G", "IQ", "EQ", "AQ", "QA", "HR", "PR", "CV",
        "VR", "AR", "IT", "US", "UK", "EU", "UN",
    ])
});

static PRONOUNCEABLE_3LETTER_CAPS: LazyLock<HashSet<&'static str>> = LazyLock::new(|| {
    HashSet::from([
        "PIN", "PRO", "MAX", "MIN", "TOP", "HOT", "NEW", "OLD", "YES", "NOT", "THE", "AND", "FOR",
        "YOU", "ALL", "ONE", "TWO", "SIX", "TEN", "NET", "WEB", "BOX", "MAC", "WIN", "ZIP", "LAB",
        "HUB", "BOT", "DEV", "OPS", "DOC", "LOG", "BUG", "FIX", "TAG", "KEY", "MAP", "SET", "GET",
        "PUT", "RUN", "ADD", "END", "FUN", "BIT", "GAS", "OIL", "TAX", "LED",
    ])
});

#[inline]
fn is_explicit_spelled_acronym(token: &str) -> bool {
    let lower = token.to_lowercase();
    SPELLED_ACRONYMS.contains(lower.as_str()) || UPPERCASE_SPELLED_ACRONYMS.contains(token)
}

fn spell_letters(word: &str) -> Option<String> {
    let lower = word.to_lowercase();
    let chars: Vec<char> = lower.chars().collect();
    if chars.is_empty() {
        return None;
    }
    let mut parts = Vec::with_capacity(chars.len());
    for (idx, ch) in chars.iter().enumerate() {
        let (sec, pri) = letter_pair(*ch)?;
        parts.push(if idx + 1 == chars.len() { pri } else { sec });
    }
    Some(parts.join(" "))
}

fn is_concatenated_spelling(adapted: &str, spelled: &str) -> bool {
    if spelled.is_empty() {
        return false;
    }
    let strip = |s: &str| -> String {
        s.chars()
            .filter(|&c| c != ' ' && c != 'ˈ' && c != 'ˌ')
            .collect()
    };
    strip(adapted) == strip(spelled)
}

fn extra_homograph(lower: &str) -> Option<&'static str> {
    Some(match lower {
        "run" => "<en>ɹˈʌn",
        "ran" => "<en>ɹˈæn",
        "hang" => "<en>hˈæŋ",
        "hung" => "<en>hˈʌŋ",
        "rang" => "<en>ɹˈæŋ",
        "rung" => "<en>ɹˈʌŋ",
        "dim" => "<en>dˈɪm",
        "ray" => "<en>ɹˈeɪ",
        "tin" => "<en>tˈɪn",
        "nun" => "<en>nˈʌn",
        _ => return None,
    })
}

fn is_en_phrase_starter(lower: &str) -> bool {
    matches!(
        lower,
        "a" | "an"
            | "the"
            | "in"
            | "on"
            | "at"
            | "to"
            | "for"
            | "of"
            | "by"
            | "from"
            | "with"
            | "as"
            | "is"
            | "are"
            | "was"
            | "were"
            | "be"
            | "do"
            | "get"
            | "set"
            | "can"
            | "may"
            | "will"
    )
}

fn plural_acronym_suffix(last_char: char) -> &'static str {
    match last_char.to_ascii_uppercase() {
        'F' => "s",
        'S' | 'X' | 'H' => "ɪz",
        _ => "z",
    }
}

fn has_en_exclusive_marker(phones: &str) -> bool {
    phones.chars().any(|c| {
        matches!(
            c,
            'ˌ' | 'ɪ' | 'ʊ' | 'ʌ' | 'ɚ' | 'ᵻ' | 'ʃ' | 'ʤ' | 'ð' | 'ɡ' | 'ɾ' | 'ɐ' | 'ɑ'
        )
    })
}

fn is_ipa_vowel_or_len(ch: char) -> bool {
    matches!(
        ch,
        'a' | 'e'
            | 'i'
            | 'o'
            | 'u'
            | 'y'
            | 'æ'
            | 'ɑ'
            | 'ɔ'
            | 'ə'
            | 'ɚ'
            | 'ɛ'
            | 'ɜ'
            | 'ɪ'
            | 'ʊ'
            | 'ʌ'
            | 'ᵻ'
            | 'ɯ'
            | 'ɤ'
            | 'ː'
    )
}

fn insert_vi_level_tone(syllable: &str) -> String {
    if syllable
        .chars()
        .any(|c| matches!(c, '→' | '↘' | '↗' | '↓' | 'ʔ'))
    {
        return syllable.to_string();
    }
    let Some(stress_pos) = syllable.find('ˈ') else {
        return syllable.to_string();
    };
    let after_stress = stress_pos + 'ˈ'.len_utf8();
    let mut insert_at = after_stress;
    let mut saw_vowel = false;
    for (rel_idx, ch) in syllable[after_stress..].char_indices() {
        if is_ipa_vowel_or_len(ch) {
            saw_vowel = true;
            insert_at = after_stress + rel_idx + ch.len_utf8();
        } else {
            break;
        }
    }
    if !saw_vowel {
        return syllable.to_string();
    }
    let mut out = String::with_capacity(syllable.len() + '→'.len_utf8());
    out.push_str(&syllable[..insert_at]);
    out.push('→');
    out.push_str(&syllable[insert_at..]);
    out
}

fn is_vi_level_tone_source(source_word: &str) -> bool {
    let lower = source_word.to_lowercase();
    if lower.is_empty() {
        return false;
    }
    if lower.len() == 1 && lower.as_bytes()[0].is_ascii_alphabetic() {
        return true;
    }
    if has_vi_diacritic(&lower) || is_valid_vi_syllable(&lower) {
        return true;
    }
    matches!(lower.as_str(), "axit" | "canxi")
}

pub fn adapt_phonemes(raw: &str, source_word: &str, is_english: bool) -> String {
    let mut phones = raw
        .replace("<en>", "")
        .replace("</en>", "")
        .replace("tʃ", "ʧ")
        .replace("dʒ", "ʤ")
        .replace("t̪", "t")
        .replace('ɗ', "d")
        .replace('ʐ', "ʒ")
        .replace("e-", "æ")
        .replace(['\u{032a}', '\u{0329}'], "")
        .replace('r', "ɹ")
        .replace('ç', "k")
        .replace('ɬ', "l")
        .replace(['\u{02b2}', '\u{0303}'], "");

    if !is_english {
        let should_mark_level_tone =
            !has_en_exclusive_marker(&phones) && is_vi_level_tone_source(source_word);
        let mut mapped = String::with_capacity(phones.len());
        for ch in phones.chars() {
            match ch {
                '1' | '7' => mapped.push('→'),
                '2' => mapped.push('↘'),
                '3' | 'ɜ' => mapped.push('↗'),
                '4' => mapped.push('↓'),
                '5' => mapped.push_str("ʔ↗"),
                '6' => mapped.push_str("ʔ↓"),
                'ˌ' => mapped.push('ˈ'),
                _ => mapped.push(ch),
            }
        }
        phones = mapped;
        let lower = source_word.to_lowercase();
        if lower.starts_with("th") {
            phones = phones.replacen('t', "θ", 1);
        } else if lower.starts_with("tr") {
            phones = phones.replacen('ʧ', "ʈʂ", 1);
        } else if lower.starts_with("gi") {
            phones = phones.replacen('z', "ʝ", 1);
        } else if RX_VI_S_ONSET.is_match(&lower).unwrap_or(false) {
            phones = phones.replacen('s', "ʂ", 1);
        }
        if should_mark_level_tone {
            phones = phones
                .split(' ')
                .map(insert_vi_level_tone)
                .collect::<Vec<_>>()
                .join(" ");
        }
    }
    phones
}

fn lookup_en(part: &str, dictionary: &SeaDictionary) -> Result<Option<String>> {
    if let Some(ov) = pronunciation_override(&part.to_lowercase()) {
        return Ok(Some(adapt_phonemes(ov, part, true)));
    }
    if let Some(res) = dictionary.lookup(part, true)? {
        if res.is_english {
            return Ok(Some(adapt_phonemes(&res.raw, part, true)));
        }
    }
    Ok(None)
}

fn split_joined(part: &str, dictionary: &SeaDictionary) -> Result<Option<String>> {
    let text = part.to_lowercase();
    if !RX_LOWER_ALPHA_6_28.is_match(&text).unwrap_or(false) {
        return Ok(None);
    }
    let n = text.len();
    let mut best: Vec<Option<Vec<String>>> = vec![None; n + 1];
    best[0] = Some(Vec::new());

    for end in 3..=n {
        for start in 0..=(end - 3) {
            let Some(before) = best[start].as_ref() else {
                continue;
            };
            if let Some(cur) = best[end].as_ref() {
                if cur.len() <= before.len() + 1 {
                    continue;
                }
            }
            if let Some(reading) = lookup_en(&text[start..end], dictionary)? {
                let mut cand = before.clone();
                cand.push(reading);
                best[end] = Some(cand);
            }
        }
    }

    match &best[n] {
        Some(found) if found.len() > 1 => Ok(Some(found.join(" "))),
        _ => Ok(None),
    }
}

fn resolve_atom(part: &str, dictionary: &SeaDictionary) -> Result<Option<String>> {
    let lower = part.to_lowercase();
    if let Some(ov) = pronunciation_override(&lower) {
        return Ok(Some(adapt_phonemes(ov, part, true)));
    }
    if is_explicit_spelled_acronym(part) || RX_ALL_CAPS_ACRONYM.is_match(part).unwrap_or(false) {
        return Ok(spell_letters(part));
    }
    if let Some(en) = lookup_en(part, dictionary)? {
        return Ok(Some(en));
    }
    split_joined(part, dictionary)
}

fn split_camel(part: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut last = 0usize;
    for m_res in RX_CAMEL_SPLIT.find_iter(part) {
        if let Ok(m) = m_res {
            if m.start() > last {
                out.push(&part[last..m.start()]);
            }
            last = m.end();
        }
    }
    if last < part.len() {
        out.push(&part[last..]);
    }
    out.into_iter().filter(|s| !s.is_empty()).collect()
}

fn resolve_camel(part: &str, dictionary: &SeaDictionary) -> Result<Option<String>> {
    let camel_parts = split_camel(part);
    if camel_parts.len() <= 1 {
        return Ok(None);
    }
    let mut readings = Vec::with_capacity(camel_parts.len());
    for cp in camel_parts {
        let Some(r) = resolve_atom(cp, dictionary)? else {
            return Ok(None);
        };
        readings.push(r);
    }
    Ok(Some(readings.join(" ")))
}

/// Split unknown English compound words into dictionary-known English subwords.
pub fn compound_reading(word: &str, dictionary: &SeaDictionary) -> Result<Option<String>> {
    if word.contains('-') {
        let hyphen_parts: Vec<&str> = word.split('-').filter(|s| !s.is_empty()).collect();
        if hyphen_parts.len() > 1 {
            let mut readings = Vec::with_capacity(hyphen_parts.len());
            let mut all_ok = true;
            for hp in hyphen_parts {
                let r = match resolve_atom(hp, dictionary)? {
                    Some(v) => Some(v),
                    None => resolve_camel(hp, dictionary)?,
                };
                if let Some(v) = r {
                    readings.push(v);
                } else {
                    all_ok = false;
                    break;
                }
            }
            if all_ok {
                return Ok(Some(readings.join(" ")));
            }
        }
    }

    if let Some(r) = resolve_camel(word, dictionary)? {
        return Ok(Some(r));
    }
    split_joined(word, dictionary)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LangHint {
    En,
    Vi,
    Ambig,
    Punct,
}

fn classify_token_lang(token: &str, dictionary: &SeaDictionary) -> Result<LangHint> {
    if !RX_STARTS_LETTER.is_match(token).unwrap_or(false) {
        return Ok(LangHint::Punct);
    }
    let lower = token.to_lowercase();
    if pronunciation_override(&lower).is_some() {
        return Ok(LangHint::En);
    }
    if has_vi_diacritic(token) {
        return Ok(LangHint::Vi);
    }
    if is_explicit_spelled_acronym(token)
        || RX_ALL_CAPS_ACRONYM.is_match(token).unwrap_or(false)
        || RX_PLURAL_ACRONYM.is_match(token).unwrap_or(false)
    {
        return Ok(LangHint::En);
    }
    if RX_HAS_NON_VI_LATIN.is_match(token).unwrap_or(false) {
        return Ok(LangHint::En);
    }
    if extra_homograph(&lower).is_some()
        || dictionary.is_true_level_homograph(token)?
        || (token.len() == 1 && token.as_bytes()[0].is_ascii_alphabetic())
    {
        return Ok(LangHint::Ambig);
    }
    if let Some(single) = dictionary.lookup(token, false)? {
        return Ok(if single.is_english {
            LangHint::En
        } else {
            LangHint::Vi
        });
    }
    Ok(LangHint::En)
}

fn should_prefer_english_for_homograph(tokens: &[&str], hints: &[LangHint], index: usize) -> bool {
    let token = tokens[index];
    if RX_ALL_CAPS_ACRONYM.is_match(token).unwrap_or(false) {
        return true;
    }
    let lower = token.to_lowercase();

    let mut en_count = 0usize;
    let mut vi_count = 0usize;
    let mut left1_en = false;
    let mut left2_en = false;
    let mut left1_vi = false;
    let mut right1_en = false;
    let mut right2_en = false;
    let mut right1_vi = false;

    let mut words_seen = 0usize;
    let mut j = index;
    while j > 0 && words_seen < 2 {
        j -= 1;
        let t = tokens[j];
        let h = hints[j];
        if h == LangHint::Punct {
            if RX_SENTENCE_BREAK.is_match(t).unwrap_or(false) {
                break;
            }
            continue;
        }
        words_seen += 1;
        if h == LangHint::En {
            en_count += 1;
            if words_seen == 1 {
                left1_en = true;
            } else if words_seen == 2 {
                left2_en = true;
            }
        } else if h == LangHint::Vi {
            vi_count += 1;
            if words_seen == 1 {
                left1_vi = true;
            }
        }
    }

    words_seen = 0;
    let mut k = index + 1;
    while k < tokens.len() && words_seen < 2 {
        let t = tokens[k];
        let h = hints[k];
        k += 1;
        if h == LangHint::Punct {
            if RX_SENTENCE_BREAK.is_match(t).unwrap_or(false) {
                break;
            }
            continue;
        }
        words_seen += 1;
        if h == LangHint::En {
            en_count += 1;
            if words_seen == 1 {
                right1_en = true;
            } else if words_seen == 2 {
                right2_en = true;
            }
        } else if h == LangHint::Vi {
            vi_count += 1;
            if words_seen == 1 {
                right1_vi = true;
            }
        }
    }

    let can_start_right_en_phrase = is_en_phrase_starter(&lower)
        || (token.chars().count() == 1
            && token.chars().next().is_some_and(|c| c.is_ascii_uppercase()));
    if left1_en && right1_en {
        return true;
    }
    if left1_en && left2_en && !right1_vi {
        return true;
    }
    if right1_en && right2_en && (!left1_vi || can_start_right_en_phrase) {
        return true;
    }
    if left1_vi && !can_start_right_en_phrase && vi_count >= 1 && en_count <= 2 {
        return false;
    }
    if en_count > vi_count {
        return true;
    }
    en_count >= 1 && vi_count == 0
}

fn resolve_homograph_preferences(tokens: &[&str], raw_hints: &[LangHint]) -> Vec<bool> {
    let mut effective_hints = raw_hints.to_vec();
    let mut prefer_english = vec![false; tokens.len()];

    let mut changed = true;
    while changed {
        changed = false;
        for i in 0..tokens.len() {
            if effective_hints[i] != LangHint::Ambig {
                continue;
            }
            if should_prefer_english_for_homograph(tokens, &effective_hints, i) {
                prefer_english[i] = true;
                effective_hints[i] = LangHint::En;
                changed = true;
            }
        }
    }

    prefer_english
}

/// Encode an IPA phoneme string into `vipocket-v1` token IDs (`add_blank = true`).
pub fn encode_phonemes_to_tokens(phonemes: &str, vocab: &VocabConfig) -> Result<Vec<i64>> {
    let mut codepoint_ids = Vec::with_capacity(phonemes.chars().count());
    let mut key_buf = [0u8; 4];
    for ch in phonemes.chars() {
        let key = ch.encode_utf8(&mut key_buf);
        let id = vocab.token_to_id.get(key).copied().ok_or_else(|| {
            PhonemizerError::UnsupportedPhoneme(format!(
                "Unsupported phoneme {:?} in \"{phonemes}\".",
                ch.to_string()
            ))
        })?;
        codepoint_ids.push(id);
    }

    let mut core = Vec::with_capacity(codepoint_ids.len() + 2);
    core.push(vocab.bos_id);
    core.extend(codepoint_ids);
    core.push(vocab.eos_id);

    if !vocab.add_blank {
        return Ok(core);
    }

    let mut out = vec![vocab.pad_id; core.len() * 2 + 1];
    for (i, &id) in core.iter().enumerate() {
        out[i * 2 + 1] = id;
    }
    Ok(out)
}

fn find_split_index(words: &[String]) -> usize {
    for rx in [&*RX_END_STRONG, &*RX_END_WEAK] {
        for i in (1..words.len()).rev() {
            if rx.is_match(&words[i - 1]).unwrap_or(false) {
                return i;
            }
        }
    }
    words.len()
}

fn clean_joined(items: &[String]) -> String {
    let joined = items.join(" ");
    let no_sp = RX_SPACE_PUNCT.replace_all(&joined, "$1");
    RX_QUOTE_PUNCT
        .replace_all(&no_sp, "$1$2")
        .trim()
        .to_string()
}

fn resolve_ellipsis_punct(
    raw_tokens: &[&str],
    idx: usize,
    phones: &[String],
    quote_open_after_prev: bool,
) -> Option<&'static str> {
    let prev_phone = phones.last()?;
    if RX_ANY_PUNCT_TOKEN.is_match(prev_phone).unwrap_or(false) {
        return None;
    }
    if quote_open_after_prev {
        if let Some(&immediate_next) = raw_tokens.get(idx + 1) {
            if immediate_next == "\"" || immediate_next == "”" {
                return Some(".");
            }
        }
    }
    let next_visible = raw_tokens[(idx + 1)..]
        .iter()
        .copied()
        .find(|cand| !RX_SILENT_DELIMITERS.is_match(cand).unwrap_or(false));
    let Some(next_tok) = next_visible else {
        return Some(".");
    };
    if RX_SENTENCE_BREAK.is_match(next_tok).unwrap_or(false)
        || RX_STARTS_UPPER_LETTER.is_match(next_tok).unwrap_or(false)
    {
        return Some(".");
    }
    Some(",")
}

fn is_punct_only_phoneme(phonemes: &str) -> bool {
    let trimmed = phonemes.trim();
    if trimmed.is_empty() {
        return true;
    }
    trimmed
        .chars()
        .all(|c| c.is_whitespace() || matches!(c, '.' | ',' | '!' | '?' | ';' | ':' | '—' | '…'))
}

fn strip_latin_diacritics(word: &str) -> String {
    let mut out = String::with_capacity(word.len());
    for ch in word.nfd() {
        match ch {
            'đ' | 'ð' => out.push('d'),
            'Đ' | 'Ð' => out.push('D'),
            'ß' => out.push_str("ss"),
            'ø' => out.push('o'),
            'Ø' => out.push('O'),
            'ł' => out.push('l'),
            'Ł' => out.push('L'),
            'æ' => out.push_str("ae"),
            'Æ' => out.push_str("AE"),
            'œ' => out.push_str("oe"),
            'Œ' => out.push_str("OE"),
            c if c.is_ascii_alphabetic() => out.push(c),
            _ => {}
        }
    }
    out
}

fn vi_syllable_to_ipa(syllable: &str) -> Option<String> {
    let mut tone = "→";
    let mut base_nfd = String::with_capacity(syllable.len());
    for ch in syllable.to_lowercase().nfd() {
        match ch {
            '\u{0300}' => tone = "↘",
            '\u{0301}' => tone = "↗",
            '\u{0309}' => tone = "↓",
            '\u{0303}' => tone = "ʔ↗",
            '\u{0323}' => tone = "ʔ↓",
            _ => base_nfd.push(ch),
        }
    }
    let base: String = base_nfd.nfc().collect();
    if base.is_empty() {
        return None;
    }
    if base == "đ" {
        return Some(format!("dˈəː{tone}"));
    }

    let (onset, after_onset) = if let Some(rest) = base.strip_prefix("ngh") {
        ("ŋ", rest)
    } else if let Some(rest) = base.strip_prefix("ng") {
        ("ŋ", rest)
    } else if let Some(rest) = base.strip_prefix("nh") {
        ("ɲ", rest)
    } else if let Some(rest) = base.strip_prefix("ch") {
        ("ʧ", rest)
    } else if let Some(rest) = base.strip_prefix("tr") {
        ("ʈʂ", rest)
    } else if let Some(rest) = base.strip_prefix("th") {
        ("θ", rest)
    } else if let Some(rest) = base.strip_prefix("ph") {
        ("f", rest)
    } else if let Some(rest) = base.strip_prefix("kh") {
        ("x", rest)
    } else if let Some(rest) = base.strip_prefix("gh") {
        ("ɣ", rest)
    } else if let Some(rest) = base.strip_prefix("qu") {
        ("kw", rest)
    } else if let Some(rest) = base.strip_prefix("gi") {
        if rest.is_empty() {
            ("ʝ", "i")
        } else {
            ("ʝ", rest)
        }
    } else if let Some(first) = base.chars().next() {
        let rest = &base[first.len_utf8()..];
        match first {
            'b' => ("b", rest),
            'c' | 'k' => ("k", rest),
            'd' => ("z", rest),
            'đ' => ("d", rest),
            'g' => ("ɣ", rest),
            'h' => ("h", rest),
            'l' => ("l", rest),
            'm' => ("m", rest),
            'n' => ("n", rest),
            'p' => ("p", rest),
            'r' => ("ɹ", rest),
            's' => ("ʂ", rest),
            't' => ("t", rest),
            'v' => ("v", rest),
            'x' => ("s", rest),
            _ => ("", base.as_str()),
        }
    } else {
        return None;
    };

    if after_onset.is_empty() {
        return None;
    }

    let (glide, after_glide) = if onset != "kw" {
        if let Some(rest) = after_onset.strip_prefix('u') {
            if rest.starts_with(['e', 'ê', 'y', 'ơ']) {
                ("w", rest)
            } else {
                ("", after_onset)
            }
        } else if let Some(rest) = after_onset.strip_prefix('o') {
            if rest.starts_with(['a', 'ă', 'e']) {
                ("w", rest)
            } else {
                ("", after_onset)
            }
        } else {
            ("", after_onset)
        }
    } else {
        ("", after_onset)
    };

    let (nucleus, after_nuc) = [
        ("iê", "iɛ"),
        ("yê", "iɛ"),
        ("ia", "iə"),
        ("ya", "iə"),
        ("uô", "uə"),
        ("ua", "uə"),
        ("ươ", "yə"),
        ("ưa", "yə"),
        ("a", "aː"),
        ("ă", "a"),
        ("â", "ə"),
        ("e", "ɛ"),
        ("ê", "e"),
        ("i", "i"),
        ("y", "i"),
        ("o", "ɔ"),
        ("ô", "o"),
        ("ơ", "əː"),
        ("u", "u"),
        ("ư", "y"),
    ]
    .into_iter()
    .find_map(|(pat, ipa)| after_glide.strip_prefix(pat).map(|rest| (ipa, rest)))?;

    let coda = match after_nuc {
        "" => "",
        "m" => "m",
        "n" => "n",
        "ng" => "ŋ",
        "nh" => "ɲ",
        "p" => "p",
        "t" => "t",
        "c" => "k",
        "ch" => "c",
        "i" | "y" => "j",
        "o" | "u" => "w",
        _ => return None,
    };

    Some(format!("{onset}{glide}ˈ{nucleus}{tone}{coda}"))
}

pub(crate) fn is_extra_homograph(word: &str) -> bool {
    extra_homograph(word).is_some()
}

pub(crate) fn is_valid_vi_syllable(word: &str) -> bool {
    vi_syllable_to_ipa(word).is_some()
}

fn lookup_vi_only_part(part: &str, dictionary: &SeaDictionary) -> Result<Option<String>> {
    if let Some(found) = dictionary.lookup(part, false)? {
        if !found.is_english {
            return Ok(Some(adapt_phonemes(&found.raw, part, false)));
        }
    }
    if let Some(vi) = vi_syllable_to_ipa(part) {
        return Ok(Some(vi));
    }
    Ok(None)
}

fn lookup_vi_or_en_part(part: &str, dictionary: &SeaDictionary) -> Result<Option<String>> {
    let lower = part.to_lowercase();
    if let Some(ov) = pronunciation_override(&lower) {
        return Ok(Some(adapt_phonemes(ov, part, true)));
    }
    if let Some(vi) = lookup_vi_only_part(part, dictionary)? {
        return Ok(Some(vi));
    }
    if let Some(found) = dictionary.lookup(part, false)? {
        return Ok(Some(adapt_phonemes(&found.raw, part, found.is_english)));
    }
    Ok(None)
}

fn resolve_non_ascii_oov(token: &str, dictionary: &SeaDictionary) -> Result<Option<String>> {
    if !RX_HAS_NON_VI_LATIN.is_match(token).unwrap_or(false) {
        if let Some(vi) = vi_syllable_to_ipa(token) {
            return Ok(Some(vi));
        }
        let boundaries: Vec<usize> = token.char_indices().map(|(i, _)| i).collect();
        for &b in &boundaries {
            if b == 0 || b == token.len() {
                continue;
            }
            let prefix = &token[..b];
            let suffix = &token[b..];
            if prefix.chars().count() < 2 || suffix.chars().count() < 2 {
                continue;
            }
            if let (Some(p_ph), Some(s_ph)) = (
                lookup_vi_or_en_part(prefix, dictionary)?,
                lookup_vi_only_part(suffix, dictionary)?,
            ) {
                return Ok(Some(format!("{p_ph} {s_ph}")));
            }
        }
    }

    let ascii = strip_latin_diacritics(token);
    if !ascii.is_empty() && ascii != token {
        if let Some(found) = dictionary.lookup(&ascii, true)? {
            return Ok(Some(adapt_phonemes(&found.raw, &ascii, found.is_english)));
        }
        if let Some(compound) = compound_reading(&ascii, dictionary)? {
            return Ok(Some(compound));
        }
        if let Some(spelled) = spell_letters(&ascii) {
            return Ok(Some(spelled));
        }
    }
    Ok(None)
}

fn expand_hyphenated_tokens(raw_tokens: Vec<&str>, dictionary: &SeaDictionary) -> Result<Vec<String>> {
    let mut out = Vec::with_capacity(raw_tokens.len());
    for token in raw_tokens {
        if token.contains('-') && RX_STARTS_LETTER.is_match(token).unwrap_or(false) {
            let lower = token.to_lowercase();
            let exact_override = pronunciation_override(&lower).is_some();
            let exact_dict = dictionary.lookup(token, false)?.is_some();
            let exact_compound = compound_reading(token, dictionary)?.is_some();
            if !exact_override && !exact_dict && !exact_compound {
                let parts: Vec<&str> = token.split('-').filter(|s| !s.is_empty()).collect();
                if parts.len() > 1 {
                    for p in parts {
                        out.push(p.to_string());
                    }
                    continue;
                }
            }
        }
        out.push(token.to_string());
    }
    Ok(out)
}

/// Normalize, phonemize, and chunk bilingual text into VITS token sequences (rule-based fallback).
pub fn phonemize_chunks(
    text: &str,
    dictionary: &SeaDictionary,
    vocab: &VocabConfig,
) -> Result<PhonemizeOutput> {
    let normalized = normalize_text_with_dict(text, dictionary)?;
    phonemize_from_normalized(&normalized, dictionary, vocab, None)
}

/// Normalize, phonemize, and chunk bilingual text guided by an optional `VPRT v1` [`MicroRouter`].
///
/// Always keeps `pronunciation_override()` precedence ahead of ML routing,
/// bypasses neural compute on zero-candidate fast-path sentences, and falls back
/// to rule-based [`phonemize_chunks`] when `router` is `None`.
pub fn phonemize_chunks_with_router(
    text: &str,
    dictionary: &SeaDictionary,
    vocab: &VocabConfig,
    router: Option<&MicroRouter>,
) -> Result<(PhonemizeOutput, Option<RouteResult>)> {
    let (normalized, route) = normalize_text_with_router(text, dictionary, router)?;
    let out = phonemize_from_normalized(&normalized, dictionary, vocab, route.as_ref())?;
    Ok((out, route))
}

/// Normalize, phonemize, and chunk text with an optional [`MicroRouter`] and [`crate::router::TelemetrySink`].
///
/// Emits a canonical `v:1` [`crate::router::RouterTelemetryKind::Trace`] record to `sink`
/// exclusively for routed utterances (`num_candidates > 0`). Fast-path utterances return
/// `None` for the telemetry record and invoke zero sink emissions.
pub fn phonemize_chunks_with_telemetry(
    text: &str,
    dictionary: &SeaDictionary,
    vocab: &VocabConfig,
    router: Option<&MicroRouter>,
    sink: Option<&dyn crate::router::TelemetrySink>,
) -> Result<(
    PhonemizeOutput,
    Option<RouteResult>,
    Option<crate::router::RouterTelemetryRecord>,
)> {
    let (out, route) = phonemize_chunks_with_router(text, dictionary, vocab, router)?;
    let record = crate::router::build_router_telemetry(
        text,
        &out,
        route.as_ref(),
        router,
        Some(dictionary),
        crate::router::RouterTelemetryKind::Trace,
        false,
        None,
    );
    if let (Some(s), Some(rec)) = (sink, record.as_ref()) {
        s.emit(rec);
    }
    Ok((out, route, record))
}

fn phonemize_from_normalized(
    normalized: &str,
    dictionary: &SeaDictionary,
    vocab: &VocabConfig,
    route: Option<&RouteResult>,
) -> Result<PhonemizeOutput> {
    let mut warnings: Vec<String> = Vec::new();
    let mut chunks: Vec<FrontendChunk> = Vec::new();

    // Build occurrence-ordered Head A decision queues and NOT_UNIT_VI trailing letters
    let mut head_a_queues: HashMap<String, VecDeque<RouteLabel>> = HashMap::new();
    let mut not_unit_letters: HashMap<String, usize> = HashMap::new();
    if let Some(rr) = route {
        if !rr.is_fast_path() {
            for dec in &rr.decisions {
                if dec.head == 'A' && dec.label != RouteLabel::RomanVi {
                    head_a_queues
                        .entry(dec.text.to_lowercase())
                        .or_default()
                        .push_back(dec.label);
                } else if dec.label == RouteLabel::NotUnitVi {
                    if let Some((_num, unit)) = crate::router::split_num_unit_span(&dec.text) {
                        *not_unit_letters.entry(unit.to_lowercase()).or_insert(0) += 1;
                    }
                }
            }
        }
    }
    let has_router_head_a = !head_a_queues.is_empty() || !not_unit_letters.is_empty();

    let initial_tokens: Vec<&str> = RX_RAW_TOKEN
        .find_iter(normalized)
        .filter_map(|m| m.ok().map(|mat| mat.as_str()))
        .collect();
    let raw_tokens = expand_hyphenated_tokens(initial_tokens, dictionary)?;
    let raw_refs: Vec<&str> = raw_tokens.iter().map(String::as_str).collect();

    let mut hints = Vec::with_capacity(raw_refs.len());
    for &t in &raw_refs {
        hints.push(classify_token_lang(t, dictionary)?);
    }
    let prefer_english_flags = resolve_homograph_preferences(&raw_refs, &hints);

    let max_phonemes = vocab.max_chunk_phonemes;
    let mut words: Vec<String> = Vec::new();
    let mut phones: Vec<String> = Vec::new();
    let mut in_straight_quote = false;
    let mut in_curly_quote = false;

    let flush = |count: usize,
                 words: &mut Vec<String>,
                 phones: &mut Vec<String>,
                 chunks: &mut Vec<FrontendChunk>|
     -> Result<()> {
        let mut phoneme_str = clean_joined(&phones[..count]);
        let text_str = clean_joined(&words[..count]);
        words.drain(..count);
        phones.drain(..count);
        if is_punct_only_phoneme(&phoneme_str) {
            return Ok(());
        }
        phoneme_str = ensure_terminal_punct(phoneme_str);
        let tokens = encode_phonemes_to_tokens(&phoneme_str, vocab)?;
        chunks.push(FrontendChunk {
            text: text_str,
            phonemes: phoneme_str,
            tokens,
        });
        Ok(())
    };

    let (alpha_multi_count, any_lower) = raw_refs.iter().fold((0usize, false), |(cnt, has_lo), &tok| {
        if tok.chars().count() >= 2 && tok.chars().any(|c| c.is_alphabetic()) {
            (cnt + 1, has_lo || tok.chars().any(|c| c.is_lowercase()))
        } else {
            (cnt, has_lo)
        }
    });
    let is_all_caps_heading = alpha_multi_count >= 2 && !any_lower;

    for (idx, &token) in raw_refs.iter().enumerate() {
        let lower = token.to_lowercase();
        let mut spoken_token: &str = token;
        let phone_str: String;

        if RX_SILENT_DELIMITERS.is_match(token).unwrap_or(false) {
            if token == "\"" {
                in_straight_quote = !in_straight_quote;
            } else if token == "“" {
                in_curly_quote = true;
            } else if token == "”" {
                in_curly_quote = false;
            }
            continue;
        } else if RX_STARTS_LETTER.is_match(token).unwrap_or(false) {
            let override_val = pronunciation_override(&lower);
            let explicit_spelled = is_explicit_spelled_acronym(token);
            let is_ascii_upper_2 =
                token.len() == 2 && token.bytes().all(|b| b.is_ascii_uppercase());
            let is_ascii_upper_3 =
                token.len() == 3 && token.bytes().all(|b| b.is_ascii_uppercase());
            let is_pronounceable_3 =
                is_ascii_upper_3 && PRONOUNCEABLE_3LETTER_CAPS.contains(token);
            let force_short_spell = override_val.is_none()
                && !is_all_caps_heading
                && (is_ascii_upper_2 || (is_ascii_upper_3 && !is_pronounceable_3));
            let is_spelled_acronym = override_val.is_none()
                && !is_pronounceable_3
                && (explicit_spelled
                    || force_short_spell
                    || (!is_all_caps_heading
                        && RX_ALL_CAPS_ACRONYM.is_match(token).unwrap_or(false)));
            let is_plural_acronym =
                override_val.is_none() && RX_PLURAL_ACRONYM.is_match(token).unwrap_or(false);

            // Pop Head A router decision matching this token's lowercase surface (if any)
            let routed_label = if has_router_head_a {
                head_a_queues
                    .get_mut(&lower)
                    .and_then(|q| q.pop_front())
            } else {
                None
            };
            let is_not_unit_letter = if has_router_head_a && token.chars().count() == 1 {
                if let Some(cnt) = not_unit_letters.get_mut(&lower) {
                    if *cnt > 0 {
                        *cnt -= 1;
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            } else {
                false
            };

            if let Some(ov) = override_val {
                phone_str = adapt_phonemes(ov, token, true);
            } else if is_not_unit_letter {
                phone_str = spell_letters(token).unwrap_or_else(|| "ˈaː".to_string());
            } else if let Some(rl) = routed_label {
                match rl {
                    RouteLabel::SpellEn => {
                        if is_plural_acronym {
                            let stem = &token[..token.len() - 1];
                            let stem_lower = stem.to_lowercase();
                            let base_phones = if let Some(stem_ov) = pronunciation_override(&stem_lower) {
                                adapt_phonemes(stem_ov, stem, true)
                            } else {
                                spell_letters(stem).unwrap_or_default()
                            };
                            let last_ch = stem.chars().last().unwrap_or('A');
                            phone_str = format!("{base_phones}{}", plural_acronym_suffix(last_ch));
                        } else {
                            phone_str = spell_letters(token).unwrap_or_default();
                        }
                    }
                    RouteLabel::Vi => {
                        if let Some(found) = dictionary.lookup(token, false)? {
                            phone_str = adapt_phonemes(&found.raw, token, found.is_english);
                        } else if let Some(compound) = compound_reading(token, dictionary)? {
                            phone_str = compound;
                        } else if let Some(oov_fallback) = resolve_non_ascii_oov(token, dictionary)? {
                            phone_str = oov_fallback;
                        } else {
                            warnings.push(format!("Spelled OOV token: {token}"));
                            phone_str = spell_letters(token)
                                .or_else(|| spell_letters(&strip_latin_diacritics(token)))
                                .unwrap_or_default();
                            if phone_str.is_empty() {
                                warnings.push(format!("Skipped unpronounceable token: {token}"));
                                continue;
                            }
                        }
                    }
                    RouteLabel::En | RouteLabel::RomanEn => {
                        if lower == "a" {
                            phone_str = "ɐ".to_string();
                        } else if let Some(eh) = extra_homograph(&lower) {
                            phone_str = adapt_phonemes(eh, token, true);
                        } else if let Some(found) = dictionary.lookup(token, true)? {
                            phone_str = adapt_phonemes(&found.raw, token, found.is_english);
                        } else if let Some(compound) = compound_reading(token, dictionary)? {
                            phone_str = compound;
                        } else if let Some(oov_fallback) = resolve_non_ascii_oov(token, dictionary)? {
                            phone_str = oov_fallback;
                        } else {
                            warnings.push(format!("Spelled OOV token: {token}"));
                            phone_str = spell_letters(token)
                                .or_else(|| spell_letters(&strip_latin_diacritics(token)))
                                .unwrap_or_default();
                            if phone_str.is_empty() {
                                warnings.push(format!("Skipped unpronounceable token: {token}"));
                                continue;
                            }
                        }
                    }
                    _ => {
                        // Fallback for unexpected label
                        phone_str = spell_letters(token).unwrap_or_default();
                    }
                }
            } else if is_plural_acronym {
                let stem = &token[..token.len() - 1];
                let stem_lower = stem.to_lowercase();
                let base_phones = if let Some(stem_ov) = pronunciation_override(&stem_lower) {
                    adapt_phonemes(stem_ov, stem, true)
                } else {
                    spell_letters(stem).unwrap_or_default()
                };
                let last_ch = stem.chars().last().unwrap_or('A');
                phone_str = format!("{base_phones}{}", plural_acronym_suffix(last_ch));
            } else if is_spelled_acronym {
                if explicit_spelled || force_short_spell {
                    phone_str = spell_letters(token).unwrap_or_default();
                } else {
                    let dict_en = dictionary.lookup(token, true)?;
                    if dict_en
                        .as_ref()
                        .is_some_and(|d| d.is_english && !d.is_common)
                    {
                        let adapted = adapt_phonemes(&dict_en.unwrap().raw, token, true);
                        let spelled = spell_letters(token).unwrap_or_default();
                        if is_concatenated_spelling(&adapted, &spelled) {
                            phone_str = spelled;
                        } else {
                            phone_str = adapted;
                        }
                    } else {
                        phone_str = spell_letters(token).unwrap_or_default();
                    }
                }
            } else {
                let prefer_en = prefer_english_flags.get(idx).copied().unwrap_or(false);
                let extra_homo = if prefer_en {
                    extra_homograph(&lower)
                } else {
                    None
                };
                if prefer_en && lower == "a" {
                    phone_str = "ɐ".to_string();
                } else if let Some(eh) = extra_homo {
                    phone_str = adapt_phonemes(eh, token, true);
                } else if let Some(found) = dictionary.lookup(token, prefer_en)? {
                    phone_str = adapt_phonemes(&found.raw, token, found.is_english);
                } else if let Some(compound) = compound_reading(token, dictionary)? {
                    phone_str = compound;
                } else if let Some(oov_fallback) = resolve_non_ascii_oov(token, dictionary)? {
                    phone_str = oov_fallback;
                } else {
                    warnings.push(format!("Spelled OOV token: {token}"));
                    let spelled = spell_letters(token)
                        .or_else(|| spell_letters(&strip_latin_diacritics(token)))
                        .unwrap_or_default();
                    if spelled.is_empty() {
                        warnings.push(format!("Skipped unpronounceable token: {token}"));
                        continue;
                    }
                    phone_str = spelled;
                }
            }
        } else if token == "…" {
            let Some(resolved) =
                resolve_ellipsis_punct(&raw_refs, idx, &phones, in_straight_quote || in_curly_quote)
            else {
                continue;
            };
            spoken_token = resolved;
            phone_str = resolved.to_string();
        } else if RX_ALLOWED_PUNCT.is_match(token).unwrap_or(false) {
            phone_str = token.to_string();
        } else {
            warnings.push(format!("Ignored symbol: {token}"));
            continue;
        }

        if phone_str.chars().count() > max_phonemes {
            return Err(PhonemizerError::InvalidInput(format!(
                "Single token \"{spoken_token}\" exceeds max_chunk_phonemes ({max_phonemes})."
            )));
        }

        while !words.is_empty() {
            let next_phones_len = phones.iter().map(|s| s.chars().count()).sum::<usize>()
                + phones.len() // spaces between items
                + phone_str.chars().count();
            let next_words_chars = words.iter().map(|s| s.encode_utf16().count()).sum::<usize>()
                + words.len()
                + spoken_token.encode_utf16().count();
            if next_phones_len > max_phonemes || next_words_chars > vocab.max_chunk_chars {
                let split_idx = find_split_index(&words);
                flush(split_idx, &mut words, &mut phones, &mut chunks)?;
            } else {
                break;
            }
        }

        words.push(spoken_token.to_string());
        phones.push(phone_str);

        if RX_SENTENCE_BREAK.is_match(spoken_token).unwrap_or(false) {
            let words_chars = words.iter().map(|s| s.encode_utf16().count()).sum::<usize>()
                + words.len().saturating_sub(1);
            if words_chars >= 120 {
                let len = words.len();
                flush(len, &mut words, &mut phones, &mut chunks)?;
            }
        }
    }

    let rem = words.len();
    flush(rem, &mut words, &mut phones, &mut chunks)?;

    Ok(PhonemizeOutput {
        normalized: normalized.to_string(),
        chunks,
        warnings,
    })
}

#[cfg(test)]
mod router_integration_tests {
    use super::*;
    use crate::router::CandidateType;
    use std::path::Path;

    fn load_dict_and_router() -> (SeaDictionary, MicroRouter) {
        let dict_path = std::env::var("SEA_G2P_BIN")
            .ok()
            .map(std::path::PathBuf::from)
            .filter(|p| p.is_file())
            .or_else(|| {
                [
                    "sea_g2p.bin",
                    "../ViPocket-TTS/frontend/sea_g2p.bin",
                    "../ViPocket-TTS/.venvs/sources/Lib/site-packages/sea_g2p/sea_g2p.bin",
                ]
                .into_iter()
                .map(Path::new)
                .find(|p| p.is_file())
                .map(Path::to_path_buf)
            })
            .expect("Could not find sea_g2p.bin; set SEA_G2P_BIN.");
        let dict = SeaDictionary::from_file(&dict_path).expect("load sea_g2p.bin");
        let router = MicroRouter::from_embedded().expect("load embedded router_v1.bin");
        (dict, router)
    }

    #[test]
    fn override_precedence_and_fast_path_bypass() {
        let (dict, router) = load_dict_and_router();
        let vocab = VocabConfig::default_vipocket_v1().expect("load vocab");

        // Fast-path: pure diacritic Vietnamese invokes zero decisions
        let (fp_out, fp_route) =
            phonemize_chunks_with_router("Bác sĩ bảo mẫu mã này khá bền.", &dict, &vocab, Some(&router))
                .expect("fast path");
        assert!(fp_route.unwrap().is_fast_path());
        assert!(!fp_out.chunks.is_empty());

        // Override precedence: ONNX, YAML, Vocos, ViPocket keep exact override IPA
        let (ov_out, _) = phonemize_chunks_with_router(
            "Dùng ONNX, YAML, Vocos và ViPocket trên máy tính.",
            &dict,
            &vocab,
            Some(&router),
        )
        .expect("override test");
        let ph = ov_out
            .chunks
            .iter()
            .map(|c| c.phonemes.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        assert!(ph.contains("ˈɑːnɪks"), "ONNX override missing in {ph}");
        assert!(ph.contains("jˈæməl"), "YAML override missing in {ph}");
        assert!(ph.contains("vˈoʊkoʊs"), "Vocos override missing in {ph}");
        assert!(ph.contains("vˌiːpˈɑːkɪt"), "ViPocket override missing in {ph}");
    }

    #[test]
    fn plural_acronyms_roman_en_and_not_unit_vi() {
        let (dict, router) = load_dict_and_router();
        let vocab = VocabConfig::default_vipocket_v1().expect("load vocab");

        let (pl_out, _) = phonemize_chunks_with_router(
            "Hệ thống hỗ trợ nhiều APIs và PDFs mới.",
            &dict,
            &vocab,
            Some(&router),
        )
        .expect("plural acronyms");
        let pl_ph = pl_out.chunks.iter().map(|c| c.phonemes.as_str()).collect::<Vec<_>>().join(" ");
        assert!(pl_ph.contains("z") && pl_ph.contains("s"), "plural acronym suffix missing: {pl_ph}");

        // Synthetic RouteResult check for ROMAN_EN and NOT_UNIT_VI
        let fake_route = RouteResult {
            text: "Chapter IV và bài 60 l.".to_string(),
            num_candidates: 2,
            decisions: vec![
                crate::router::SpanDecision {
                    text: "IV".to_string(),
                    start: 8,
                    end: 10,
                    cand_type: CandidateType::RomanCand,
                    cand_index: 0,
                    head: 'A',
                    label: RouteLabel::RomanEn,
                    confidence: 0.99,
                },
                crate::router::SpanDecision {
                    text: "60 l".to_string(),
                    start: 19,
                    end: 23,
                    cand_type: CandidateType::NumUnit,
                    cand_index: 1,
                    head: 'B',
                    label: RouteLabel::NotUnitVi,
                    confidence: 0.99,
                },
            ],
        };
        let norm = crate::normalize::normalize_with_route_result(&fake_route.text, &dict, &fake_route)
            .expect("norm");
        assert!(norm.contains("sáu mươi l"), "NOT_UNIT_VI expanded unit unexpectedly: {norm}");
        assert!(!norm.contains("lít"), "NOT_UNIT_VI must not expand to lít: {norm}");
        assert!(norm.contains("IV"), "ROMAN_EN should stay literal Roman numeral: {norm}");
    }

    #[test]
    fn explicit_vi_level_tone_and_foreign_guard() {
        let (dict, router) = load_dict_and_router();
        let vocab = VocabConfig::default_vipocket_v1().expect("load vocab");

        // Collision words in Vietnamese get explicit level-tone → after vowel nucleus
        for (text, expected_sub) in [
            ("Em đi học.", "ˈɛ→m"),
            ("Đầu bạc răng long rồi.", "lˈɔ→ŋ"),
            ("Gạo nấu men rất thơm.", "mˈɛ→n"),
            ("Tôi làm xong việc.", "sˈɔ→ŋ"),
            ("Ba bà bá.", "bˈaː→"),
            ("Câu này hay.", "kˈə→w"),
        ] {
            let (out, _) = phonemize_chunks_with_router(text, &dict, &vocab, Some(&router))
                .expect("phonemize vi");
            let ph = out.chunks.iter().map(|c| c.phonemes.as_str()).collect::<Vec<_>>().join(" ");
            assert!(
                ph.contains(expected_sub),
                "expected {expected_sub:?} in {ph:?} for {text:?}"
            );
        }

        // Fallback vi_syllable_to_ipa defaults to →
        assert_eq!(vi_syllable_to_ipa("ba").as_deref(), Some("bˈaː→"));
        assert_eq!(vi_syllable_to_ipa("em").as_deref(), Some("ˈɛ→m"));
        assert_eq!(vi_syllable_to_ipa("cà").as_deref(), Some("kˈaː↘"));

        // Multi-syllable Vietnamese loanwords receive → per unmarked syllable
        for (text, expected_sub) in [
            ("anpơ", "ˈaː→n pˈəː→"),
            ("canxi", "kˈaː→n sˈi→"),
        ] {
            let (out, _) = phonemize_chunks_with_router(text, &dict, &vocab, None)
                .expect("phonemize loanword");
            let ph = out.chunks.iter().map(|c| c.phonemes.as_str()).collect::<Vec<_>>().join(" ");
            assert!(
                ph.contains(expected_sub),
                "expected {expected_sub:?} in {ph:?} for {text:?}"
            );
        }

        // Untagged foreign entries in sea_g2p.bin single must NOT receive →
        for word in ["adrenalin", "abaxis", "blaut"] {
            let found = dict.lookup(word, false).expect("lookup").expect("exists");
            let ph = adapt_phonemes(&found.raw, word, found.is_english);
            assert!(
                !ph.contains('→'),
                "untagged foreign word {word:?} unexpectedly got →: {ph:?}"
            );
        }

        // English words and spelled acronyms remain →-free
        for text in ["LLM", "A long time ago.", "Two men arrived."] {
            let (out, _) = phonemize_chunks_with_router(text, &dict, &vocab, Some(&router))
                .expect("phonemize en");
            let ph = out.chunks.iter().map(|c| c.phonemes.as_str()).collect::<Vec<_>>().join(" ");
            assert!(!ph.contains('→'), "English text {text:?} got →: {ph:?}");
        }
    }
}
