use std::cmp::Ordering;
use std::fs;
use std::path::Path;

use unicode_normalization::UnicodeNormalization;

use crate::{PhonemizerError, Result};

/// Lookup result returned by [`SeaDictionary::lookup`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DictLookupResult {
    pub raw: String,
    pub is_english: bool,
    pub is_common: bool,
}

/// Lexical flags computed from `SEAP v2` matching `data_pipeline/router/sea_dict.py::word_flags`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WordFlags {
    pub in_vi_dict: bool,
    pub in_en_dict: bool,
    pub is_common: bool,
    pub is_homograph: bool,
    pub is_oov: bool,
}

/// Reader for the `SEAP v2` binary dictionary (`sea_g2p.bin`).
#[derive(Debug, Clone)]
pub struct SeaDictionary {
    bytes: Vec<u8>,
    string_count: u32,
    string_offsets_pos: u32,
    single_count: u32,
    single_pos: u32,
    common_count: u32,
    common_pos: u32,
}

#[inline]
fn has_non_level_vi_tone(s: &str) -> bool {
    s.chars()
        .any(|c| matches!(c, '2' | '3' | '4' | '5' | '6' | 'ɜ'))
}

#[inline]
pub(crate) fn has_vi_diacritic(s: &str) -> bool {
    s.chars().any(|c| c as u32 > 0x7F)
}

impl SeaDictionary {
    /// Load a `SEAP v2` dictionary from disk.
    pub fn from_file(path: &Path) -> Result<Self> {
        let bytes = fs::read(path)?;
        Self::from_bytes(bytes)
    }

    /// Construct a `SEAP v2` dictionary from raw bytes.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        if bytes.len() < 48 || &bytes[0..4] != b"SEAP" {
            return Err(PhonemizerError::InvalidDictionary(
                "A SEAP v2 sea_g2p.bin dictionary is required.".to_string(),
            ));
        }
        let version = read_u32_le(&bytes, 4);
        if version != 2 {
            return Err(PhonemizerError::InvalidDictionary(
                "A SEAP v2 sea_g2p.bin dictionary is required.".to_string(),
            ));
        }

        let string_count = read_u32_le(&bytes, 8);
        let single_count = read_u32_le(&bytes, 12);
        let common_count = read_u32_le(&bytes, 16);
        let string_offsets_pos = read_u32_le(&bytes, 20);
        let single_pos = read_u32_le(&bytes, 24);
        let common_pos = read_u32_le(&bytes, 28);

        for (count, offset, stride) in [
            (string_count, string_offsets_pos, 4usize),
            (single_count, single_pos, 8usize),
            (common_count, common_pos, 12usize),
        ] {
            let end = (offset as usize)
                .checked_add((count as usize).saturating_mul(stride))
                .ok_or_else(|| {
                    PhonemizerError::InvalidDictionary("Invalid SEAP v2 index bounds.".to_string())
                })?;
            if end > bytes.len() {
                return Err(PhonemizerError::InvalidDictionary(
                    "Invalid SEAP v2 index bounds.".to_string(),
                ));
            }
        }

        Ok(Self {
            bytes,
            string_count,
            string_offsets_pos,
            single_count,
            single_pos,
            common_count,
            common_pos,
        })
    }

    fn read_string(&self, id: u32) -> Result<&str> {
        if id >= self.string_count {
            return Err(PhonemizerError::InvalidDictionary(
                "Invalid dictionary string ID.".to_string(),
            ));
        }
        let off_pos = (self.string_offsets_pos as usize) + (id as usize) * 4;
        let rel = read_u32_le(&self.bytes, off_pos) as usize;
        let start = 48usize.saturating_add(rel);
        if start < 48 || start >= self.bytes.len() {
            return Err(PhonemizerError::InvalidDictionary(
                "Invalid dictionary string.".to_string(),
            ));
        }
        let max_end = (start + 4096).min(self.bytes.len());
        let rel_end = self.bytes[start..max_end]
            .iter()
            .position(|&b| b == 0)
            .ok_or_else(|| {
                PhonemizerError::InvalidDictionary("Invalid dictionary string.".to_string())
            })?;
        std::str::from_utf8(&self.bytes[start..start + rel_end]).map_err(|_| {
            PhonemizerError::InvalidDictionary("Invalid UTF-8 in dictionary string.".to_string())
        })
    }

    fn search(&self, word: &str, common: bool) -> Result<Option<[&str; 2]>> {
        let (stride, position, count) = if common {
            (12usize, self.common_pos as usize, self.common_count)
        } else {
            (8usize, self.single_pos as usize, self.single_count)
        };
        if count == 0 {
            return Ok(None);
        }
        let mut low: i64 = 0;
        let mut high: i64 = (count as i64) - 1;
        while low <= high {
            let mid = (low + high) / 2;
            let at = position + (mid as usize) * stride;
            let key = self.read_string(read_u32_le(&self.bytes, at))?;
            match key.cmp(word) {
                Ordering::Equal => {
                    let v0 = self.read_string(read_u32_le(&self.bytes, at + 4))?;
                    let v1 = if common {
                        self.read_string(read_u32_le(&self.bytes, at + 8))?
                    } else {
                        ""
                    };
                    return Ok(Some([v0, v1]));
                }
                Ordering::Less => low = mid + 1,
                Ordering::Greater => high = mid - 1,
            }
        }
        Ok(None)
    }

    /// Returns `true` if `word` is a true level-tone VI–EN homograph in the `common` table.
    pub fn is_true_level_homograph(&self, word: &str) -> Result<bool> {
        let key: String = word.to_lowercase().nfc().collect();
        let Some([v0, _]) = self.search(&key, true)? else {
            return Ok(false);
        };
        if !has_vi_diacritic(&key) && has_non_level_vi_tone(v0) {
            return Ok(false);
        }
        Ok(true)
    }

    /// Iterate over all `(word, raw_ipa)` pairs in the `single` lexicon table.
    pub fn iter_single(&self) -> impl Iterator<Item = Result<(&str, &str)>> + '_ {
        (0..self.single_count).map(|i| {
            let at = (self.single_pos as usize) + (i as usize) * 8;
            let key = self.read_string(read_u32_le(&self.bytes, at))?;
            let val = self.read_string(read_u32_le(&self.bytes, at + 4))?;
            Ok((key, val))
        })
    }

    /// Look up `word` in `common` (selecting EN if `prefer_english` or forced) then `single`.
    ///
    /// Standalone 1-character ASCII letters (`f, h, l, m, n, r, s, w, x, z`) are NOT forced
    /// to English when `prefer_english == false`, so Vietnamese text like "chữ M hoa" or
    /// "hình chữ L" receives Vietnamese letter names matching audio while `word_flags()` and
    /// `is_true_level_homograph()` remain unchanged for `router_v1.bin` feature parity.
    pub fn lookup(&self, word: &str, prefer_english: bool) -> Result<Option<DictLookupResult>> {
        let key: String = word.to_lowercase().nfc().collect();
        if let Some([v0, v1]) = self.search(&key, true)? {
            let is_single_ascii_letter =
                key.len() == 1 && key.as_bytes()[0].is_ascii_alphabetic();
            let force_en =
                !is_single_ascii_letter && !has_vi_diacritic(&key) && has_non_level_vi_tone(v0);
            let use_en = prefer_english || force_en;
            let raw = if use_en { v1 } else { v0 };
            return Ok(Some(DictLookupResult {
                raw: raw.to_string(),
                is_english: use_en || raw.starts_with("<en>"),
                is_common: !force_en,
            }));
        }
        if let Some([v0, _]) = self.search(&key, false)? {
            return Ok(Some(DictLookupResult {
                raw: v0.to_string(),
                is_english: v0.starts_with("<en>"),
                is_common: false,
            }));
        }
        Ok(None)
    }

    /// Compute lexical flags for a surface token using `SEAP v2`, mirroring Python `sea_dict.py::word_flags`.
    pub fn word_flags(&self, word: &str) -> Result<WordFlags> {
        let key: String = word.to_lowercase().nfc().collect();
        let is_extra = crate::phonemizer::is_extra_homograph(&key);
        if let Some([v0, _]) = self.search(&key, true)? {
            let force_en = !has_vi_diacritic(&key) && has_non_level_vi_tone(v0);
            let is_true_homograph = !force_en;
            return Ok(WordFlags {
                in_vi_dict: !force_en,
                in_en_dict: true,
                is_common: is_true_homograph,
                is_homograph: is_true_homograph || is_extra,
                is_oov: false,
            });
        }
        if let Some([v0, _]) = self.search(&key, false)? {
            let is_en = v0.starts_with("<en>");
            return Ok(WordFlags {
                in_vi_dict: !is_en,
                in_en_dict: is_en,
                is_common: false,
                is_homograph: is_extra,
                is_oov: false,
            });
        }
        Ok(WordFlags {
            in_vi_dict: false,
            in_en_dict: false,
            is_common: false,
            is_homograph: is_extra,
            is_oov: true,
        })
    }
}

#[inline]
fn read_u32_le(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn load_dict() -> SeaDictionary {
        let dict_path = std::env::var("SEA_G2P_BIN")
            .ok()
            .map(std::path::PathBuf::from)
            .filter(|p| p.is_file())
            .or_else(|| {
                [
                    "sea_g2p.bin",
                    "../ViPocket-TTS/frontend/sea_g2p.bin",
                    "../onas-audio/crates/tts_core/assets/sea_g2p.bin",
                ]
                .into_iter()
                .map(Path::new)
                .find(|p| p.is_file())
                .map(Path::to_path_buf)
            })
            .expect("Could not find sea_g2p.bin; set SEA_G2P_BIN.");
        SeaDictionary::from_file(&dict_path).expect("load sea_g2p.bin")
    }

    #[test]
    fn single_ascii_letters_keep_vi_reading_without_changing_router_flags() {
        let dict = load_dict();
        for ch in ["f", "h", "l", "m", "n", "r", "s", "w", "x", "z"] {
            let vi = dict
                .lookup(ch, false)
                .expect("lookup vi")
                .expect("entry exists");
            assert!(!vi.is_english, "expected VI reading for {ch}, got {vi:?}");
            let en = dict
                .lookup(ch, true)
                .expect("lookup en")
                .expect("entry exists");
            assert!(en.is_english, "expected EN reading for {ch}, got {en:?}");
            assert!(
                !dict.is_true_level_homograph(ch).expect("homograph check"),
                "is_true_level_homograph must remain false for {ch}"
            );
            let flags = dict.word_flags(ch).expect("word_flags");
            assert!(
                !flags.in_vi_dict && flags.in_en_dict && !flags.is_common,
                "word_flags must remain unchanged for {ch}: {flags:?}"
            );
        }
        // Multi-char forced-EN entries remain forced to English
        for word in ["it", "at", "up", "ac", "ap"] {
            let res = dict
                .lookup(word, false)
                .expect("lookup")
                .expect("entry exists");
            assert!(res.is_english, "expected forced EN for {word}, got {res:?}");
        }
    }
}
