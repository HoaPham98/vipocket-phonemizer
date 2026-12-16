use std::sync::LazyLock;

use fancy_regex::{Captures, Regex};
use unicode_normalization::UnicodeNormalization;

use crate::{PhonemizerError, Result};

pub const NORMALIZER_REVISION: &str = "vipocket-normalizer-v1";

const MAX_TEXT_CHARACTERS: usize = 10_000;
const DIGITS: [&str; 10] = [
    "không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín",
];

fn digit_sequence(value: &str) -> String {
    value
        .chars()
        .map(|c| {
            c.to_digit(10)
                .and_then(|d| DIGITS.get(d as usize).copied())
                .unwrap_or("")
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn group(value: u64, full: bool) -> String {
    let hundreds = value / 100;
    let tens = (value % 100) / 10;
    let ones = value % 10;
    let mut words: Vec<&str> = Vec::new();
    if hundreds > 0 || full {
        words.push(DIGITS[hundreds as usize]);
        words.push("trăm");
    }
    if tens > 1 {
        words.push(DIGITS[tens as usize]);
        words.push("mươi");
    } else if tens == 1 {
        words.push("mười");
    } else if ones > 0 && (hundreds > 0 || full) {
        words.push("lẻ");
    }
    if ones > 0 {
        let one_word = if ones == 1 && tens > 1 {
            "mốt"
        } else if ones == 5 && tens > 0 {
            "lăm"
        } else {
            DIGITS[ones as usize]
        };
        words.push(one_word);
    }
    words.join(" ")
}

/// Convert a non-negative integer string into spoken Vietnamese words.
pub fn vietnamese_integer(value: &str) -> String {
    if value.len() > 12 {
        return digit_sequence(value);
    }
    if value.len() > 1 && value.starts_with('0') {
        return digit_sequence(value);
    }
    let mut remaining: u64 = value.parse().unwrap_or(0);
    if remaining == 0 {
        return DIGITS[0].to_string();
    }
    let mut words: Vec<String> = Vec::new();
    for (scale, name) in [
        (1_000_000_000u64, "tỷ"),
        (1_000_000u64, "triệu"),
        (1_000u64, "nghìn"),
        (1u64, ""),
    ] {
        let part = remaining / scale;
        remaining %= scale;
        if part == 0 {
            continue;
        }
        words.push(group(part, !words.is_empty() && part < 100));
        if !name.is_empty() {
            words.push(name.to_string());
        }
    }
    words.join(" ")
}

fn vietnamese_number(raw: &str) -> String {
    let (sign, unsigned) = if let Some(rest) = raw.strip_prefix('-') {
        ("âm ", rest)
    } else if let Some(rest) = raw.strip_prefix('+') {
        ("dương ", rest)
    } else {
        ("", raw)
    };

    if RX_THOUSANDS_DOT.is_match(unsigned).unwrap_or(false)
        || RX_THOUSANDS_COMMA.is_match(unsigned).unwrap_or(false)
    {
        let cleaned: String = unsigned.chars().filter(|&c| c != '.' && c != ',').collect();
        return format!("{sign}{}", vietnamese_integer(&cleaned));
    }

    let parts: Vec<&str> = unsigned.split(['.', ',']).collect();
    if parts.len() == 1 {
        return format!("{sign}{}", vietnamese_integer(parts[0]));
    }
    let whole = parts[0];
    let frac = parts[1];
    if frac.is_empty() {
        return format!("{sign}{}", vietnamese_integer(whole));
    }
    format!(
        "{sign}{} phẩy {}",
        vietnamese_integer(whole),
        digit_sequence(frac)
    )
}

fn expand_date(day: &str, month: &str, year: &str) -> String {
    let d: u32 = day.parse().unwrap_or(0);
    let m: u32 = month.parse().unwrap_or(0);
    let y: u32 = year.parse().unwrap_or(0);
    let leap = y % 4 == 0 && (y % 100 != 0 || y % 400 == 0);
    let days = [31, if leap { 29 } else { 28 }, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
    let max_d = days.get(m.wrapping_sub(1) as usize).copied().unwrap_or(0);
    if y < 1 || m < 1 || m > 12 || d < 1 || d > max_d {
        return format!(
            "{} trên {} trên {}",
            vietnamese_integer(day),
            vietnamese_integer(month),
            vietnamese_integer(year)
        );
    }
    format!(
        "ngày {} tháng {} năm {}",
        vietnamese_integer(&d.to_string()),
        vietnamese_integer(&m.to_string()),
        vietnamese_integer(&y.to_string())
    )
}

fn re(pat: &str) -> Regex {
    Regex::new(pat).expect("valid regex")
}

fn replace_with<F>(rx: &Regex, text: &str, mut cb: F) -> String
where
    F: FnMut(&Captures<'_>) -> String,
{
    let mut out = String::with_capacity(text.len());
    let mut last = 0usize;
    for cap_res in rx.captures_iter(text) {
        let Ok(caps) = cap_res else { break };
        let Some(m) = caps.get(0) else { continue };
        out.push_str(&text[last..m.start()]);
        out.push_str(&cb(&caps));
        last = m.end();
    }
    out.push_str(&text[last..]);
    out
}

static RX_THOUSANDS_DOT: LazyLock<Regex> = LazyLock::new(|| re(r"^\d{1,3}(?:\.\d{3})+$"));
static RX_THOUSANDS_COMMA: LazyLock<Regex> = LazyLock::new(|| re(r"^\d{1,3}(?:,\d{3})+$"));
static RX_SOUND_TAG: LazyLock<Regex> = LazyLock::new(|| re(r"\[[^\]\d]{1,30}\]"));
static RX_CPP: LazyLock<Regex> = LazyLock::new(|| re(r"\bC\+\+"));
static RX_CSHARP: LazyLock<Regex> = LazyLock::new(|| re(r"\bC#"));
static RX_FSHARP: LazyLock<Regex> = LazyLock::new(|| re(r"\bF#"));
static RX_DATE_ISO: LazyLock<Regex> =
    LazyLock::new(|| re(r"(?i)(?<![\p{L}\p{N}])(?:ngày\s+)?(\d{4})-(\d{2})-(\d{2})(?![\p{L}\p{N}])"));
static RX_DATE_DMY: LazyLock<Regex> =
    LazyLock::new(|| re(r"(?i)(?<![\p{L}\p{N}])(?:ngày\s+)?(\d{1,2})/(\d{1,2})/(\d{4})(?![\p{L}\p{N}])"));
static RX_TIME_24H: LazyLock<Regex> =
    LazyLock::new(|| re(r"(?<![\p{L}\p{N}:])(\d{1,2}):(\d{2})(?::(\d{2}))?(?![\p{L}\p{N}:])"));
static RX_VER_MULTI: LazyLock<Regex> =
    LazyLock::new(|| re(r"(?<![A-Za-z0-9_])(\d+(?:\.\d+){2,})(?![A-Za-z0-9_])"));
static RX_VER_TWO: LazyLock<Regex> = LazyLock::new(|| {
    re(r"((?:(?<![\p{L}\p{M}\d])[A-Za-z0-9+#]*[A-Z][A-Za-z0-9+#]*|phiên bản|version|bản|(?<![\p{L}\p{M}])v)[\s-]?)(\d+)\.(\d{1,3})(?!\d|[.,]\d)")
});
static RX_TEMP_C: LazyLock<Regex> = LazyLock::new(|| re(r"(?i)℃|°\s*C(?![\p{L}\p{N}])"));
static RX_TEMP_F: LazyLock<Regex> = LazyLock::new(|| re(r"(?i)℉|°\s*F(?![\p{L}\p{N}])"));
static RX_DEG: LazyLock<Regex> = LazyLock::new(|| re(r"°"));

static UNIT_MAP: LazyLock<Vec<(Regex, &'static str)>> = LazyLock::new(|| {
    vec![
        (re(r"(\d+(?:[.,]\d+)*)\s*(?:VNĐ|VND|vnđ|vnd)(?![\p{L}\p{M}])"), " đồng"),
        (re(r"(\d+(?:[.,]\d+)*)\s*đ(?![\p{L}\p{M}])"), " đồng"),
        (re(r"(?i)(\d+(?:[.,]\d+)*)\s*USD(?![\p{L}\p{M}])"), " đô la mỹ"),
        (re(r"\$\s*(\d+(?:[.,]\d+)*)"), " đô la"),
        (re(r"(\d+(?:[.,]\d+)*)k(?![\p{L}\p{M}])"), " nghìn"),
        (re(r"(\d+(?:[.,]\d+)*)\s*TB(?![\p{L}\p{M}])"), " tê ra bai"),
        (re(r"(\d+(?:[.,]\d+)*)\s*GB(?![\p{L}\p{M}])"), " ghi ga bai"),
        (re(r"(\d+(?:[.,]\d+)*)\s*MB(?![\p{L}\p{M}])"), " mê ga bai"),
        (re(r"(\d+(?:[.,]\d+)*)\s*KB(?![\p{L}\p{M}])"), " ki lô bai"),
        (re(r"(?i)(\d+(?:[.,]\d+)*)\s*GHz(?![\p{L}\p{M}])"), " ghi ga héc"),
        (re(r"(?i)(\d+(?:[.,]\d+)*)\s*MHz(?![\p{L}\p{M}])"), " mê ga héc"),
        (re(r"(?i)(\d+(?:[.,]\d+)*)\s*kHz(?![\p{L}\p{M}])"), " ki lô héc"),
        (re(r"(?i)(\d+(?:[.,]\d+)*)\s*Hz(?![\p{L}\p{M}])"), " héc"),
        (re(r"(\d+(?:[.,]\d+)*)\s*ms(?![\p{L}\p{M}])"), " mi li giây"),
        (re(r"(\d+(?:[.,]\d+)*)\s*km(?![\p{L}\p{M}])"), " ki lô mét"),
        (re(r"(\d+(?:[.,]\d+)*)\s*cm(?![\p{L}\p{M}])"), " xen ti mét"),
        (re(r"(\d+(?:[.,]\d+)*)\s*mm(?![\p{L}\p{M}])"), " mi li mét"),
        (re(r"(\d+(?:[.,]\d+)*)\s*kg(?![\p{L}\p{M}])"), " ki lô gam"),
        (re(r"(\d+(?:[.,]\d+)*)\s*s(?![\p{L}\p{M}])"), " giây"),
        (re(r"(\d+(?:[.,]\d+)*)\s*%"), " phần trăm"),
    ]
});

static RX_RANGE: LazyLock<Regex> =
    LazyLock::new(|| re(r"(\d+(?:[.,]\d+)?)\s*[-–—]\s*(\d+(?:[.,]\d+)?)"));
static RX_FRAC: LazyLock<Regex> = LazyLock::new(|| re(r"(\d+)\s*/\s*(\d+)"));
static RX_MINUS_SP: LazyLock<Regex> = LazyLock::new(|| re(r"(\d)\s+-\s+(?=\d)"));
static RX_UNICODE_MINUS: LazyLock<Regex> = LazyLock::new(|| re(r"−(?=\d)"));
static RX_PLUS_NUM: LazyLock<Regex> = LazyLock::new(|| re(r"(\d)\s*\+\s*(?=\d)"));
static RX_MUL_NUM: LazyLock<Regex> = LazyLock::new(|| re(r"(\d)\s*[×*]\s*(?=\d)"));
static RX_DIV_NUM: LazyLock<Regex> = LazyLock::new(|| re(r"(\d)\s*÷\s*(?=\d)"));
static RX_LETTER_DIGIT: LazyLock<Regex> = LazyLock::new(|| re(r"(\p{L})(?=\d)|(\d)(?=\p{L})"));
static RX_NUM_ALL: LazyLock<Regex> =
    LazyLock::new(|| re(r"(?<![\p{L}\p{N}])[+-]?\d+(?:[.,]\d+)*(?![\p{L}\p{N}])"));
static RX_SYMBOLS_SPACE: LazyLock<Regex> = LazyLock::new(|| re(r"[/\\@#~`*<>\[\]{}|^$]"));
static RX_WS: LazyLock<Regex> = LazyLock::new(|| re(r"\s+"));
static RX_SPACE_PUNCT: LazyLock<Regex> = LazyLock::new(|| re(r"\s+([.,!?;:…])"));

/// Normalize raw Vietnamese / bilingual Vietnamese–English text into clean spoken form.
pub fn normalize_text(text: &str) -> Result<String> {
    if text.trim().is_empty() {
        return Ok(".".to_string());
    }
    if text.encode_utf16().count() > MAX_TEXT_CHARACTERS {
        return Err(PhonemizerError::InvalidInput(format!(
            "Input exceeds {MAX_TEXT_CHARACTERS} characters."
        )));
    }

    let nfc: String = text.nfc().collect();
    let mut spoken = RX_SOUND_TAG.replace_all(&nfc, " ").trim().to_string();
    if spoken.is_empty() {
        return Ok(".".to_string());
    }

    // 1. Programming language symbols
    spoken = RX_CPP.replace_all(&spoken, "C plus plus").into_owned();
    spoken = RX_CSHARP.replace_all(&spoken, "C sharp").into_owned();
    spoken = RX_FSHARP.replace_all(&spoken, "F sharp").into_owned();

    // 2. Dates
    spoken = replace_with(&RX_DATE_ISO, &spoken, |c| {
        expand_date(&c[3], &c[2], &c[1])
    });
    spoken = replace_with(&RX_DATE_DMY, &spoken, |c| {
        expand_date(&c[1], &c[2], &c[3])
    });

    // 3. 24-hour Times
    spoken = replace_with(&RX_TIME_24H, &spoken, |c| {
        let h: u32 = c[1].parse().unwrap_or(99);
        let mi: u32 = c[2].parse().unwrap_or(99);
        let sec_opt = c.get(3).map(|m| m.as_str());
        let sc: u32 = sec_opt.and_then(|s| s.parse().ok()).unwrap_or(0);
        if h > 23 || mi > 59 || sc > 59 {
            return c[0].to_string();
        }
        let base = format!(
            "{} giờ {} phút",
            vietnamese_integer(&h.to_string()),
            vietnamese_integer(&mi.to_string())
        );
        match sec_opt {
            None => base,
            Some(_) => format!("{base} {} giây", vietnamese_integer(&sc.to_string())),
        }
    });

    // 4. Multi-part & two-part versions
    spoken = replace_with(&RX_VER_MULTI, &spoken, |c| {
        c[1].split('.').collect::<Vec<_>>().join(" chấm ")
    });
    spoken = replace_with(&RX_VER_TWO, &spoken, |c| {
        format!("{}{} chấm {}", &c[1], &c[2], &c[3])
    });

    // 5. Temperatures
    spoken = RX_TEMP_C.replace_all(&spoken, " độ xê ").into_owned();
    spoken = RX_TEMP_F.replace_all(&spoken, " độ ép ").into_owned();
    spoken = RX_DEG.replace_all(&spoken, " độ ").into_owned();

    // 6. Units
    for (rx, suffix) in UNIT_MAP.iter() {
        spoken = replace_with(rx, &spoken, |c| format!("{}{}", &c[1], suffix));
    }

    // 7. Ranges & fractions
    spoken = replace_with(&RX_RANGE, &spoken, |c| format!("{} đến {}", &c[1], &c[2]));
    spoken = replace_with(&RX_FRAC, &spoken, |c| format!("{} trên {}", &c[1], &c[2]));

    // 8. Arithmetic
    spoken = replace_with(&RX_MINUS_SP, &spoken, |c| format!("{} trừ ", &c[1]));
    spoken = RX_UNICODE_MINUS.replace_all(&spoken, "-").into_owned();
    spoken = replace_with(&RX_PLUS_NUM, &spoken, |c| format!("{} cộng ", &c[1]));
    spoken = replace_with(&RX_MUL_NUM, &spoken, |c| format!("{} nhân ", &c[1]));
    spoken = replace_with(&RX_DIV_NUM, &spoken, |c| format!("{} chia ", &c[1]));

    // 9. Attached letters & digits
    spoken = replace_with(&RX_LETTER_DIGIT, &spoken, |c| {
        let p1 = c.get(1).map(|m| m.as_str()).unwrap_or("");
        let p2 = c.get(2).map(|m| m.as_str()).unwrap_or("");
        format!("{p1}{p2} ")
    });

    // 10. Numbers
    spoken = replace_with(&RX_NUM_ALL, &spoken, |c| vietnamese_number(&c[0]));

    // 11. Common symbols
    spoken = spoken
        .replace('%', " phần trăm ")
        .replace('&', " và ")
        .replace('=', " bằng ")
        .replace('+', " cộng ")
        .replace('×', " nhân ")
        .replace('÷', " chia ")
        .replace("...", "…")
        .replace('–', " ");
    spoken = RX_SYMBOLS_SPACE.replace_all(&spoken, " ").into_owned();

    // 12. Collapse whitespace
    spoken = RX_WS.replace_all(&spoken, " ").into_owned();
    spoken = RX_SPACE_PUNCT.replace_all(&spoken, "$1").trim().to_string();

    if spoken.is_empty() {
        Ok(".".to_string())
    } else {
        Ok(spoken)
    }
}
