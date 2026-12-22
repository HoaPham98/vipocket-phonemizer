use std::collections::HashSet;
use std::sync::LazyLock;

use fancy_regex::{Captures, Regex};
use unicode_normalization::UnicodeNormalization;

use crate::dict::SeaDictionary;
use crate::router::{MicroRouter, RouteLabel, RouteResult};
use crate::{PhonemizerError, Result};

pub const NORMALIZER_REVISION: &str = "vipocket-normalizer-v3.0";

const MAX_TEXT_CHARACTERS: usize = 10_000;
const DIGITS: [&str; 10] = [
    "không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín",
];
const EN_DIGITS: [&str; 10] = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
];
const EN_UNDER_20: [&str; 20] = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
    "nineteen",
];
const EN_TENS: [&str; 10] = [
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
];

static UNACCENTED_VI_COMMON: LazyLock<HashSet<&'static str>> = LazyLock::new(|| {
    HashSet::from([
        "va", "la", "co", "khong", "cho", "cua", "trong", "ngoai", "tren", "duoi", "sau", "truoc",
        "den", "tu", "sang", "ra", "vao", "len", "xuong", "di", "ve", "o", "tai", "bang", "voi",
        "nhu", "ma", "nhung", "hay", "hoac", "vi", "de", "khi", "neu", "thi", "da", "dang", "se",
        "van", "chi", "cung", "rat", "qua", "nhieu", "it", "hon", "nhat", "tot", "xau", "moi",
        "cu", "lon", "nho", "cao", "thap", "nhanh", "cham", "ngay", "thang", "nam", "gio", "phut",
        "giay", "lan", "thu", "buoc", "phan", "chuong", "trang", "bai", "con", "cai", "nguoi",
        "em", "anh", "chi", "toi", "ban", "minh", "chung", "ta", "ho", "no", "day", "nay", "kia",
        "do", "xong", "het", "duoc", "bi", "biet", "hieu", "noi", "lam", "dung", "chay", "doc",
        "viet", "mua", "gia", "tien", "trieu", "nghin", "tram", "ty", "dong", "giam", "nua",
        "thoi", "nhe", "nha", "xin", "chao", "cac", "hen", "gap", "lai", "xe",
    ])
});

static SHARED_UNIT_WORDS: LazyLock<HashSet<&'static str>> = LazyLock::new(|| {
    HashSet::from([
        "vnd", "tb", "gb", "mb", "kb", "ghz", "mhz", "khz", "hz", "ms", "km", "cm", "mm", "kg",
        "c", "f",
    ])
});

static CLEAR_EN_SHORT_WORDS: LazyLock<HashSet<&'static str>> = LazyLock::new(|| {
    HashSet::from([
        "usd", "sec", "secs", "second", "seconds", "minute", "minutes", "hour", "hours", "day",
        "days", "step", "part", "chapter", "version", "level", "page", "model",
    ])
});

#[inline]
fn has_vi_diacritic_letter(s: &str) -> bool {
    s.chars().any(|c| {
        matches!(
            c,
            'à' | 'á'
                | 'ả'
                | 'ã'
                | 'ạ'
                | 'ă'
                | 'ằ'
                | 'ắ'
                | 'ẳ'
                | 'ẵ'
                | 'ặ'
                | 'â'
                | 'ầ'
                | 'ấ'
                | 'ẩ'
                | 'ẫ'
                | 'ậ'
                | 'è'
                | 'é'
                | 'ẻ'
                | 'ẽ'
                | 'ẹ'
                | 'ê'
                | 'ề'
                | 'ế'
                | 'ể'
                | 'ễ'
                | 'ệ'
                | 'ì'
                | 'í'
                | 'ỉ'
                | 'ĩ'
                | 'ị'
                | 'ò'
                | 'ó'
                | 'ỏ'
                | 'õ'
                | 'ọ'
                | 'ô'
                | 'ồ'
                | 'ố'
                | 'ổ'
                | 'ỗ'
                | 'ộ'
                | 'ơ'
                | 'ờ'
                | 'ớ'
                | 'ở'
                | 'ỡ'
                | 'ợ'
                | 'ù'
                | 'ú'
                | 'ủ'
                | 'ũ'
                | 'ụ'
                | 'ư'
                | 'ừ'
                | 'ứ'
                | 'ử'
                | 'ữ'
                | 'ự'
                | 'ỳ'
                | 'ý'
                | 'ỷ'
                | 'ỹ'
                | 'ỵ'
                | 'đ'
                | 'À'
                | 'Á'
                | 'Ả'
                | 'Ã'
                | 'Ạ'
                | 'Ă'
                | 'Ằ'
                | 'Ắ'
                | 'Ẳ'
                | 'Ẵ'
                | 'Ặ'
                | 'Â'
                | 'Ầ'
                | 'Ấ'
                | 'Ẩ'
                | 'Ẫ'
                | 'Ậ'
                | 'È'
                | 'É'
                | 'Ẻ'
                | 'Ẽ'
                | 'Ẹ'
                | 'Ê'
                | 'Ề'
                | 'Ế'
                | 'Ể'
                | 'Ễ'
                | 'Ệ'
                | 'Ì'
                | 'Í'
                | 'Ỉ'
                | 'Ĩ'
                | 'Ị'
                | 'Ò'
                | 'Ó'
                | 'Ỏ'
                | 'Õ'
                | 'Ọ'
                | 'Ô'
                | 'Ồ'
                | 'Ố'
                | 'Ổ'
                | 'Ỗ'
                | 'Ộ'
                | 'Ơ'
                | 'Ờ'
                | 'Ớ'
                | 'Ở'
                | 'Ỡ'
                | 'Ợ'
                | 'Ù'
                | 'Ú'
                | 'Ủ'
                | 'Ũ'
                | 'Ụ'
                | 'Ư'
                | 'Ừ'
                | 'Ứ'
                | 'Ử'
                | 'Ữ'
                | 'Ự'
                | 'Ỳ'
                | 'Ý'
                | 'Ỷ'
                | 'Ỹ'
                | 'Ỵ'
                | 'Đ'
        )
    })
}

fn digit_sequence(value: &str, table: &[&str; 10]) -> String {
    value
        .chars()
        .map(|c| {
            c.to_digit(10)
                .and_then(|d| table.get(d as usize).copied())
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
        return digit_sequence(value, &DIGITS);
    }
    if value.len() > 1 && value.starts_with('0') {
        return digit_sequence(value, &DIGITS);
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
        digit_sequence(frac, &DIGITS)
    )
}

fn english_group(value: u64) -> String {
    let mut words: Vec<&str> = Vec::new();
    let hundreds = value / 100;
    let rem = value % 100;
    if hundreds > 0 {
        words.push(EN_UNDER_20[hundreds as usize]);
        words.push("hundred");
    }
    if rem > 0 {
        if rem < 20 {
            words.push(EN_UNDER_20[rem as usize]);
        } else {
            let tens = rem / 10;
            let ones = rem % 10;
            words.push(EN_TENS[tens as usize]);
            if ones > 0 {
                words.push(EN_UNDER_20[ones as usize]);
            }
        }
    }
    words.join(" ")
}

/// Convert a non-negative integer string into spoken English words.
pub fn english_integer(value: &str) -> String {
    if value.len() > 12 {
        return digit_sequence(value, &EN_DIGITS);
    }
    if value.len() > 1 && value.starts_with('0') {
        return digit_sequence(value, &EN_DIGITS);
    }
    let mut remaining: u64 = value.parse().unwrap_or(0);
    if remaining == 0 {
        return EN_DIGITS[0].to_string();
    }
    let mut words: Vec<String> = Vec::new();
    for (scale, name) in [
        (1_000_000_000u64, "billion"),
        (1_000_000u64, "million"),
        (1_000u64, "thousand"),
        (1u64, ""),
    ] {
        let part = remaining / scale;
        remaining %= scale;
        if part == 0 {
            continue;
        }
        words.push(english_group(part));
        if !name.is_empty() {
            words.push(name.to_string());
        }
    }
    words.join(" ")
}

fn english_number(raw: &str) -> String {
    let (sign, unsigned) = if let Some(rest) = raw.strip_prefix('-') {
        ("minus ", rest)
    } else if let Some(rest) = raw.strip_prefix('+') {
        ("plus ", rest)
    } else {
        ("", raw)
    };

    if RX_THOUSANDS_COMMA.is_match(unsigned).unwrap_or(false) {
        let cleaned: String = unsigned.chars().filter(|&c| c != ',').collect();
        return format!("{sign}{}", english_integer(&cleaned));
    }

    let parts: Vec<&str> = unsigned.split(['.', ',']).collect();
    if parts.len() == 1 {
        return format!("{sign}{}", english_integer(parts[0]));
    }
    let whole = parts[0];
    let frac = parts[1];
    if frac.is_empty() {
        return format!("{sign}{}", english_integer(whole));
    }
    format!(
        "{sign}{} point {}",
        english_integer(whole),
        digit_sequence(frac, &EN_DIGITS)
    )
}

fn roman_to_int_up_to_30(token: &str) -> Option<u32> {
    if token.is_empty() || !RX_ROMAN_1_30.is_match(token).unwrap_or(false) {
        return None;
    }
    let bytes = token.as_bytes();
    let mut total: u32 = 0;
    let mut i = 0;
    while i < bytes.len() {
        let ch = bytes[i];
        let next = bytes.get(i + 1).copied();
        if ch == b'I' && next == Some(b'X') {
            total += 9;
            i += 2;
        } else if ch == b'I' && next == Some(b'V') {
            total += 4;
            i += 2;
        } else if ch == b'X' {
            total += 10;
            i += 1;
        } else if ch == b'V' {
            total += 5;
            i += 1;
        } else if ch == b'I' {
            total += 1;
            i += 1;
        } else {
            return None;
        }
    }
    if (1..=30).contains(&total) {
        Some(total)
    } else {
        None
    }
}

fn expand_short_date(prefix: &str, day: &str, month: &str) -> String {
    let d: u32 = day.parse().unwrap_or(0);
    let m: u32 = month.parse().unwrap_or(0);
    let days = [31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
    let max_d = days.get(m.wrapping_sub(1) as usize).copied().unwrap_or(0);
    if m < 1 || m > 12 || d < 1 || d > max_d {
        return format!(
            "{prefix} {} trên {}",
            vietnamese_integer(day),
            vietnamese_integer(month)
        );
    }
    format!(
        "{prefix} {} tháng {}",
        vietnamese_integer(&d.to_string()),
        vietnamese_integer(&m.to_string())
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

fn split_zero_width<'a>(rx: &Regex, text: &'a str) -> Vec<&'a str> {
    let mut parts = Vec::new();
    let mut last = 0usize;
    for m_res in rx.find_iter(text) {
        let Ok(m) = m_res else { break };
        if m.start() > last {
            parts.push(&text[last..m.start()]);
        }
        last = m.end();
    }
    if last < text.len() {
        parts.push(&text[last..]);
    }
    parts
}

static RX_THOUSANDS_DOT: LazyLock<Regex> = LazyLock::new(|| re(r"^\d{1,3}(?:\.\d{3})+$"));
static RX_THOUSANDS_COMMA: LazyLock<Regex> = LazyLock::new(|| re(r"^\d{1,3}(?:,\d{3})+$"));
static RX_ROMAN_1_30: LazyLock<Regex> = LazyLock::new(|| re(r"^X{0,3}(?:IX|IV|V?I{0,3})$"));
static RX_VI_ROMAN_CONTEXT: LazyLock<Regex> = LazyLock::new(|| {
    re(r"(?i)(?<![\p{L}\p{N}])(thế kỷ|giai đoạn|lần thứ|chương|phần|khóa|thứ)\s+([IVX]{1,6})(?![\p{L}\p{N}])")
});
static RX_QUOTE_SPAN: LazyLock<Regex> = LazyLock::new(|| re(r#""[^"\n]+"|“[^”\n]+”"#));
static RX_SPLIT_QUOTE_SENT: LazyLock<Regex> = LazyLock::new(|| re(r"(?<=[.!?…])(?=\s+\S)"));
static RX_SPLIT_CLAUSE: LazyLock<Regex> = LazyLock::new(|| re(r"(?<=[.!?…;:,])(?=\s|$)"));
static RX_ASCII_WORDS: LazyLock<Regex> = LazyLock::new(|| re(r"[A-Za-z]+"));
static RX_ALNUM_CODE: LazyLock<Regex> = LazyLock::new(|| re(r"\b[A-Z]\d+\b"));
static RX_EN_TECH_UNIT: LazyLock<Regex> =
    LazyLock::new(|| re(r"\b(?:kHz|MHz|GHz|Hz|GB|MB|KB|TB|ms|USD)\b"));
static RX_SOUND_TAG: LazyLock<Regex> = LazyLock::new(|| re(r"\[[^\]\d]{1,30}\]"));
static RX_CPP: LazyLock<Regex> = LazyLock::new(|| re(r"\bC\+\+"));
static RX_CSHARP: LazyLock<Regex> = LazyLock::new(|| re(r"\bC#"));
static RX_FSHARP: LazyLock<Regex> = LazyLock::new(|| re(r"\bF#"));
static RX_DATE_ISO: LazyLock<Regex> =
    LazyLock::new(|| re(r"(?i)(?<![\p{L}\p{N}])(?:ngày\s+)?(\d{4})-(\d{2})-(\d{2})(?![\p{L}\p{N}])"));
static RX_DATE_DMY: LazyLock<Regex> =
    LazyLock::new(|| re(r"(?i)(?<![\p{L}\p{N}])(?:ngày\s+)?(\d{1,2})/(\d{1,2})/(\d{4})(?![\p{L}\p{N}])"));
static RX_DATE_DM_MASKED_Y: LazyLock<Regex> =
    LazyLock::new(|| re(r"(?i)(?<![\p{L}\p{N}])(?:ngày\s+)?(\d{1,2})/(\d{1,2})/(\d{2}[×x]{2})(?![\p{L}\p{N}])"));
static RX_DATE_DM_CTX: LazyLock<Regex> =
    LazyLock::new(|| re(r"(?i)(?<![\p{L}\p{N}])(ngày|mùng)\s+(\d{1,2})/(\d{1,2})(?![\p{L}\p{N}/])"));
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
        (re(r"(\d+(?:[.,]\d+)*)\s*ha(?![\p{L}\p{M}])"), " héc ta"),
        (re(r"(\d+(?:[.,]\d+)*)\s*mg(?![\p{L}\p{M}])"), " mi li gam"),
        (re(r"(\d+(?:[.,]\d+)*)\s*ml(?![\p{L}\p{M}])"), " mi li lít"),
        (re(r"(\d+(?:[.,]\d+)*)\s*g(?![\p{L}\p{M}])"), " gam"),
        (re(r"(\d+(?:[.,]\d+)*)\s*m(?![\p{L}\p{M}])"), " mét"),
        (re(r"(\d+(?:[.,]\d+)*)\s*l(?![\p{L}\p{M}])"), " lít"),
        (re(r"(\d+(?:[.,]\d+)*)\s*s(?![\p{L}\p{M}])"), " giây"),
        (re(r"(\d+(?:[.,]\d+)*)\s*%"), " phần trăm"),
    ]
});

static EN_UNIT_MAP: LazyLock<Vec<(Regex, &'static str)>> = LazyLock::new(|| {
    vec![
        (re(r"(?i)(\d+(?:[.,]\d+)*)\s*USD(?![\p{L}\p{M}])"), " dollars"),
        (re(r"\$\s*(\d+(?:[.,]\d+)*)"), " dollars"),
        (re(r"(\d+(?:[.,]\d+)*)\s*TB(?![\p{L}\p{M}])"), " terabytes"),
        (re(r"(\d+(?:[.,]\d+)*)\s*GB(?![\p{L}\p{M}])"), " gigabytes"),
        (re(r"(\d+(?:[.,]\d+)*)\s*MB(?![\p{L}\p{M}])"), " megabytes"),
        (re(r"(\d+(?:[.,]\d+)*)\s*KB(?![\p{L}\p{M}])"), " kilobytes"),
        (re(r"(?i)(\d+(?:[.,]\d+)*)\s*GHz(?![\p{L}\p{M}])"), " gigahertz"),
        (re(r"(?i)(\d+(?:[.,]\d+)*)\s*MHz(?![\p{L}\p{M}])"), " megahertz"),
        (re(r"(?i)(\d+(?:[.,]\d+)*)\s*kHz(?![\p{L}\p{M}])"), " kilohertz"),
        (re(r"(?i)(\d+(?:[.,]\d+)*)\s*Hz(?![\p{L}\p{M}])"), " hertz"),
        (re(r"(\d+(?:[.,]\d+)*)\s*ms(?![\p{L}\p{M}])"), " milliseconds"),
        (re(r"(\d+(?:[.,]\d+)*)\s*km(?![\p{L}\p{M}])"), " kilometers"),
        (re(r"(\d+(?:[.,]\d+)*)\s*cm(?![\p{L}\p{M}])"), " centimeters"),
        (re(r"(\d+(?:[.,]\d+)*)\s*mm(?![\p{L}\p{M}])"), " millimeters"),
        (re(r"(\d+(?:[.,]\d+)*)\s*kg(?![\p{L}\p{M}])"), " kilograms"),
        (re(r"(\d+(?:[.,]\d+)*)\s*mg(?![\p{L}\p{M}])"), " milligrams"),
        (re(r"(\d+(?:[.,]\d+)*)\s*ml(?![\p{L}\p{M}])"), " milliliters"),
        (re(r"(\d{1,3})\s*s(?![\p{L}\p{M}])"), " seconds"),
        (re(r"(\d+(?:[.,]\d+)*)\s*%"), " percent"),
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
static RX_SYMBOLS_SPACE: LazyLock<Regex> = LazyLock::new(|| re(r"[/\\@#~`*<>\[\]{}|^$·]|-_-"));
static RX_OUTER_SINGLE_QUOTE: LazyLock<Regex> =
    LazyLock::new(|| re(r"(?<![\p{L}\p{M}])'|'(?![\p{L}\p{M}])"));
static RX_WS: LazyLock<Regex> = LazyLock::new(|| re(r"\s+"));
static RX_SPACE_PUNCT: LazyLock<Regex> = LazyLock::new(|| re(r"\s+([.,!?;:…])"));

struct ClauseSegment<'a> {
    text: &'a str,
    is_quoted: bool,
}

fn split_speech_segments(input: &str) -> Vec<ClauseSegment<'_>> {
    let mut quote_parts: Vec<ClauseSegment<'_>> = Vec::new();
    let mut last = 0usize;
    for m_res in RX_QUOTE_SPAN.find_iter(input) {
        let Ok(m) = m_res else { break };
        if m.start() > last {
            quote_parts.push(ClauseSegment {
                text: &input[last..m.start()],
                is_quoted: false,
            });
        }
        quote_parts.push(ClauseSegment {
            text: m.as_str(),
            is_quoted: true,
        });
        last = m.end();
    }
    if last < input.len() {
        quote_parts.push(ClauseSegment {
            text: &input[last..],
            is_quoted: false,
        });
    }

    let mut out = Vec::new();
    for part in quote_parts {
        let rx = if part.is_quoted {
            &*RX_SPLIT_QUOTE_SENT
        } else {
            &*RX_SPLIT_CLAUSE
        };
        for piece in split_zero_width(rx, part.text) {
            if !piece.is_empty() {
                out.push(ClauseSegment {
                    text: piece,
                    is_quoted: part.is_quoted,
                });
            }
        }
    }
    out
}

fn is_dict_unaccented_vi(lower: &str, dictionary: &SeaDictionary) -> bool {
    if crate::phonemizer::is_extra_homograph(lower) {
        return false;
    }
    match dictionary.lookup(lower, false) {
        Ok(Some(res)) => {
            !res.is_english
                && !res.is_common
                && crate::phonemizer::is_valid_vi_syllable(lower)
        }
        _ => false,
    }
}

fn is_english_clause(
    segment: &ClauseSegment<'_>,
    sentence_has_vi_diacritics: bool,
    dictionary: Option<&SeaDictionary>,
) -> bool {
    let clean = segment.text.trim();
    if clean.is_empty() || has_vi_diacritic_letter(clean) {
        return false;
    }

    let words: Vec<&str> = RX_ASCII_WORDS
        .find_iter(clean)
        .filter_map(|m| m.ok().map(|mat| mat.as_str()))
        .collect();
    let has_digit = clean.chars().any(|c| c.is_ascii_digit());
    if words.is_empty() {
        return !sentence_has_vi_diacritics
            && has_digit
            && clean.contains('$');
    }

    let mut vi_unaccented_count = 0usize;
    let mut clear_en_count = 0usize;
    for w in &words {
        let lower = w.to_lowercase();
        if SHARED_UNIT_WORDS.contains(lower.as_str()) {
            continue;
        }
        if UNACCENTED_VI_COMMON.contains(lower.as_str())
            || dictionary.is_some_and(|d| is_dict_unaccented_vi(&lower, d))
        {
            vi_unaccented_count += 1;
        } else {
            clear_en_count += 1;
        }
    }

    if vi_unaccented_count + clear_en_count >= 2 {
        return clear_en_count > vi_unaccented_count;
    }

    let has_explicit_en_unit = clean.contains('$')
        || (!sentence_has_vi_diacritics && RX_EN_TECH_UNIT.is_match(clean).unwrap_or(false))
        || words
            .iter()
            .any(|w| CLEAR_EN_SHORT_WORDS.contains(w.to_lowercase().as_str()));

    if has_digit
        && (clear_en_count >= 1
            || RX_ALNUM_CODE.is_match(clean).unwrap_or(false)
            || has_explicit_en_unit)
        && (!sentence_has_vi_diacritics || segment.is_quoted)
    {
        return true;
    }

    false
}

fn normalize_vietnamese_clause(clause: &str) -> String {
    let mut spoken = clause.to_string();

    // 2. Dates
    spoken = replace_with(&RX_DATE_ISO, &spoken, |c| {
        expand_date(&c[3], &c[2], &c[1])
    });
    spoken = replace_with(&RX_DATE_DMY, &spoken, |c| {
        expand_date(&c[1], &c[2], &c[3])
    });
    spoken = replace_with(&RX_DATE_DM_MASKED_Y, &spoken, |c| {
        expand_short_date("ngày", &c[1], &c[2])
    });
    spoken = replace_with(&RX_DATE_DM_CTX, &spoken, |c| {
        expand_short_date(&c[1], &c[2], &c[3])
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
    spoken
        .replace('%', " phần trăm ")
        .replace('&', " và ")
        .replace('=', " bằng ")
        .replace('+', " cộng ")
        .replace('×', " nhân ")
        .replace('÷', " chia ")
}

fn normalize_english_clause(clause: &str) -> String {
    let mut spoken = clause.to_string();

    // Versions read with "point"
    spoken = replace_with(&RX_VER_MULTI, &spoken, |c| {
        c[1].split('.').collect::<Vec<_>>().join(" point ")
    });
    spoken = replace_with(&RX_VER_TWO, &spoken, |c| {
        format!("{}{} point {}", &c[1], &c[2], &c[3])
    });

    // Temperatures
    spoken = RX_TEMP_C.replace_all(&spoken, " degrees Celsius ").into_owned();
    spoken = RX_TEMP_F
        .replace_all(&spoken, " degrees Fahrenheit ")
        .into_owned();
    spoken = RX_DEG.replace_all(&spoken, " degrees ").into_owned();

    // Currencies & units
    for (rx, suffix) in EN_UNIT_MAP.iter() {
        spoken = replace_with(rx, &spoken, |c| format!("{}{}", &c[1], suffix));
    }

    // Ranges & fractions
    spoken = replace_with(&RX_RANGE, &spoken, |c| format!("{} to {}", &c[1], &c[2]));
    spoken = replace_with(&RX_FRAC, &spoken, |c| format!("{} over {}", &c[1], &c[2]));

    // Arithmetic
    spoken = replace_with(&RX_MINUS_SP, &spoken, |c| format!("{} minus ", &c[1]));
    spoken = RX_UNICODE_MINUS.replace_all(&spoken, "-").into_owned();
    spoken = replace_with(&RX_PLUS_NUM, &spoken, |c| format!("{} plus ", &c[1]));
    spoken = replace_with(&RX_MUL_NUM, &spoken, |c| format!("{} times ", &c[1]));
    spoken = replace_with(&RX_DIV_NUM, &spoken, |c| format!("{} divided by ", &c[1]));

    // Separate attached letters and digits ("R2" -> "R 2")
    spoken = replace_with(&RX_LETTER_DIGIT, &spoken, |c| {
        let p1 = c.get(1).map(|m| m.as_str()).unwrap_or("");
        let p2 = c.get(2).map(|m| m.as_str()).unwrap_or("");
        format!("{p1}{p2} ")
    });

    // Numbers
    spoken = replace_with(&RX_NUM_ALL, &spoken, |c| english_number(&c[0]));

    // Common symbols
    spoken
        .replace('%', " percent ")
        .replace('&', " and ")
        .replace('=', " equals ")
        .replace('+', " plus ")
        .replace('×', " times ")
        .replace('÷', " divided by ")
}

/// Normalize raw Vietnamese / bilingual Vietnamese–English text into clean spoken form.
pub fn normalize_text(text: &str) -> Result<String> {
    normalize_text_inner(text, None)
}

/// Normalize text with `SeaDictionary`-assisted unaccented Vietnamese detection.
pub fn normalize_text_with_dict(text: &str, dictionary: &SeaDictionary) -> Result<String> {
    normalize_text_inner(text, Some(dictionary))
}

/// Normalize text guided by an optional `VPRT v1` [`MicroRouter`].
///
/// When `router` is `None`, falls back identically to [`normalize_text_with_dict`].
/// When the input has zero candidate spans (`is_fast_path()`), zero neural compute runs.
pub fn normalize_text_with_router(
    text: &str,
    dictionary: &SeaDictionary,
    router: Option<&MicroRouter>,
) -> Result<(String, Option<RouteResult>)> {
    let Some(r) = router else {
        return Ok((normalize_text_with_dict(text, dictionary)?, None));
    };
    if text.trim().is_empty() {
        return Ok((".".to_string(), None));
    }
    if text.encode_utf16().count() > MAX_TEXT_CHARACTERS {
        return Err(PhonemizerError::InvalidInput(format!(
            "Input exceeds {MAX_TEXT_CHARACTERS} characters."
        )));
    }
    let nfc: String = text.nfc().collect();
    let stripped = RX_SOUND_TAG.replace_all(&nfc, " ").trim().to_string();
    if stripped.is_empty() {
        return Ok((".".to_string(), None));
    }
    let route = r.route_sentence(&stripped, Some(dictionary));
    if route.is_fast_path() {
        let out = normalize_text_inner(&stripped, Some(dictionary))?;
        return Ok((out, Some(route)));
    }
    let out = normalize_with_route_result(&stripped, dictionary, &route)?;
    Ok((out, Some(route)))
}

fn expand_unit_vi(num: &str, unit: &str) -> String {
    let n = vietnamese_number(num);
    let label = match unit {
        "đ" => "đồng",
        "%" => "phần trăm",
        "TB" => "tê ra bai",
        "GB" | "gb" => "ghi ga bai",
        "MB" | "mb" => "mê ga bai",
        "KB" | "kb" => "ki lô bai",
        "PB" => "pê ta bai",
        "tb" => "tê ra bai",
        "GHz" => "ghi ga héc",
        "MHz" => "mê ga héc",
        "kHz" => "ki lô héc",
        "Hz" => "héc",
        "Mbps" => "mê ga bít trên giây",
        "Gbps" => "ghi ga bít trên giây",
        "kbps" => "ki lô bít trên giây",
        "ms" => "mi li giây",
        "ns" => "na nô giây",
        "us" | "μs" => "mi crô giây",
        "km/h" => "ki lô mét trên giờ",
        "m/s" => "mét trên giây",
        "km²" => "ki lô mét vuông",
        "m²" => "mét vuông",
        "cm²" => "xen ti mét vuông",
        "km" => "ki lô mét",
        "cm" => "xen ti mét",
        "mm" => "mi li mét",
        "nm" => "na nô mét",
        "kg" => "ki lô gam",
        "mg" => "mi li gam",
        "ml" | "mL" => "mi li lít",
        "dB" => "đề xi ben",
        "kW" => "ki lô oát",
        "MW" => "mê ga oát",
        "mA" => "mi li am pe",
        "mV" => "mi li vôn",
        "°C" => "độ xê",
        "°F" => "độ ép",
        "px" => "píc xeo",
        "fps" => "khung hình trên giây",
        "m" => "mét",
        "g" => "gam",
        "l" | "L" => "lít",
        "s" => "giây",
        "h" => "giờ",
        "V" => "vôn",
        "W" => "oát",
        "A" => "am pe",
        other => other,
    };
    format!("{n} {label}")
}

fn expand_unit_en(num: &str, unit: &str) -> String {
    let n = english_number(num);
    let label = match unit {
        "đ" => "dong",
        "%" => "percent",
        "TB" | "tb" => "terabytes",
        "GB" | "gb" => "gigabytes",
        "MB" | "mb" => "megabytes",
        "KB" | "kb" => "kilobytes",
        "PB" => "petabytes",
        "GHz" => "gigahertz",
        "MHz" => "megahertz",
        "kHz" => "kilohertz",
        "Hz" => "hertz",
        "Mbps" => "megabits per second",
        "Gbps" => "gigabits per second",
        "kbps" => "kilobits per second",
        "ms" => "milliseconds",
        "ns" => "nanoseconds",
        "us" | "μs" => "microseconds",
        "km/h" => "kilometers per hour",
        "m/s" => "meters per second",
        "km²" => "square kilometers",
        "m²" => "square meters",
        "cm²" => "square centimeters",
        "km" => "kilometers",
        "cm" => "centimeters",
        "mm" => "millimeters",
        "nm" => "nanometers",
        "kg" => "kilograms",
        "mg" => "milligrams",
        "ml" | "mL" => "milliliters",
        "dB" => "decibels",
        "kW" => "kilowatts",
        "MW" => "megawatts",
        "mA" => "milliamps",
        "mV" => "millivolts",
        "°C" => "degrees Celsius",
        "°F" => "degrees Fahrenheit",
        "px" => "pixels",
        "fps" => "frames per second",
        "m" => "meters",
        "g" => "grams",
        "l" | "L" => "liters",
        "s" => "seconds",
        "h" => "hours",
        "V" => "volts",
        "W" => "watts",
        "A" => "amps",
        other => other,
    };
    format!("{n} {label}")
}

fn expand_currency_span(surf: &str, english: bool) -> Option<String> {
    let mut chars = surf.chars();
    let sym = chars.next()?;
    if !matches!(sym, '$' | '€' | '£' | '¥' | '₫') {
        return None;
    }
    let num = chars.as_str().trim();
    let (n, unit) = if english {
        let u = match sym {
            '$' => "dollars",
            '€' => "euros",
            '£' => "pounds",
            '¥' => "yen",
            '₫' => "dong",
            _ => "",
        };
        (english_number(num), u)
    } else {
        let u = match sym {
            '$' => "đô la",
            '€' => "ơ rô",
            '£' => "bảng anh",
            '¥' => "yên",
            '₫' => "đồng",
            _ => "",
        };
        (vietnamese_number(num), u)
    };
    Some(format!("{n} {unit}"))
}

fn prev_word_lower(text: &str, byte_pos: usize) -> Option<String> {
    let before = text[..byte_pos].trim_end();
    before
        .split(|c: char| c.is_whitespace() || matches!(c, ',' | ';' | ':' | '(' | '"' | '“'))
        .next_back()
        .map(|s| s.to_lowercase())
}

fn expand_routed_head_b(
    text: &str,
    start: usize,
    surf: &str,
    label: RouteLabel,
) -> Option<String> {
    match label {
        RouteLabel::RomanVi => {
            roman_to_int_up_to_30(surf).map(|v| vietnamese_integer(&v.to_string()))
        }
        RouteLabel::DateVi => {
            let (d, m) = surf.split_once('/')?;
            let prev = prev_word_lower(text, start);
            let has_ctx = matches!(
                prev.as_deref(),
                Some("ngày") | Some("mùng") | Some("hôm")
            );
            let body = format!(
                "{} tháng {}",
                vietnamese_integer(d.trim()),
                vietnamese_integer(m.trim())
            );
            if has_ctx {
                Some(body)
            } else {
                Some(format!("ngày {body}"))
            }
        }
        RouteLabel::FractionVi => {
            let (a, b) = surf.split_once('/')?;
            Some(format!(
                "{} phần {}",
                vietnamese_integer(a.trim()),
                vietnamese_integer(b.trim())
            ))
        }
        RouteLabel::ScoreVi => {
            if let Some((a, b)) = surf.split_once('/') {
                Some(format!(
                    "{} trên {}",
                    vietnamese_integer(a.trim()),
                    vietnamese_integer(b.trim())
                ))
            } else if let Some((a, b)) = surf.split_once(['-', '–']) {
                Some(format!(
                    "{} {}",
                    vietnamese_integer(a.trim()),
                    vietnamese_integer(b.trim())
                ))
            } else {
                None
            }
        }
        RouteLabel::RangeVi => {
            let (a, b) = surf.split_once(['-', '–'])?;
            Some(format!(
                "{} đến {}",
                vietnamese_integer(a.trim()),
                vietnamese_integer(b.trim())
            ))
        }
        RouteLabel::DecimalVi => Some(vietnamese_number(surf)),
        RouteLabel::ThousandVi => {
            let cleaned: String = surf.chars().filter(|&c| c != '.' && c != ',').collect();
            Some(vietnamese_integer(&cleaned))
        }
        RouteLabel::VersionVi => {
            let parts: Vec<String> = surf
                .split(['.', ','])
                .map(|p| vietnamese_integer(p.trim()))
                .collect();
            Some(parts.join(" chấm "))
        }
        RouteLabel::VersionEn => {
            let parts: Vec<String> = surf
                .split(['.', ','])
                .map(|p| english_integer(p.trim()))
                .collect();
            Some(parts.join(" point "))
        }
        RouteLabel::NumVi => {
            if let Some((a, b)) = surf.split_once(['-', '–']) {
                Some(format!(
                    "{} đến {}",
                    vietnamese_integer(a.trim()),
                    vietnamese_integer(b.trim())
                ))
            } else {
                Some(vietnamese_number(surf))
            }
        }
        RouteLabel::NumEn => {
            if let Some((a, b)) = surf.split_once('/') {
                Some(format!(
                    "{} over {}",
                    english_integer(a.trim()),
                    english_integer(b.trim())
                ))
            } else if let Some((a, b)) = surf.split_once(['-', '–']) {
                Some(format!(
                    "{} to {}",
                    english_integer(a.trim()),
                    english_integer(b.trim())
                ))
            } else {
                Some(english_number(surf))
            }
        }
        RouteLabel::UnitVi => {
            if let Some(c) = expand_currency_span(surf, false) {
                return Some(c);
            }
            let (num, unit) = crate::router::split_num_unit_span(surf)?;
            Some(expand_unit_vi(&num, &unit))
        }
        RouteLabel::UnitEn => {
            if let Some(c) = expand_currency_span(surf, true) {
                return Some(c);
            }
            let (num, unit) = crate::router::split_num_unit_span(surf)?;
            Some(expand_unit_en(&num, &unit))
        }
        RouteLabel::NotUnitVi => {
            if let Some((num, unit)) = crate::router::split_num_unit_span(surf) {
                Some(format!("{} {unit}", vietnamese_number(&num)))
            } else {
                Some(vietnamese_number(surf))
            }
        }
        _ => None,
    }
}

pub(crate) fn normalize_with_route_result(
    stripped_nfc: &str,
    dictionary: &SeaDictionary,
    route: &RouteResult,
) -> Result<String> {
    // Collect deterministic ranges that normalize.rs owns natively (ISO dates, 24h times,
    // masked-year dates) so Head B router expansions do not split them apart.
    let mut protected_ranges: Vec<(usize, usize)> = Vec::new();
    for rx_p in [&*RX_DATE_ISO, &*RX_DATE_DM_MASKED_Y, &*RX_TIME_24H] {
        for m_res in rx_p.find_iter(stripped_nfc) {
            if let Ok(m) = m_res {
                protected_ranges.push((m.start(), m.end()));
            }
        }
    }

    let mut spoken = String::with_capacity(stripped_nfc.len() + 64);
    let mut cursor = 0usize;
    for dec in &route.decisions {
        if dec.start < cursor || dec.end > stripped_nfc.len() {
            continue;
        }
        // Skip Head B spans inside ISO dates, masked-year dates, or 24h times
        if dec.head == 'B'
            && protected_ranges
                .iter()
                .any(|&(ps, pe)| dec.start >= ps && dec.end <= pe)
        {
            continue;
        }
        // Skip plain/unit numbers preceded by unary minus (e.g. "-18°C") so negative sign expands properly
        if dec.head == 'B' {
            let before = &stripped_nfc[..dec.start];
            if before.ends_with('-') || before.ends_with('−') {
                let prev2 = before[..before.len() - before.chars().next_back().unwrap().len_utf8()]
                    .chars()
                    .next_back();
                if prev2.is_none_or(|c| c.is_whitespace() || matches!(c, '(' | '[' | ':' | ',' | '"'))
                {
                    continue;
                }
            }
            // Skip plain numbers directly followed by deterministic unit suffixes not in KNOWN_UNITS
            // (e.g. "120k", "30 USD", "750.000 VND", "20 ha")
            let after = &stripped_nfc[dec.end..];
            if matches!(dec.cand_type, crate::router::CandidateType::PlainNum | crate::router::CandidateType::DotNum) {
                let after_trim = after.trim_start();
                let is_det_suffix = after.starts_with('k')
                    && after
                        .chars()
                        .nth(1)
                        .is_none_or(|c| !c.is_alphanumeric())
                    || after_trim.starts_with("USD")
                    || after_trim.starts_with("usd")
                    || after_trim.starts_with("VND")
                    || after_trim.starts_with("vnd")
                    || after_trim.starts_with("VNĐ")
                    || after_trim.starts_with("vnđ");
                if is_det_suffix {
                    continue;
                }
            }
        }
        let replacement = if dec.head == 'B' || dec.label == RouteLabel::RomanVi {
            expand_routed_head_b(stripped_nfc, dec.start, &dec.text, dec.label)
        } else {
            None
        };
        if let Some(rep) = replacement {
            spoken.push_str(&stripped_nfc[cursor..dec.start]);
            if let Some(prev_ch) = spoken.chars().next_back() {
                if prev_ch.is_alphanumeric() {
                    spoken.push(' ');
                }
            }
            spoken.push_str(&rep);
            if let Some(next_ch) = stripped_nfc[dec.end..].chars().next() {
                if next_ch.is_alphanumeric() {
                    spoken.push(' ');
                }
            }
            cursor = dec.end;
        }
    }
    spoken.push_str(&stripped_nfc[cursor..]);

    // Finish remaining deterministic normalization (C++/C#, 3-part dates, times,
    // quotes, ellipsis, symbols, whitespace) without re-running RX_VI_ROMAN_CONTEXT.
    spoken = RX_CPP.replace_all(&spoken, "C plus plus").into_owned();
    spoken = RX_CSHARP.replace_all(&spoken, "C sharp").into_owned();
    spoken = RX_FSHARP.replace_all(&spoken, "F sharp").into_owned();

    let sentence_has_vi_diacritics = has_vi_diacritic_letter(&spoken);
    let mut merged = String::with_capacity(spoken.len());
    for seg in split_speech_segments(&spoken) {
        if is_english_clause(&seg, sentence_has_vi_diacritics, Some(dictionary)) {
            merged.push_str(&normalize_english_clause(seg.text));
        } else {
            merged.push_str(&normalize_vietnamese_clause(seg.text));
        }
    }
    spoken = merged;

    spoken = spoken.replace("...", "…").replace('–', " ");
    spoken = RX_SYMBOLS_SPACE.replace_all(&spoken, " ").into_owned();
    spoken = RX_OUTER_SINGLE_QUOTE.replace_all(&spoken, "").into_owned();
    spoken = RX_WS.replace_all(&spoken, " ").into_owned();
    spoken = RX_SPACE_PUNCT.replace_all(&spoken, "$1").trim().to_string();

    if spoken.is_empty() {
        Ok(".".to_string())
    } else {
        Ok(spoken)
    }
}

fn normalize_text_inner(text: &str, dictionary: Option<&SeaDictionary>) -> Result<String> {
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

    // 1. Programming language symbols & Vietnamese contextual Roman numerals (I..XXX)
    spoken = RX_CPP.replace_all(&spoken, "C plus plus").into_owned();
    spoken = RX_CSHARP.replace_all(&spoken, "C sharp").into_owned();
    spoken = RX_FSHARP.replace_all(&spoken, "F sharp").into_owned();
    spoken = replace_with(&RX_VI_ROMAN_CONTEXT, &spoken, |c| {
        let prefix = &c[1];
        let roman = &c[2];
        if !roman.bytes().all(|b| matches!(b, b'I' | b'V' | b'X')) {
            return c[0].to_string();
        }
        match roman_to_int_up_to_30(roman) {
            Some(val) => format!("{prefix} {val}"),
            None => c[0].to_string(),
        }
    });

    // 2. Language-aware clause expansion (preserve quotes intact across commas)
    let sentence_has_vi_diacritics = has_vi_diacritic_letter(&spoken);
    let mut merged = String::with_capacity(spoken.len());
    for seg in split_speech_segments(&spoken) {
        if is_english_clause(&seg, sentence_has_vi_diacritics, dictionary) {
            merged.push_str(&normalize_english_clause(seg.text));
        } else {
            merged.push_str(&normalize_vietnamese_clause(seg.text));
        }
    }
    spoken = merged;

    // 3. Shared symbol cleanup & whitespace normalization
    spoken = spoken.replace("...", "…").replace('–', " ");
    spoken = RX_SYMBOLS_SPACE.replace_all(&spoken, " ").into_owned();
    spoken = RX_OUTER_SINGLE_QUOTE.replace_all(&spoken, "").into_owned();
    spoken = RX_WS.replace_all(&spoken, " ").into_owned();
    spoken = RX_SPACE_PUNCT.replace_all(&spoken, "$1").trim().to_string();

    if spoken.is_empty() {
        Ok(".".to_string())
    } else {
        Ok(spoken)
    }
}

#[cfg(test)]
mod tests {
    use super::normalize_text;

    #[test]
    fn vietnamese_short_dates_and_masked_years() {
        assert_eq!(
            normalize_text("Ngày 20/8, thứ Tư.").unwrap(),
            "Ngày hai mươi tháng tám, thứ Tư."
        );
        assert_eq!(
            normalize_text("Quốc khánh mùng 1/10.").unwrap(),
            "Quốc khánh mùng một tháng mười."
        );
        assert_eq!(
            normalize_text("Ngày kiểm nghiệm: 17/7/20××.").unwrap(),
            "Ngày kiểm nghiệm: ngày mười bảy tháng bảy."
        );
    }

    #[test]
    fn vietnamese_units_and_english_clauses() {
        assert_eq!(
            normalize_text("Uống 5 ml dung dịch, nặng 110 g, dài 200 m, rộng 2,8 ha. Xe 10 km.").unwrap(),
            "Uống năm mi li lít dung dịch, nặng một trăm mười gam, dài hai trăm mét, rộng hai phẩy tám héc ta. Xe mười ki lô mét."
        );
        assert_eq!(
            normalize_text("She said: \"Add 5 ml and 10 mg in 20 seconds.\"").unwrap(),
            "She said: \"Add five milliliters and ten milligrams in twenty seconds.\""
        );
    }

    #[test]
    fn single_quotes_and_book_symbols_hygiene() {
        assert_eq!(
            normalize_text("Chữ 'tương đồng' · và \"I've got it\" -_-.").unwrap(),
            "Chữ tương đồng và \"I've got it\"."
        );
    }

    #[test]
    fn routed_head_b_all_13_labels_and_roman_vi() {
        use super::{expand_routed_head_b, RouteLabel};
        let s_le = "lễ 10/10";
        let s_ngay = "ngày 10/10";
        assert_eq!(expand_routed_head_b(s_le, s_le.find("10/10").unwrap(), "10/10", RouteLabel::DateVi).unwrap(), "ngày mười tháng mười");
        assert_eq!(expand_routed_head_b(s_ngay, s_ngay.find("10/10").unwrap(), "10/10", RouteLabel::DateVi).unwrap(), "mười tháng mười");
        assert_eq!(expand_routed_head_b("chiếm 3/4", 0, "3/4", RouteLabel::FractionVi).unwrap(), "ba phần bốn");
        assert_eq!(expand_routed_head_b("điểm 9/10", 0, "9/10", RouteLabel::ScoreVi).unwrap(), "chín trên mười");
        assert_eq!(expand_routed_head_b("tỷ số 3-2", 0, "3-2", RouteLabel::ScoreVi).unwrap(), "ba hai");
        assert_eq!(expand_routed_head_b("từ 3-5 ngày", 0, "3-5", RouteLabel::RangeVi).unwrap(), "ba đến năm");
        assert_eq!(expand_routed_head_b("dài 3,5 mét", 0, "3,5", RouteLabel::DecimalVi).unwrap(), "ba phẩy năm");
        assert_eq!(expand_routed_head_b("giá 1.000", 0, "1.000", RouteLabel::ThousandVi).unwrap(), "một nghìn");
        assert_eq!(expand_routed_head_b("bản 2.1.3", 0, "2.1.3", RouteLabel::VersionVi).unwrap(), "hai chấm một chấm ba");
        assert_eq!(expand_routed_head_b("version 2.1", 0, "2.1", RouteLabel::VersionEn).unwrap(), "two point one");
        assert_eq!(expand_routed_head_b("năm 1984", 0, "1984", RouteLabel::NumVi).unwrap(), "một nghìn chín trăm tám mươi bốn");
        assert_eq!(expand_routed_head_b("in 2024", 0, "2024", RouteLabel::NumEn).unwrap(), "two thousand twenty four");
        assert_eq!(expand_routed_head_b("24 kHz", 0, "24 kHz", RouteLabel::UnitVi).unwrap(), "hai mươi bốn ki lô héc");
        assert_eq!(expand_routed_head_b("24 kHz", 0, "24 kHz", RouteLabel::UnitEn).unwrap(), "twenty four kilohertz");
        assert_eq!(expand_routed_head_b("bài 60 l", 0, "60 l", RouteLabel::NotUnitVi).unwrap(), "sáu mươi l");
        assert_eq!(expand_routed_head_b("chương IV", 0, "IV", RouteLabel::RomanVi).unwrap(), "bốn");
    }
}
