/**
 * ViPocket-TTS Bilingual Vietnamese–English Speech Text Normalizer (Apache-2.0).
 *
 * Adapted from loanhviet/Kokoro-Vietnamese-Lite normalize-text.ts (Apache-2.0) and
 * extended for mobile app Vietnamese–English text: currencies (VND, đ, k, USD, $),
 * tech/measurement units (GB, MB, KB, TB, ms, kHz, GHz, km, kg, %), versions, dates,
 * times, numbers, ranges, language-aware English clause expansion, and Vietnamese Roman numerals.
 *
 * Zero dependencies — runs natively on Node 22+ and ports 1:1 to Kotlin / Swift / Dart / Rust.
 */

export const NORMALIZER_REVISION = 'vipocket-normalizer-v2';

const MAX_TEXT_CHARACTERS = 10_000;
const DIGITS = ['không', 'một', 'hai', 'ba', 'bốn', 'năm', 'sáu', 'bảy', 'tám', 'chín'] as const;
const EN_DIGITS = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine'] as const;
const EN_UNDER_20 = [
  'zero',
  'one',
  'two',
  'three',
  'four',
  'five',
  'six',
  'seven',
  'eight',
  'nine',
  'ten',
  'eleven',
  'twelve',
  'thirteen',
  'fourteen',
  'fifteen',
  'sixteen',
  'seventeen',
  'eighteen',
  'nineteen',
] as const;
const EN_TENS = [
  '',
  '',
  'twenty',
  'thirty',
  'forty',
  'fifty',
  'sixty',
  'seventy',
  'eighty',
  'ninety',
] as const;

const VI_DIACRITIC_CHAR =
  /[àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ]/iu;

const UNACCENTED_VI_COMMON: ReadonlySet<string> = new Set([
  'va',
  'la',
  'co',
  'khong',
  'cho',
  'cua',
  'trong',
  'ngoai',
  'tren',
  'duoi',
  'sau',
  'truoc',
  'den',
  'tu',
  'sang',
  'ra',
  'vao',
  'len',
  'xuong',
  'di',
  've',
  'o',
  'tai',
  'bang',
  'voi',
  'nhu',
  'ma',
  'nhung',
  'hay',
  'hoac',
  'vi',
  'de',
  'khi',
  'neu',
  'thi',
  'da',
  'dang',
  'se',
  'van',
  'chi',
  'cung',
  'rat',
  'qua',
  'nhieu',
  'it',
  'hon',
  'nhat',
  'tot',
  'xau',
  'moi',
  'cu',
  'lon',
  'nho',
  'cao',
  'thap',
  'nhanh',
  'cham',
  'ngay',
  'thang',
  'nam',
  'gio',
  'phut',
  'giay',
  'lan',
  'thu',
  'buoc',
  'phan',
  'chuong',
  'trang',
  'bai',
  'con',
  'cai',
  'nguoi',
  'em',
  'anh',
  'chi',
  'toi',
  'ban',
  'minh',
  'chung',
  'ta',
  'ho',
  'no',
  'day',
  'nay',
  'kia',
  'do',
  'xong',
  'het',
  'duoc',
  'bi',
  'biet',
  'hieu',
  'noi',
  'lam',
  'dung',
  'chay',
  'doc',
  'viet',
  'mua',
  'gia',
  'tien',
  'trieu',
  'nghin',
  'tram',
  'ty',
  'dong',
  'giam',
  'nua',
  'thoi',
  'nhe',
  'nha',
  'xin',
  'chao',
  'cac',
  'hen',
  'gap',
  'lai',
]);

const SHARED_UNIT_WORDS: ReadonlySet<string> = new Set([
  'vnd',
  'tb',
  'gb',
  'mb',
  'kb',
  'ghz',
  'mhz',
  'khz',
  'hz',
  'ms',
  'km',
  'cm',
  'mm',
  'kg',
  'c',
  'f',
]);

const CLEAR_EN_SHORT_WORDS: ReadonlySet<string> = new Set([
  'usd',
  'sec',
  'secs',
  'second',
  'seconds',
  'minute',
  'minutes',
  'hour',
  'hours',
  'day',
  'days',
  'step',
  'part',
  'chapter',
  'version',
  'level',
  'page',
  'model',
]);

const ALPHANUMERIC_CODE_TOKEN = /\b[A-Z]\d+\b/u;
const EN_TECH_UNIT_TOKEN = /\b(?:kHz|MHz|GHz|Hz|GB|MB|KB|TB|ms|USD)\b/u;

function digitSequence(value: string, table: readonly string[] = DIGITS): string {
  return Array.from(value, (digit) => table[Number(digit)] ?? '').join(' ');
}

function group(value: number, full: boolean): string {
  const hundreds = Math.floor(value / 100);
  const tens = Math.floor((value % 100) / 10);
  const ones = value % 10;
  const words: string[] = [];
  if (hundreds > 0 || full) words.push(DIGITS[hundreds] ?? '', 'trăm');
  if (tens > 1) words.push(DIGITS[tens] ?? '', 'mươi');
  else if (tens === 1) words.push('mười');
  else if (ones > 0 && (hundreds > 0 || full)) words.push('lẻ');
  if (ones > 0) {
    words.push(
      ones === 1 && tens > 1 ? 'mốt' : ones === 5 && tens > 0 ? 'lăm' : (DIGITS[ones] ?? ''),
    );
  }
  return words.join(' ');
}

export function vietnameseInteger(value: string): string {
  if (value.length > 12) return digitSequence(value, DIGITS);
  if (value.length > 1 && value.startsWith('0')) return digitSequence(value, DIGITS);
  let remaining = Number(value);
  if (remaining === 0) return DIGITS[0];
  const words: string[] = [];
  for (const [scale, name] of [
    [1_000_000_000, 'tỷ'],
    [1_000_000, 'triệu'],
    [1_000, 'nghìn'],
    [1, ''],
  ] as const) {
    const part = Math.floor(remaining / scale);
    remaining %= scale;
    if (part === 0) continue;
    words.push(group(part, words.length > 0 && part < 100));
    if (name !== '') words.push(name);
  }
  return words.join(' ');
}

function vietnameseNumber(raw: string): string {
  const sign = raw.startsWith('-') ? 'âm ' : raw.startsWith('+') ? 'dương ' : '';
  const unsigned = raw.replace(/^[+-]/u, '');
  // Thousands grouping: 150.000 or 1,250,000 -> 150000 / 1250000
  if (/^\d{1,3}(?:\.\d{3})+$/u.test(unsigned) || /^\d{1,3}(?:,\d{3})+$/u.test(unsigned)) {
    return sign + vietnameseInteger(unsigned.replace(/[.,]/gu, ''));
  }
  const parts = unsigned.split(/[.,]/u);
  if (parts.length === 1) {
    return sign + vietnameseInteger(parts[0] ?? '0');
  }
  const whole = parts[0] ?? '0';
  const frac = parts[1] ?? '';
  if (!frac) return sign + vietnameseInteger(whole);
  return `${sign}${vietnameseInteger(whole)} phẩy ${digitSequence(frac, DIGITS)}`;
}

function englishGroup(value: number): string {
  const words: string[] = [];
  const hundreds = Math.floor(value / 100);
  const rem = value % 100;
  if (hundreds > 0) {
    words.push(EN_UNDER_20[hundreds] ?? '', 'hundred');
  }
  if (rem > 0) {
    if (rem < 20) {
      words.push(EN_UNDER_20[rem] ?? '');
    } else {
      const tens = Math.floor(rem / 10);
      const ones = rem % 10;
      words.push(EN_TENS[tens] ?? '');
      if (ones > 0) words.push(EN_UNDER_20[ones] ?? '');
    }
  }
  return words.join(' ');
}

export function englishInteger(value: string): string {
  if (value.length > 12) return digitSequence(value, EN_DIGITS);
  if (value.length > 1 && value.startsWith('0')) return digitSequence(value, EN_DIGITS);
  let remaining = Number(value);
  if (remaining === 0) return EN_DIGITS[0];
  const words: string[] = [];
  for (const [scale, name] of [
    [1_000_000_000, 'billion'],
    [1_000_000, 'million'],
    [1_000, 'thousand'],
    [1, ''],
  ] as const) {
    const part = Math.floor(remaining / scale);
    remaining %= scale;
    if (part === 0) continue;
    words.push(englishGroup(part));
    if (name !== '') words.push(name);
  }
  return words.join(' ');
}

function englishNumber(raw: string): string {
  const sign = raw.startsWith('-') ? 'minus ' : raw.startsWith('+') ? 'plus ' : '';
  const unsigned = raw.replace(/^[+-]/u, '');
  if (/^\d{1,3}(?:,\d{3})+$/u.test(unsigned)) {
    return sign + englishInteger(unsigned.replace(/,/gu, ''));
  }
  const parts = unsigned.split(/[.,]/u);
  if (parts.length === 1) {
    return sign + englishInteger(parts[0] ?? '0');
  }
  const whole = parts[0] ?? '0';
  const frac = parts[1] ?? '';
  if (!frac) return sign + englishInteger(whole);
  return `${sign}${englishInteger(whole)} point ${digitSequence(frac, EN_DIGITS)}`;
}

function romanToIntUpTo30(token: string): number | null {
  if (!token || !/^(X{0,3})(IX|IV|V?I{0,3})$/u.test(token)) return null;
  let total = 0;
  let i = 0;
  while (i < token.length) {
    const ch = token[i]!;
    const next = token[i + 1];
    if (ch === 'I' && next === 'X') {
      total += 9;
      i += 2;
    } else if (ch === 'I' && next === 'V') {
      total += 4;
      i += 2;
    } else if (ch === 'X') {
      total += 10;
      i += 1;
    } else if (ch === 'V') {
      total += 5;
      i += 1;
    } else if (ch === 'I') {
      total += 1;
      i += 1;
    } else {
      return null;
    }
  }
  return total >= 1 && total <= 30 ? total : null;
}

const VI_ROMAN_CONTEXT =
  /(?<![\p{L}\p{N}])(thế kỷ|giai đoạn|lần thứ|chương|phần|khóa|thứ)\s+([IVX]{1,6})(?![\p{L}\p{N}])/giu;

function expandDate(day: string, month: string, year: string): string {
  const d = Number(day);
  const m = Number(month);
  const y = Number(year);
  const leap = y % 4 === 0 && (y % 100 !== 0 || y % 400 === 0);
  const days = [31, leap ? 29 : 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
  if (y < 1 || m < 1 || m > 12 || d < 1 || d > (days[m - 1] ?? 0)) {
    return `${vietnameseInteger(day)} trên ${vietnameseInteger(month)} trên ${vietnameseInteger(year)}`;
  }
  return `ngày ${vietnameseInteger(String(d))} tháng ${vietnameseInteger(String(m))} năm ${vietnameseInteger(String(y))}`;
}

const SOUND_TAG = /\[[^\]\d]{1,30}\]/gu;

// Product/software version numbers: Python 3.12, iOS 18.2, v3.2, phiên bản 2.5
const VERSION_TWO_PART =
  /(?<=(?:(?<![\p{L}\p{M}\d])[A-Za-z0-9+#]*[A-Z][A-Za-z0-9+#]*|phiên bản|version|bản|(?<![\p{L}\p{M}])v)[\s-]?)(\d+)\.(\d{1,3})(?!\d|[.,]\d)/gu;

// Units spoken after numbers (order longest-first to avoid partial matches)
const UNIT_MAP: ReadonlyArray<readonly [RegExp, string]> = [
  [/(\d+(?:[.,]\d+)*)\s*(?:VNĐ|VND|vnđ|vnd)(?![\p{L}\p{M}])/gu, '$1 đồng'],
  [/(\d+(?:[.,]\d+)*)\s*đ(?![\p{L}\p{M}])/gu, '$1 đồng'],
  [/(\d+(?:[.,]\d+)*)\s*USD(?![\p{L}\p{M}])/giu, '$1 đô la mỹ'],
  [/\$\s*(\d+(?:[.,]\d+)*)/gu, '$1 đô la'],
  [/(\d+(?:[.,]\d+)*)k(?![\p{L}\p{M}])/gu, '$1 nghìn'],
  [/(\d+(?:[.,]\d+)*)\s*TB(?![\p{L}\p{M}])/gu, '$1 tê ra bai'],
  [/(\d+(?:[.,]\d+)*)\s*GB(?![\p{L}\p{M}])/gu, '$1 ghi ga bai'],
  [/(\d+(?:[.,]\d+)*)\s*MB(?![\p{L}\p{M}])/gu, '$1 mê ga bai'],
  [/(\d+(?:[.,]\d+)*)\s*KB(?![\p{L}\p{M}])/gu, '$1 ki lô bai'],
  [/(\d+(?:[.,]\d+)*)\s*GHz(?![\p{L}\p{M}])/giu, '$1 ghi ga héc'],
  [/(\d+(?:[.,]\d+)*)\s*MHz(?![\p{L}\p{M}])/giu, '$1 mê ga héc'],
  [/(\d+(?:[.,]\d+)*)\s*kHz(?![\p{L}\p{M}])/giu, '$1 ki lô héc'],
  [/(\d+(?:[.,]\d+)*)\s*Hz(?![\p{L}\p{M}])/giu, '$1 héc'],
  [/(\d+(?:[.,]\d+)*)\s*ms(?![\p{L}\p{M}])/gu, '$1 mi li giây'],
  [/(\d+(?:[.,]\d+)*)\s*km(?![\p{L}\p{M}])/gu, '$1 ki lô mét'],
  [/(\d+(?:[.,]\d+)*)\s*cm(?![\p{L}\p{M}])/gu, '$1 xen ti mét'],
  [/(\d+(?:[.,]\d+)*)\s*mm(?![\p{L}\p{M}])/gu, '$1 mi li mét'],
  [/(\d+(?:[.,]\d+)*)\s*kg(?![\p{L}\p{M}])/gu, '$1 ki lô gam'],
  [/(\d+(?:[.,]\d+)*)\s*s(?![\p{L}\p{M}])/gu, '$1 giây'],
  [/(\d+(?:[.,]\d+)*)\s*%/gu, '$1 phần trăm'],
];

const EN_UNIT_MAP: ReadonlyArray<readonly [RegExp, string]> = [
  [/(\d+(?:[.,]\d+)*)\s*USD(?![\p{L}\p{M}])/giu, '$1 dollars'],
  [/\$\s*(\d+(?:[.,]\d+)*)/gu, '$1 dollars'],
  [/(\d+(?:[.,]\d+)*)\s*TB(?![\p{L}\p{M}])/gu, '$1 terabytes'],
  [/(\d+(?:[.,]\d+)*)\s*GB(?![\p{L}\p{M}])/gu, '$1 gigabytes'],
  [/(\d+(?:[.,]\d+)*)\s*MB(?![\p{L}\p{M}])/gu, '$1 megabytes'],
  [/(\d+(?:[.,]\d+)*)\s*KB(?![\p{L}\p{M}])/gu, '$1 kilobytes'],
  [/(\d+(?:[.,]\d+)*)\s*GHz(?![\p{L}\p{M}])/giu, '$1 gigahertz'],
  [/(\d+(?:[.,]\d+)*)\s*MHz(?![\p{L}\p{M}])/giu, '$1 megahertz'],
  [/(\d+(?:[.,]\d+)*)\s*kHz(?![\p{L}\p{M}])/giu, '$1 kilohertz'],
  [/(\d+(?:[.,]\d+)*)\s*Hz(?![\p{L}\p{M}])/giu, '$1 hertz'],
  [/(\d+(?:[.,]\d+)*)\s*ms(?![\p{L}\p{M}])/gu, '$1 milliseconds'],
  [/(\d+(?:[.,]\d+)*)\s*km(?![\p{L}\p{M}])/gu, '$1 kilometers'],
  [/(\d+(?:[.,]\d+)*)\s*cm(?![\p{L}\p{M}])/gu, '$1 centimeters'],
  [/(\d+(?:[.,]\d+)*)\s*mm(?![\p{L}\p{M}])/gu, '$1 millimeters'],
  [/(\d+(?:[.,]\d+)*)\s*kg(?![\p{L}\p{M}])/gu, '$1 kilograms'],
  [/(\d{1,3})\s*s(?![\p{L}\p{M}])/gu, '$1 seconds'],
  [/(\d+(?:[.,]\d+)*)\s*%/gu, '$1 percent'],
];

interface ClauseSegment {
  readonly text: string;
  readonly isQuoted: boolean;
}

/**
 * Split text into clause segments while keeping balanced quoted spans ("..." / “...”)
 * intact before comma splitting so comma-containing English quotes are classified as one block.
 */
function splitSpeechSegments(input: string): ClauseSegment[] {
  const quoteParts: ClauseSegment[] = [];
  const quoteRx = /("[^"\n]+"|“[^”\n]+”)/gu;
  let last = 0;
  let match: RegExpExecArray | null;
  while ((match = quoteRx.exec(input)) !== null) {
    if (match.index > last) {
      quoteParts.push({ text: input.slice(last, match.index), isQuoted: false });
    }
    quoteParts.push({ text: match[0], isQuoted: true });
    last = match.index + match[0].length;
  }
  if (last < input.length) {
    quoteParts.push({ text: input.slice(last), isQuoted: false });
  }

  const out: ClauseSegment[] = [];
  for (const part of quoteParts) {
    if (part.isQuoted) {
      // Split only at internal sentence breaks (. ! ? …) if multi-sentence quote, preserving commas
      const innerPieces = part.text.split(/(?<=[.!?…])(?=\s+\S)/u);
      for (const p of innerPieces) {
        if (p) out.push({ text: p, isQuoted: true });
      }
    } else {
      const sub = part.text.split(/(?<=[.!?…;:,])(?=\s|$)/u);
      for (const s of sub) {
        if (s) out.push({ text: s, isQuoted: false });
      }
    }
  }
  return out;
}

function isEnglishClause(
  segment: ClauseSegment,
  sentenceHasViDiacritics: boolean,
): boolean {
  const clean = segment.text.trim();
  if (!clean || VI_DIACRITIC_CHAR.test(clean)) return false;

  const words = clean.match(/[A-Za-z]+/g) ?? [];
  const hasDigit = /\d/u.test(clean);
  if (words.length === 0) {
    return !sentenceHasViDiacritics && /\$\s*\d/u.test(clean);
  }

  let viUnaccentedCount = 0;
  let clearEnCount = 0;
  for (const w of words) {
    const lower = w.toLowerCase();
    if (SHARED_UNIT_WORDS.has(lower)) continue;
    if (UNACCENTED_VI_COMMON.has(lower)) viUnaccentedCount++;
    else clearEnCount++;
  }

  const nonUnitTotal = viUnaccentedCount + clearEnCount;
  if (nonUnitTotal >= 2) {
    return clearEnCount > viUnaccentedCount;
  }

  // Short ASCII-only clauses (e.g. "Step 1.", "R2.", "24 kHz.", "$10.", "in 30 seconds.")
  const hasExplicitEnUnit =
    /\$/u.test(clean) ||
    (!sentenceHasViDiacritics && EN_TECH_UNIT_TOKEN.test(clean)) ||
    words.some((w) => CLEAR_EN_SHORT_WORDS.has(w.toLowerCase()));

  if (hasDigit && (clearEnCount >= 1 || ALPHANUMERIC_CODE_TOKEN.test(clean) || hasExplicitEnUnit)) {
    // Allow unambiguous EN unit/word even inside a quote or standalone English sentence
    if (!sentenceHasViDiacritics || segment.isQuoted) return true;
  }

  return false;
}

function normalizeVietnameseClause(clause: string): string {
  let spoken = clause;

  // 2. Dates (ISO YYYY-MM-DD and ngày DD/MM/YYYY or DD/MM/YYYY)
  spoken = spoken.replace(
    /(?<![\p{L}\p{N}])(?:ngày\s+)?(\d{4})-(\d{2})-(\d{2})(?![\p{L}\p{N}])/giu,
    (_m, year: string, month: string, day: string) => expandDate(day, month, year),
  );
  spoken = spoken.replace(
    /(?<![\p{L}\p{N}])(?:ngày\s+)?(\d{1,2})\/(\d{1,2})\/(\d{4})(?![\p{L}\p{N}])/giu,
    (_m, day: string, month: string, year: string) => expandDate(day, month, year),
  );

  // 3. 24-hour Times (HH:MM or HH:MM:SS)
  spoken = spoken.replace(
    /(?<![\p{L}\p{N}:])(\d{1,2}):(\d{2})(?::(\d{2}))?(?![\p{L}\p{N}:])/gu,
    (match, hour: string, minute: string, second: string | undefined) => {
      const h = Number(hour);
      const mi = Number(minute);
      const sc = second === undefined ? 0 : Number(second);
      if (h > 23 || mi > 59 || sc > 59) return match;
      const base = `${vietnameseInteger(String(h))} giờ ${vietnameseInteger(String(mi))} phút`;
      return second === undefined ? base : `${base} ${vietnameseInteger(String(sc))} giây`;
    },
  );

  // 4. Multi-part versions (1.2.3) and two-part product versions (Python 3.12, v3.2)
  spoken = spoken.replace(/\b(\d+(?:\.\d+){2,})\b/gu, (v) => v.split('.').join(' chấm '));
  spoken = spoken.replace(VERSION_TWO_PART, '$1 chấm $2');

  // 5. Temperatures before general unit expansion
  spoken = spoken
    .replace(/℃|°\s*C(?![\p{L}\p{N}])/giu, ' độ xê ')
    .replace(/℉|°\s*F(?![\p{L}\p{N}])/giu, ' độ ép ')
    .replace(/°/gu, ' độ ');

  // 6. Currencies, storage/freq/time/distance units, percentages
  for (const [rx, repl] of UNIT_MAP) {
    spoken = spoken.replace(rx, repl);
  }

  // 7. Numeric ranges & fractions (15–25 -> 15 đến 25, 3/4 -> 3 trên 4)
  spoken = spoken
    .replace(/(\d+(?:[.,]\d+)?)\s*[-–—]\s*(\d+(?:[.,]\d+)?)/gu, '$1 đến $2')
    .replace(/(\d+)\s*\/\s*(\d+)/gu, '$1 trên $2');

  // 8. Arithmetic operators with spaces
  spoken = spoken
    .replace(/(\d)\s+-\s+(?=\d)/gu, '$1 trừ ')
    .replace(/−(?=\d)/gu, '-')
    .replace(/(\d)\s*\+\s*(?=\d)/gu, '$1 cộng ')
    .replace(/(\d)\s*[×*]\s*(?=\d)/gu, '$1 nhân ')
    .replace(/(\d)\s*÷\s*(?=\d)/gu, '$1 chia ');

  // 9. Separate attached letters and digits (e.g. "v3" -> "v 3", "5G" -> "5 G", "Qwen2.5")
  spoken = spoken.replace(/(\p{L})(?=\d)|(\d)(?=\p{L})/gu, '$1$2 ');

  // 10. Expand remaining numbers (thousands, decimals, integers)
  spoken = spoken.replace(
    /(?<![\p{L}\p{N}])[+-]?\d+(?:[.,]\d+)*(?![\p{L}\p{N}])/gu,
    (num) => vietnameseNumber(num),
  );

  // 11. Remaining common symbols
  spoken = spoken
    .replace(/%/gu, ' phần trăm ')
    .replace(/&/gu, ' và ')
    .replace(/=/gu, ' bằng ')
    .replace(/\+/gu, ' cộng ')
    .replace(/×/gu, ' nhân ')
    .replace(/÷/gu, ' chia ');

  return spoken;
}

function normalizeEnglishClause(clause: string): string {
  let spoken = clause;

  // Multi-part and two-part software versions read with "point"
  spoken = spoken.replace(/\b(\d+(?:\.\d+){2,})\b/gu, (v) => v.split('.').join(' point '));
  spoken = spoken.replace(VERSION_TWO_PART, '$1 point $2');

  // Temperatures
  spoken = spoken
    .replace(/℃|°\s*C(?![\p{L}\p{N}])/giu, ' degrees Celsius ')
    .replace(/℉|°\s*F(?![\p{L}\p{N}])/giu, ' degrees Fahrenheit ')
    .replace(/°/gu, ' degrees ');

  // Currencies & units
  for (const [rx, repl] of EN_UNIT_MAP) {
    spoken = spoken.replace(rx, repl);
  }

  // Ranges & fractions
  spoken = spoken
    .replace(/(\d+(?:[.,]\d+)?)\s*[-–—]\s*(\d+(?:[.,]\d+)?)/gu, '$1 to $2')
    .replace(/(\d+)\s*\/\s*(\d+)/gu, '$1 over $2');

  // Arithmetic operators
  spoken = spoken
    .replace(/(\d)\s+-\s+(?=\d)/gu, '$1 minus ')
    .replace(/−(?=\d)/gu, '-')
    .replace(/(\d)\s*\+\s*(?=\d)/gu, '$1 plus ')
    .replace(/(\d)\s*[×*]\s*(?=\d)/gu, '$1 times ')
    .replace(/(\d)\s*÷\s*(?=\d)/gu, '$1 divided by ');

  // Separate attached letters and digits ("R2" -> "R 2")
  spoken = spoken.replace(/(\p{L})(?=\d)|(\d)(?=\p{L})/gu, '$1$2 ');

  // Expand remaining numbers in English
  spoken = spoken.replace(
    /(?<![\p{L}\p{N}])[+-]?\d+(?:[.,]\d+)*(?![\p{L}\p{N}])/gu,
    (num) => englishNumber(num),
  );

  // Remaining common symbols
  spoken = spoken
    .replace(/%/gu, ' percent ')
    .replace(/&/gu, ' and ')
    .replace(/=/gu, ' equals ')
    .replace(/\+/gu, ' plus ')
    .replace(/×/gu, ' times ')
    .replace(/÷/gu, ' divided by ');

  return spoken;
}

/**
 * Normalize raw Vietnamese / bilingual Vietnamese–English text into clean spoken form.
 * Always deterministic and never throws on punctuation/symbols/tech strings.
 */
export function normalizeText(text: string): string {
  if (!text || !text.trim()) return '.';
  if (text.length > MAX_TEXT_CHARACTERS) {
    throw new Error(`Input exceeds ${MAX_TEXT_CHARACTERS} characters.`);
  }

  let spoken = text.normalize('NFC');
  spoken = spoken.replace(SOUND_TAG, ' ').trim();
  if (!spoken) return '.';

  // 1. Programming language symbols & Vietnamese contextual Roman numerals (I..XXX)
  spoken = spoken
    .replace(/\bC\+\+/g, 'C plus plus')
    .replace(/\bC#/g, 'C sharp')
    .replace(/\bF#/g, 'F sharp')
    .replace(VI_ROMAN_CONTEXT, (match, prefix: string, roman: string) => {
      if (!/^[IVX]+$/u.test(roman)) return match;
      const val = romanToIntUpTo30(roman);
      return val !== null ? `${prefix} ${val}` : match;
    });

  // 2. Language-aware clause expansion (preserve quotes intact across commas)
  const sentenceHasViDiacritics = VI_DIACRITIC_CHAR.test(spoken);
  const segments = splitSpeechSegments(spoken);
  spoken = segments
    .map((seg) =>
      isEnglishClause(seg, sentenceHasViDiacritics)
        ? normalizeEnglishClause(seg.text)
        : normalizeVietnameseClause(seg.text),
    )
    .join('');

  // 3. Shared symbol cleanup & whitespace normalization
  spoken = spoken
    .replace(/\.\.\./gu, '…')
    .replace(/–/gu, ' ')
    .replace(/[\/\\@#~`*<>[\]{}|^$]/gu, ' ')
    .replace(/\s+/gu, ' ')
    .replace(/\s+([.,!?;:…])/gu, '$1')
    .trim();

  return spoken || '.';
}
