/**
 * ViPocket-TTS Bilingual Vietnamese–English Speech Text Normalizer (Apache-2.0).
 *
 * Adapted from loanhviet/Kokoro-Vietnamese-Lite normalize-text.ts (Apache-2.0) and
 * extended for mobile app Vietnamese–English text: currencies (VND, đ, k, USD, $),
 * tech/measurement units (GB, MB, KB, TB, ms, kHz, GHz, km, kg, %), versions, dates,
 * times, numbers, and ranges.
 *
 * Zero dependencies — runs natively on Node 22+ and ports 1:1 to Kotlin / Swift / Dart.
 */

export const NORMALIZER_REVISION = 'vipocket-normalizer-v1';

const MAX_TEXT_CHARACTERS = 10_000;
const DIGITS = ['không', 'một', 'hai', 'ba', 'bốn', 'năm', 'sáu', 'bảy', 'tám', 'chín'] as const;

function digitSequence(value: string): string {
  return Array.from(value, (digit) => DIGITS[Number(digit)] ?? '').join(' ');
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
  if (value.length > 12) return digitSequence(value);
  if (value.length > 1 && value.startsWith('0')) return digitSequence(value);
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
  return `${sign}${vietnameseInteger(whole)} phẩy ${digitSequence(frac)}`;
}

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

  // 1. Programming language symbols
  spoken = spoken
    .replace(/\bC\+\+/g, 'C plus plus')
    .replace(/\bC#/g, 'C sharp')
    .replace(/\bF#/g, 'F sharp');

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

  // 11. Remaining common symbols (en-dash between words -> clean space)
  spoken = spoken
    .replace(/%/gu, ' phần trăm ')
    .replace(/&/gu, ' và ')
    .replace(/=/gu, ' bằng ')
    .replace(/\+/gu, ' cộng ')
    .replace(/×/gu, ' nhân ')
    .replace(/÷/gu, ' chia ')
    .replace(/\.\.\./gu, '…')
    .replace(/–/gu, ' ')
    .replace(/[\/\\@#~`*<>[\]{}|^$]/gu, ' ');

  // 12. Collapse whitespace while preserving clean punctuation
  spoken = spoken
    .replace(/\s+/gu, ' ')
    .replace(/\s+([.,!?;:…])/gu, '$1')
    .trim();

  return spoken || '.';
}
