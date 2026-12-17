/**
 * ViPocket-TTS Unified Bilingual G2P Frontend & VITS Tokenizer (Apache-2.0).
 *
 * Format attribution:
 *   - SEAP v2 binary dictionary format: pnnbao97/sea-g2p src/core/dict.rs (Apache-2.0).
 *   - Compound splitter & tone adapter concept: loanhviet/Kokoro-Vietnamese-Lite (Apache-2.0).
 *
 * Key ViPocket-TTS enhancements:
 *   1. Explicit { raw, isEnglish, isCommon } lookup so English readings in the 231-word
 *      `common` homograph table NEVER get corrupted by Vietnamese tone/consonant rules.
 *   2. Deterministic ±2-neighbor context disambiguator for all 231 VI–EN homographs
 *      ("in ra màn hình" -> VI /ˈin/ vs "model in production" -> EN /ˈɪn/).
 *   3. Frozen VITS add_blank=true token format: [0, bos, 0, p1, 0, ..., pk, 0, eos, 0],
 *      chunked to <= 240 phonemes (<= 485 tokens) for < 70 MB mobile Peak RAM.
 *   4. Zero dependencies — runs natively on Node 22+ and ports cleanly to Kotlin/Swift/Dart.
 */

import { normalizeText } from './normalize_text.ts';

export const FRONTEND_REVISION = 'vipocket-frontend-v2.0.0';

export interface VocabConfig {
  readonly version: string;
  readonly sample_rate: number;
  readonly add_blank: boolean;
  readonly pad_id: number;
  readonly bos_id: number;
  readonly eos_id: number;
  readonly space_id: number;
  readonly max_chunk_phonemes: number;
  readonly max_chunk_chars: number;
  readonly vocab_size: number;
  readonly token_to_id: Readonly<Record<string, number>>;
}

export interface DictLookupResult {
  readonly raw: string;
  readonly isEnglish: boolean;
  readonly isCommon: boolean;
}

export interface FrontendChunk {
  readonly text: string;
  readonly phonemes: string;
  readonly tokens: readonly number[];
}

export interface PhonemizeOutput {
  readonly normalized: string;
  readonly chunks: readonly FrontendChunk[];
  readonly warnings: readonly string[];
}

const NON_LEVEL_VI_TONE = /[23456ɜ]/u;

export class SeaDictionary {
  private readonly bytes: Uint8Array;
  private readonly view: DataView;
  private readonly decoder: TextDecoder;

  constructor(bytes: Uint8Array) {
    this.bytes = bytes;
    this.view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    this.decoder = new TextDecoder('utf-8', { fatal: true });
    if (
      bytes.length < 48 ||
      new TextDecoder().decode(bytes.subarray(0, 4)) !== 'SEAP' ||
      this.u32(4) !== 2
    ) {
      throw new Error('A SEAP v2 sea_g2p.bin dictionary is required.');
    }
    for (const [countAt, offsetAt, stride] of [
      [8, 20, 4],
      [12, 24, 8],
      [16, 28, 12],
    ]) {
      if (this.u32(offsetAt) + this.u32(countAt) * stride > bytes.length) {
        throw new Error('Invalid SEAP v2 index bounds.');
      }
    }
  }

  private u32(at: number): number {
    return this.view.getUint32(at, true);
  }

  private readString(id: number): string {
    if (id >= this.u32(8)) throw new Error('Invalid dictionary string ID.');
    const start = 48 + this.u32(this.u32(20) + id * 4);
    const end = this.bytes.indexOf(0, start);
    if (start < 48 || end < start || end - start > 4096) {
      throw new Error('Invalid dictionary string.');
    }
    return this.decoder.decode(this.bytes.subarray(start, end));
  }

  private search(word: string, common: boolean): readonly string[] | null {
    const stride = common ? 12 : 8;
    const position = this.u32(common ? 28 : 24);
    let low = 0;
    let high = this.u32(common ? 16 : 12) - 1;
    while (low <= high) {
      const mid = Math.floor((low + high) / 2);
      const at = position + mid * stride;
      const key = this.readString(this.u32(at));
      if (key === word) {
        return common
          ? [this.readString(this.u32(at + 4)), this.readString(this.u32(at + 8))]
          : [this.readString(this.u32(at + 4))];
      }
      if (key < word) low = mid + 1;
      else high = mid - 1;
    }
    return null;
  }

  isTrueLevelHomograph(word: string): boolean {
    const key = word.toLowerCase().normalize('NFC');
    const common = this.search(key, true);
    if (!common || common[0] === undefined) return false;
    // If common[0] has non-level tone (2,3,4,5,6,ɜ) while input is ASCII, it is unaccented VI
    // (e.g. "it"->"ít", "chip"->"chíp", "at"->"át") -> always English in accented Vietnamese text!
    if (!HAS_VI_DIACRITIC.test(key) && NON_LEVEL_VI_TONE.test(common[0])) return false;
    return true;
  }

  lookup(word: string, preferEnglish = false): DictLookupResult | null {
    const key = word.toLowerCase().normalize('NFC');
    const common = this.search(key, true);
    if (common) {
      const forceEn =
        !HAS_VI_DIACRITIC.test(key) &&
        common[0] !== undefined &&
        NON_LEVEL_VI_TONE.test(common[0]);
      const useEn = preferEnglish || forceEn;
      const raw = common[useEn ? 1 : 0];
      if (raw === undefined) return null;
      return { raw, isEnglish: useEn || raw.startsWith('<en>'), isCommon: !forceEn };
    }
    const single = this.search(key, false);
    if (!single || single[0] === undefined) return null;
    const raw = single[0];
    return { raw, isEnglish: raw.startsWith('<en>'), isCommon: false };
  }
}

// [secondary, primary] stress pairs matching American English / Kokoro acronym IPA:
// non-final letters receive secondary stress (ˌ), final letter receives primary stress (ˈ).
const LETTERS: Readonly<Record<string, readonly [string, string]>> = {
  a: ['ˌeɪ', 'ˈeɪ'],
  b: ['bˌiː', 'bˈiː'],
  c: ['sˌiː', 'sˈiː'],
  d: ['dˌiː', 'dˈiː'],
  e: ['ˌiː', 'ˈiː'],
  f: ['ˌɛf', 'ˈɛf'],
  g: ['ʤˌiː', 'ʤˈiː'],
  h: ['ˌeɪʧ', 'ˈeɪʧ'],
  i: ['ˌaɪ', 'ˈaɪ'],
  j: ['ʤˌeɪ', 'ʤˈeɪ'],
  k: ['kˌeɪ', 'kˈeɪ'],
  l: ['ˌɛl', 'ˈɛl'],
  m: ['ˌɛm', 'ˈɛm'],
  n: ['ˌɛn', 'ˈɛn'],
  o: ['ˌoʊ', 'ˈoʊ'],
  p: ['pˌiː', 'pˈiː'],
  q: ['kjˌuː', 'kjˈuː'],
  r: ['ˌɑːɹ', 'ˈɑːɹ'],
  s: ['ˌɛs', 'ˈɛs'],
  t: ['tˌiː', 'tˈiː'],
  u: ['jˌuː', 'jˈuː'],
  v: ['vˌiː', 'vˈiː'],
  w: ['dˌʌbəljuː', 'dˈʌbəljuː'],
  x: ['ˌɛks', 'ˈɛks'],
  y: ['wˌaɪ', 'wˈaɪ'],
  z: ['zˌiː', 'zˈiː'],
};

const TONES: Readonly<Record<string, string>> = {
  '1': '→',
  '7': '→',
  '2': '↘',
  '3': '↗',
  ɜ: '↗',
  '4': '↓',
  '5': 'ʔ↗',
  '6': 'ʔ↓',
};

/** Explicit English/tech pronunciations (always English, bypassing VI rules). */
export const PRONUNCIATIONS: Readonly<Record<string, string>> = Object.assign(
  Object.create(null) as Record<string, string>,
  {
    // AI / ML / Mobile / Dev brand & tech terms
    onnx: '<en>ˈɑːnɪks',
    pytorch: '<en>pˈaɪtɔːɹʧ',
    kubernetes: '<en>kˌuːbɚnˈɛtiːz',
    langchain: '<en>lˈæŋʧeɪn',
    langgraph: '<en>lˈæŋɡɹæf',
    langfuse: '<en>lˈæŋfjuːz',
    supabase: '<en>sˈuːpəbeɪs',
    qwen: '<en>kwˈɛn',
    ollama: '<en>oʊlˈɑːmə',
    nemotron: '<en>nˈɛmətɹɑːn',
    groq: '<en>ɡɹˈɑːk',
    runpod: '<en>ɹˈʌnpɑːd',
    chatgpt: '<en>ʧˈæt ʤˌiːpˌiːtˈiː',
    'dall-e': '<en>dˈɑːli',
    ios: '<en>aɪ oʊ ˈɛs',
    macos: '<en>mˈæk oʊ ˈɛs',
    wifi: '<en>wˈaɪfaɪ',
    'wi-fi': '<en>wˈaɪfaɪ',
    json: '<en>ʤˈeɪsən',
    yaml: '<en>jˈæməl',
    toml: '<en>tˈɑːməl',
    oauth: '<en>oʊ ˈɔːθ',
    nginx: '<en>ˈɛnʤɪn ˈɛks',
    antigravity: '<en>ˌæntiɡɹˈævɪti',
    kokoro: '<en>kˈoʊkəɹoʊ',
    vieneu: '<en>vˌiːˈɛn jˈuː',
    vipocket: '<en>vˌiːpˈɑːkɪt',
    vocos: '<en>vˈoʊkoʊs',
    matcha: '<en>mˈɑːʧə',
    onnxruntime: '<en>ˈɑːnɪks ɹˈʌntaɪm',
    xnnpack: '<en>ˌɛksˌɛnˈɛn pˈæk',
    phonemizer: '<en>fˈoʊnəmˌaɪzɚ',
    vits: '<en>vˈɪts',
    vits2: '<en>vˈɪts tˈuː',
    // Short all-caps words said as words (not spelled letter-by-letter)
    ram: '<en>ɹˈæm',
    rom: '<en>ɹˈɑːm',
    sim: '<en>sˈɪm',
    tech: '<en>tˈɛk',
    app: '<en>ˈæp',
    ok: '<en>oʊkˈeɪ',
    okay: '<en>oʊkˈeɪ',
  },
);

/** Acronyms ALWAYS spelled letter-by-letter (cannot be valid Vietnamese words). */
export const SPELLED_ACRONYMS: ReadonlySet<string> = new Set([
  'cpu',
  'gpu',
  'npu',
  'xpu',
  'api',
  'sdk',
  'tts',
  'asr',
  'llm',
  'nlp',
  'vad',
  'wer',
  'cer',
  'rtf',
  'url',
  'sql',
  'html',
  'css',
  'http',
  'https',
  'aws',
  'gcp',
  'otp',
  'adk',
  'adlc',
  'apk',
  'ipa',
  'pcm',
  'wav',
  'fp',
  'vnd',
  'usd',
]);

/** Acronyms spelled ONLY when written UPPERCASE (lowercase forms are valid VI words like "ai", "ui"). */
export const UPPERCASE_SPELLED_ACRONYMS: ReadonlySet<string> = new Set([
  'AI',
  'UI',
  'UX',
  'VC',
  'IDE',
  'ID',
  'INT',
  'G',
]);

function isExplicitSpelledAcronym(token: string): boolean {
  return SPELLED_ACRONYMS.has(token.toLowerCase()) || UPPERCASE_SPELLED_ACRONYMS.has(token);
}

/**
 * Common English words mislabeled as Vietnamese-only (no `<en>`) in sea_g2p.bin's `single` table.
 * Routed through the ±2 context disambiguator so English context reads them properly without
 * breaking genuine Vietnamese occurrences.
 */
export const EXTRA_HOMOGRAPHS: Readonly<Record<string, string>> = Object.assign(
  Object.create(null) as Record<string, string>,
  {
    run: '<en>ɹˈʌn',
    ran: '<en>ɹˈæn',
    hang: '<en>hˈæŋ',
    hung: '<en>hˈʌŋ',
    rang: '<en>ɹˈæŋ',
    rung: '<en>ɹˈʌŋ',
    dim: '<en>dˈɪm',
    ray: '<en>ɹˈeɪ',
    tin: '<en>tˈɪn',
    nun: '<en>nˈʌn',
  },
);

const EN_PHRASE_STARTERS: ReadonlySet<string> = new Set([
  'a',
  'an',
  'the',
  'in',
  'on',
  'at',
  'to',
  'for',
  'of',
  'by',
  'from',
  'with',
  'as',
  'is',
  'are',
  'was',
  'were',
  'be',
  'do',
  'get',
  'set',
  'can',
  'may',
  'will',
]);

const ALL_CAPS_ACRONYM = /^[A-Z]{2,5}$/u;
const PLURAL_ACRONYM = /^[A-Z]{2,5}s$/u;
const HAS_VI_DIACRITIC = /[^\u0000-\u007F]/u;
const HAS_NON_VI_LATIN = /[fjwz]/iu;
const SENTENCE_BREAK = /^[.!?;…]$/u;
const SILENT_DELIMITERS = /^["“”()]+$/u;
const ALLOWED_PUNCT = /^[.,!?;:—…]$/u;

type DictLike = Pick<SeaDictionary, 'lookup' | 'isTrueLevelHomograph'>;

function spellLetters(word: string): string | null {
  const chars = Array.from(word.toLowerCase());
  const letters = chars.map((ch, idx) => {
    const pair = LETTERS[ch];
    if (!pair) return undefined;
    return idx === chars.length - 1 ? pair[1] : pair[0];
  });
  return letters.every(Boolean) ? letters.join(' ') : null;
}

function pluralAcronymSuffix(lastChar: string): string {
  const upper = lastChar.toUpperCase();
  if (upper === 'F') return 's';
  if (upper === 'S' || upper === 'X' || upper === 'H') return 'ɪz';
  return 'z';
}

export function adaptPhonemes(raw: string, sourceWord: string, isEnglish: boolean): string {
  let phones = raw
    .replace(/<\/?en>/gu, '')
    .replace(/tʃ/gu, 'ʧ')
    .replace(/dʒ/gu, 'ʤ')
    .replace(/t̪/gu, 't')
    .replace(/ɗ/gu, 'd')
    .replace(/ʐ/gu, 'ʒ')
    .replace(/e-/gu, 'æ')
    .replace(/[\u032a\u0329]/gu, '')
    .replace(/r/gu, 'ɹ')
    .replace(/ç/gu, 'k')
    .replace(/ɬ/gu, 'l')
    .replace(/[\u02b2\u0303]/gu, '');

  if (!isEnglish) {
    phones = phones.replace(/[1-7ɜ]/gu, (tone) => TONES[tone] ?? tone);
    const lower = sourceWord.toLowerCase();
    if (lower.startsWith('th')) phones = phones.replace('t', 'θ');
    else if (lower.startsWith('tr')) phones = phones.replace('ʧ', 'ʈʂ');
    else if (lower.startsWith('gi')) phones = phones.replace('z', 'ʝ');
    else if (/^s(?![chklmnptw])/u.test(lower)) phones = phones.replace('s', 'ʂ');
  }
  return phones;
}

/**
 * Split unknown English compound words (e.g. DeepSeek, fine-tuning, openrouter, VoiceConversion)
 * into dictionary-known English subwords via dynamic programming.
 */
export function compoundReading(word: string, dictionary: DictLike): string | null {
  const lookupEn = (part: string): string | null => {
    const override = PRONUNCIATIONS[part.toLowerCase()];
    if (override) return adaptPhonemes(override, part, true);
    const res = dictionary.lookup(part, true);
    return res && res.isEnglish ? adaptPhonemes(res.raw, part, true) : null;
  };

  const resolveAtom = (part: string): string | null => {
    const lower = part.toLowerCase();
    const override = PRONUNCIATIONS[lower];
    if (override) return adaptPhonemes(override, part, true);
    if (isExplicitSpelledAcronym(part) || ALL_CAPS_ACRONYM.test(part)) return spellLetters(part);
    return lookupEn(part) ?? splitJoined(part);
  };

  // 1. Try splitting on explicit hyphens first (preserves "ViPocket-TTS", "zero-shot", "fine-tuning")
  if (word.includes('-')) {
    const hyphenParts = word.split('-').filter(Boolean);
    if (hyphenParts.length > 1) {
      const readings = hyphenParts.map((hp) => resolveAtom(hp) ?? resolveCamel(hp));
      if (readings.every((r) => r !== null)) return readings.join(' ');
    }
  }

  return resolveCamel(word) ?? splitJoined(word);

  function resolveCamel(part: string): string | null {
    const camelParts = part
      .split(/(?<=\p{Ll})(?=\p{Lu})|(?<=\p{Lu})(?=\p{Lu}\p{Ll})/u)
      .filter(Boolean);
    if (camelParts.length <= 1) return null;
    const readings = camelParts.map((cp) => resolveAtom(cp));
    return readings.every((r) => r !== null) ? readings.join(' ') : null;
  }

  function splitJoined(part: string): string | null {
    const text = part.toLowerCase();
    if (!/^[a-z]{6,28}$/u.test(text)) return null;
    const best: (readonly string[] | null)[] = [[]];
    for (let end = 3; end <= text.length; end++) {
      best[end] = null;
      for (let start = 0; start <= end - 3; start++) {
        const before = best[start];
        if (before === null || before === undefined) continue;
        if (best[end] !== null && best[end]!.length <= before.length + 1) continue;
        const reading = lookupEn(text.slice(start, end));
        if (reading !== null) best[end] = [...before, reading];
      }
    }
    const found = best[text.length];
    return found && found.length > 1 ? found.join(' ') : null;
  }
}

type LangHint = 'EN' | 'VI' | 'AMBIG' | 'PUNCT';

function classifyTokenLang(token: string, dictionary: DictLike): LangHint {
  if (!/^\p{L}/u.test(token)) return 'PUNCT';
  const lower = token.toLowerCase();
  if (PRONUNCIATIONS[lower] !== undefined) return 'EN';
  if (HAS_VI_DIACRITIC.test(token)) return 'VI';
  if (
    isExplicitSpelledAcronym(token) ||
    ALL_CAPS_ACRONYM.test(token) ||
    PLURAL_ACRONYM.test(token)
  ) {
    return 'EN';
  }
  if (HAS_NON_VI_LATIN.test(token)) return 'EN';
  if (EXTRA_HOMOGRAPHS[lower] !== undefined) return 'AMBIG';
  if (dictionary.isTrueLevelHomograph(token)) return 'AMBIG';
  const single = dictionary.lookup(token, false);
  if (single) return single.isEnglish ? 'EN' : 'VI';
  return 'EN';
}

/**
 * Deterministic ±2-word context disambiguation for VI–EN homographs.
 * Never crosses sentence boundaries (. ! ? ; …).
 */
function shouldPreferEnglishForHomograph(
  tokens: readonly string[],
  hints: readonly LangHint[],
  index: number,
): boolean {
  const token = tokens[index] ?? '';
  if (ALL_CAPS_ACRONYM.test(token)) return true;
  const lower = token.toLowerCase();

  let enCount = 0;
  let viCount = 0;
  let left1En = false;
  let left2En = false;
  let left1Vi = false;
  let right1En = false;
  let right2En = false;
  let right1Vi = false;

  // Scan left up to 2 word tokens within the same sentence
  let wordsSeen = 0;
  for (let j = index - 1; j >= 0 && wordsSeen < 2; j--) {
    const t = tokens[j] ?? '';
    const h = hints[j];
    if (h === 'PUNCT') {
      if (SENTENCE_BREAK.test(t)) break;
      continue;
    }
    wordsSeen++;
    if (h === 'EN') {
      enCount++;
      if (wordsSeen === 1) left1En = true;
      else if (wordsSeen === 2) left2En = true;
    } else if (h === 'VI') {
      viCount++;
      if (wordsSeen === 1) left1Vi = true;
    }
  }

  // Scan right up to 2 word tokens within the same sentence
  wordsSeen = 0;
  for (let j = index + 1; j < tokens.length && wordsSeen < 2; j++) {
    const t = tokens[j] ?? '';
    const h = hints[j];
    if (h === 'PUNCT') {
      if (SENTENCE_BREAK.test(t)) break;
      continue;
    }
    wordsSeen++;
    if (h === 'EN') {
      enCount++;
      if (wordsSeen === 1) right1En = true;
      else if (wordsSeen === 2) right2En = true;
    } else if (h === 'VI') {
      viCount++;
      if (wordsSeen === 1) right1Vi = true;
    }
  }

  // Asymmetric 2-word phrase rule prevents left EN runs from pulling a VI linker ("landing page sang máy chủ")
  // while keeping right-branch EN phrase starters ("để do it now", "thử an audio test") and uppercase letters ("bằng C++") English.
  const canStartRightEnPhrase = EN_PHRASE_STARTERS.has(lower) || /^[A-Z]$/u.test(token);
  if (left1En && right1En) return true;
  if (left1En && left2En && !right1Vi) return true;
  if (right1En && right2En && (!left1Vi || canStartRightEnPhrase)) return true;
  if (left1Vi && !canStartRightEnPhrase && viCount >= 1 && enCount <= 2) return false;
  if (enCount > viCount) return true;
  if (enCount >= 1 && viCount === 0) return true;
  return false;
}

/**
 * Iteratively propagate AMBIG -> EN within sentences until fixed point so consecutive English
 * homographs (e.g. "to hang the dim ray") do not stall mid-sentence.
 */
function resolveHomographPreferences(
  tokens: readonly string[],
  rawHints: readonly LangHint[],
): readonly boolean[] {
  const effectiveHints: LangHint[] = [...rawHints];
  const preferEnglish = new Array<boolean>(tokens.length).fill(false);

  let changed = true;
  while (changed) {
    changed = false;
    for (let i = 0; i < tokens.length; i++) {
      if (effectiveHints[i] !== 'AMBIG') continue;
      if (shouldPreferEnglishForHomograph(tokens, effectiveHints, i)) {
        preferEnglish[i] = true;
        effectiveHints[i] = 'EN';
        changed = true;
      }
    }
  }

  return preferEnglish;
}

export function encodePhonemesToTokens(phonemes: string, vocab: VocabConfig): number[] {
  const codepointIds: number[] = [];
  for (const ch of Array.from(phonemes)) {
    const id = vocab.token_to_id[ch];
    if (id === undefined) {
      throw new Error(`Unsupported phoneme ${JSON.stringify(ch)} in "${phonemes}".`);
    }
    codepointIds.push(id);
  }
  const core = [vocab.bos_id, ...codepointIds, vocab.eos_id];
  if (!vocab.add_blank) return core;

  // Intersperse pad_id (0): [0, bos, 0, p1, 0, ..., pk, 0, eos, 0]
  const out = new Array<number>(core.length * 2 + 1).fill(vocab.pad_id);
  for (let i = 0; i < core.length; i++) {
    out[i * 2 + 1] = core[i]!;
  }
  return out;
}

export function phonemizeChunks(
  text: string,
  dictionary: DictLike,
  vocab: VocabConfig,
): PhonemizeOutput {
  const normalized = normalizeText(text);
  const warnings: string[] = [];
  const chunks: FrontendChunk[] = [];

  const rawTokens =
    normalized.match(/[\p{L}\p{M}]+(?:['’-][\p{L}\p{M}]+)*|[^\s\p{L}\p{M}]/gu) ?? [];
  const hints = rawTokens.map((t) => classifyTokenLang(t, dictionary));
  const preferEnglishFlags = resolveHomographPreferences(rawTokens, hints);

  const maxPhonemes = vocab.max_chunk_phonemes;
  let words: string[] = [];
  let phones: string[] = [];
  let inStraightQuote = false;
  let inCurlyQuote = false;

  const joinedLen = (items: readonly string[]): number => Array.from(items.join(' ')).length;

  const resolveEllipsisPunct = (idx: number, quoteOpenAfterPrev: boolean): '.' | ',' | null => {
    const prevPhone = phones[phones.length - 1];
    if (!prevPhone || /^[.,!?;:—]$/u.test(prevPhone)) return null;
    if (quoteOpenAfterPrev) {
      const immediateNext = rawTokens[idx + 1];
      if (immediateNext === '"' || immediateNext === '”') return '.';
    }
    let nextVisible: string | undefined;
    for (let j = idx + 1; j < rawTokens.length; j++) {
      const cand = rawTokens[j]!;
      if (!SILENT_DELIMITERS.test(cand)) {
        nextVisible = cand;
        break;
      }
    }
    if (!nextVisible || SENTENCE_BREAK.test(nextVisible)) return '.';
    if (/^\p{Lu}/u.test(nextVisible)) return '.';
    return ',';
  };

  const ensureTerminalPunct = (s: string): string => {
    if (!s) return s;
    if (/[.!?…]["”)]*$/u.test(s)) return s;
    if (/[,;:]+$/u.test(s)) return s.replace(/[,;:]+$/u, '.');
    return `${s}.`;
  };

  const flush = (count = words.length): void => {
    let phonemeStr = phones
      .slice(0, count)
      .join(' ')
      .replace(/\s+([.,!?;:…])/gu, '$1')
      .replace(/([.!?…])\s+(["”)])/gu, '$1$2')
      .trim();
    const textStr = words
      .slice(0, count)
      .join(' ')
      .replace(/\s+([.,!?;:…])/gu, '$1')
      .replace(/([.!?…])\s+(["”)])/gu, '$1$2')
      .trim();
    words = words.slice(count);
    phones = phones.slice(count);
    if (!phonemeStr) return;
    phonemeStr = ensureTerminalPunct(phonemeStr);
    chunks.push({
      text: textStr,
      phonemes: phonemeStr,
      tokens: encodePhonemesToTokens(phonemeStr, vocab),
    });
  };

  const findSplitIndex = (): number => {
    for (const boundary of [/[.!?…]$/u, /[,;:]$/u]) {
      for (let i = words.length - 1; i > 0; i--) {
        if (boundary.test(words[i - 1] ?? '')) return i;
      }
    }
    return words.length;
  };

  for (let idx = 0; idx < rawTokens.length; idx++) {
    const token = rawTokens[idx]!;
    const lower = token.toLowerCase();
    let spokenToken = token;
    let phoneStr: string;

    if (SILENT_DELIMITERS.test(token)) {
      if (token === '"') inStraightQuote = !inStraightQuote;
      else if (token === '“') inCurlyQuote = true;
      else if (token === '”') inCurlyQuote = false;
      continue;
    } else if (/^\p{L}/u.test(token)) {
      const override = PRONUNCIATIONS[lower];
      const explicitSpelled = isExplicitSpelledAcronym(token);
      const isSpelledAcronym =
        (explicitSpelled && override === undefined) ||
        (ALL_CAPS_ACRONYM.test(token) && override === undefined);
      const isPluralAcronym = PLURAL_ACRONYM.test(token) && override === undefined;

      if (override !== undefined) {
        phoneStr = adaptPhonemes(override, token, true);
      } else if (isPluralAcronym) {
        const stem = token.slice(0, -1);
        const stemOverride = PRONUNCIATIONS[stem.toLowerCase()];
        const basePhones =
          stemOverride !== undefined
            ? adaptPhonemes(stemOverride, stem, true)
            : (spellLetters(stem) ?? '');
        phoneStr = `${basePhones}${pluralAcronymSuffix(stem.slice(-1))}`;
      } else if (isSpelledAcronym) {
        // If an ALL_CAPS token is actually a known English word (e.g. "HELLO" <=5) not in explicit acronyms:
        const dictEn = dictionary.lookup(token, true);
        if (!explicitSpelled && dictEn && dictEn.isEnglish && !dictEn.isCommon) {
          phoneStr = adaptPhonemes(dictEn.raw, token, true);
        } else {
          phoneStr = spellLetters(token) ?? '';
        }
      } else {
        const preferEn = preferEnglishFlags[idx] ?? false;
        const extraHomo = preferEn ? EXTRA_HOMOGRAPHS[lower] : undefined;
        if (preferEn && lower === 'a') {
          // Kokoro/American English pronounces indefinite article "a" as unstressed /ɐ/,
          // not citation /ˈeɪ/; keeping ˈeɪ poisoned 1,272 training tokens and pulled
          // acronym "A" (/ˌeɪ/ in API/AI) toward "a"/"ơ".
          phoneStr = 'ɐ';
        } else if (extraHomo !== undefined) {
          phoneStr = adaptPhonemes(extraHomo, token, true);
        } else {
          const found = dictionary.lookup(token, preferEn);
          if (found) {
            phoneStr = adaptPhonemes(found.raw, token, found.isEnglish);
          } else {
            const compound = compoundReading(token, dictionary);
            if (compound !== null) {
              phoneStr = compound;
            } else {
              warnings.push(`Spelled OOV token: ${token}`);
              phoneStr = spellLetters(token) ?? '';
              if (!phoneStr) {
                warnings.push(`Skipped unpronounceable token: ${token}`);
                continue;
              }
            }
          }
        }
      }
    } else if (token === '…') {
      const resolved = resolveEllipsisPunct(idx, inStraightQuote || inCurlyQuote);
      if (resolved === null) continue;
      spokenToken = resolved;
      phoneStr = resolved;
    } else if (ALLOWED_PUNCT.test(token)) {
      phoneStr = token;
    } else {
      warnings.push(`Ignored symbol: ${token}`);
      continue;
    }

    if (Array.from(phoneStr).length > maxPhonemes) {
      throw new Error(`Single token "${spokenToken}" exceeds max_chunk_phonemes (${maxPhonemes}).`);
    }

    while (
      words.length > 0 &&
      (joinedLen([...phones, phoneStr]) > maxPhonemes ||
        [...words, spokenToken].join(' ').length > vocab.max_chunk_chars)
    ) {
      flush(findSplitIndex());
    }

    words.push(spokenToken);
    phones.push(phoneStr);

    // Flush eagerly after sentence-ending punctuation if chunk is already substantial (>= 120 chars)
    if (SENTENCE_BREAK.test(spokenToken) && words.join(' ').length >= 120) {
      flush();
    }
  }

  flush();

  if (!chunks.length) {
    chunks.push({
      text: '.',
      phonemes: '.',
      tokens: encodePhonemesToTokens('.', vocab),
    });
  }

  return { normalized, chunks, warnings };
}
