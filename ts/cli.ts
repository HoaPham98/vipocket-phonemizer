/**
 * ViPocket-TTS Frontend CLI (Node 22+ native TypeScript, zero dependencies).
 *
 * Modes:
 *   1. JSONL batch bridge (default, stdin -> stdout) for Python data_pipeline:
 *        node frontend/cli.ts [--dict path/to/sea_g2p.bin] [--vocab frontend/vocab.json]
 *      Input line:  {"id": "001", "text": "Xin chào API"}
 *      Output line: {"id": "001", "normalized": "...", "chunks": [...], "warnings": [...]}
 *
 *   2. Single-text inspection:
 *        node frontend/cli.ts --text "Không ai biết về AI dùng ONNX."
 *
 *   3. Golden parity test runner / generator:
 *        node frontend/cli.ts --test frontend/test_cases.json
 *        node frontend/cli.ts --test frontend/test_cases.json --update-golden
 */

import fs from 'node:fs';
import path from 'node:path';
import readline from 'node:readline';
import { fileURLToPath } from 'node:url';

import {
  FRONTEND_REVISION,
  SeaDictionary,
  phonemizeChunks,
  type VocabConfig,
} from './frontend.ts';
import { NORMALIZER_REVISION } from './normalize_text.ts';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT_DIR = path.resolve(__dirname, '..');

function resolveDefaultDict(): string {
  const candidates = [
    path.join(__dirname, 'sea_g2p.bin'),
    path.join(ROOT_DIR, '.venvs', 'sources', 'Lib', 'site-packages', 'sea_g2p', 'sea_g2p.bin'),
    path.join(ROOT_DIR, '.venv', 'Lib', 'site-packages', 'sea_g2p', 'sea_g2p.bin'),
  ];
  for (const c of candidates) {
    if (fs.existsSync(c)) return c;
  }
  throw new Error(
    `Could not locate sea_g2p.bin. Pass --dict <path> or place sea_g2p.bin in frontend/. Checked: ${candidates.join(', ')}`,
  );
}

interface CliArgs {
  dictPath: string;
  vocabPath: string;
  text: string | null;
  testPath: string | null;
  updateGolden: boolean;
}

function parseArgs(argv: readonly string[]): CliArgs {
  let dictPath = '';
  let vocabPath = fs.existsSync(path.join(__dirname, '..', 'vocab.json'))
    ? path.join(__dirname, '..', 'vocab.json')
    : path.join(__dirname, 'vocab.json');
  let text: string | null = null;
  let testPath: string | null = null;
  let updateGolden = false;

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i]!;
    if (arg === '--dict' && argv[i + 1]) dictPath = argv[++i]!;
    else if (arg === '--vocab' && argv[i + 1]) vocabPath = argv[++i]!;
    else if (arg === '--text' && argv[i + 1]) text = argv[++i]!;
    else if (arg === '--test' && argv[i + 1]) testPath = argv[++i]!;
    else if (arg === '--update-golden') updateGolden = true;
    else if (arg === '--help' || arg === '-h') {
      console.log(
        'Usage: node frontend/cli.ts [--dict sea_g2p.bin] [--vocab frontend/vocab.json] [--text "..."] [--test frontend/test_cases.json [--update-golden]]',
      );
      process.exit(0);
    }
  }

  return {
    dictPath: dictPath || resolveDefaultDict(),
    vocabPath,
    text,
    testPath,
    updateGolden,
  };
}

interface GoldenTestCase {
  id: string;
  category: string;
  text: string;
  must_contain_phonemes?: string[];
  must_not_contain_phonemes?: string[];
  min_chunks?: number;
  max_warnings?: number;
  expected_normalized?: string;
  expected_chunks?: Array<{
    text: string;
    phonemes: string;
    tokens: number[];
  }>;
}

interface GoldenTestFile {
  frontend_revision: string;
  normalizer_revision: string;
  vocab_version: string;
  cases: GoldenTestCase[];
}

function runTestSuite(
  testPath: string,
  dict: SeaDictionary,
  vocab: VocabConfig,
  updateGolden: boolean,
): number {
  const suite = JSON.parse(fs.readFileSync(testPath, 'utf-8')) as GoldenTestFile;
  let passed = 0;
  let failed = 0;

  for (const tc of suite.cases) {
    const out = phonemizeChunks(tc.text, dict, vocab);
    const allPhonemes = out.chunks.map((c) => c.phonemes).join(' ');
    const errs: string[] = [];

    // Verify invariants on every chunk
    for (const ch of out.chunks) {
      if (vocab.add_blank) {
        if (ch.tokens[0] !== vocab.pad_id || ch.tokens[ch.tokens.length - 1] !== vocab.pad_id) {
          errs.push('add_blank boundary pad_id missing');
        }
        if (ch.tokens[1] !== vocab.bos_id || ch.tokens[ch.tokens.length - 2] !== vocab.eos_id) {
          errs.push('bos_id / eos_id position mismatch');
        }
      }
      for (const tid of ch.tokens) {
        if (tid < 0 || tid >= vocab.vocab_size) {
          errs.push(`token ID out of range: ${tid}`);
        }
      }
    }

    if (tc.must_contain_phonemes) {
      for (const needle of tc.must_contain_phonemes) {
        if (!allPhonemes.includes(needle)) {
          errs.push(`expected phoneme substring "${needle}" not found in "${allPhonemes}"`);
        }
      }
    }
    if (tc.must_not_contain_phonemes) {
      for (const bad of tc.must_not_contain_phonemes) {
        if (allPhonemes.includes(bad)) {
          errs.push(`forbidden phoneme substring "${bad}" found in "${allPhonemes}"`);
        }
      }
    }
    if (tc.min_chunks !== undefined && out.chunks.length < tc.min_chunks) {
      errs.push(`expected >= ${tc.min_chunks} chunks, got ${out.chunks.length}`);
    }
    if (tc.max_warnings !== undefined && out.warnings.length > tc.max_warnings) {
      errs.push(`expected <= ${tc.max_warnings} warnings, got ${out.warnings.length}: ${out.warnings.join('; ')}`);
    }

    if (updateGolden) {
      tc.expected_normalized = out.normalized;
      tc.expected_chunks = out.chunks.map((c) => ({
        text: c.text,
        phonemes: c.phonemes,
        tokens: [...c.tokens],
      }));
    } else if (tc.expected_chunks) {
      const actualJson = JSON.stringify(out.chunks);
      const expectedJson = JSON.stringify(tc.expected_chunks);
      if (actualJson !== expectedJson) {
        errs.push(`golden chunk/token parity mismatch!\n  expected: ${expectedJson}\n  actual:   ${actualJson}`);
      }
      if (tc.expected_normalized !== undefined && out.normalized !== tc.expected_normalized) {
        errs.push(`normalized mismatch: expected "${tc.expected_normalized}", got "${out.normalized}"`);
      }
    }

    if (errs.length > 0) {
      failed++;
      console.error(`[FAIL] ${tc.id} (${tc.category}): "${tc.text}"`);
      for (const e of errs) console.error(`       -> ${e}`);
    } else {
      passed++;
    }
  }

  if (updateGolden && failed === 0) {
    suite.frontend_revision = FRONTEND_REVISION;
    suite.normalizer_revision = NORMALIZER_REVISION;
    suite.vocab_version = vocab.version;
    fs.writeFileSync(testPath, `${JSON.stringify(suite, null, 2)}\n`, 'utf-8');
    console.log(`[UPDATED] Wrote ${suite.cases.length} golden test cases to ${testPath}`);
  }

  console.log(`[Frontend Tests] ${passed}/${suite.cases.length} passed, ${failed} failed.`);
  return failed === 0 ? 0 : 1;
}

async function runJsonlBridge(dict: SeaDictionary, vocab: VocabConfig): Promise<number> {
  const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
  for await (const line of rl) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    const row = JSON.parse(trimmed) as { id?: string; text: string };
    const out = phonemizeChunks(row.text, dict, vocab);
    process.stdout.write(`${JSON.stringify({ id: row.id ?? null, ...out })}\n`);
  }
  return 0;
}

async function main(): Promise<void> {
  const args = parseArgs(process.argv.slice(2));
  const vocab = JSON.parse(fs.readFileSync(args.vocabPath, 'utf-8')) as VocabConfig;
  const dictBytes = fs.readFileSync(args.dictPath);
  const dict = new SeaDictionary(new Uint8Array(dictBytes.buffer, dictBytes.byteOffset, dictBytes.byteLength));

  if (args.testPath) {
    process.exitCode = runTestSuite(args.testPath, dict, vocab, args.updateGolden);
    return;
  }

  if (args.text !== null) {
    const out = phonemizeChunks(args.text, dict, vocab);
    console.log(JSON.stringify(out, null, 2));
    return;
  }

  process.exitCode = await runJsonlBridge(dict, vocab);
}

main().catch((err: unknown) => {
  console.error(err);
  process.exit(1);
});
