use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::process;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use vipocket_phonemizer::{
    phonemize_chunks, FrontendChunk, SeaDictionary, VocabConfig, FRONTEND_REVISION,
    NORMALIZER_REVISION,
};

#[derive(Debug, Deserialize)]
struct BatchInputLine {
    id: Value,
    text: String,
}

#[derive(Debug, Serialize)]
struct BatchOutputLine<'a> {
    id: Value,
    normalized: &'a str,
    chunks: &'a [FrontendChunk],
    warnings: &'a [String],
}

#[derive(Debug, Deserialize, Serialize)]
struct GoldenTestCase {
    id: String,
    category: String,
    text: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    must_contain_phonemes: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    must_not_contain_phonemes: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    min_chunks: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    max_warnings: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    expected_normalized: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    expected_chunks: Option<Vec<FrontendChunk>>,
}

#[derive(Debug, Deserialize, Serialize)]
struct GoldenTestFile {
    frontend_revision: String,
    normalizer_revision: String,
    vocab_version: String,
    cases: Vec<GoldenTestCase>,
}

struct CliArgs {
    dict_path: Option<PathBuf>,
    vocab_path: Option<PathBuf>,
    text: Option<String>,
    test_path: Option<PathBuf>,
    update_golden: bool,
    audit_dir: Option<PathBuf>,
}

fn print_usage() {
    println!(
        "Usage: vipocket-phonemizer [--dict path/to/sea_g2p.bin] [--vocab path/to/vocab.json] \
         [--text \"...\"] [--test test_cases.json [--update-golden]] [--audit-dir dir]"
    );
}

fn parse_args() -> std::result::Result<CliArgs, String> {
    let mut args = env::args().skip(1);
    let mut out = CliArgs {
        dict_path: None,
        vocab_path: None,
        text: None,
        test_path: None,
        update_golden: false,
        audit_dir: None,
    };

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--dict" => {
                let val = args
                    .next()
                    .ok_or_else(|| "Missing value for --dict".to_string())?;
                out.dict_path = Some(PathBuf::from(val));
            }
            "--vocab" => {
                let val = args
                    .next()
                    .ok_or_else(|| "Missing value for --vocab".to_string())?;
                out.vocab_path = Some(PathBuf::from(val));
            }
            "--text" => {
                let val = args
                    .next()
                    .ok_or_else(|| "Missing value for --text".to_string())?;
                out.text = Some(val);
            }
            "--test" => {
                let val = args
                    .next()
                    .ok_or_else(|| "Missing value for --test".to_string())?;
                out.test_path = Some(PathBuf::from(val));
            }
            "--update-golden" => {
                out.update_golden = true;
            }
            "--audit-dir" => {
                let val = args
                    .next()
                    .ok_or_else(|| "Missing value for --audit-dir".to_string())?;
                out.audit_dir = Some(PathBuf::from(val));
            }
            "--help" | "-h" => {
                print_usage();
                process::exit(0);
            }
            other => return Err(format!("Unknown argument: {other}")),
        }
    }

    Ok(out)
}

fn resolve_dict_path(explicit: Option<PathBuf>) -> std::result::Result<PathBuf, String> {
    if let Some(p) = explicit {
        if p.is_file() {
            return Ok(p);
        }
        return Err(format!("Dictionary not found: {}", p.display()));
    }
    if let Ok(env_p) = env::var("SEA_G2P_BIN") {
        let p = PathBuf::from(&env_p);
        if p.is_file() {
            return Ok(p);
        }
    }
    let mut candidates = vec![
        PathBuf::from("sea_g2p.bin"),
        PathBuf::from("frontend/sea_g2p.bin"),
        PathBuf::from("../ViPocket-TTS/frontend/sea_g2p.bin"),
        PathBuf::from(".venvs/sources/Lib/site-packages/sea_g2p/sea_g2p.bin"),
        PathBuf::from(".venv/Lib/site-packages/sea_g2p/sea_g2p.bin"),
    ];
    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("sea_g2p.bin"));
        }
    }
    for cand in &candidates {
        if cand.is_file() {
            return Ok(cand.clone());
        }
    }
    Err(format!(
        "Could not locate sea_g2p.bin. Pass --dict <path> or set SEA_G2P_BIN. Checked: {}",
        candidates
            .iter()
            .map(|p| p.display().to_string())
            .collect::<Vec<_>>()
            .join(", ")
    ))
}

fn run_test_suite(
    test_path: &Path,
    dict: &SeaDictionary,
    vocab: &VocabConfig,
    update_golden: bool,
) -> std::result::Result<i32, String> {
    let raw = fs::read_to_string(test_path)
        .map_err(|e| format!("Failed to read {}: {e}", test_path.display()))?;
    let mut suite: GoldenTestFile = serde_json::from_str(&raw)
        .map_err(|e| format!("Failed to parse {}: {e}", test_path.display()))?;

    let mut passed = 0usize;
    let mut failed = 0usize;

    for tc in &mut suite.cases {
        let out = phonemize_chunks(&tc.text, dict, vocab)
            .map_err(|e| format!("[{}] phonemize_chunks failed: {e}", tc.id))?;
        let all_phonemes = out
            .chunks
            .iter()
            .map(|c| c.phonemes.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        let mut errs: Vec<String> = Vec::new();

        for ch in &out.chunks {
            if vocab.add_blank {
                if ch.tokens.first().copied() != Some(vocab.pad_id)
                    || ch.tokens.last().copied() != Some(vocab.pad_id)
                {
                    errs.push("add_blank boundary pad_id missing".to_string());
                }
                if ch.tokens.len() < 4
                    || ch.tokens[1] != vocab.bos_id
                    || ch.tokens[ch.tokens.len() - 2] != vocab.eos_id
                {
                    errs.push("bos_id / eos_id position mismatch".to_string());
                }
            }
            for &tid in &ch.tokens {
                if tid < 0 || (tid as usize) >= vocab.vocab_size {
                    errs.push(format!("token ID out of range: {tid}"));
                }
            }
        }

        for needle in &tc.must_contain_phonemes {
            if !all_phonemes.contains(needle.as_str()) {
                errs.push(format!(
                    "expected phoneme substring \"{needle}\" not found in \"{all_phonemes}\""
                ));
            }
        }
        for bad in &tc.must_not_contain_phonemes {
            if all_phonemes.contains(bad.as_str()) {
                errs.push(format!(
                    "forbidden phoneme substring \"{bad}\" found in \"{all_phonemes}\""
                ));
            }
        }
        if let Some(min_c) = tc.min_chunks {
            if out.chunks.len() < min_c {
                errs.push(format!(
                    "expected >= {min_c} chunks, got {}",
                    out.chunks.len()
                ));
            }
        }
        if let Some(max_w) = tc.max_warnings {
            if out.warnings.len() > max_w {
                errs.push(format!(
                    "expected <= {max_w} warnings, got {}: {}",
                    out.warnings.len(),
                    out.warnings.join("; ")
                ));
            }
        }

        if update_golden {
            tc.expected_normalized = Some(out.normalized);
            tc.expected_chunks = Some(out.chunks);
        } else if let Some(exp_chunks) = &tc.expected_chunks {
            if &out.chunks != exp_chunks {
                errs.push("golden chunk/token parity mismatch".to_string());
            }
            if let Some(exp_norm) = &tc.expected_normalized {
                if &out.normalized != exp_norm {
                    errs.push(format!(
                        "normalized mismatch: expected \"{exp_norm}\", got \"{}\"",
                        out.normalized
                    ));
                }
            }
        }

        if errs.is_empty() {
            passed += 1;
        } else {
            failed += 1;
            eprintln!("FAIL [{}] ({}):", tc.id, tc.category);
            for e in errs {
                eprintln!("  - {e}");
            }
        }
    }

    if update_golden {
        suite.frontend_revision = FRONTEND_REVISION.to_string();
        suite.normalizer_revision = NORMALIZER_REVISION.to_string();
        suite.vocab_version = vocab.version.clone();
        let serialized = serde_json::to_string_pretty(&suite)
            .map_err(|e| format!("Failed to serialize golden suite: {e}"))?;
        fs::write(test_path, format!("{serialized}\n"))
            .map_err(|e| format!("Failed to write {}: {e}", test_path.display()))?;
        println!(
            "Updated golden test expectations in {} ({} cases).",
            test_path.display(),
            suite.cases.len()
        );
    }

    println!(
        "Frontend golden tests ({FRONTEND_REVISION}): {passed}/{} passed, {failed} failed.",
        suite.cases.len()
    );
    Ok(if failed > 0 { 1 } else { 0 })
}

fn collect_audit_files(dir: &Path, out: &mut Vec<PathBuf>) -> io::Result<()> {
    let mut entries: Vec<_> = fs::read_dir(dir)?.collect::<io::Result<Vec<_>>>()?;
    entries.sort_by_key(|e| e.path());
    for entry in entries {
        let p = entry.path();
        if p.is_dir() {
            collect_audit_files(&p, out)?;
        } else if let Some(ext) = p.extension().and_then(|s| s.to_str()) {
            if ext.eq_ignore_ascii_case("md") || ext.eq_ignore_ascii_case("txt") {
                out.push(p);
            }
        }
    }
    Ok(())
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

fn run_audit_dir(
    dir: &Path,
    dict: &SeaDictionary,
    vocab: &VocabConfig,
) -> std::result::Result<i32, String> {
    if !dir.is_dir() {
        return Err(format!("Audit directory not found: {}", dir.display()));
    }
    let mut files = Vec::new();
    collect_audit_files(dir, &mut files)
        .map_err(|e| format!("Failed to scan {}: {e}", dir.display()))?;

    let mut total_paras = 0usize;
    let mut total_chars = 0usize;
    let mut total_chunks = 0usize;
    let mut skipped_tokens = 0usize;
    let mut punct_only_chunks = 0usize;
    let mut errors = 0usize;
    let mut warning_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut skipped_samples: Vec<String> = Vec::new();
    let mut punct_samples: Vec<String> = Vec::new();

    for file in &files {
        let raw = fs::read_to_string(file)
            .map_err(|e| format!("Failed to read {}: {e}", file.display()))?;
        total_chars += raw.chars().count();
        for para in raw.lines().map(str::trim).filter(|s| !s.is_empty()) {
            total_paras += 1;
            match phonemize_chunks(para, dict, vocab) {
                Ok(out) => {
                    total_chunks += out.chunks.len();
                    for w in &out.warnings {
                        *warning_counts.entry(w.clone()).or_insert(0) += 1;
                        if w.starts_with("Skipped unpronounceable token:") {
                            skipped_tokens += 1;
                            if skipped_samples.len() < 10 {
                                skipped_samples.push(format!("{}: {w}", file.display()));
                            }
                        }
                    }
                    for ch in &out.chunks {
                        if is_punct_only_phoneme(&ch.phonemes) {
                            punct_only_chunks += 1;
                            if punct_samples.len() < 10 {
                                punct_samples.push(format!(
                                    "{}: text={:?} phonemes={:?}",
                                    file.display(),
                                    ch.text,
                                    ch.phonemes
                                ));
                            }
                        }
                    }
                }
                Err(e) => {
                    errors += 1;
                    eprintln!("ERROR in {}: {e}", file.display());
                }
            }
        }
    }

    println!(
        "Audit ({FRONTEND_REVISION}) {}: files={}, paragraphs={}, chars={}, chunks={}",
        dir.display(),
        files.len(),
        total_paras,
        total_chars,
        total_chunks
    );
    println!(
        "Gate metrics: skipped_tokens={skipped_tokens}, punct_only_chunks={punct_only_chunks}, errors={errors}, distinct_warnings={}",
        warning_counts.len()
    );

    if !warning_counts.is_empty() {
        let mut sorted: Vec<_> = warning_counts.into_iter().collect();
        sorted.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        println!("Top warnings:");
        for (w, cnt) in sorted.into_iter().take(20) {
            println!("  {cnt}x  {w}");
        }
    }
    for s in skipped_samples {
        eprintln!("SKIPPED SAMPLE: {s}");
    }
    for s in punct_samples {
        eprintln!("PUNCT-ONLY CHUNK: {s}");
    }

    Ok(if skipped_tokens > 0 || punct_only_chunks > 0 || errors > 0 {
        1
    } else {
        0
    })
}

fn run_batch_jsonl(dict: &SeaDictionary, vocab: &VocabConfig) -> std::result::Result<i32, String> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out_lock = io::BufWriter::new(stdout.lock());

    for (line_no, line_res) in stdin.lock().lines().enumerate() {
        let line = line_res.map_err(|e| format!("Failed reading stdin: {e}"))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req: BatchInputLine = serde_json::from_str(trimmed)
            .map_err(|e| format!("Invalid JSON on line {}: {e}", line_no + 1))?;
        let res = phonemize_chunks(&req.text, dict, vocab)
            .map_err(|e| format!("Phonemize error on line {}: {e}", line_no + 1))?;
        let payload = BatchOutputLine {
            id: req.id,
            normalized: &res.normalized,
            chunks: &res.chunks,
            warnings: &res.warnings,
        };
        serde_json::to_writer(&mut out_lock, &payload)
            .map_err(|e| format!("Failed writing JSONL output: {e}"))?;
        out_lock
            .write_all(b"\n")
            .map_err(|e| format!("Failed writing newline: {e}"))?;
    }
    out_lock
        .flush()
        .map_err(|e| format!("Failed flushing stdout: {e}"))?;
    Ok(0)
}

fn main() {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("Error: {e}");
            process::exit(2);
        }
    };

    let dict_path = match resolve_dict_path(args.dict_path) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("Error: {e}");
            process::exit(2);
        }
    };

    let dict = match SeaDictionary::from_file(&dict_path) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("Error loading dictionary {}: {e}", dict_path.display());
            process::exit(2);
        }
    };

    let vocab = match args.vocab_path {
        Some(vp) => match fs::read_to_string(&vp).and_then(|s| {
            VocabConfig::from_json_str(&s)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
        }) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("Error loading vocab {}: {e}", vp.display());
                process::exit(2);
            }
        },
        None => match VocabConfig::default_vipocket_v1() {
            Ok(v) => v,
            Err(e) => {
                eprintln!("Error loading bundled vocab: {e}");
                process::exit(2);
            }
        },
    };

    let code = if let Some(test_path) = &args.test_path {
        run_test_suite(test_path, &dict, &vocab, args.update_golden)
    } else if let Some(audit_dir) = &args.audit_dir {
        run_audit_dir(audit_dir, &dict, &vocab)
    } else if let Some(text) = &args.text {
        match phonemize_chunks(text, &dict, &vocab) {
            Ok(out) => match serde_json::to_string_pretty(&out) {
                Ok(json) => {
                    println!("{json}");
                    Ok(0)
                }
                Err(e) => Err(format!("Failed serializing output: {e}")),
            },
            Err(e) => Err(format!("Phonemize error: {e}")),
        }
    } else {
        run_batch_jsonl(&dict, &vocab)
    };

    match code {
        Ok(c) => process::exit(c),
        Err(e) => {
            eprintln!("Error: {e}");
            process::exit(1);
        }
    }
}
