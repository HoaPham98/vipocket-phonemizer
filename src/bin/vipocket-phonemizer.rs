use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::process;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use vipocket_phonemizer::{
    build_router_telemetry, phonemize_chunks_with_router, FrontendChunk, MicroRouter,
    RouterTelemetryKind, SeaDictionary, SpanDecision, VocabConfig, FRONTEND_REVISION,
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

#[derive(Debug, Serialize)]
struct RouterDecisionLine<'a> {
    id: Value,
    num_candidates: usize,
    decisions: &'a [SpanDecision],
}

#[derive(Debug, Serialize)]
struct LowConfEntry<'a> {
    file: &'a str,
    text: &'a str,
    surface: &'a str,
    cand_type: &'a str,
    label: &'a str,
    confidence: f32,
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
    router_path: Option<PathBuf>,
    no_router: bool,
    max_chunk_phonemes: Option<usize>,
    text: Option<String>,
    test_path: Option<PathBuf>,
    update_golden: bool,
    audit_dir: Option<PathBuf>,
    audit_low_conf: Option<PathBuf>,
    audit_telemetry: Option<PathBuf>,
    dump_router_decisions: bool,
    bench_jsonl: Option<PathBuf>,
}

fn print_usage() {
    println!(
        "Usage: vipocket-phonemizer [--dict path/to/sea_g2p.bin] [--vocab path/to/vocab.json] \
         [--router path/to/router_v1.bin | --no-router] [--max-chunk-phonemes N] [--text \"...\"] \
         [--test test_cases.json [--update-golden]] [--audit-dir dir [--audit-low-conf out.jsonl] [--audit-telemetry telemetry.jsonl]] \
         [--dump-router-decisions] [--bench-jsonl file.jsonl]"
    );
}

fn parse_args() -> std::result::Result<CliArgs, String> {
    let mut args = env::args().skip(1);
    let mut out = CliArgs {
        dict_path: None,
        vocab_path: None,
        router_path: None,
        no_router: false,
        max_chunk_phonemes: None,
        text: None,
        test_path: None,
        update_golden: false,
        audit_dir: None,
        audit_low_conf: None,
        audit_telemetry: None,
        dump_router_decisions: false,
        bench_jsonl: None,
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
            "--router" => {
                let val = args
                    .next()
                    .ok_or_else(|| "Missing value for --router".to_string())?;
                out.router_path = Some(PathBuf::from(val));
            }
            "--no-router" => {
                out.no_router = true;
            }
            "--max-chunk-phonemes" => {
                let val = args
                    .next()
                    .ok_or_else(|| "Missing value for --max-chunk-phonemes".to_string())?;
                let parsed = val
                    .parse::<usize>()
                    .map_err(|_| format!("Invalid integer for --max-chunk-phonemes: {val}"))?;
                if parsed == 0 {
                    return Err("--max-chunk-phonemes must be > 0".to_string());
                }
                out.max_chunk_phonemes = Some(parsed);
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
            "--audit-low-conf" => {
                let val = args
                    .next()
                    .ok_or_else(|| "Missing value for --audit-low-conf".to_string())?;
                out.audit_low_conf = Some(PathBuf::from(val));
            }
            "--audit-telemetry" => {
                let val = args
                    .next()
                    .ok_or_else(|| "Missing value for --audit-telemetry".to_string())?;
                out.audit_telemetry = Some(PathBuf::from(val));
            }
            "--dump-router-decisions" => {
                out.dump_router_decisions = true;
            }
            "--bench-jsonl" => {
                let val = args
                    .next()
                    .ok_or_else(|| "Missing value for --bench-jsonl".to_string())?;
                out.bench_jsonl = Some(PathBuf::from(val));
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

fn resolve_router(
    explicit: Option<PathBuf>,
    no_router: bool,
    dict_path: &Path,
) -> std::result::Result<Option<MicroRouter>, String> {
    if no_router {
        return Ok(None);
    }
    if let Some(p) = explicit {
        if !p.is_file() {
            return Err(format!("Router binary not found: {}", p.display()));
        }
        return MicroRouter::from_file(&p)
            .map(Some)
            .map_err(|e| format!("Error loading router {}: {e}", p.display()));
    }
    if let Ok(env_p) = env::var("ROUTER_BIN") {
        let p = PathBuf::from(&env_p);
        if !p.is_file() {
            return Err(format!("ROUTER_BIN not found: {}", p.display()));
        }
        return MicroRouter::from_file(&p)
            .map(Some)
            .map_err(|e| format!("Error loading router {}: {e}", p.display()));
    }
    let mut candidates = Vec::new();
    if let Some(dir) = dict_path.parent() {
        candidates.push(dir.join("router_v1.bin"));
    }
    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("router_v1.bin"));
        }
    }
    candidates.push(PathBuf::from("router_v1.bin"));
    candidates.push(PathBuf::from("outputs/router_v1/router_v1.bin"));
    for cand in candidates {
        if cand.is_file() {
            return MicroRouter::from_file(&cand)
                .map(Some)
                .map_err(|e| format!("Error loading router {}: {e}", cand.display()));
        }
    }
    MicroRouter::from_embedded()
        .map(Some)
        .map_err(|e| format!("Error loading embedded router: {e}"))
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
    router: Option<&MicroRouter>,
    update_golden: bool,
) -> std::result::Result<i32, String> {
    let raw = fs::read_to_string(test_path)
        .map_err(|e| format!("Failed to read {}: {e}", test_path.display()))?;
    let mut suite: GoldenTestFile = serde_json::from_str(&raw)
        .map_err(|e| format!("Failed to parse {}: {e}", test_path.display()))?;

    let mut passed = 0usize;
    let mut failed = 0usize;

    for tc in &mut suite.cases {
        let (out, _rr) = phonemize_chunks_with_router(&tc.text, dict, vocab, router)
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
    router: Option<&MicroRouter>,
    low_conf_path: Option<&Path>,
    telemetry_path: Option<&Path>,
) -> std::result::Result<i32, String> {
    if !dir.is_dir() {
        return Err(format!("Audit directory not found: {}", dir.display()));
    }
    let mut files = Vec::new();
    collect_audit_files(dir, &mut files)
        .map_err(|e| format!("Failed to scan {}: {e}", dir.display()))?;

    let mut low_conf_writer = match low_conf_path {
        Some(p) => {
            if let Some(parent) = p.parent() {
                if !parent.as_os_str().is_empty() {
                    let _ = fs::create_dir_all(parent);
                }
            }
            let f = fs::File::create(p)
                .map_err(|e| format!("Failed to create low-conf log {}: {e}", p.display()))?;
            Some(io::BufWriter::new(f))
        }
        None => None,
    };

    let mut telemetry_writer = match telemetry_path {
        Some(p) => {
            if let Some(parent) = p.parent() {
                if !parent.as_os_str().is_empty() {
                    let _ = fs::create_dir_all(parent);
                }
            }
            let f = fs::File::create(p)
                .map_err(|e| format!("Failed to create telemetry log {}: {e}", p.display()))?;
            Some(io::BufWriter::new(f))
        }
        None => None,
    };

    let mut total_paras = 0usize;
    let mut total_chars = 0usize;
    let mut total_chunks = 0usize;
    let mut skipped_tokens = 0usize;
    let mut punct_only_chunks = 0usize;
    let mut errors = 0usize;
    let mut low_conf_count = 0usize;
    let mut fast_path_paras = 0usize;
    let mut warning_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut skipped_samples: Vec<String> = Vec::new();
    let mut punct_samples: Vec<String> = Vec::new();

    for file in &files {
        let file_disp = file.display().to_string();
        let raw = fs::read_to_string(file)
            .map_err(|e| format!("Failed to read {}: {e}", file.display()))?;
        total_chars += raw.chars().count();
        for para in raw.lines().map(str::trim).filter(|s| !s.is_empty()) {
            total_paras += 1;
            match phonemize_chunks_with_router(para, dict, vocab, router) {
                Ok((out, rr_opt)) => {
                    if let Some(rr) = rr_opt {
                        if let Some(tw) = telemetry_writer.as_mut() {
                            if let Some(rec) = build_router_telemetry(
                                para,
                                &out,
                                Some(&rr),
                                router,
                                Some(dict),
                                RouterTelemetryKind::Trace,
                                false,
                                None,
                            ) {
                                tw.write_all(rec.to_jsonl().as_bytes())
                                    .map_err(|e| format!("Failed writing telemetry JSONL: {e}"))?;
                                tw.write_all(b"\n")
                                    .map_err(|e| format!("Failed writing telemetry newline: {e}"))?;
                            }
                        }
                        if rr.is_fast_path() {
                            fast_path_paras += 1;
                        }
                        for dec in &rr.decisions {
                            if dec.confidence < 0.75 {
                                low_conf_count += 1;
                                if let Some(w) = low_conf_writer.as_mut() {
                                    let entry = LowConfEntry {
                                        file: &file_disp,
                                        text: para,
                                        surface: &dec.text,
                                        cand_type: dec.cand_type.as_str(),
                                        label: dec.label.as_str(),
                                        confidence: dec.confidence,
                                    };
                                    serde_json::to_writer(&mut *w, &entry)
                                        .map_err(|e| format!("Failed writing low-conf JSONL: {e}"))?;
                                    w.write_all(b"\n")
                                        .map_err(|e| format!("Failed writing low-conf newline: {e}"))?;
                                }
                            }
                        }
                    }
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
    if let Some(mut w) = low_conf_writer {
        w.flush().map_err(|e| format!("Failed flushing low-conf log: {e}"))?;
    }
    if let Some(mut w) = telemetry_writer {
        w.flush().map_err(|e| format!("Failed flushing telemetry log: {e}"))?;
    }

    println!(
        "Audit ({FRONTEND_REVISION}, router={}) {}: files={}, paragraphs={}, chars={}, chunks={}",
        if router.is_some() { "on" } else { "off" },
        dir.display(),
        files.len(),
        total_paras,
        total_chars,
        total_chunks
    );
    println!(
        "Gate metrics: skipped_tokens={skipped_tokens}, punct_only_chunks={punct_only_chunks}, errors={errors}, distinct_warnings={}, fast_path_paras={fast_path_paras}, low_conf_lt_0_75={low_conf_count}",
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

fn run_batch_jsonl(
    dict: &SeaDictionary,
    vocab: &VocabConfig,
    router: Option<&MicroRouter>,
) -> std::result::Result<i32, String> {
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
        let (res, _rr) = phonemize_chunks_with_router(&req.text, dict, vocab, router)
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

fn run_dump_router_decisions(
    dict: &SeaDictionary,
    router: Option<&MicroRouter>,
) -> std::result::Result<i32, String> {
    let r = router.ok_or_else(|| "Router must be loaded for --dump-router-decisions".to_string())?;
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
        let rr = r.route_sentence(&req.text, Some(dict));
        let payload = RouterDecisionLine {
            id: req.id,
            num_candidates: rr.num_candidates,
            decisions: &rr.decisions,
        };
        serde_json::to_writer(&mut out_lock, &payload)
            .map_err(|e| format!("Failed writing decision JSONL: {e}"))?;
        out_lock
            .write_all(b"\n")
            .map_err(|e| format!("Failed writing newline: {e}"))?;
    }
    out_lock
        .flush()
        .map_err(|e| format!("Failed flushing stdout: {e}"))?;
    Ok(0)
}

fn read_vm_hwm_kb() -> Option<u64> {
    let s = fs::read_to_string("/proc/self/status").ok()?;
    for line in s.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            return rest.split_whitespace().next()?.parse::<u64>().ok();
        }
    }
    None
}

fn run_bench_jsonl(
    bench_path: &Path,
    dict: &SeaDictionary,
    vocab: &VocabConfig,
    router: Option<&MicroRouter>,
) -> std::result::Result<i32, String> {
    let raw = fs::read_to_string(bench_path)
        .map_err(|e| format!("Failed reading {}: {e}", bench_path.display()))?;
    let texts: Vec<String> = raw
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let req: BatchInputLine = serde_json::from_str(l)
                .map_err(|e| format!("Invalid JSON in bench file: {e}"))?;
            Ok(req.text)
        })
        .collect::<std::result::Result<Vec<_>, String>>()?;
    if texts.is_empty() {
        return Err("Bench file is empty".to_string());
    }

    // Warmup
    for t in texts.iter().take(10) {
        let _ = phonemize_chunks_with_router(t, dict, vocab, router);
    }

    let mut lat_us: Vec<f64> = Vec::with_capacity(texts.len());
    let mut fast_path = 0usize;
    let total_start = std::time::Instant::now();
    for t in &texts {
        let t0 = std::time::Instant::now();
        let (_out, rr) = phonemize_chunks_with_router(t, dict, vocab, router)
            .map_err(|e| format!("Bench phonemize error: {e}"))?;
        lat_us.push(t0.elapsed().as_secs_f64() * 1e6);
        if rr.as_ref().is_some_and(|r| r.is_fast_path()) {
            fast_path += 1;
        }
    }
    let total_ms = total_start.elapsed().as_secs_f64() * 1e3;
    lat_us.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = lat_us.len();
    let mean_ms = (lat_us.iter().sum::<f64>() / n as f64) / 1000.0;
    let p50_ms = lat_us[n / 2] / 1000.0;
    let p95_ms = lat_us[(n * 95) / 100] / 1000.0;
    let rss_mb = read_vm_hwm_kb().map(|kb| (kb as f64) / 1024.0);

    let out = serde_json::json!({
        "router_enabled": router.is_some(),
        "sentences": n,
        "fast_path_sentences": fast_path,
        "total_ms": (total_ms * 100.0).round() / 100.0,
        "mean_ms": (mean_ms * 1000.0).round() / 1000.0,
        "p50_ms": (p50_ms * 1000.0).round() / 1000.0,
        "p95_ms": (p95_ms * 1000.0).round() / 1000.0,
        "vm_hwm_mb": rss_mb.map(|v| (v * 100.0).round() / 100.0),
    });
    println!("{}", serde_json::to_string_pretty(&out).unwrap());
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

    let router = match resolve_router(args.router_path, args.no_router, &dict_path) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("Error: {e}");
            process::exit(2);
        }
    };

    let mut vocab = match args.vocab_path {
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

    if let Some(max_p) = args.max_chunk_phonemes {
        vocab.max_chunk_phonemes = max_p;
        if vocab.max_chunk_chars < max_p {
            vocab.max_chunk_chars = max_p;
        }
    }

    let code = if args.dump_router_decisions {
        run_dump_router_decisions(&dict, router.as_ref())
    } else if let Some(bench_path) = &args.bench_jsonl {
        run_bench_jsonl(bench_path, &dict, &vocab, router.as_ref())
    } else if let Some(test_path) = &args.test_path {
        run_test_suite(test_path, &dict, &vocab, router.as_ref(), args.update_golden)
    } else if let Some(audit_dir) = &args.audit_dir {
        run_audit_dir(
            audit_dir,
            &dict,
            &vocab,
            router.as_ref(),
            args.audit_low_conf.as_deref(),
            args.audit_telemetry.as_deref(),
        )
    } else if let Some(text) = &args.text {
        match phonemize_chunks_with_router(text, &dict, &vocab, router.as_ref()) {
            Ok((out, _rr)) => match serde_json::to_string_pretty(&out) {
                Ok(json) => {
                    println!("{json}");
                    Ok(0)
                }
                Err(e) => Err(format!("Failed serializing output: {e}")),
            },
            Err(e) => Err(format!("Phonemize error: {e}")),
        }
    } else {
        run_batch_jsonl(&dict, &vocab, router.as_ref())
    };

    match code {
        Ok(c) => process::exit(c),
        Err(e) => {
            eprintln!("Error: {e}");
            process::exit(1);
        }
    }
}
