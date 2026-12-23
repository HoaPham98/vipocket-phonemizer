use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use serde_json::Value;
use vipocket_phonemizer::{
    phonemize_chunks_with_router, MicroRouter, SeaDictionary, VocabConfig,
};

fn locate_sea_g2p_bin() -> PathBuf {
    if let Ok(p) = std::env::var("SEA_G2P_BIN") {
        let path = PathBuf::from(p);
        if path.is_file() {
            return path;
        }
    }
    for cand in [
        "sea_g2p.bin",
        "../ViPocket-TTS/frontend/sea_g2p.bin",
        "../ViPocket-TTS/.venvs/sources/Lib/site-packages/sea_g2p/sea_g2p.bin",
    ] {
        let path = Path::new(cand);
        if path.is_file() {
            return path.to_path_buf();
        }
    }
    panic!("Could not find sea_g2p.bin; set SEA_G2P_BIN.");
}

#[test]
fn cli_jsonl_batch_round_trip() {
    let bin = env!("CARGO_BIN_EXE_vipocket-phonemizer");
    let dict_path = locate_sea_g2p_bin();
    let dict = SeaDictionary::from_file(&dict_path).expect("load dict");
    let vocab = VocabConfig::default_vipocket_v1().expect("load vocab");
    let router = MicroRouter::from_embedded().expect("load embedded router");

    let inputs = [
        ("c1", "Xin chào thế giới."),
        ("c2", "Kiểm tra API key với 150.000đ."),
        ("c3", "Anh ấy nói: \"In 1984, we ran 2000 tests.\""),
    ];

    let mut payload = String::new();
    for (id, text) in &inputs {
        let line = serde_json::json!({ "id": id, "text": text });
        payload.push_str(&line.to_string());
        payload.push('\n');
    }

    let mut child = Command::new(bin)
        .arg("--dict")
        .arg(&dict_path)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn vipocket-phonemizer");

    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(payload.as_bytes())
        .expect("write stdin");

    let output = child.wait_with_output().expect("wait cli");
    assert!(
        output.status.success(),
        "CLI failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let stdout = String::from_utf8(output.stdout).expect("utf8 stdout");
    let lines: Vec<&str> = stdout.lines().filter(|l| !l.trim().is_empty()).collect();
    assert_eq!(lines.len(), inputs.len());

    for ((id, text), line) in inputs.iter().zip(lines.iter()) {
        let parsed: Value = serde_json::from_str(line).expect("parse jsonl line");
        let (expected, _) = phonemize_chunks_with_router(text, &dict, &vocab, Some(&router))
            .expect("phonemize");
        assert_eq!(parsed["id"], *id);
        assert_eq!(parsed["normalized"], expected.normalized);
        assert_eq!(
            parsed["chunks"],
            serde_json::to_value(&expected.chunks).unwrap()
        );
        assert_eq!(
            parsed["warnings"],
            serde_json::to_value(&expected.warnings).unwrap()
        );
    }
}

#[test]
fn cli_router_flags_and_low_conf_audit() {
    let bin = env!("CARGO_BIN_EXE_vipocket-phonemizer");
    let dict_path = locate_sea_g2p_bin();

    // 1. Missing explicit --router exits with code 2
    let bad = Command::new(bin)
        .arg("--dict")
        .arg(&dict_path)
        .arg("--router")
        .arg("nonexistent_router.bin")
        .arg("--text")
        .arg("Xin chào.")
        .output()
        .expect("run missing router");
    assert_eq!(bad.status.code(), Some(2));

    // 2. --no-router forces rule-based fallback
    let no_r = Command::new(bin)
        .arg("--dict")
        .arg(&dict_path)
        .arg("--no-router")
        .arg("--text")
        .arg("Ngày 20/8, thứ Tư.")
        .output()
        .expect("run --no-router");
    assert!(no_r.status.success());
    let no_r_json: Value = serde_json::from_slice(&no_r.stdout).expect("parse --no-router json");
    assert_eq!(no_r_json["normalized"], "Ngày hai mươi tháng tám, thứ Tư.");

    // 3. Embedded router (default, no --router needed) + --audit-dir + --audit-low-conf
    let tmp_dir = std::env::temp_dir().join(format!("vipocket_router_audit_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).expect("create temp dir");
    fs::write(
        tmp_dir.join("sample.md"),
        "Bác sĩ bảo mẫu mã này khá bền.\nTỷ số 3-2 và mô hình YAML chạy 24 kHz.\n",
    )
    .expect("write sample md");
    let low_conf_path = tmp_dir.join("low_conf.jsonl");
    let telemetry_path = tmp_dir.join("telemetry.jsonl");
    let r_out = Command::new(bin)
        .arg("--dict")
        .arg(&dict_path)
        .arg("--audit-dir")
        .arg(&tmp_dir)
        .arg("--audit-low-conf")
        .arg(&low_conf_path)
        .arg("--audit-telemetry")
        .arg(&telemetry_path)
        .output()
        .expect("run embedded router audit");
    assert!(
        r_out.status.success(),
        "router audit failed: {}",
        String::from_utf8_lossy(&r_out.stderr)
    );
    let stdout = String::from_utf8_lossy(&r_out.stdout);
    assert!(stdout.contains("router=on"));
    assert!(stdout.contains("fast_path_paras=1"));
    assert!(low_conf_path.is_file());
    assert!(telemetry_path.is_file());
    let tel_raw = fs::read_to_string(&telemetry_path).expect("read telemetry.jsonl");
    let tel_lines: Vec<&str> = tel_raw.lines().filter(|l| !l.trim().is_empty()).collect();
    assert_eq!(tel_lines.len(), 1, "fast-path line must be omitted: {tel_raw}");
    let tel_json: Value = serde_json::from_str(tel_lines[0]).expect("parse telemetry jsonl");
    assert_eq!(tel_json["v"], 1);
    assert_eq!(tel_json["kind"], "trace");
    assert!(tel_json["text"].as_str().unwrap().contains("YAML"));
    assert!(tel_json["decisions"].as_array().is_some_and(|a| !a.is_empty()));
    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn cli_audit_dir_clean_passes_and_missing_fails() {
    let bin = env!("CARGO_BIN_EXE_vipocket-phonemizer");
    let dict_path = locate_sea_g2p_bin();

    let tmp_dir = std::env::temp_dir().join(format!("vipocket_audit_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).expect("create temp audit dir");
    fs::write(
        tmp_dir.join("chap01.md"),
        "# Chương 1\n\nXin chào mọi người. Hệ thống API hoạt động tốt.\n",
    )
    .expect("write temp md");

    let ok_out = Command::new(bin)
        .arg("--dict")
        .arg(&dict_path)
        .arg("--audit-dir")
        .arg(&tmp_dir)
        .output()
        .expect("run audit-dir");
    assert!(
        ok_out.status.success(),
        "Expected clean audit-dir to pass, stderr: {}",
        String::from_utf8_lossy(&ok_out.stderr)
    );
    let stdout = String::from_utf8_lossy(&ok_out.stdout);
    assert!(stdout.contains("skipped_tokens=0"));
    assert!(stdout.contains("punct_only_chunks=0"));

    let bad_out = Command::new(bin)
        .arg("--dict")
        .arg(&dict_path)
        .arg("--audit-dir")
        .arg(tmp_dir.join("nonexistent_subdir"))
        .output()
        .expect("run missing audit-dir");
    assert!(!bad_out.status.success());

    let _ = fs::remove_dir_all(&tmp_dir);
}

#[test]
fn cli_max_chunk_phonemes_override_keeps_single_chunk() {
    let bin = env!("CARGO_BIN_EXE_vipocket-phonemizer");
    let dict_path = locate_sea_g2p_bin();

    // Long Vietnamese sentence (~255 phonemes under v3.1.0) with internal comma
    let long_text = "Trong buổi họp sáng nay, chúng tôi đã thảo luận rất kỹ về kế hoạch triển khai hệ thống mới trên toàn bộ các chi nhánh phía Bắc, đồng thời xem xét lại tiến độ kiểm thử chất lượng để đảm bảo mọi tính năng hoạt động ổn định trước ngày phát hành chính thức.";

    // Default (240 limit) splits into >= 2 chunks
    let def_out = Command::new(bin)
        .arg("--dict")
        .arg(&dict_path)
        .arg("--text")
        .arg(long_text)
        .output()
        .expect("run default max chunk");
    assert!(def_out.status.success());
    let def_json: Value = serde_json::from_slice(&def_out.stdout).expect("parse default json");
    let def_chunks = def_json["chunks"].as_array().expect("chunks array");
    assert!(
        def_chunks.len() >= 2,
        "expected default 240 limit to split long sentence, got {} chunk(s)",
        def_chunks.len()
    );

    // Override (512 limit) keeps 1 chunk preserving internal commas
    let ov_out = Command::new(bin)
        .arg("--dict")
        .arg(&dict_path)
        .arg("--max-chunk-phonemes")
        .arg("512")
        .arg("--text")
        .arg(long_text)
        .output()
        .expect("run override max chunk");
    assert!(ov_out.status.success());
    let ov_json: Value = serde_json::from_slice(&ov_out.stdout).expect("parse override json");
    let ov_chunks = ov_json["chunks"].as_array().expect("chunks array");
    assert_eq!(
        ov_chunks.len(),
        1,
        "expected --max-chunk-phonemes 512 to emit 1 chunk, got {}",
        ov_chunks.len()
    );
    let ph = ov_chunks[0]["phonemes"].as_str().expect("phonemes string");
    assert!(
        ph.contains(','),
        "expected internal comma preserved in single chunk: {ph}"
    );
}
