use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use vipocket_phonemizer::{
    build_router_telemetry, phonemize_chunks_with_router, phonemize_chunks_with_telemetry,
    MicroRouter, RouterTelemetryHub, RouterTelemetryKind, RouterTelemetryRecord, SeaDictionary,
    VocabConfig, FRONTEND_REVISION, ROUTER_TELEMETRY_MAX_CHARS, ROUTER_TELEMETRY_SCHEMA_VERSION,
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
fn fast_path_returns_none_for_trace_and_some_for_flag() {
    let dict = SeaDictionary::from_file(&locate_sea_g2p_bin()).expect("load dict");
    let vocab = VocabConfig::default_vipocket_v1().expect("load vocab");
    let router = MicroRouter::from_embedded().expect("load embedded router");

    let text = "Bác sĩ bảo mẫu mã này khá bền.";
    let (out, route) = phonemize_chunks_with_router(text, &dict, &vocab, Some(&router))
        .expect("phonemize fast-path");
    assert!(route.as_ref().expect("route").is_fast_path());

    let trace = build_router_telemetry(
        text,
        &out,
        route.as_ref(),
        Some(&router),
        Some(&dict),
        RouterTelemetryKind::Trace,
        false,
        None,
    );
    assert!(trace.is_none(), "fast-path must emit no Trace record");

    let flag = build_router_telemetry(
        text,
        &out,
        route.as_ref(),
        Some(&router),
        Some(&dict),
        RouterTelemetryKind::Flag,
        true,
        Some("sai thanh"),
    )
    .expect("Flag record must always be emitted");
    assert_eq!(flag.v, ROUTER_TELEMETRY_SCHEMA_VERSION);
    assert_eq!(flag.kind, RouterTelemetryKind::Flag);
    assert!(flag.phonemes.as_deref().is_some_and(|p| !p.is_empty()));
    assert_eq!(flag.note.as_deref(), Some("sai thanh"));
    assert!(!flag.rule_disagree);
    assert_eq!(flag.min_conf, 1.0);
    assert_eq!(flag.router_sha.len(), 8);
    assert_eq!(flag.frontend_rev, FRONTEND_REVISION);

    let line = flag.to_jsonl();
    assert!(!line.contains('\n'));
    let parsed: RouterTelemetryRecord = serde_json::from_str(&line).expect("parse jsonl");
    assert_eq!(parsed, flag);
}

#[test]
fn routed_trace_preserves_numbers_flags_disagreement_and_truncates() {
    let dict = SeaDictionary::from_file(&locate_sea_g2p_bin()).expect("load dict");
    let vocab = VocabConfig::default_vipocket_v1().expect("load vocab");
    let router = MicroRouter::from_embedded().expect("load embedded router");

    let text = "Giá 150.000đ và phim CT năm 1984.";
    let (out, route) = phonemize_chunks_with_router(text, &dict, &vocab, Some(&router))
        .expect("phonemize routed");
    let rec = build_router_telemetry(
        text,
        &out,
        route.as_ref(),
        Some(&router),
        Some(&dict),
        RouterTelemetryKind::Trace,
        false,
        None,
    )
    .expect("routed sentence must produce Trace");

    assert_eq!(rec.kind, RouterTelemetryKind::Trace);
    assert!(!rec.decisions.is_empty());
    assert!(rec.phonemes.is_none());
    assert!(rec.truncated.is_none());
    assert!(rec.min_conf >= 0.0 && rec.min_conf <= 1.0);
    let jsonl = rec.to_jsonl();
    assert!(jsonl.contains("150.000đ"));
    assert!(jsonl.contains("1984"));
    assert!(jsonl.contains("\"kind\":\"trace\""));
    assert!(!jsonl.contains("\"ts\":"));

    // rule_disagree detection on known divergence ("## Phần 1")
    let phan = "## Phần 1";
    let (p_out, p_route) = phonemize_chunks_with_router(phan, &dict, &vocab, Some(&router))
        .expect("phonemize phan");
    let p_rec = build_router_telemetry(
        phan,
        &p_out,
        p_route.as_ref(),
        Some(&router),
        Some(&dict),
        RouterTelemetryKind::Trace,
        false,
        None,
    )
    .expect("phan trace");
    assert!(p_rec.rule_disagree, "expected rule_disagree on ## Phần 1");

    // UTF-8-safe 800-char truncation on Vietnamese text
    let long_text = "bà ".repeat(300);
    let (l_out, l_route) = phonemize_chunks_with_router(&long_text, &dict, &vocab, Some(&router))
        .expect("phonemize long");
    let l_rec = build_router_telemetry(
        &long_text,
        &l_out,
        l_route.as_ref(),
        Some(&router),
        Some(&dict),
        RouterTelemetryKind::Flag,
        true,
        None,
    )
    .expect("long flag");
    assert_eq!(l_rec.truncated, Some(true));
    assert_eq!(l_rec.text.chars().count(), ROUTER_TELEMETRY_MAX_CHARS);
}

#[test]
fn hub_fanout_unsubscribe_reentrancy_and_isolation() {
    let dict = SeaDictionary::from_file(&locate_sea_g2p_bin()).expect("load dict");
    let vocab = VocabConfig::default_vipocket_v1().expect("load vocab");
    let router = MicroRouter::from_embedded().expect("load embedded router");

    let hub_a = Arc::new(RouterTelemetryHub::new());
    let hub_b = Arc::new(RouterTelemetryHub::new());

    let seen_1 = Arc::new(Mutex::new(Vec::<String>::new()));
    let seen_2 = Arc::new(Mutex::new(Vec::<String>::new()));
    let seen_b = Arc::new(Mutex::new(Vec::<String>::new()));

    let s1 = seen_1.clone();
    let sub_1 = hub_a.subscribe(Arc::new(move |rec: &RouterTelemetryRecord| {
        s1.lock().unwrap().push(rec.text.clone());
    }));
    let s2 = seen_2.clone();
    let hub_for_reentry = hub_a.clone();
    let _sub_2 = hub_a.subscribe(Arc::new(move |rec: &RouterTelemetryRecord| {
        s2.lock().unwrap().push(rec.text.clone());
        // Re-entrant check: must not deadlock
        let _ = hub_for_reentry.subscriber_count();
    }));
    let sb = seen_b.clone();
    let _sub_b = hub_b.subscribe(Arc::new(move |rec: &RouterTelemetryRecord| {
        sb.lock().unwrap().push(rec.text.clone());
    }));

    assert_eq!(hub_a.subscriber_count(), 2);
    assert_eq!(hub_b.subscriber_count(), 1);

    // Fast-path emits 0 records
    let (_, _, rec_fp) = phonemize_chunks_with_telemetry(
        "Bác sĩ bảo mẫu mã này khá bền.",
        &dict,
        &vocab,
        Some(&router),
        Some(hub_a.as_ref()),
    )
    .expect("fast-path");
    assert!(rec_fp.is_none());
    assert!(seen_1.lock().unwrap().is_empty());
    assert!(seen_2.lock().unwrap().is_empty());

    // Routed emits 1 record to both subscribers on hub_a, 0 on hub_b
    let (_, _, rec_1) = phonemize_chunks_with_telemetry(
        "Bác sĩ xem phim CT rồi kết luận.",
        &dict,
        &vocab,
        Some(&router),
        Some(hub_a.as_ref()),
    )
    .expect("routed 1");
    assert!(rec_1.is_some());
    assert_eq!(seen_1.lock().unwrap().len(), 1);
    assert_eq!(seen_2.lock().unwrap().len(), 1);
    assert!(seen_b.lock().unwrap().is_empty());

    assert!(hub_a.unsubscribe(sub_1));
    assert!(!hub_a.unsubscribe(sub_1));
    assert_eq!(hub_a.subscriber_count(), 1);

    let _ = phonemize_chunks_with_telemetry(
        "Giá bán 150.000đ tại Hà Nội.",
        &dict,
        &vocab,
        Some(&router),
        Some(hub_a.as_ref()),
    )
    .expect("routed 2");
    assert_eq!(seen_1.lock().unwrap().len(), 1);
    assert_eq!(seen_2.lock().unwrap().len(), 2);
    assert!(seen_b.lock().unwrap().is_empty());
}

#[test]
fn hub_streams_non_blocking_over_mpsc_across_threads() {
    let dict = SeaDictionary::from_file(&locate_sea_g2p_bin()).expect("load dict");
    let vocab = VocabConfig::default_vipocket_v1().expect("load vocab");
    let router = MicroRouter::from_embedded().expect("load embedded router");

    let hub = Arc::new(RouterTelemetryHub::new());
    let (tx, rx) = std::sync::mpsc::channel::<String>();
    let sub_id = hub.subscribe(Arc::new(move |rec: &RouterTelemetryRecord| {
        let _ = tx.send(rec.to_jsonl());
    }));

    // Consumer thread simulates an async host shipper / writer draining the stream.
    let consumer = std::thread::spawn(move || {
        let mut received = Vec::new();
        while let Ok(line) = rx.recv() {
            let parsed: RouterTelemetryRecord =
                serde_json::from_str(&line).expect("valid streamed JSONL");
            received.push(parsed);
        }
        received
    });

    let inputs = [
        "Bác sĩ bảo mẫu mã này khá bền.",        // fast-path -> skipped
        "Bác sĩ xem phim CT rồi kết luận.",     // routed #1
        "## Phần 1",                            // routed #2 (rule_disagree)
        "Giá bán 150.000đ tại Hà Nội.",         // routed #3
    ];
    for text in inputs {
        let _ = phonemize_chunks_with_telemetry(
            text,
            &dict,
            &vocab,
            Some(&router),
            Some(hub.as_ref()),
        )
        .expect("phonemize stream input");
    }

    // Dropping the subscription drops the Sender clone inside the sink, closing the stream cleanly.
    assert!(hub.unsubscribe(sub_id));
    assert_eq!(hub.subscriber_count(), 0);

    let streamed = consumer.join().expect("consumer thread finished cleanly");
    assert_eq!(streamed.len(), 3, "only routed utterances should stream");
    assert!(streamed[0].text.contains("CT"));
    assert!(streamed[1].rule_disagree);
    assert!(streamed[2].text.contains("150.000đ"));
}
