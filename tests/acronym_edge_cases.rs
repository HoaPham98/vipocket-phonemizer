use std::path::{Path, PathBuf};

use vipocket_phonemizer::{phonemize_chunks, SeaDictionary, VocabConfig};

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
    panic!("Could not find sea_g2p.bin");
}

fn load_ctx() -> (SeaDictionary, VocabConfig) {
    let dict = SeaDictionary::from_file(&locate_sea_g2p_bin()).expect("load sea_g2p.bin");
    let vocab = VocabConfig::default_vipocket_v1().expect("load vocab.json");
    (dict, vocab)
}

fn run_one(dict: &SeaDictionary, vocab: &VocabConfig, text: &str) -> (String, Vec<String>, Vec<i64>) {
    let res = phonemize_chunks(text, dict, vocab).expect("phonemize_chunks");
    let phones = res
        .chunks
        .iter()
        .map(|c| c.phonemes.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    let mut toks = Vec::new();
    for c in &res.chunks {
        for &id in &c.tokens {
            assert!(
                (0..84).contains(&id),
                "token id {id} out of 84-token vocab for {text}"
            );
            toks.push(id);
        }
    }
    (phones, res.warnings, toks)
}

#[test]
fn two_letter_acronyms_spell_by_default() {
    let (dict, vocab) = load_ctx();
    let cases = [
        ("IQ", "ˌaɪ kjˈuː"),
        ("EQ", "ˌiː kjˈuː"),
        ("AQ", "ˌeɪ kjˈuː"),
        ("IT", "ˌaɪ tˈiː"),
        ("AR", "ˌeɪ ˈɑːɹ"),
        ("QA", "kjˌuː ˈeɪ"),
        ("US", "jˌuː ˈɛs"),
        ("UK", "jˌuː kˈeɪ"),
        ("EU", "ˌiː jˈuː"),
        ("UN", "jˌuː ˈɛn"),
        ("HR", "ˌeɪʧ ˈɑːɹ"),
        ("PR", "pˌiː ˈɑːɹ"),
        ("CV", "sˌiː vˈiː"),
        ("VR", "vˌiː ˈɑːɹ"),
        ("PM", "pˌiː ˈɛm"),
        ("PO", "pˌiː ˈoʊ"),
        ("BA", "bˌiː ˈeɪ"),
        ("BI", "bˌiː ˈaɪ"),
        ("ML", "ˌɛm ˈɛl"),
        ("DL", "dˌiː ˈɛl"),
        ("DB", "dˌiː bˈiː"),
        ("OS", "ˌoʊ ˈɛs"),
        ("IP", "ˌaɪ pˈiː"),
        ("PC", "pˌiː sˈiː"),
        ("TV", "tˌiː vˈiː"),
        ("EV", "ˌiː vˈiː"),
        ("UV", "jˌuː vˈiː"),
        ("HD", "ˌeɪʧ dˈiː"),
        ("SD", "ˌɛs dˈiː"),
        ("CD", "sˌiː dˈiː"),
    ];
    for (acro, expected) in cases {
        let sentence = format!("Chỉ số {acro} trong báo cáo.");
        let (ph, warnings, _) = run_one(&dict, &vocab, &sentence);
        assert!(
            ph.contains(expected),
            "Expected {acro} in '{sentence}' to contain '{expected}', got '{ph}'"
        );
        assert!(
            warnings.is_empty(),
            "Unexpected warnings for '{sentence}': {warnings:?}"
        );
    }
}

#[test]
fn three_letter_acronyms_spell_by_default() {
    let (dict, vocab) = load_ctx();
    let cases = [
        ("CEO", "sˌiː ˌiː ˈoʊ"),
        ("CTO", "sˌiː tˌiː ˈoʊ"),
        ("CFO", "sˌiː ˌɛf ˈoʊ"),
        ("KPI", "kˌeɪ pˌiː ˈaɪ"),
        ("ROI", "ˌɑːɹ ˌoʊ ˈaɪ"),
        ("MBA", "ˌɛm bˌiː ˈeɪ"),
        ("DNA", "dˌiː ˌɛn ˈeɪ"),
        ("RNA", "ˌɑːɹ ˌɛn ˈeɪ"),
        ("GDP", "ʤˌiː dˌiː pˈiː"),
        ("WHO", "dˌʌbəljuː ˌeɪʧ ˈoʊ"),
        ("WTO", "dˌʌbəljuː tˌiː ˈoʊ"),
        ("NGO", "ˌɛn ʤˌiː ˈoʊ"),
        ("VPN", "vˌiː pˌiː ˈɛn"),
        ("SSH", "ˌɛs ˌɛs ˈeɪʧ"),
        ("DNS", "dˌiː ˌɛn ˈɛs"),
        ("CLI", "sˌiː ˌɛl ˈaɪ"),
        ("GUI", "ʤˌiː jˌuː ˈaɪ"),
        ("PDF", "pˌiː dˌiː ˈɛf"),
    ];
    for (acro, expected) in cases {
        let sentence = format!("Tài liệu {acro} mới.");
        let (ph, warnings, _) = run_one(&dict, &vocab, &sentence);
        assert!(
            ph.contains(expected),
            "Expected {acro} in '{sentence}' to contain '{expected}', got '{ph}'"
        );
        assert!(
            warnings.is_empty(),
            "Unexpected warnings for '{sentence}': {warnings:?}"
        );
    }
}

#[test]
fn pronounceable_exceptions_are_not_spelled() {
    let (dict, vocab) = load_ctx();
    let cases = [
        ("Mọi thứ OK rồi.", "oʊkˈeɪ"),
        ("Dung lượng RAM lớn.", "ɹˈæm"),
        ("Bộ nhớ ROM máy.", "ɹˈɑːm"),
        ("Thẻ SIM điện thoại.", "sˈɪm"),
        ("Cài đặt APP mới.", "ˈæp"),
        ("Nhập mã PIN đi.", "pˈɪn"),
        ("Bản PRO và MAX rất tốt.", "pɹˈoʊ"),
        ("Cơ quan NASA phóng tàu.", "nˈæsɐ"),
    ];
    for (sentence, expected_substr) in cases {
        let (ph, warnings, _) = run_one(&dict, &vocab, sentence);
        assert!(
            ph.contains(expected_substr),
            "Expected '{sentence}' to contain '{expected_substr}', got '{ph}'"
        );
        assert!(
            warnings.is_empty(),
            "Unexpected warnings for '{sentence}': {warnings:?}"
        );
    }
    // Also ensure PIN/PRO/MAX/MIN/LAB/HUB/BOT/WEB/NET are not spelled as separate letters
    for tok in ["PIN", "PRO", "MAX", "MIN", "LAB", "HUB", "BOT", "WEB", "NET"] {
        let sentence = format!("Hệ thống {tok} ổn định.");
        let (ph, _, _) = run_one(&dict, &vocab, &sentence);
        assert!(
            !ph.contains("pˌiː") && !ph.contains("ˌɛm ˌeɪ") && !ph.contains("ˌɛl ˌeɪ"),
            "Pronounceable token {tok} should not be spelled letter-by-letter, got '{ph}'"
        );
    }
}

#[test]
fn roman_numerals_after_ordinal_read_vietnamese() {
    let (dict, vocab) = load_ctx();
    for (sentence, forbidden) in [
        ("Đọc chương IV của sách.", "ˌaɪ vˈiː"),
        ("Trong thế kỷ XX vừa qua.", "ˌɛks ˈɛks"),
        ("Xem phần II tài liệu.", "ˌaɪ ˈaɪ"),
        ("Lần thứ IX tổ chức.", "ˌaɪ ˈɛks"),
    ] {
        let (ph, _, _) = run_one(&dict, &vocab, sentence);
        assert!(
            !ph.contains(forbidden),
            "Roman numeral in '{sentence}' should read Vietnamese, not '{forbidden}', got '{ph}'"
        );
    }
}

#[test]
fn all_caps_headings_do_not_spell_normal_words_but_keep_explicit_acronyms() {
    let (dict, vocab) = load_ctx();
    let (ph_vi, _, _) = run_one(&dict, &vocab, "CHƯƠNG II: TÓM TẮT BÀI HỌC");
    assert!(
        !ph_vi.contains("ˌaɪ ˈaɪ"),
        "ALL-CAPS VI heading should read Roman II naturally, got '{ph_vi}'"
    );

    let (ph_en, _, _) = run_one(&dict, &vocab, "THE ART OF WAR");
    assert!(
        !ph_en.contains("tˌiː ˌeɪʧ") && !ph_en.contains("ˌoʊ ˈɛf"),
        "ALL-CAPS EN heading should read words naturally, got '{ph_en}'"
    );

    let (ph_mix, _, _) = run_one(&dict, &vocab, "CHƯƠNG II: CHỈ SỐ IQ VÀ AI");
    assert!(
        ph_mix.contains("ˌaɪ kjˈuː"),
        "Explicit acronym IQ in ALL-CAPS heading should still spell, got '{ph_mix}'"
    );
    assert!(
        ph_mix.contains("ˌeɪ ˈaɪ"),
        "Explicit acronym AI in ALL-CAPS heading should still spell, got '{ph_mix}'"
    );
}

#[test]
fn plural_acronyms_spell_with_english_plural_suffix() {
    let (dict, vocab) = load_ctx();
    for (sentence, expected) in [
        ("Các bài đo IQs khác nhau.", "ˌaɪ kjˈuːz"),
        ("Nhiều hồ sơ CVs gửi tới.", "sˌiː vˈiːz"),
        ("Tích hợp APIs và GPUs.", "ˌeɪ pˌiː ˈaɪz"),
        ("Xuất file PDFs nhanh.", "pˌiː dˌiː ˈɛfs"),
    ] {
        let (ph, _, _) = run_one(&dict, &vocab, sentence);
        assert!(
            ph.contains(expected),
            "Expected '{sentence}' to contain '{expected}', got '{ph}'"
        );
    }
}

#[test]
fn vietnamese_strips_secondary_stress_while_english_keeps_it() {
    let (dict, vocab) = load_ctx();
    let vi_cases = [
        "Giải quyết triệt để lỗi này.",
        "Sự kiên trì làm nên thành công.",
        "Bạn hãy để ý chi tiết nhỏ.",
        "Việc ngủ đủ rất cần thiết để cơ thể phục hồi.",
        "Giọng của em rất rõ.",
        "Bọn em đang làm việc.",
        "Tra cứu từ điển tiếng Việt và đọc sách là thói quen tốt.",
    ];
    for sentence in vi_cases {
        let (ph, warnings, _) = run_one(&dict, &vocab, sentence);
        assert!(
            !ph.contains('ˌ'),
            "Expected zero 'ˌ' in Vietnamese sentence '{sentence}', got '{ph}'"
        );
        if sentence.contains("triệt để") {
            assert!(
                ph.contains("dˈe↓"),
                "Expected 'để' promoted to primary stress dˈe↓ in '{sentence}', got '{ph}'"
            );
        }
        if sentence.contains("làm nên") {
            assert!(
                ph.contains("nˈen"),
                "Expected 'nên' promoted to primary stress nˈen in '{sentence}', got '{ph}'"
            );
        }
        assert!(
            warnings.is_empty(),
            "Unexpected warnings for '{sentence}': {warnings:?}"
        );
    }

    let en_cases = [
        ("Chỉ số IQ cao.", "ˌaɪ kjˈuː"),
        ("Vị trí QA mới.", "kjˌuː ˈeɪ"),
        ("Học kubernetes và antigravity.", "kˌuːbɚnˈɛtiːz"),
    ];
    for (sentence, expected_with_sec) in en_cases {
        let (ph, warnings, _) = run_one(&dict, &vocab, sentence);
        assert!(
            ph.contains(expected_with_sec),
            "Expected English/acronym secondary stress '{expected_with_sec}' in '{sentence}', got '{ph}'"
        );
        assert!(
            warnings.is_empty(),
            "Unexpected warnings for '{sentence}': {warnings:?}"
        );
    }
}
