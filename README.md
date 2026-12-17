# vipocket-phonemizer

Bilingual **Vietnamese–English** G2P phonemizer and VITS tokenizer for **[ViPocket-TTS](https://huggingface.co/mahpaoh/ViPocket-TTS-v1)** (`vipocket-frontend-v2.1.0` / `vipocket-normalizer-v2.1`), written in **pure Rust** as the single source of truth for Python pipelines, CLI auditing, and mobile apps, verified against 98 golden test cases (`test_cases.json`).

## Features

- **Pure Rust (`vipocket-phonemizer`):** Reads `sea_g2p.bin` (`SEAP v2` binary dictionary) directly with zero Python/Node runtime dependencies — ready for Rust + Flutter (`flutter_rust_bridge`), mobile, desktop, and training pipelines.
- **Rust CLI Binary (`vipocket-phonemizer`):** Supports JSONL `stdin -> stdout` batching, `--text`, `--test`, `--update-golden`, and `--audit-dir` real-book stress-test gates.
- **Frozen `vipocket-v1` Vocabulary (`vocab.json`):** 84 IPA phoneme tokens with `add_blank = true` (`[0, bos, 0, p1, 0, ..., eos, 0]`) and automatic chunking (`<= 240` phonemes / `<= 240` chars), keeping 100% backward compatibility with `v1` models.
- **Bilingual Rules (v2):**
  - Deterministic ±2-word asymmetric context disambiguation + iterative sentence propagation for 231 `common` homographs and `EXTRA_HOMOGRAPHS` (`run`, `ran`, `hang`, `hung`, `rang`, `rung`, `dim`, `ray`, `tin`, `nun`).
  - Quote-block-preserving language-aware English/Vietnamese number, decimal, version, unit, and currency expansion plus Vietnamese contextual Roman numerals (`I..XXX`).
  - English article `"a"` → `/ɐ/`, spelled plural acronyms (`APIs` `/z/`, `PDFs` `/s/`, `OSs` `/ɪz/`), rare phoneme mapping (`r→ɹ`, `ç→k`, `ɬ→l`, strip `ʲ`/`̃`), silent visual quotes/parens, and normalized ellipsis (`…` → `.`/`,`).

## Dictionary Setup (`sea_g2p.bin`)

Download `sea_g2p.bin` (`Apache-2.0`, ≈62.8 MB) from [`pnnbao97/sea-g2p` (v0.11.0)](https://github.com/pnnbao97/sea-g2p/releases/tag/v0.11.0) and place it in your project or pass its path at runtime.

## Rust Usage

Add to `Cargo.toml`:

```toml
[dependencies]
vipocket-phonemizer = { git = "https://github.com/HoaPham98/vipocket-phonemizer" }
```

Example:

```rust
use std::path::Path;
use vipocket_phonemizer::{phonemize_chunks, SeaDictionary, VocabConfig};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dict = SeaDictionary::from_file(Path::new("sea_g2p.bin"))?;
    let vocab = VocabConfig::default_vipocket_v1()?;

    let out = phonemize_chunks("Bạn cần kiểm tra lại API key trong phần settings.", &dict, &vocab)?;
    for chunk in &out.chunks {
        println!("text: {}", chunk.text);
        println!("phonemes: {}", chunk.phonemes);
        println!("tokens ({}): {:?}", chunk.tokens.len(), &chunk.tokens[..10.min(chunk.tokens.len())]);
    }
    Ok(())
}
```

## CLI Usage

```bash
cargo run --release -- --dict sea_g2p.bin --text "Bạn cần kiểm tra lại API key trong phần settings."
cargo run --release -- --dict sea_g2p.bin --test test_cases.json
cargo run --release -- --dict sea_g2p.bin --audit-dir path/to/book_chapters
```

## ONNX Model Weights

Pair the token IDs emitted by `vipocket-phonemizer` with the ONNX models at [`mahpaoh/ViPocket-TTS-v1`](https://huggingface.co/mahpaoh/ViPocket-TTS-v1) (`24 kHz`, recommended `scales = [0.667, 1.0, 0.45]`).

## License & Attribution

Licensed under **Apache License 2.0** (`LICENSE`).

- `SEAP v2` binary dictionary format: [`pnnbao97/sea-g2p`](https://github.com/pnnbao97/sea-g2p) (Apache-2.0)
- Compound splitter & normalizer reference: [`loanhviet/Kokoro-Vietnamese-Lite`](https://huggingface.co/loanhviet/Kokoro-Vietnamese-Lite) (Apache-2.0)
