# Router Telemetry API & Contract (`v:1`)

`vipocket-phonemizer` provides a **transport-agnostic, zero-dependency** telemetry producer API for Active Learning and offline auditing of the `VPRT v1` micro-router.

The crate does **not** perform network I/O, maintain global mutable state, or assume any specific collector backend. Host applications own buffering, deduplication, timestamping, user UI, and transport (local file, queue, object storage, log service, etc.).

## 1. Public Rust API

Exported from the crate root (`vipocket_phonemizer`):

- `RouterTelemetryKind`: `Trace` (`"trace"`) | `Flag` (`"flag"`)
- `RouterTelemetryDecision`: `{ t, c, l, p }`
- `RouterTelemetryRecord`: canonical `v:1` record (`Serialize` + `Deserialize`), with `record.to_jsonl() -> String`
- `build_router_telemetry(raw_text, output, route, router, dict, kind, include_phonemes, note) -> Option<RouterTelemetryRecord>`
- `TelemetrySink`: `pub trait TelemetrySink: Send + Sync { fn emit(&self, record: &RouterTelemetryRecord); }`
- `RouterTelemetryHub`: instance-scoped, thread-safe pub/sub hub (`new`, `subscribe`, `unsubscribe`, `publish`, `subscriber_count`) built on `std::sync`
- `phonemize_chunks_with_telemetry(text, dict, vocab, router, sink) -> Result<(PhonemizeOutput, Option<RouteResult>, Option<RouterTelemetryRecord>)>`

Constants:
- `ROUTER_TELEMETRY_SCHEMA_VERSION: u32 = 1`
- `ROUTER_TELEMETRY_MAX_CHARS: usize = 800`

### Behavior Notes

- For `RouterTelemetryKind::Trace`, `build_router_telemetry` returns `None` when `route` is absent or fast-path (`num_candidates == 0`). No rule comparison runs on fast-path utterances.
- For `RouterTelemetryKind::Flag`, `build_router_telemetry` always returns `Some(record)` (even on fast-path or rule-fallback runs), with spoken `phonemes` included when `include_phonemes == true`.
- `rule_disagree` is computed on routed utterances when `dict` is provided by comparing `output.normalized` against `normalize_text_with_router(raw_text, dict, None)`.
- `has_oov` is `true` when `output.warnings` contains `"Spelled OOV token:"`.
- `RouterTelemetryHub::publish` clones subscriber `Arc`s and releases its internal mutex **before** calling `emit`, so re-entrant `subscribe`/`unsubscribe` calls will not deadlock.
- **Non-blocking sink contract:** `emit` runs synchronously on the caller's thread. Sinks should enqueue into a channel or bounded buffer rather than performing blocking I/O inside `emit`.

## 2. Canonical `v:1` JSONL Schema

One compact JSON object per line:

```json
{
  "v": 1,
  "kind": "trace",
  "router_sha": "059b8b2f",
  "frontend_rev": "vipocket-frontend-v3.1.0",
  "text": "Bác sĩ xem phim CT rồi kết luận.",
  "norm": "Bác sĩ xem phim CT rồi kết luận.",
  "min_conf": 0.682,
  "rule_disagree": false,
  "has_oov": false,
  "decisions": [
    {"t": "CT", "c": "ACRONYM_CAPS", "l": "VI", "p": 0.682}
  ]
}
```

| Field | Type | Required | Description |
| --- | --- | :---: | --- |
| `v` | `u32` | yes | Schema version (`1`). |
| `kind` | `"trace" \| "flag"` | yes | Passive routed utterance vs explicit user report. |
| `ts` | `string` | no | Optional UTC RFC3339 timestamp supplied by the host/collector (omitted by producer to stay zero-dep). |
| `router_sha` | `string` | yes | First 8 hex chars of `router_v1.bin` SHA-256, or `"none"`. |
| `frontend_rev` | `string` | yes | `FRONTEND_REVISION` (e.g. `"vipocket-frontend-v3.1.0"`). |
| `text` | `string` | yes | Original input text (truncated at `800` UTF-8 chars). |
| `norm` | `string` | yes | Normalized text (truncated at `800` UTF-8 chars). |
| `min_conf` | `f32` | yes | Minimum candidate confidence (`1.0` if no candidates). |
| `rule_disagree` | `bool` | yes | `true` when ML and rule normalized text differ. |
| `has_oov` | `bool` | yes | `true` when a `Spelled OOV token:` warning occurred. |
| `phonemes` | `string` | no | Joined spoken phoneme output (recommended for `flag`). |
| `note` | `string` | no | Optional human note for `flag`. |
| `truncated` | `bool` | no | `true` only when `text` or `norm` exceeded `800` chars. |
| `decisions` | `array` | yes | Array of `{ t, c, l, p }` (`surface`, `cand_type`, `label`, `confidence`). |

## 3. Usage Example (Instance-Scoped Hub)

```rust
use std::sync::Arc;
use vipocket_phonemizer::{
    phonemize_chunks_with_telemetry, MicroRouter, RouterTelemetryHub, SeaDictionary, VocabConfig,
};

let hub = Arc::new(RouterTelemetryHub::new());
let sub_id = hub.subscribe(Arc::new(|rec| {
    // Non-blocking enqueue to your own channel, ring buffer, or file writer:
    let _jsonl_line = rec.to_jsonl();
}));

let (out, route, _rec) = phonemize_chunks_with_telemetry(
    "Bác sĩ xem phim CT rồi kết luận.",
    &dict,
    &vocab,
    Some(&router),
    Some(hub.as_ref()),
)?;

hub.unsubscribe(sub_id);
```

## 4. CLI Usage

`--audit-telemetry <path>` emits canonical `v:1` `trace` JSONL lines for every routed paragraph during `--audit-dir`:

```bash
vipocket-phonemizer --dict sea_g2p.bin --audit-dir path/to/chapters --audit-telemetry telemetry.jsonl
```

`--audit-low-conf <path>` remains available and unchanged for backward compatibility.

## 5. Host & Privacy Guidelines

- **Recommended modes in host apps:** `all_routed` (unbiased capture of every routed utterance; captures high-confidence errors that `confidence < 0.75` misses), `flagged_only`, or `off`.
- **Session deduplication:** Producer is stateless. Hosts that cache audio or re-synthesize paragraphs should deduplicate `trace` records by `(router_sha, hash(text))` per session.
- **Privacy & data hygiene:** Producer records intentionally omit absolute file paths, book titles, and user identifiers. Do **not** run destructive numeric scrubbing on `text`/`norm`/`decisions` if collecting training data—numeric spans (`1984`, `150.000đ`, `38.1080873807`) are core router signals.
