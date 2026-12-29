//! PyO3 Python bindings implementing `contracts/native-package-v1.md`.

use std::path::Path;

use pyo3::exceptions::{PyFileNotFoundError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::{
    adapt_phonemes, encode_phonemes_to_tokens, phonemize_chunks_with_router, MicroRouter,
    SeaDictionary, VocabConfig, FRONTEND_REVISION, NORMALIZER_REVISION, PINNED_ROUTER_V1_SHA256,
};

const CORE_VERSION: &str = env!("CARGO_PKG_VERSION");

#[pyclass(frozen)]
pub struct Phonemizer {
    dict: SeaDictionary,
    vocab: VocabConfig,
    router: Option<MicroRouter>,
    router_sha256: Option<String>,
}

fn load_error_to_py(path: &Path, err: crate::PhonemizerError) -> PyErr {
    if !path.exists() {
        PyFileNotFoundError::new_err(format!("Asset not found: {} ({err})", path.display()))
    } else {
        PyValueError::new_err(format!("Invalid asset {}: {err}", path.display()))
    }
}

#[pymethods]
impl Phonemizer {
    #[new]
    #[pyo3(signature = (dict_path, vocab_path=None, router_path=None, no_router=false))]
    fn new(
        dict_path: String,
        vocab_path: Option<String>,
        router_path: Option<String>,
        no_router: bool,
    ) -> PyResult<Self> {
        let dict_p = Path::new(&dict_path);
        let dict = SeaDictionary::from_file(dict_p).map_err(|e| load_error_to_py(dict_p, e))?;

        let vocab = match vocab_path {
            Some(ref vp) => {
                let p = Path::new(vp);
                let raw = std::fs::read_to_string(p)
                    .map_err(|e| PyFileNotFoundError::new_err(format!("{}: {e}", p.display())))?;
                VocabConfig::from_json_str(&raw).map_err(|e| load_error_to_py(p, e))?
            }
            None => VocabConfig::default_vipocket_v1()
                .map_err(|e| PyValueError::new_err(format!("Invalid bundled vocab: {e}")))?,
        };

        let router = if no_router {
            None
        } else if let Some(ref rp) = router_path {
            let p = Path::new(rp);
            Some(MicroRouter::from_file(p).map_err(|e| load_error_to_py(p, e))?)
        } else {
            Some(
                MicroRouter::from_embedded()
                    .map_err(|e| PyValueError::new_err(format!("Invalid embedded router: {e}")))?,
            )
        };

        let router_sha256 = router.as_ref().map(|_| PINNED_ROUTER_V1_SHA256.to_string());

        Ok(Self {
            dict,
            vocab,
            router,
            router_sha256,
        })
    }

    #[getter]
    fn router_loaded(&self) -> bool {
        self.router.is_some()
    }

    #[getter]
    fn vocab_version(&self) -> &str {
        &self.vocab.version
    }

    #[getter]
    fn vocab_size(&self) -> usize {
        self.vocab.vocab_size
    }

    #[pyo3(signature = (text, *, language="bi", router_enabled=None))]
    fn phonemize(
        &self,
        py: Python<'_>,
        text: &str,
        language: &str,
        router_enabled: Option<bool>,
    ) -> PyResult<Py<PyDict>> {
        if !matches!(language, "vi" | "en" | "bi") {
            return Err(PyValueError::new_err(format!(
                "Unsupported language: {language:?} (expected 'vi', 'en', or 'bi')"
            )));
        }
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Err(PyValueError::new_err("Input text must not be empty"));
        }

        let use_router = self.router.is_some() && router_enabled != Some(false);
        let router_ref = if use_router {
            self.router.as_ref()
        } else {
            None
        };

        // For isolated single-word pure vi/en calls (e.g. shared-word distinguishability),
        // force dictionary lookup in the requested language.
        let is_single_word = !trimmed.chars().any(|c| c.is_whitespace());
        let forced_single = if is_single_word && matches!(language, "vi" | "en") {
            let prefer_en = language == "en";
            match self.dict.lookup(trimmed, prefer_en) {
                Ok(Some(entry)) => {
                    let phones = adapt_phonemes(&entry.raw, trimmed, prefer_en);
                    encode_phonemes_to_tokens(&phones, &self.vocab)
                        .ok()
                        .map(|tokens| (phones, tokens))
                }
                _ => None,
            }
        } else {
            None
        };

        let (normalized, chunks_vec, warnings, decisions_vec, route_text) =
            if let Some((phones, tokens)) = forced_single {
                (
                    trimmed.to_string(),
                    vec![(trimmed.to_string(), phones, tokens)],
                    Vec::<String>::new(),
                    Vec::new(),
                    trimmed.to_string(),
                )
            } else {
                let (out, route) = py
                    .allow_threads(|| {
                        phonemize_chunks_with_router(text, &self.dict, &self.vocab, router_ref)
                    })
                    .map_err(|e| PyValueError::new_err(format!("Phonemization failed: {e}")))?;
                let chunks = out
                    .chunks
                    .into_iter()
                    .map(|c| (c.text, c.phonemes, c.tokens))
                    .collect();
                let mut r_text = out.normalized.clone();
                let mut decs = Vec::new();
                if let Some(rr) = route {
                    r_text = rr.text;
                    for d in rr.decisions {
                        decs.push((
                            d.text,
                            d.start,
                            d.end,
                            d.cand_type.as_str().to_string(),
                            d.label.as_str().to_string(),
                            d.confidence,
                        ));
                    }
                }
                (out.normalized, chunks, out.warnings, decs, r_text)
            };

        let res = PyDict::new(py);
        res.set_item("normalized", normalized)?;

        let py_chunks = PyList::empty(py);
        for (c_text, c_phonemes, c_tokens) in chunks_vec {
            let cd = PyDict::new(py);
            cd.set_item("text", c_text)?;
            cd.set_item("phonemes", c_phonemes)?;
            cd.set_item("tokens", c_tokens)?;
            py_chunks.append(cd)?;
        }
        res.set_item("chunks", py_chunks)?;
        res.set_item("warnings", warnings)?;

        let py_decs = PyList::empty(py);
        for (d_text, d_start, d_end, d_type, d_label, d_conf) in decisions_vec {
            let dd = PyDict::new(py);
            dd.set_item("text", d_text)?;
            dd.set_item("start", d_start)?;
            dd.set_item("end", d_end)?;
            dd.set_item("cand_type", d_type)?;
            dd.set_item("label", d_label)?;
            dd.set_item("confidence", d_conf)?;
            dd.set_item("rule_disagree", false)?;
            py_decs.append(dd)?;
        }
        res.set_item("router_decisions", py_decs)?;
        res.set_item("route_text", route_text)?;

        let engine = PyDict::new(py);
        engine.set_item("core_version", CORE_VERSION)?;
        engine.set_item("core_revision", FRONTEND_REVISION)?;
        engine.set_item("normalizer_revision", NORMALIZER_REVISION)?;
        engine.set_item("vocab_version", &self.vocab.version)?;
        engine.set_item("vocab_size", self.vocab.vocab_size)?;
        engine.set_item("router_enabled", use_router)?;
        engine.set_item("router_loaded", self.router.is_some())?;
        if use_router {
            engine.set_item("router_sha256", self.router_sha256.as_deref())?;
        } else {
            engine.set_item("router_sha256", py.None())?;
        }
        res.set_item("engine", engine)?;

        Ok(res.unbind())
    }

    #[pyo3(signature = (texts, *, language="bi", router_enabled=None))]
    fn phonemize_batch(
        &self,
        py: Python<'_>,
        texts: Vec<String>,
        language: &str,
        router_enabled: Option<bool>,
    ) -> PyResult<Py<PyList>> {
        let out = PyList::empty(py);
        for text in texts {
            out.append(self.phonemize(py, &text, language, router_enabled)?)?;
        }
        Ok(out.unbind())
    }
}

#[pymodule]
fn vipocket_phonemizer(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("CORE_VERSION", CORE_VERSION)?;
    m.add("FRONTEND_REVISION", FRONTEND_REVISION)?;
    m.add("NORMALIZER_REVISION", NORMALIZER_REVISION)?;
    m.add("PINNED_ROUTER_V1_SHA256", PINNED_ROUTER_V1_SHA256)?;
    m.add_class::<Phonemizer>()?;
    Ok(())
}
