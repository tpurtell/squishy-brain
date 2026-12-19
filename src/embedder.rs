use anyhow::{Context, Result};
use model2vec_rs::model::StaticModel;

/// Abstraction for dense L2-normalized text embeddings.
/// Allows production runs to use `model2vec-rs` (`minishlab/potion-retrieval-32M`)
/// while unit & integration tests run 100% offline with deterministic synthetic vectors.
pub trait Embedder: Send + Sync {
    /// Dimensionality of output embeddings.
    fn dim(&self) -> usize;

    /// Encode a single text slice into a unit-normalized embedding vector of length `dim`
    /// (zero allocation of an owned `String` wrapper, ideal for per-worker streaming).
    fn embed_one(&self, text: &str) -> Vec<f32>;

    /// Encode a batch of texts into one row-major flat buffer of `texts.len() * dim`
    /// L2-normalized floats (or all-zeros if an input produces a zero-norm vector).
    fn embed_batch_flat(&self, texts: &[String]) -> Vec<f32>;
}

/// Production embedder backed by `model2vec-rs` (`StaticModel`).
pub struct Model2VecEmbedder {
    model: StaticModel,
    max_length: Option<usize>,
}

impl Model2VecEmbedder {
    /// Load a Model2Vec model from a HuggingFace repo ID (e.g. `minishlab/potion-retrieval-32M`)
    /// or a local directory.
    pub fn load(model_id_or_path: &str, max_length: Option<usize>) -> Result<Self> {
        let model = StaticModel::from_pretrained(model_id_or_path, None, Some(true), None)
            .with_context(|| format!("failed to load model2vec model `{model_id_or_path}`"))?
            .with_max_length(max_length);
        Ok(Self { model, max_length })
    }
}

impl Embedder for Model2VecEmbedder {
    fn dim(&self) -> usize {
        self.model.dim()
    }

    fn embed_one(&self, text: &str) -> Vec<f32> {
        let mut v = self.model.encode_single(text);
        normalize_in_place(&mut v);
        v
    }

    fn embed_batch_flat(&self, texts: &[String]) -> Vec<f32> {
        if texts.is_empty() {
            return Vec::new();
        }
        let mut flat = self
            .model
            .encode_flat_with_args(texts, self.max_length, Some(true));
        let dim = self.model.dim();
        // Guarantee strict L2 unit normalization and sanitize any NaN/zero rows.
        for row in flat.chunks_exact_mut(dim) {
            normalize_in_place(row);
        }
        flat
    }
}

/// Normalize a slice in-place to unit L2 length. Returns `true` if non-zero,
/// or zeroes the slice and returns `false` for degenerate zero/non-finite vectors.
#[inline]
pub fn normalize_in_place(vec: &mut [f32]) -> bool {
    let mut norm_sq = 0.0_f32;
    for &x in vec.iter() {
        norm_sq += x * x;
    }
    if !norm_sq.is_finite() || norm_sq <= 1e-12 {
        vec.fill(0.0);
        return false;
    }
    let inv = norm_sq.sqrt().recip();
    for x in vec.iter_mut() {
        *x *= inv;
    }
    true
}

/// Deterministic offline feature-hashing embedder for fast unit & integration tests.
/// Maps word unigrams & character 3-grams onto a fixed-dim L2-normalized vector so
/// lexically similar texts have high cosine similarity and distinct topics separate cleanly.
#[derive(Debug, Clone)]
pub struct HashEmbedder {
    dim: usize,
}

impl HashEmbedder {
    pub fn new(dim: usize) -> Self {
        assert!(dim > 0);
        Self { dim }
    }
}

impl Embedder for HashEmbedder {
    fn dim(&self) -> usize {
        self.dim
    }

    fn embed_one(&self, text: &str) -> Vec<f32> {
        let mut row = vec![0.0_f32; self.dim];
        for token in text.split(|c: char| !c.is_alphanumeric() && c != '_') {
            if token.is_empty() {
                continue;
            }
            let mut h: u64 = 0xcbf2_9ce4_8422_2325;
            for b in token.bytes() {
                h ^= u64::from(b.to_ascii_lowercase());
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
            let bucket = (h as usize) % self.dim;
            let sign = if (h >> 63) == 0 { 1.0_f32 } else { -1.0_f32 };
            row[bucket] += sign;
        }
        normalize_in_place(&mut row);
        row
    }

    fn embed_batch_flat(&self, texts: &[String]) -> Vec<f32> {
        let mut out = Vec::with_capacity(texts.len() * self.dim);
        for text in texts {
            out.extend_from_slice(&self.embed_one(text));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_embedder_clusters_similar_text() {
        let emb = HashEmbedder::new(64);
        let texts = vec![
            "rust async tokio stream channel mutex".to_string(),
            "rust async tokio stream channel rwlock".to_string(),
            "cuda warp matrix multiply tensor core fp16".to_string(),
        ];
        let flat = emb.embed_batch_flat(&texts);
        let dot = |i: usize, j: usize| -> f32 {
            flat[i * 64..(i + 1) * 64]
                .iter()
                .zip(&flat[j * 64..(j + 1) * 64])
                .map(|(a, b)| a * b)
                .sum()
        };
        let sim_similar = dot(0, 1);
        let sim_different = dot(0, 2);
        assert!(sim_similar > 0.6, "sim_similar={sim_similar}");
        assert!(sim_different < 0.25, "sim_different={sim_different}");
    }
}
