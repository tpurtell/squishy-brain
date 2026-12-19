use crate::types::{Chunk, PoolStats, SourceKind, hash_chunk_text};
use rayon::prelude::*;
use std::collections::{BTreeMap, HashSet};

/// Threshold above which dot-product scans parallelize across Rayon workers.
const PARALLEL_DOT_THRESHOLD: usize = 2048;

/// Maximum active item count for maintaining the exact dense pairwise cosine matrix.
/// At 4096 items, the matrix is 64 MiB max; for typical 500K-token pools (~500-800 items),
/// it is ~1-2.5 MiB (L3-resident) and eliminates ~75% of all dot products during eviction.
/// Above this limit, the pool automatically drops the matrix and falls back to on-demand
/// SIMD dot products so memory stays strictly O(C + P).
const MAX_SIM_MATRIX_ITEMS: usize = 4096;

/// Pure in-memory constant-memory streaming diversity reservoir.
///
/// Maintains a set of chunks whose cumulative token count never exceeds `cap_tokens`
/// (except transiently during insertion before immediate eviction). Whenever inserting
/// a new chunk pushes `total_tokens > cap_tokens`, the reservoir repeatedly finds the
/// globally closest pair `(a, b)` in cosine similarity space and evicts whichever of
/// `a` or `b` sits in the denser neighborhood (higher second-nearest cosine similarity),
/// keeping the outer/unique semantic frontier intact.
pub struct DiversityPool {
    dim: usize,
    cap_tokens: usize,
    chunks: Vec<Chunk>,
    /// Contiguous row-major L2-normalized vectors of shape `[len, dim]`.
    vectors: Vec<f32>,
    /// Cached index `j != i` maximizing `dot(vec[i], vec[j])` (`usize::MAX` if `len < 2`).
    nearest_idx: Vec<usize>,
    /// Cached similarity `dot(vec[i], vec[nearest_idx[i]])` (`f32::NEG_INFINITY` if `len < 2`).
    nearest_sim: Vec<f32>,
    /// Optional dense row-major pairwise similarity matrix of capacity `[sim_stride, sim_stride]`.
    /// Entry `[i * sim_stride + j]` stores exact `dot(vec[i], vec[j])` (`NEG_INFINITY` on diagonal).
    sim_matrix: Option<Vec<f32>>,
    sim_stride: usize,
    total_tokens: usize,
    seen_hashes: HashSet<u64>,
    stats: PoolStats,
    /// Scratch buffer reused across inserts to avoid heap churn.
    sim_scratch: Vec<f32>,
    /// Scratch buffer for dirty indices during eviction.
    dirty_scratch: Vec<usize>,
    /// Runtime-cached AVX2+FMA capability flag (x86_64 only).
    use_avx2_fma: bool,
}

impl DiversityPool {
    pub fn new(dim: usize, cap_tokens: usize) -> Self {
        Self::with_matrix_limit(dim, cap_tokens, MAX_SIM_MATRIX_ITEMS)
    }

    fn with_matrix_limit(dim: usize, cap_tokens: usize, initial_matrix_limit: usize) -> Self {
        assert!(dim > 0, "embedding dimension must be > 0");
        let use_matrix = initial_matrix_limit > 0;
        let sim_stride = if use_matrix {
            256.min(initial_matrix_limit)
        } else {
            0
        };
        let sim_matrix = if use_matrix {
            Some(vec![f32::NEG_INFINITY; sim_stride * sim_stride])
        } else {
            None
        };
        Self {
            dim,
            cap_tokens,
            chunks: Vec::new(),
            vectors: Vec::new(),
            nearest_idx: Vec::new(),
            nearest_sim: Vec::new(),
            sim_matrix,
            sim_stride,
            total_tokens: 0,
            seen_hashes: HashSet::new(),
            stats: PoolStats::default(),
            sim_scratch: Vec::new(),
            dirty_scratch: Vec::new(),
            use_avx2_fma: detect_avx2_fma(),
        }
    }

    pub fn len(&self) -> usize {
        self.chunks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }

    pub fn total_tokens(&self) -> usize {
        self.total_tokens
    }

    pub fn cap_tokens(&self) -> usize {
        self.cap_tokens
    }

    pub fn stats(&self) -> &PoolStats {
        &self.stats
    }

    pub fn chunks(&self) -> &[Chunk] {
        &self.chunks
    }

    /// Record exact duplicates suppressed upstream before embedding.
    pub fn record_duplicates_skipped(&mut self, count: usize) {
        self.stats.duplicates_skipped += count;
    }

    /// Check and record exact-text deduplication BEFORE embedding.
    /// Returns `true` if this chunk text is novel and should be embedded.
    pub fn mark_if_novel(&mut self, text: &str) -> bool {
        let h = hash_chunk_text(text);
        if self.seen_hashes.insert(h) {
            true
        } else {
            self.stats.duplicates_skipped += 1;
            false
        }
    }

    /// Insert a chunk with its pre-normalized unit vector of length `dim`.
    /// Immediately enforces `total_tokens <= cap_tokens` via closest-pair eviction.
    pub fn insert(&mut self, chunk: Chunk, unit_vec: &[f32]) {
        debug_assert_eq!(unit_vec.len(), self.dim);

        self.stats.seen_chunks += 1;
        self.stats.seen_tokens += chunk.tokens;

        if self.cap_tokens == 0 || chunk.tokens == 0 || chunk.tokens > self.cap_tokens {
            return;
        }

        // Reject degenerate zero-norm embeddings so cosine similarity stays finite.
        if !is_nonzero_finite(unit_vec) {
            self.stats.zero_norm_skipped += 1;
            return;
        }

        let n = self.chunks.len();
        if n == 0 {
            self.ensure_matrix_capacity(1);
            self.chunks.push(chunk);
            self.vectors.extend_from_slice(unit_vec);
            self.nearest_idx.push(usize::MAX);
            self.nearest_sim.push(f32::NEG_INFINITY);
            if let Some(ref mut mat) = self.sim_matrix {
                mat[0] = f32::NEG_INFINITY;
            }
            self.total_tokens += self.chunks[0].tokens;
            return;
        }

        // Compute dot products against all active vectors.
        self.compute_dots_against(unit_vec);

        let new_id = n;
        self.ensure_matrix_capacity(new_id + 1);

        let mut best_idx = 0usize;
        let mut best_sim = f32::NEG_INFINITY;

        if let Some(ref mut mat) = self.sim_matrix {
            let stride = self.sim_stride;
            let new_row_base = new_id * stride;
            for i in 0..n {
                let sim = self.sim_scratch[i];
                mat[new_row_base + i] = sim;
                mat[i * stride + new_id] = sim;
                if sim > best_sim {
                    best_sim = sim;
                    best_idx = i;
                }
                if sim > self.nearest_sim[i] {
                    self.nearest_sim[i] = sim;
                    self.nearest_idx[i] = new_id;
                }
            }
            mat[new_row_base + new_id] = f32::NEG_INFINITY;
        } else {
            for i in 0..n {
                let sim = self.sim_scratch[i];
                if sim > best_sim {
                    best_sim = sim;
                    best_idx = i;
                }
                if sim > self.nearest_sim[i] {
                    self.nearest_sim[i] = sim;
                    self.nearest_idx[i] = new_id;
                }
            }
        }

        self.total_tokens += chunk.tokens;
        self.chunks.push(chunk);
        self.vectors.extend_from_slice(unit_vec);
        self.nearest_idx.push(best_idx);
        self.nearest_sim.push(best_sim);

        while self.total_tokens > self.cap_tokens && self.chunks.len() >= 2 {
            self.evict_one(false);
        }
    }

    /// Snapshot pre-finalization counts and trim the pool down to `target_tokens`
    /// using the exact same closest-pair diversity eviction.
    pub fn finalize_to(&mut self, target_tokens: usize) -> PoolStats {
        self.stats.pre_finalize_chunks = self.chunks.len();
        self.stats.pre_finalize_tokens = self.total_tokens;

        if target_tokens == 0 {
            self.stats.evictions_finalize += self.chunks.len();
            self.chunks.clear();
            self.vectors.clear();
            self.nearest_idx.clear();
            self.nearest_sim.clear();
            self.total_tokens = 0;
        } else {
            while self.total_tokens > target_tokens && self.chunks.len() >= 2 {
                self.evict_one(true);
            }
            if self.chunks.len() == 1 && self.total_tokens > target_tokens {
                self.chunks.clear();
                self.vectors.clear();
                self.nearest_idx.clear();
                self.nearest_sim.clear();
                self.total_tokens = 0;
                self.stats.evictions_finalize += 1;
            }
        }

        self.stats.final_chunks = self.chunks.len();
        self.stats.final_tokens = self.total_tokens;
        let mut by_kind: BTreeMap<SourceKind, (usize, usize)> = BTreeMap::new();
        for c in &self.chunks {
            let entry = by_kind.entry(c.source_kind).or_insert((0, 0));
            entry.0 += 1;
            entry.1 += c.tokens;
        }
        self.stats.final_by_kind = by_kind;
        self.stats.clone()
    }

    /// Consume the pool and return surviving chunks sorted deterministically by
    /// `(source_kind, source_path, start_line)` for clean, reproducible output JSONL.
    pub fn into_sorted_chunks(mut self) -> Vec<Chunk> {
        self.chunks.sort_by(|a, b| {
            a.source_kind
                .cmp(&b.source_kind)
                .then_with(|| a.source_path.cmp(&b.source_path))
                .then_with(|| a.start_line.cmp(&b.start_line))
                .then_with(|| a.end_line.cmp(&b.end_line))
        });
        self.chunks
    }

    fn ensure_matrix_capacity(&mut self, needed: usize) {
        if self.sim_matrix.is_none() || needed <= self.sim_stride {
            return;
        }
        if needed > MAX_SIM_MATRIX_ITEMS {
            // Drop dense matrix cleanly and fall back to on-demand SIMD dot products.
            self.sim_matrix = None;
            self.sim_stride = 0;
            return;
        }
        let old_stride = self.sim_stride;
        let new_stride = needed.next_power_of_two().min(MAX_SIM_MATRIX_ITEMS);
        let old_mat = self.sim_matrix.take().unwrap();
        let mut new_mat = vec![f32::NEG_INFINITY; new_stride * new_stride];
        let active = self.chunks.len();
        for i in 0..active {
            let src = &old_mat[i * old_stride..i * old_stride + active];
            let dst = &mut new_mat[i * new_stride..i * new_stride + active];
            dst.copy_from_slice(src);
        }
        self.sim_matrix = Some(new_mat);
        self.sim_stride = new_stride;
    }

    /// Evict one member of the globally closest pair `(a, b)`.
    fn evict_one(&mut self, is_finalize: bool) {
        let n = self.chunks.len();
        debug_assert!(n >= 2);

        // Step 1: Global argmax of nearest_sim gives the closest pair (a, b).
        let mut a = 0usize;
        let mut max_sim = self.nearest_sim[0];
        for (i, &s) in self.nearest_sim.iter().enumerate().take(n).skip(1) {
            if s > max_sim {
                max_sim = s;
                a = i;
            }
        }
        let b = self.nearest_idx[a];
        debug_assert!(b < n && b != a);

        // Step 2: Density tie-breaker between `a` and `b`.
        // Evict whichever has higher second-nearest similarity (denser cluster),
        // falling back to higher cumulative positive similarity, then deterministic index.
        let (victim, survivor_old, survivor_cached_nn) = if n == 2 {
            if a > b { (a, b, None) } else { (b, a, None) }
        } else {
            let (sec_a_idx, sec_a_sim, sum_a) = self.second_nearest_and_density(a, b);
            let (sec_b_idx, sec_b_sim, sum_b) = self.second_nearest_and_density(b, a);

            let diff = sec_a_sim - sec_b_sim;
            let evict_a = if diff.abs() > 1e-6 {
                diff > 0.0
            } else if (sum_a - sum_b).abs() > 1e-5 {
                sum_a > sum_b
            } else {
                a > b
            };

            if evict_a {
                (a, b, Some((sec_b_idx, sec_b_sim)))
            } else {
                (b, a, Some((sec_a_idx, sec_a_sim)))
            }
        };

        // Step 3: Swap-remove `victim`.
        let last = n - 1;
        let removed_tokens = self.chunks[victim].tokens;
        self.total_tokens -= removed_tokens;
        self.chunks.swap_remove(victim);

        if victim != last {
            let src_start = last * self.dim;
            let dst_start = victim * self.dim;
            self.vectors
                .copy_within(src_start..src_start + self.dim, dst_start);
        }
        self.vectors.truncate(last * self.dim);
        self.nearest_idx.swap_remove(victim);
        self.nearest_sim.swap_remove(victim);

        if let Some(ref mut mat) = self.sim_matrix {
            let stride = self.sim_stride;
            if victim != last {
                // Move row `last` into row `victim`.
                let src_row = last * stride;
                let dst_row = victim * stride;
                mat.copy_within(src_row..src_row + last, dst_row);
                // Move column `last` into column `victim` across rows `0..last`.
                for i in 0..last {
                    mat[i * stride + victim] = mat[i * stride + last];
                }
                mat[victim * stride + victim] = f32::NEG_INFINITY;
            }
        }

        if is_finalize {
            self.stats.evictions_finalize += 1;
        } else {
            self.stats.evictions_streaming += 1;
        }

        let new_n = last;
        if new_n < 2 {
            if new_n == 1 {
                self.nearest_idx[0] = usize::MAX;
                self.nearest_sim[0] = f32::NEG_INFINITY;
            }
            return;
        }

        // Remap survivor index and its already-computed exact next-nearest neighbor.
        let survivor_new = if survivor_old == last {
            victim
        } else {
            survivor_old
        };
        let remapped_survivor_nn = survivor_cached_nn.map(|(old_nn, sim)| {
            let new_nn = if old_nn == last { victim } else { old_nn };
            (new_nn, sim)
        });

        // Step 4: Remap references to `last` -> `victim` and collect indices whose
        // cached nearest neighbor was `victim`.
        self.dirty_scratch.clear();
        for i in 0..new_n {
            let nn = self.nearest_idx[i];
            if nn == victim {
                if i == survivor_new
                    && let Some((new_nn, sim)) = remapped_survivor_nn
                {
                    self.nearest_idx[i] = new_nn;
                    self.nearest_sim[i] = sim;
                    continue;
                }
                self.dirty_scratch.push(i);
            } else if nn == last && victim != last {
                self.nearest_idx[i] = victim;
            }
        }

        // Step 5: Recompute exact nearest neighbor ONLY for affected items.
        // With `sim_matrix`, this is a pure L1-cache slice scan with ZERO dot products.
        let dirty_count = self.dirty_scratch.len();
        for d in 0..dirty_count {
            let idx = self.dirty_scratch[d];
            let (nn_idx, nn_sim) = self.find_nearest_for(idx);
            self.nearest_idx[idx] = nn_idx;
            self.nearest_sim[idx] = nn_sim;
        }
    }

    /// Compute `dot(vec[i], query)` for every active `i` into `self.sim_scratch`.
    fn compute_dots_against(&mut self, query: &[f32]) {
        let n = self.chunks.len();
        let dim = self.dim;
        let use_avx2 = self.use_avx2_fma;
        self.sim_scratch.resize(n, 0.0);

        if n >= PARALLEL_DOT_THRESHOLD {
            let vectors = &self.vectors;
            self.sim_scratch
                .par_iter_mut()
                .enumerate()
                .for_each(|(i, slot)| {
                    let row = &vectors[i * dim..(i + 1) * dim];
                    *slot = dot_product_fast(row, query, use_avx2);
                });
        } else {
            for i in 0..n {
                let row = &self.vectors[i * dim..(i + 1) * dim];
                self.sim_scratch[i] = dot_product_fast(row, query, use_avx2);
            }
        }
    }

    /// For item `target`, compute its closest neighbor excluding both `target` and `partner`,
    /// along with the sum of positive cosine similarities (secondary density score).
    fn second_nearest_and_density(&self, target: usize, partner: usize) -> (usize, f32, f32) {
        let n = self.chunks.len();
        let mut best_idx = usize::MAX;
        let mut best_sim = f32::NEG_INFINITY;
        let mut density_sum = 0.0_f32;

        if let Some(ref mat) = self.sim_matrix {
            let row = &mat[target * self.sim_stride..target * self.sim_stride + n];
            for (k, &sim) in row.iter().enumerate() {
                if k == target || k == partner {
                    continue;
                }
                if sim > best_sim {
                    best_sim = sim;
                    best_idx = k;
                }
                if sim > 0.0 {
                    density_sum += sim;
                }
            }
            return (best_idx, best_sim, density_sum);
        }

        let dim = self.dim;
        let use_avx2 = self.use_avx2_fma;
        let tv = &self.vectors[target * dim..(target + 1) * dim];
        for k in 0..n {
            if k == target || k == partner {
                continue;
            }
            let kv = &self.vectors[k * dim..(k + 1) * dim];
            let sim = dot_product_fast(tv, kv, use_avx2);
            if sim > best_sim {
                best_sim = sim;
                best_idx = k;
            }
            if sim > 0.0 {
                density_sum += sim;
            }
        }
        (best_idx, best_sim, density_sum)
    }

    /// Recompute exact nearest neighbor for active item `idx`.
    fn find_nearest_for(&self, idx: usize) -> (usize, f32) {
        let n = self.chunks.len();
        let mut best_idx = usize::MAX;
        let mut best_sim = f32::NEG_INFINITY;

        if let Some(ref mat) = self.sim_matrix {
            let row = &mat[idx * self.sim_stride..idx * self.sim_stride + n];
            for (j, &sim) in row.iter().enumerate() {
                if sim > best_sim {
                    best_sim = sim;
                    best_idx = j;
                }
            }
            return (best_idx, best_sim);
        }

        let dim = self.dim;
        let use_avx2 = self.use_avx2_fma;
        let iv = &self.vectors[idx * dim..(idx + 1) * dim];
        for j in 0..n {
            if j == idx {
                continue;
            }
            let jv = &self.vectors[j * dim..(j + 1) * dim];
            let sim = dot_product_fast(iv, jv, use_avx2);
            if sim > best_sim {
                best_sim = sim;
                best_idx = j;
            }
        }
        (best_idx, best_sim)
    }
}

/// Compute shared `C + P` finalization targets for `code_pool` and `convo_pool`.
///
/// Guarantees:
/// - If both pools meet or exceed their nominal budgets (`code >= C`, `convo >= P`),
///   returns `(C, P)`.
/// - If either pool falls short of its nominal budget, the surplus transfers to the
///   other pool up to `min(code_tokens + convo_tokens, C + P)`.
pub fn compute_shared_targets(
    code_budget: usize,
    convo_budget: usize,
    code_tokens: usize,
    convo_tokens: usize,
) -> (usize, usize) {
    let code_target = code_budget
        .saturating_add(convo_budget.saturating_sub(convo_tokens))
        .min(code_tokens);
    let convo_target = convo_budget
        .saturating_add(code_budget.saturating_sub(code_tokens))
        .min(convo_tokens);
    (code_target, convo_target)
}

#[inline]
fn detect_avx2_fma() -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        false
    }
}

#[inline]
fn dot_product_fast(a: &[f32], b: &[f32], use_avx2_fma: bool) -> f32 {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if use_avx2_fma {
            // SAFETY: `use_avx2_fma` was checked via `is_x86_feature_detected!("avx2")` and `"fma"`.
            return unsafe { dot_product_avx2_fma(a, b) };
        }
    }
    let _ = use_avx2_fma;
    dot_product(a, b)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_product_avx2_fma(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    debug_assert_eq!(a.len(), b.len());
    let len = a.len();
    let mut i = 0usize;

    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();

    let pa = a.as_ptr();
    let pb = b.as_ptr();

    while i + 32 <= len {
        unsafe {
            let a0 = _mm256_loadu_ps(pa.add(i));
            let b0 = _mm256_loadu_ps(pb.add(i));
            acc0 = _mm256_fmadd_ps(a0, b0, acc0);

            let a1 = _mm256_loadu_ps(pa.add(i + 8));
            let b1 = _mm256_loadu_ps(pb.add(i + 8));
            acc1 = _mm256_fmadd_ps(a1, b1, acc1);

            let a2 = _mm256_loadu_ps(pa.add(i + 16));
            let b2 = _mm256_loadu_ps(pb.add(i + 16));
            acc2 = _mm256_fmadd_ps(a2, b2, acc2);

            let a3 = _mm256_loadu_ps(pa.add(i + 24));
            let b3 = _mm256_loadu_ps(pb.add(i + 24));
            acc3 = _mm256_fmadd_ps(a3, b3, acc3);
        }
        i += 32;
    }

    let sum01 = _mm256_add_ps(acc0, acc1);
    let sum23 = _mm256_add_ps(acc2, acc3);
    let mut total = _mm256_add_ps(sum01, sum23);

    while i + 8 <= len {
        unsafe {
            let av = _mm256_loadu_ps(pa.add(i));
            let bv = _mm256_loadu_ps(pb.add(i));
            total = _mm256_fmadd_ps(av, bv, total);
        }
        i += 8;
    }

    // Horizontal sum of 8 f32 lanes in `total`.
    let hi128 = _mm256_extractf128_ps(total, 1);
    let lo128 = _mm256_castps256_ps128(total);
    let sum128 = _mm_add_ps(lo128, hi128);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_movehl_ps(shuf, sums);
    let mut res = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));

    while i < len {
        res += a[i] * b[i];
        i += 1;
    }
    res
}

/// Portable 8-way unrolled inner product designed for LLVM auto-vectorization.
#[inline]
pub fn dot_product(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = [0.0_f32; 8];
    let (a_chunks, a_rem) = a.as_chunks::<8>();
    let (b_chunks, b_rem) = b.as_chunks::<8>();

    for (ac, bc) in a_chunks.iter().zip(b_chunks.iter()) {
        acc[0] += ac[0] * bc[0];
        acc[1] += ac[1] * bc[1];
        acc[2] += ac[2] * bc[2];
        acc[3] += ac[3] * bc[3];
        acc[4] += ac[4] * bc[4];
        acc[5] += ac[5] * bc[5];
        acc[6] += ac[6] * bc[6];
        acc[7] += ac[7] * bc[7];
    }

    let mut sum = (acc[0] + acc[1]) + (acc[2] + acc[3]) + (acc[4] + acc[5]) + (acc[6] + acc[7]);
    for (&x, &y) in a_rem.iter().zip(b_rem.iter()) {
        sum += x * y;
    }
    sum
}

#[inline]
fn is_nonzero_finite(v: &[f32]) -> bool {
    let mut norm_sq = 0.0_f32;
    for &x in v {
        if !x.is_finite() {
            return false;
        }
        norm_sq += x * x;
    }
    norm_sq > 1e-12
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::embedder::normalize_in_place;

    fn make_chunk(id: usize, tokens: usize) -> Chunk {
        Chunk {
            text: format!("chunk-{id}"),
            source_path: format!("file_{id}.rs"),
            start_line: 1,
            end_line: 10,
            tokens,
            source_kind: SourceKind::Code,
        }
    }

    /// Brute-force O(N^2) oracle for verifying exactness of incremental nearest-neighbor tracking.
    struct BruteOracle {
        items: Vec<(Chunk, Vec<f32>)>,
        cap: usize,
        tokens: usize,
        use_avx2: bool,
    }

    impl BruteOracle {
        fn new(cap: usize) -> Self {
            Self {
                items: Vec::new(),
                cap,
                tokens: 0,
                use_avx2: detect_avx2_fma(),
            }
        }

        fn insert(&mut self, chunk: Chunk, vec: Vec<f32>) {
            self.tokens += chunk.tokens;
            self.items.push((chunk, vec));
            while self.tokens > self.cap && self.items.len() >= 2 {
                self.evict_one();
            }
        }

        fn evict_one(&mut self) {
            let n = self.items.len();
            let mut best_a = 0;
            let mut best_b = 1;
            let mut best_sim = f32::NEG_INFINITY;
            for i in 0..n {
                let mut nn_j = usize::MAX;
                let mut nn_s = f32::NEG_INFINITY;
                for j in 0..n {
                    if i == j {
                        continue;
                    }
                    let s = dot_product_fast(&self.items[i].1, &self.items[j].1, self.use_avx2);
                    if s > nn_s {
                        nn_s = s;
                        nn_j = j;
                    }
                }
                if nn_s > best_sim {
                    best_sim = nn_s;
                    best_a = i;
                    best_b = nn_j;
                }
            }

            let victim = if n == 2 {
                best_a.max(best_b)
            } else {
                let stats = |t: usize, p: usize| -> (f32, f32) {
                    let mut sec = f32::NEG_INFINITY;
                    let mut sum = 0.0_f32;
                    for k in 0..n {
                        if k == t || k == p {
                            continue;
                        }
                        let s = dot_product_fast(&self.items[t].1, &self.items[k].1, self.use_avx2);
                        if s > sec {
                            sec = s;
                        }
                        if s > 0.0 {
                            sum += s;
                        }
                    }
                    (sec, sum)
                };
                let (sa, suma) = stats(best_a, best_b);
                let (sb, sumb) = stats(best_b, best_a);
                let diff = sa - sb;
                let evict_a = if diff.abs() > 1e-6 {
                    diff > 0.0
                } else if (suma - sumb).abs() > 1e-5 {
                    suma > sumb
                } else {
                    best_a > best_b
                };
                if evict_a { best_a } else { best_b }
            };

            self.tokens -= self.items[victim].0.tokens;
            self.items.swap_remove(victim);
        }
    }

    fn run_oracle_equivalence(matrix_limit: usize) {
        let dim = 40; // Tests both 32-wide AVX2 main loop, 8-wide tail, and scalar remainder.
        let cap = 250;
        let mut pool = DiversityPool::with_matrix_limit(dim, cap, matrix_limit);
        let mut oracle = BruteOracle::new(cap);

        let mut seed: u64 = 0x517c_c1b7_2722_0a95;
        let mut next_f32 = || -> f32 {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let bits = ((seed >> 33) as u32) as f32 / (u32::MAX as f32 / 2.0);
            bits - 1.0
        };

        for id in 0..250 {
            let mut v = vec![0.0_f32; dim];
            let cluster = (id % 5) as f32;
            for (d, slot) in v.iter_mut().enumerate() {
                *slot = next_f32()
                    + if d == (id % dim) {
                        2.0 + 0.1 * cluster
                    } else {
                        0.0
                    };
            }
            normalize_in_place(&mut v);
            let tokens = 20 + (id % 37);
            let c = make_chunk(id, tokens);
            pool.insert(c.clone(), &v);
            oracle.insert(c, v);

            let n = pool.len();
            assert_eq!(pool.total_tokens(), oracle.tokens);
            assert_eq!(n, oracle.items.len());
            if n >= 2 {
                for i in 0..n {
                    let nn = pool.nearest_idx[i];
                    assert!(nn < n && nn != i);
                    let mut best_s = f32::NEG_INFINITY;
                    for j in 0..n {
                        if i == j {
                            continue;
                        }
                        let s = dot_product(
                            &pool.vectors[i * dim..(i + 1) * dim],
                            &pool.vectors[j * dim..(j + 1) * dim],
                        );
                        if s > best_s {
                            best_s = s;
                        }
                    }
                    assert!(
                        (pool.nearest_sim[i] - best_s).abs() < 1e-5,
                        "step {id} item {i}: cached {} vs true {best_s}",
                        pool.nearest_sim[i]
                    );
                }
            }
        }

        let mut fast_ids: Vec<&str> = pool.chunks().iter().map(|c| c.text.as_str()).collect();
        let mut oracle_ids: Vec<&str> = oracle.items.iter().map(|(c, _)| c.text.as_str()).collect();
        fast_ids.sort();
        oracle_ids.sort();
        assert_eq!(fast_ids, oracle_ids);
    }

    #[test]
    fn incremental_pool_matches_bruteforce_oracle_in_matrix_and_fallback_modes() {
        run_oracle_equivalence(4096); // Dense similarity matrix + growth test
        run_oracle_equivalence(0); // On-demand fallback mode
    }

    #[test]
    fn avx2_dot_product_matches_portable_within_fp32_eps() {
        for len in [1, 7, 8, 15, 31, 32, 39, 64, 512, 517] {
            let a: Vec<f32> = (0..len).map(|i| ((i * 17) as f32).sin()).collect();
            let b: Vec<f32> = (0..len).map(|i| ((i * 31) as f32).cos()).collect();
            let portable = dot_product(&a, &b);
            let fast = dot_product_fast(&a, &b, detect_avx2_fma());
            assert!(
                (portable - fast).abs() < 1e-4,
                "len={len} portable={portable} fast={fast}"
            );
        }
    }

    #[test]
    fn tie_breaker_evicts_denser_cluster_member() {
        let mut pool = DiversityPool::new(2, 300);
        let mut v_dense_core = vec![1.0, 0.0];
        let mut v_dense_inner = vec![0.999, 0.044];
        let mut v_dense_outer = vec![0.95, 0.312];
        let mut v_outlier = vec![0.0, 1.0];
        normalize_in_place(&mut v_dense_core);
        normalize_in_place(&mut v_dense_inner);
        normalize_in_place(&mut v_dense_outer);
        normalize_in_place(&mut v_outlier);

        pool.insert(make_chunk(0, 100), &v_dense_core);
        pool.insert(make_chunk(1, 100), &v_dense_inner);
        pool.insert(make_chunk(2, 100), &v_dense_outer);
        pool.insert(make_chunk(3, 100), &v_outlier);

        let kept: Vec<&str> = pool.chunks().iter().map(|c| c.text.as_str()).collect();
        assert_eq!(kept.len(), 3);
        assert!(kept.contains(&"chunk-3"), "outlier must survive");
        assert!(kept.contains(&"chunk-2"), "outer cluster edge must survive");
        assert!(
            !kept.contains(&"chunk-1"),
            "denser interior member must be evicted"
        );
    }

    #[test]
    fn shared_cp_finalization_covers_all_four_cases() {
        assert_eq!(
            compute_shared_targets(350_000, 150_000, 500_000, 500_000),
            (350_000, 150_000)
        );
        assert_eq!(
            compute_shared_targets(350_000, 150_000, 500_000, 40_000),
            (460_000, 40_000)
        );
        assert_eq!(
            compute_shared_targets(350_000, 150_000, 100_000, 500_000),
            (100_000, 400_000)
        );
        assert_eq!(
            compute_shared_targets(350_000, 150_000, 120_000, 80_000),
            (120_000, 80_000)
        );
        assert_eq!(
            compute_shared_targets(350_000, 150_000, 400_000, 40_000),
            (400_000, 40_000)
        );
    }
}
