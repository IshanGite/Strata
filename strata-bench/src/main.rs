//! Index benchmark: builds the real HNSW and disk-backed Vamana indexes and measures them
//! against exact brute-force search on the same vectors.
//!
//! Run from the repository root:
//!
//! ```text
//! cargo run --release -p strata-bench -- [vectors] [queries]
//! ```
//!
//! The data is synthetic (clustered, 128 dimensions, fixed seed). This is a single-node,
//! single-thread measurement of the index layer. It does not measure the cluster, the
//! transaction path or any other database.

use std::time::Instant;

use rand::{rngs::StdRng, Rng, SeedableRng};
use strata_index::{
    hnsw::{HnswConfig, HnswIndex},
    vamana::VamanaConfig,
    vamana_disk::VamanaDiskIndex,
    AnnIndex,
};
use strata_simd::l2_distance;

const DIM: usize = 128;
const K: usize = 10;
const CLUSTERS: usize = 100;
const SEED: u64 = 42;

struct Row {
    name: &'static str,
    recall: f64,
    p50_us: f64,
    p99_us: f64,
    build_s: f64,
    memory_mb: f64,
}

fn main() {
    let args: Vec<usize> = std::env::args()
        .skip(1)
        .map(|a| a.parse().expect("arguments must be whole numbers"))
        .collect();
    let n = args.first().copied().unwrap_or(20_000).max(K);
    let queries = args.get(1).copied().unwrap_or(1_000).max(1);

    let mut rng = StdRng::seed_from_u64(SEED);
    let centres: Vec<Vec<f32>> = (0..CLUSTERS)
        .map(|_| (0..DIM).map(|_| rng.gen::<f32>()).collect())
        .collect();
    let mut sample = || -> Vec<f32> {
        let centre = &centres[rng.gen_range(0..CLUSTERS)];
        centre
            .iter()
            .map(|c| c + rng.gen_range(-0.25..0.25))
            .collect()
    };
    let data: Vec<(u64, Vec<f32>)> = (0..n as u64).map(|id| (id, sample())).collect();
    let probes: Vec<Vec<f32>> = (0..queries).map(|_| sample()).collect();

    let mut latencies = Vec::with_capacity(queries);
    let truth: Vec<Vec<u64>> = probes
        .iter()
        .map(|q| {
            let start = Instant::now();
            let ids = exact(&data, q);
            latencies.push(start.elapsed().as_secs_f64() * 1e6);
            ids
        })
        .collect();
    let mut rows = vec![Row {
        name: "Brute force (exact)",
        recall: 1.0,
        p50_us: percentile(&mut latencies, 0.50),
        p99_us: percentile(&mut latencies, 0.99),
        build_s: 0.0,
        memory_mb: (n * DIM * 4) as f64 / 1e6,
    }];

    let start = Instant::now();
    let mut hnsw = HnswIndex::new(DIM, HnswConfig::default());
    for (id, vector) in &data {
        hnsw.insert(*id, vector).expect("hnsw insert");
    }
    let build_s = start.elapsed().as_secs_f64();
    rows.push(measure("HNSW (in memory)", &hnsw, build_s, &probes, &truth));

    let dir = std::env::temp_dir().join(format!("strata-bench-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create a temporary directory");
    let mut config = VamanaConfig {
        pq_subspaces: 16,
        beam_width: 8,
        rerank_factor: 10,
        ..VamanaConfig::default()
    };
    let start = Instant::now();
    VamanaDiskIndex::build(&data, config.clone(), &dir, "bench").expect("vamana build");
    let build_s = start.elapsed().as_secs_f64();
    for (name, rerank_factor) in [
        ("Vamana (on disk), re-rank 100", 10),
        ("Vamana (on disk), re-rank 300", 30),
    ] {
        config.rerank_factor = rerank_factor;
        let vamana = VamanaDiskIndex::open(config.clone(), &dir, "bench").expect("vamana open");
        rows.push(measure(name, &vamana, build_s, &probes, &truth));
    }
    std::fs::remove_dir_all(&dir).expect("remove the temporary directory");

    println!("{n} vectors, {DIM} dimensions, {queries} queries, seed {SEED}\n");
    println!("| Index | Recall@{K} | p50 (us) | p99 (us) | Build (s) | Memory (MB) |");
    println!("|---|---|---|---|---|---|");
    for r in &rows {
        println!(
            "| {} | {:.3} | {:.0} | {:.0} | {:.1} | {:.1} |",
            r.name, r.recall, r.p50_us, r.p99_us, r.build_s, r.memory_mb
        );
    }
}

/// Ids of the true nearest neighbours, by scanning every vector.
fn exact(data: &[(u64, Vec<f32>)], query: &[f32]) -> Vec<u64> {
    let mut all: Vec<(f32, u64)> = data
        .iter()
        .map(|(id, v)| (l2_distance(query, v), *id))
        .collect();
    all.select_nth_unstable_by(K - 1, |a, b| a.0.total_cmp(&b.0));
    all.truncate(K);
    all.into_iter().map(|(_, id)| id).collect()
}

fn measure(
    name: &'static str,
    index: &dyn AnnIndex,
    build_s: f64,
    probes: &[Vec<f32>],
    truth: &[Vec<u64>],
) -> Row {
    let mut latencies = Vec::with_capacity(probes.len());
    let mut hits = 0;
    for (query, expected) in probes.iter().zip(truth) {
        let start = Instant::now();
        let found = index.search_knn(query, K).expect("search");
        latencies.push(start.elapsed().as_secs_f64() * 1e6);
        hits += found.iter().filter(|(id, _)| expected.contains(id)).count();
    }
    Row {
        name,
        recall: hits as f64 / (probes.len() * K) as f64,
        p50_us: percentile(&mut latencies, 0.50),
        p99_us: percentile(&mut latencies, 0.99),
        build_s,
        memory_mb: index.stats().memory_bytes as f64 / 1e6,
    }
}

fn percentile(values: &mut [f64], q: f64) -> f64 {
    values.sort_by(f64::total_cmp);
    values[((values.len() - 1) as f64 * q).round() as usize]
}
