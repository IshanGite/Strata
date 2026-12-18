# Strata

A distributed vector database written from scratch in Rust: Raft replication, range-partitioned shards, Percolator-style
transactions, and HNSW and Vamana (DiskANN) nearest-neighbour search.

It is a learning and research codebase, **not production software**. It is used as a library: there is no server binary yet,
and the tests start multi-node clusters inside one process, talking over gRPC on localhost.

## What is here

| Crate | What it does |
|---|---|
| `strata-consensus` | Raft: elections, log replication, snapshots, joint-consensus membership changes |
| `strata-sharding` | Range routing table, one Raft group per shard, split, merge and rebalance planning |
| `strata-txn` | Hybrid logical clocks, multi-version reads, two-phase commit with a primary lock |
| `strata-storage` | LSM tree: write-ahead log, memtable, SSTables, Bloom filters, compaction |
| `strata-index` | HNSW in memory, Vamana on disk with product quantisation, learned entry points |
| `strata-simd` | Distance functions (NEON on Arm, plain Rust elsewhere) and the product quantiser |
| `strata-planner` | Chooses a search strategy from filter selectivity and memory size |
| `strata-server` | Put, get, delete, range scan and scatter-gather k-nearest-neighbour search over gRPC |
| `strata-runtime` | Clock, disk and network behind a trait, with a small simulated version |

The tests cover elections under network partitions, a three-node cluster losing its leader mid-write, cross-shard commits,
write conflicts, a coordinator crash during commit, search across nodes holding different shards, shard split and merge, crash recovery with a million keys, and search
recall against brute force.

```bash
cargo test --workspace
```

## Benchmarks

One thread, one machine (Apple M4, 16 GB), 20,000 synthetic vectors of 128 dimensions in 100 clusters, 1,000 queries,
recall against exact search. This measures the index layer only, not the cluster.

```bash
cargo run --release -p strata-bench
```

| Index | Recall@10 | p50 (µs) | p99 (µs) | Build (s) | Memory (MB) |
|---|---|---|---|---|---|
| Brute force (exact) | 1.000 | 251 | 590 | 0.0 | 10.2 |
| HNSW (in memory) | 1.000 | 75 | 92 | 7.7 | 15.8 |
| Vamana on disk, re-rank 100 | 0.783 | 189 | 213 | 8.8 | 0.8 |
| Vamana on disk, re-rank 300 | 1.000 | 431 | 484 | 8.8 | 0.8 |

- HNSW is the fast option when the data fits in memory.
- Vamana holds about 5% of HNSW's memory. To match its recall it re-ranks 300 candidates from disk, and at this size that is
  **slower than scanning every vector**. The data set is small enough to sit in the operating system's file cache, so these
  numbers say little about behaviour on a data set larger than memory.

### A bug worth knowing about

An earlier version of the disk index found under 1% of the true neighbours on this benchmark, and its tests passed. Two causes:

1. Pruning removes the long edges between clusters, so a search starting from the medoid alone never left its own cluster.
   Searches now start from up to 256 points spread across the data, and a repair pass makes every vector reachable.
2. The quantiser added up plain distances per subspace. Only squared distances add up, so candidates were ranked wrongly.

Both now have regression tests that fail on the old code.

## Known gaps

- **Vector indexes are not replicated or saved.** A put updates the in-memory HNSW index on the node that receives it. The
  index does not go through Raft and is not rebuilt after a restart. The server fixes the dimension at 128, and does not use
  the Vamana index or the planner.
- **Building the Vamana index holds every vector in memory**; only searching it is disk-backed.
- **The write-ahead log is not fsynced**, and consensus ignores errors from writing it. A power failure can lose acknowledged
  writes.
- **No linearizable reads.** Reads come from local storage with no leader lease or read index, so they can be stale.
- **Transactions aim for snapshot isolation, not serializability.** Cleanup of abandoned locks relies on a simple timeout.
- **Search can return partial results.** A search asks only the first node listed for a remote shard, and skips it without an error
  if that node cannot be reached.
- **The simulator is a scaffold.** It builds nodes and steps a clock; it does not yet run a workload or check results.
- **The WebAssembly client compiles, but cannot reach the server**, which does not speak gRPC-Web.

## Formal models

[`docs/formal/`](docs/formal/) holds TLA+ specifications of Raft, joint consensus and the commit protocol, written alongside
the code. They describe the design and do not check the Rust. No model-checker output is recorded, and the joint-consensus
model puts no bound on election terms, so it cannot be explored exhaustively as written.

## More

[Architecture](docs/ARCHITECTURE.md) · [Design decisions](docs/DESIGN_DECISIONS.md)
