# Strata Design Decisions

This document outlines the core architectural and algorithmic choices made in Strata, detailing the alternatives considered and the rationale behind each decision.

## 1. Vector Indexing: Vamana vs. HNSW

### Context
Strata needs an indexing algorithm for fast, high-recall approximate nearest neighbor (ANN) search over millions of dense vectors.

### Alternatives
- **HNSW (Hierarchical Navigable Small World):** The industry standard (used by FAISS, Weaviate, Qdrant, Milvus). It uses a multi-layered graph for fast logarithmic search but consumes significant memory (bidirectional edges on multiple layers).
- **Vamana (DiskANN):** A single-layer graph algorithm tailored for out-of-core (disk-backed) memory. It builds a pruned proximity graph whose neighbour lists can be read from disk during search.

### Decision
**Vamana** is the on-disk index and **HNSW** the in-memory one.
- **Why:** HNSW keeps every vector and edge in memory. A Vamana search keeps only compressed codes there and reads the rest
  from disk. The server currently uses HNSW only, and building a Vamana index still needs every vector in memory.

## 2. Sharding Strategy: Hash vs. Range

### Context
Data must be partitioned across nodes in the Raft cluster to scale out storage and compute.

### Alternatives
- **Hash Sharding:** Keys are hashed, and the hash determines the shard. Even distribution, but no efficient range scans.
- **Range Sharding:** Contiguous blocks of keys form a shard. Allows range scans, split and merge, but can develop hotspots.

### Decision
**Range Sharding.** The routing table maps key ranges to Raft groups.
- **Why:** it supports ordered scans and lets a shard be split or merged by moving a boundary. Vector k-NN search has to
  scatter to every shard under either scheme, so it does not decide the question. Hotspots are left to the rebalancer.

## 3. Clock Synchronization: HLC vs. TrueTime

### Context
Cross-shard distributed transactions require comparable timestamps to order writes.

### Alternatives
- **Google TrueTime:** Hardware-assisted clocks (atomic/GPS) providing strict bounds on uncertainty. Offers external consistency (Strict Serializability) but requires specialized hardware.
- **Hybrid Logical Clocks (HLC):** Combines physical NTP clocks with a logical counter.

### Decision
**Hybrid Logical Clocks (HLC)**.
- **Why:** Strata is designed to be an open-source system deployable on commodity hardware in standard cloud environments (AWS, GCP, bare metal) where hardware-assisted bounded clocks are unavailable. HLCs order causally related events without special hardware, but give no external consistency.

## 4. Distributed Transactions: Percolator vs. Basic 2PC

### Context
To support atomic multi-shard writes and secondary indexing updates, a distributed commit protocol is required.

### Alternatives
- **Basic Two-Phase Commit (2PC):** Requires a heavy coordinator state, blocks indefinitely on coordinator failure, and suffers from read-write blocking.
- **Percolator-style 2PC:** Decentralizes the transaction state into the data cells themselves using locks and write intent records.

### Decision
**Percolator-style 2PC**.
- **Why:** Percolator elegantly maps to our Raft-backed LSM tree. By storing locks alongside data (`lock_key`, `write_key`), we remove the need for a centralized transaction manager, eliminating a massive scalability bottleneck and single point of failure. It targets Snapshot Isolation, not Serializability, and supports multi-version reads.
