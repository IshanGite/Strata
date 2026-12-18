# Formal Models

The TLA+ specifications of the consensus and transaction protocols, with the bounds in their `.cfg` files. **No TLC output is
recorded in this repository, so treat every property below as intended, not proven.**

## Specifications

### 1. Raft Core (`RaftCore.tla`)
- **Properties stated**: 
  - `ElectionSafety`: At most one leader per term.
  - `LogMatching`: If two logs have an entry with the same index and term, they are identical up to that index.
  - `StateMachineSafety`: If a server has applied a log entry at a given index, no other server will ever apply a different log entry for the same index.
- **Model Bounds**: 3 Servers, 2 Values, Max Term = 2, Max Log Length = 2.

### 2. Joint Consensus (`JointConsensus.tla`)
- **Properties stated**:
  - `Safety`: No concurrent leaders with different configurations can be elected in the same term. Disjoint active quorums never simultaneously elect a leader.
- **Model Bounds**: 4 Servers (C1 = 3, C2 = 3, two shared). There is no bound on election terms, so the state space is
  infinite and the model needs a state constraint before it can be explored fully.

### 3. Transaction Protocol (`TxnProtocol.tla`)
- **Properties stated**:
  - `Atomicity`: No transaction is partially visible. If any key updated by a transaction is seen as committed, all other keys involved in the transaction are also seen as committed (by resolving via the primary lock).
- **Model Bounds**: 2 Keys, 2 Transactions.

## Limitations of the Model

Even once checked, these models would be limited:
- **State Space Bound**: The models are bounded to small numbers of servers (3-5), terms, and log entries to keep checking times reasonable. Unbounded log lengths or terms are not verified.
- **Network Model**: The network is modeled as a simple asynchronous message pool where messages can be reordered or delayed. Real-world Byzantine faults, arbitrary byte corruption, and complex network partitions (beyond simple message loss/delay) are not covered.
- **Implementation Discrepancy**: Checking them would verify the *specification*, not the Rust code. Bugs might still exist in the Rust implementation due to memory handling, async task scheduling, or logical errors not present in the idealized TLA+ model.
