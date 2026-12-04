# Runtime architecture and support boundaries

## Three state lifetimes

| Lifetime | Shared implementation | Responsibility |
| --- | --- | --- |
| One speculative round | `persistent_arena`, `runtime_session`, `kv_window`, `kv_cache`, `feature_exchange`, `state_workspace` | Register graph slots, maintain logical/physical cache positions, commit accepted rows, reuse feature and metadata storage |
| Requests and sessions | `request_history`, `request_arenas`, `request_resources`, adapter snapshots | Restore matching target and draft history; preserve resident state between conversation turns |
| Memory pressure | `resource_ladder`, `draft_lifecycle`, `decode_resource_adapter`, `draft_resume_history` | Observe available memory, choose staged actions, detach resources at legal boundaries, recover draft state before reattachment |

The public headers retain the historical `dflash` namespace. DFlash, EAGLE-3, and MTP use these components, while their model-specific graph and decoder classes implement different acceptance and state semantics. This is not one universal model graph or a claim that every switch combination is interchangeable.

## Persistent storage and accepted-state updates

Graph I/O lives in reusable registered slots. Compatible QNN contexts can register views of the same backing allocation; ownership and registration lifetimes remain distinct. A graph may be released while other live views retain the shared allocation.

KV updates track a logical history and a physical ring cursor. Accepted rows are written into one or two wrapped spans instead of shifting the whole historical window. Dimension-major key storage needs layout-aware copies rather than one contiguous token-row copy. Graph output selection is supplied by the adapter.

Target feature pages supply the drafter's required history. RoPE rows, masks, and preparation workspaces are retained where valid. Finite-precision attention reductions can depend on KV physical order and graph width; ring/linear or chunking changes are not promised to be token-identical.

## Adapter semantics

- **DFlash:** one graph proposes a block. Persistent draft KV tracks consumed committed target features. A saved draft state plus the retained feature window supports recovery; background catch-up uses private draft state until a legal reattachment boundary.
- **EAGLE-3:** recursive drafting writes provisional KV. The adapter saves overwritten rows, rolls back rejected rollout, and fills accepted token/feature history. Fixed S4 trees commit the accepted path; the common KV layer does not choose that path.
- **MTP:** ordinary KV commits together with convolutional and GDN state from the accepted boundary. Matching registered state buffers can exchange bindings. Recurrent state requires checkpoints; it cannot be truncated as if every tensor had a token axis. Sharing a producer's state requires preserving it before producer teardown.

## Prefix and session reuse

Prefix snapshots retain token identities and the inference payload needed for restoration: target KV, boundary features/prediction data, draft state, and recurrent checkpoints when applicable. Lookup checks common token history, then selects a restorable boundary. Target chunk replay and finer-grained draft restoration can start at different positions. Missing draft history is rebuilt from known tokens/features before speculation resumes.

Session continuation keeps the immediately preceding conversation state resident and consumes appended input. S32 continuation is an explicit path with geometry and state restrictions. In particular, MTP S32 exports only its final recurrent state, so padded rows must not be committed.

## Memory reclamation

The staged ladder moves from resident speculation through independent-cache eviction, cold-prefill release, draft release, and a narrower single-row target. It uses system available memory, fresh observations, dwell intervals, and reservations for loading. Active references and queued prefill demand affect what can actually be freed.

Workers can destroy detached contexts and load draft resources while the active target continues decoding. DFlash additionally has an opt-in asynchronous catch-up path. EAGLE-3 and MTP retain bounded token/feature replay records while the drafter is absent; overflow keeps the session target-only rather than attaching stale state.

Releasing a graph does not imply that all shared weights or DMA-BUF allocations are freed. Target-width switching and some recovery preparation still introduce synchronous work. The implementation does not guarantee uninterrupted TPOT, lower latency under every pressure pattern, or that every feature combination has been measured.
