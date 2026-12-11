# Newton Development Guidelines

Read and follow the canonical [source code and public API guidelines](CODING_GUIDELINES.rst) before changing or reviewing Newton code. This file contains agent-specific workflow instructions; the linked guide is authoritative for coding and API design.
For reviews, also read and apply the [review guidelines](REVIEW_GUIDELINES.rst) and follow `.agents/skills/code-review-newton/SKILL.md`.

## Dynamic world boundaries

- World lifecycle belongs to Newton: `newton.worlds.WorldDirectory` owns world identities, generations, placement, admission and compaction planning. World storage also belongs to Newton: `newton._src.sim.world_storage` owns typed tables, readiness, withdrawal, retirement and row transfers. Warp owns only simulation-agnostic mechanisms: `warp.experimental.virtual_memory` provides physical page pools and address ranges that never move, and Warp's capture core provides graph retention and parallel branches. Build storage on Warp's public `PagePool` and `Reservation`; do not add a second page or address-range layer to Newton, and do not move storage or lifecycle policy into Warp.
- MJWarp owns numerical types, local allocations, defaults, alignment, reset and transfer semantics. Newton composes its native operations with its world storage and Warp's graph operations; MJWarp never imports Newton or Warp's virtual memory module. Do not restore StepBindings, Data.scratch, a native managed workspace, or a second native field/default catalog.
- The MuJoCo world composition consists of passive records and free operations. Do not add forwarding methods, computed properties, custom allocation constructors or a generic runtime manager. Borrowed population records contain actual descriptors; validate their lifetime before allocating or recording consumers. Public count validation must not traverse private scratch; compose its canonical descriptor signature into full preparation and backing-service validation.
- Newton's MuJoCo preparation emits the authoritative numeric model mapping. Tasks select from that mapping and keep their own scalar-joint or control restrictions; they must not reconstruct private actuator encodings or import private native solver APIs.
- Declare solver replication relations where buffers are allocated. Replicate device-owned property-edit history and model-update scratch; do not restore host history mirrors or runtime readbacks when integrating graph-safe upstream updates.
- MJWarp's array_fields, replace_arrays and metadata_signature own native enumeration, rebinding and metadata validation. Newton consumes declared dimensions and freezes concrete and symbolic descriptors; do not introduce a native schema walker in Newton.
- Choose persistent field packing by its declared domain: all nonempty contact columns use prefix-backed storage, including scalar and vector element arrays. Preserve dense one-dimensional world counters separately; array rank alone must not determine the contact backing policy. Gate reserved contact capacity greater than readiness with zero dense contact payload.
- Numerical stages allocate scratch locally. Do not restore StepWork, scratch-layout catalogs or external context/array injection APIs; algorithm-local contexts may remain inside their owning stage. Backing, readiness, graph bindings and publication belong here.
- All temporaries use ordinary numerical allocations. Warp's canonical allocation records and exact W/C/D count identities are their only layout source; native region completion proofs permit storage reuse. Allocate private transient storage only for actual domain payloads, with its own readiness in admission, growth, shrink and retirement. Fixed native arrays remain dense graph-lifetime owners, explicitly reported outside the packed budget. Never initialize or compact transient scratch as episode state. Discovery is non-executable and bounded; callbacks reproduce the same recording twice without host side effects.
- Attribute native scratch to the exact canonical regions returned at numerical call sites, never region counts or equal maxima. Zero-element requests still require native attribution but have no storage domain; bind distinct empty descriptors. Reject unknown symbolic operands or explicit strides before allocating storage. Fixed native requests have no fabricated dynamic domain.
- Query compatible allocation pairs in one Warp dependency batch. Within-step reuse requires the admitted numerical path's explicit no-indirect-transient-access contract and Warp's complete consumer-order proof; opaque native operations refuse finer reuse. Keep callbacks outside that contract, preserve exact count domains and revalidate final physical overlaps. Never substitute kernel names, numerical stage labels or equal sizes for a lifetime proof.
- Candidate and CCD numerical counts are the authoritative minimum over all actual owners in each domain; share their exact scalar identity for managed memory admission. Freeze their descriptors even when a domain has no scratch. Service validation iterates authoritative population owners, never caller-replaceable view tuples. Keep CCD admission zero before discovery, withdraw C/D counts inside the guarded joined shrink phase, and publish only after all corresponding stores are ready. Do not retain an empty CCD Data owner.
- Newton supplies concrete capacity Data and authoritative population scalars, and constructs its shallow execution projection with exact Warp CountParameter identities. Equal maxima never establish domain identity. Concrete VMM descriptors still need accessible-range authorization for IO.
- Capture ordinary Warp launches with canonical operand and memory-operation records. This root owns count meaning, storage admission, exact native/application memory ranges and the ordered lifecycle program. Warp owns count binding and update buffers; callbacks declare dynamic operands directly using the borrowed execution Data. Reject callback memory operations until their storage admission is established.
- Keep count binding, byte-layout checks, graph identity, retention and native dependency proofs in Warp; retain tables and transfers with their `retain_graph`, which also refuses to close them while the graph lives; do not move an old managed workspace class wholesale into this root. Freeze storage/count relations before recording and invalidate failed captures. Release preparation callbacks after binding.
- Generated-kernel invalidation uses MJWarp's cache operation, never its private cache representation. Execution count meaning comes from canonical operands, independently of memoization or kernel identity.

- Use the cloner's prototype/occurrence/instance relations as the architectural reference: resolve names and paths to integer IDs before entering numeric relation APIs. Do not accept `int | str` identities or repeat symbolic resolution downstream.
- Keep lifetime validity, physical readiness and task participation with their respective owners. Public world records describe numeric relations and the domain publication protocol; allocation and scheduling scratch stays private.
- Readiness queries check borrowed population identity and lifetime, then read authoritative storage and retirement state. Do not revalidate unrelated numerical descriptors in these queries; preserve full descriptor checks at consumer preparation and backing-service boundaries.
- Physics callbacks consume borrowed population data and use ordinary Warp launches. They must not borrow private field-storage owners or separately notify a graph updater. Numeric launch declarations do not certify memory-operation storage: reject callback fills/copies until their exact operands have an explicit storage-admission path.
- Physics callbacks declare dynamic counts at ordinary Warp launch sites through `population.execution_data`; integer operands mean fixed work. Do not restore an application-binding compiler or per-population node ledger. Callback memory operations still require explicit storage admission.
- Validate prepared native descriptors after the final physics callback at the population composition boundary, before pose recording or publication. Ordinary kinematics receives numerical data only.
- Test inverse mappings, multiplicity, stale generations and allowed writes, and add structural gates for rejected boundary crossings. Matching numerical outputs alone does not establish architectural completeness.
- Name immutable definitions prototypes and mutable instances populations. Distinguish a reusable world ID, a lifetime handle (ID and generation), a storage slot and a request index.
- Generation exhaustion must never make a live world impossible to destroy. Retire a terminal generation without wrapping; permanently exclude its dead identity from reuse.
- Invalid transaction or compaction phases cancel publication and advancement until a fresh batch; later stages must not restore permission from the rejected transaction.
- Fresh W/C/D growth checks every domain before mapping, maps the complete batch before readiness publication, and initializes contact Data suffixes and publishes joint C/D counts before directory admission. Consume ordered directory-service receipts into sticky native health before their buffer can be reused. Historical growth joins readers and publication but only adds mappings; never delegate growth to resizing or release backing. Deferred shrink withdraws directory admission, then shared C/D counts, then readiness of every persistent and transient owner; latch every receipt and order all future consumers after the complete publication. Keep one pending batch until reclamation or cancellation; cancellation preserves the withdrawn prefix and is forbidden after any field starts reclamation. Joined resize remains explicit; no task may inspect backing ledgers to choose a service path.
- Deferred backing dependencies and quarantine use checked CUDA event operations and maintenance joins. Retain pending owners and original errors after failure; leave a failed maintenance scope before quarantining.
- Capture independent prototype initialization and relocation as sibling branches, joining before shared directory publication. Branch callbacks may write only their admitted prototype destinations and acknowledgements; complete global update/error guards remain before any physics branch.
- Evaluate a shared lifecycle predicate once around parallel work with that same predicate; do not repeat one conditional decision per prototype. Contact invalidation remains native-owned, covers emptied populations independently of readiness and physics permits, and retains exact per-branch memory attribution.
- Keep live counts, protected prefixes, certified ready prefixes and reserved capacities distinct. Readiness can be withdrawn without unmapping memory; mapped bytes do not establish safe access. Order shared-budget reclamation by actual mapped byte ranges, including unpublished headroom retained after clean failed growth, rather than by readiness.
- Keep batch diagnostics on batch results, not membership relations. Expose borrowed directory data from a physics composition root; keep its mutating directory owner private.
- Keep borrowed relation and batch diagnostics readable after quarantine or closure. Read access does not grant submission rights or certify physical readiness.
- Reject Boolean and lossy numeric coercions at integer identity, capacity and byte-count boundaries. Name byte units and mapping directions explicitly.
- Validate launch declarations before emitting kernels. An irreversible preparation failure invalidates the entire graph; another updater must not publish it after a caught error. Keep preparation callbacks out of retained execution state.
- Roll back physical-handle acquisition on every exceptional exit, including interruption. Keep cleanup survivors in the authoritative ledger and keep failed-retirement diagnostics readable for retry.
- Reject unsafe copy aliasing before launch. Exact self-copy can do no work; disjoint packed fields remain valid even when their enclosing address spans overlap.
- Key typed fill patterns by canonical element bytes, never display representations. Equivalent typed values share prepared patterns; distinct bytes remain distinct, including during capture.
- Numerical parity must reject nonfinite state explicitly. Include allocation reuse and poisoned scratch in first-write regressions; matching NaNs are not evidence of correct dynamics.
- MuJoCo 3.17 owns convergence scaling from the current mass matrix. Do not retain a second mean-inertia calculation or refresh compilation-only statistics during model notifications; use native constant updates directly.
- Omit a generic derived-property refresh only when the prepared bank proves its edit provenance remains unchanged. Keep that certificate in the existing bank relation; do not add a mirrored cache flag or bypass later generic invalidation and mode transitions. Withdraw it before a world transfer can replace that history, including transfers that subsequently fail.
- Keep test-only fault injection out of public constructors. Patch private driver loaders in tests instead of exporting a fake-driver callback ABI.
- Document every supported public owner method and property so the API documentation filter cannot silently hide operations; gate this without asserting incidental prose or inherited members.
- Verify decorated Warp records in rendered Sphinx pages: every field needs its source description and type, and compiler metadata must not appear as public record members.
- A homogeneous world prototype must broadcast each nonempty batched Model parameter from one row. Compaction relocates live Data, not immutable Model parameters; reject slot-dependent model batches before allocation.
- After graph retirement and consumer joins, invalidate borrowed native views and detach owned program metadata; invalid views must not prolong native Data projections. Capture closures retain population owners, not detached Data projections that outlive close through retained exceptions. Preserve only documented diagnostics and retryable resource ledgers.

## Workflow

- Create a feature branch on your fork before committing—never commit directly to `main`. Give the pull request a concise, descriptive title.
- Use imperative mood in commit messages ("Fix X", not "Fixed X"), with a roughly 50-character subject and a body wrapped at 72 characters that explains what and why.
- Verify regression tests fail without the fix before committing.

Run `uvx pre-commit run -a` to lint and format before committing. Use `uv` for all commands; fall back to `venv` or `conda` only if `uv` is unavailable.

```bash
# Examples
uv sync --extra examples
uv run -m newton.examples basic_pendulum
```

## Tests

Follow the canonical [test organization and runtime guidelines](CODING_GUIDELINES.rst#test-organization-and-runtime) when changing or reviewing tests.

```bash
uv run --extra dev -m newton.tests
uv run --extra dev -m newton.tests -k test_viewer_log_shapes           # specific test
uv run --extra dev -m newton.tests -k test_basic.example_basic_shapes  # example test
uv run --extra dev --extra torch-cu12 -m newton.tests                  # with PyTorch
```

```bash
# Benchmarks
uvx --with virtualenv asv run --launch-method spawn main^!
```

## PR Instructions

- If opening a pull request on GitHub, use the template in `.github/PULL_REQUEST_TEMPLATE.md`.
- Follow `changelog/README.md`: add a Towncrier fragment for user-facing changes instead of editing `CHANGELOG.md` directly. A `.skip` reason is optional for changes without user-facing impact.
- Preview fragments with `uvx --from towncrier==25.8.0 towncrier build --draft --version X.Y.Z --date YYYY-MM-DD`.

## Examples

- Follow the `Example` class format.
  - Implement `test_final()` or `test_post_step()`; an example may implement both.
  - In test mode, `test_post_step()` runs after each simulation step and `test_final()` runs after the example completes.
- Register the example in `README.md` with its `python -m newton.examples <name>` command and a 320x320 JPEG screenshot.
- Include a module docstring with a general description, success criteria, and run commands, as described in `docs/guide/development.rst` (Embedded success criteria). CI checks every registered example.
