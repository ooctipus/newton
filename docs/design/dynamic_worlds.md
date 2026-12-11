# Growable-memory native world populations

`newton.solvers.mujoco_worlds_prepare` composes homogeneous MJWarp prototypes into a changing set of world instances. Its result is a passive `MuJoCoWorlds` record. Each prototype keeps its topology, geometry, inertia and solver constants. A replacement initializes another prototype's instance and publishes a new lifetime; it does not rewrite an articulation's topology in place.

This API is experimental. It requires CUDA and Python 3.11 or newer, and Newton's optional `sim` dependencies. Importing base Newton does not load this optional composition.

The current integration build uses MuJoCo `3.17.1.dev1007121963` from `https://py.mujoco.org/`, selected by the repository's uv source and override. The application must also select the qualified custom Warp build for recorded counts and allocations: [Warp PR #1](https://github.com/ooctipus/warp/pull/1) is merged into `ooctipus/warp:mem_fragmentation` at `3806983b31eff7bc3ec677ee324bc4179c086c33`. Released Warp does not provide the required count-update API or `warp.experimental.virtual_memory`. Newton's optional dependency pins select the matching MJWarp revision; Warp installation remains application-owned.

## Ownership

The consuming application owns prototype preparation, controls, initialization payloads, observations, reset policy, graph submission and maintenance scheduling. Newton's MuJoCo world operations own the native population composition:

- `newton.worlds.WorldDirectory` owns world identities, generations, placement and admission: the world lifecycle. Its records (`WorldCommands`, `WorldResults`, `WorldDirectoryData`, ...) are Warp structs that task kernels read directly.
- Newton's world storage owns `Table` (typed W/C/D rows with published readiness, device-checked stream-ordered withdrawal and non-blocking reclamation) and `TableTransfer` (validated row copies for initialization and compaction). It builds on `warp.experimental.virtual_memory`, which owns mechanisms without simulation knowledge: `PagePool` (budgeted physical pages shared by every population) and `Reservation` (address ranges that never move, with memory mapped behind their front).
- Warp's capture core retains resources (`Graph.retain`), composes parallel branches (`wp.capture_parallel`) and binds declared counts to captured CUDA kernel nodes; it chooses no physics stages.
- MJWarp owns numerical Data, defaults, alignment requirements and ordinary local scratch allocations. Algorithm-local records such as `SolverContext` remain inside their numerical stages. MJWarp imports neither Newton nor Warp's virtual memory module and has no storage, readiness, graph-binding or publication manager.
- Newton owns the admitted feature subset, lifecycle ordering and storage admission. Native work and callbacks declare symbolic count operands directly; one Warp update point receives the exact W/C/D sources. Warp owns binding and replay resources.
- Native MJWarp `Data` is the authoritative physical state. There is no dense Newton `State` mirror.

`mjw.array_fields(model_or_data)` yields native paths, borrowed arrays and their declared
dimensions. `mjw.replace_arrays(template, arrays)` binds replacement arrays without copying
payload or assigning readiness. MJWarp owns this representation; Newton consumes its
`nworld`/`naconmax` axes to allocate storage, then changes scalar capacities explicitly with
`dataclasses.replace`. Numerical extents never determine capacity domains, and an array
appearing at two native paths does not acquire a second allocation owner.

All numerical stages allocate their own temporary arrays at their point of use.
There is no `StepWork`, external numerical-context injection, or parallel scratch
layout catalog. Warp records ordinary allocations with their exact symbolic
operands. Newton owns no second native shape or field catalog. Numerical alignment
checks remain with MJWarp; typed packing and accessible-range checks belong to Newton's
world storage `Table`, and unmapped-memory checks on whole-array operations belong to Warp.

Capture performs two startup recordings. The first is non-executable discovery:
Warp supplies distinct, unmapped CUDA virtual addresses without committing maximum
temporary payloads. Newton packs compatible occurrences only when Warp proves
that all earlier consumers complete before all later consumers. Each numerical
substep has its own closed region inside the existing conditional and parallel
program. The admitted numerical path promises no indirect access to temporary
arrays, allowing proofs inside a region; unknown native operations refuse that
finer reuse. Persistent callback outputs stay outside these contracts. Newton
batches compatible allocation pairs into one native-order query, then substitutes
distinct array views. Warp revalidates the final operands and DAG before executable
publication. Only exact regions returned at native step call sites own these
allocations. Unknown symbolic dimensions and explicit strides are rejected.

Newton constructs concrete capacity `Data` and a shallow execution projection
using the same arrays and three distinct Warp `CountParameter` identities for
worlds, contact candidates and CCD work. Equal bounds never establish count
meaning. Nonempty dynamic requests must carry the exact leading count identity.
Each domain with payload gets one private transient field storage; absent domains
have no placeholder owner. Fixed native requests use dense graph-lifetime arrays;
zero-element requests retain distinct empty descriptors and need no count domain.
Names are only numeric slot labels in storage metadata.

World scratch shares the directory's live-count source. Candidate and CCD owners
share one authoritative admitted count per domain, published as the minimum of
all corresponding owners' ready prefixes. CCD has no Data storage owner: before
scratch discovery its count and the population's joint admission are zero. GPU
execution guards check physical readiness independently. Joined shrink withdraws
C/D counts before changing mappings; successful service or clean partial budget
failure republishes only the resulting safe prefixes. Every scratch owner joins
backing service and retirement. Scratch is never initialized, copied, or compacted
as episode state: each numerical stage writes its temporaries before reading them.

Discovery graph ownership is released after final recording; final arrays retain
only their actual storage. The memory report exposes `discovery`, W/C/D
`transient_storages`, `transient_fixed_bytes`, two startup recording passes and
zero runtime recaptures. Dense fixed arrays and discovery graph/driver metadata
are reported separately from the packed backing budget. MJWarp's
`metadata_signature` and numerical layout checks validate Data; Newton freezes
all storage, scratch and published scalar descriptors, including absent domains.
Public borrowed-count validation checks only its canonical count relation; full
private scratch validation belongs to preparation and backing service. Reading a
joint selection does not rescan unrelated transient allocations.
The execution projection owns no second physical state and does not certify readiness.

Newton-to-MuJoCo conversion publishes `SolverMuJoCo.model_mapping`, a passive
`MuJoCoModelMapping` containing read-only numeric correspondences and reference
offsets. Scalar affine coordinates have explicit IDs; unsupported nonlinear
coordinate entries are `-1`. Tasks select from this relation and retain their own
scalar-joint, actuator-uniqueness and root-frame restrictions. They do not decode
private solver mappings. Names and paths resolve before numeric binding; Newton
selection domains use `Model.AttributeFrequency` identities.

The former `newton.worlds` namespace and Newton's generic allocator, directory and graph implementations are removed. Import each standalone concept directly; there are no compatibility aliases.

## Public native operations

`mujoco_worlds_prepare` constructs the concrete physics composition from immutable one-world Model/Data pairs. `mujoco_worlds_capture` prepares its single executable, `mujoco_worlds_grow_backing` admits more physical capacity, `mujoco_worlds_resize_backing` performs joined memory maintenance including shrinkage, `mujoco_worlds_memory_report` reports each owner's retained bytes, and `mujoco_worlds_close` retires resources after graph borrowers are gone. Every operation takes the passive record as its first argument; the record has no forwarding methods or allocation constructor.

The `directory` field contains borrowed `WorldDirectoryData`. `batch_result` contains the outcome and advancement permission. Both remain readable after quarantine or closure; reading metadata does not authorize replay or certify physical readiness. Call `mujoco_worlds_validate(runtime)` before preparing consumers of an open runtime.

`populations` contains passive `MuJoCoWorldPopulation` records with their numeric prototype index, immutable model, authoritative Data, reserved capacities, live count and accessible-prefix counts. Call `mujoco_world_population_validate(population)` before preparing consumers; it rejects retired or replaced descriptors. `mujoco_world_population_ready_capacity(population)` checks the population identity and lifetime, then queries the jointly backed world/contact/CCD/transient prefix in world units. It neither validates borrowed numerical descriptors nor certifies completion of queued GPU initialization. Applications record ordinary Warp kernels; a separate preparation operation binds their exact captured records to numeric count sources. Borrowed records confer no backing-service or retirement authority.

A handle is `(world_id, generation)`. A slot is a prototype-local storage position. Compaction may move a handle to another slot without changing its generation. Symbolic names and scene paths must be resolved outside this numeric relation API.

## Prepare and capture

The following integration fragment assumes `prepared` contains warmed one-world native Model/Data pairs. The application supplies capacities, initial accessible prefixes and a byte budget appropriate to those prototypes; this is not a standalone asset-loading example.

```python
from newton.solvers import (
    mujoco_worlds_capture,
    mujoco_worlds_close,
    mujoco_worlds_grow_backing,
    mujoco_worlds_prepare,
    mujoco_worlds_resize_backing,
)
from newton.worlds import WorldOperation, create_world_commands, create_world_results

runtime = mujoco_worlds_prepare(
    prepared,
    world_capacities=world_capacities,
    id_capacity=id_capacity,
    command_capacity=command_capacity,
    initial_world_ready_capacities=initial_world_ready_capacities,
    memory_budget_bytes=memory_budget_bytes,
)
commands = create_world_commands(command_capacity, device=runtime.device)
results = create_world_results(command_capacity, device=runtime.device)
graph = mujoco_worlds_capture(runtime, commands, results, substeps=substeps, retain=application_buffers)
```

Omitting `memory_budget_bytes` selects fixed backing. Both paths use the same instance protocol and native solver program. With virtual backing, reserved capacity is not physically committed capacity. The byte budget includes mapped and reusable spare physical backing. Initial prefixes must be backed before they are admitted.

Preparation validates Model batch parameters, Data descriptors, canonical typed allocation records, storage alignment, buffers and launch declarations before publication. Every nonempty batched immutable Model parameter must broadcast from one row: moving Data must not change a world's constants. Newton's composition admits the qualified feature subset listed below; MJWarp validates its numerical array contracts independently.

A captured graph retains the exact directory, storage, transfer, discovered scratch, binding and explicitly supplied application resources. Callbacks run in both startup recordings and must reproduce their operations without host side effects or callback-owned allocations. They are released afterward. Each runtime publishes one executable; a failed irreversible recording invalidates that preparation rather than silently retrying partially marked nodes.

## Replace a world

The opcode is `WorldOperation.REPLACE`, with numeric value 2. Episode reset remains application meaning. A replacement keeps the identity, initializes a spare destination and increments the generation only when publication succeeds. The old lifetime survives admission or initialization failure. Same-prototype replacement also needs a spare destination under the current protocol.

```python
# Populate the existing command buffers before submitting the graph.
# These writes are schematic host-side setup, not a GPU reset kernel.
commands.sequence.fill_(next_sequence)
commands.count.fill_(request_count)
# Application code writes operation, world_id, generation and prototype
# for exactly the consumed request prefix. A replacement uses:
operation = int(WorldOperation.REPLACE)
```

Newton records validation, admission, complete default-state transfer, optional domain initialization, lifetime publication and same-prototype compaction. It relocates every retained world field, including solver history. Validation receives only command inputs, rejection statuses and the accepted-prefix flag. Initialization receives only its admitted indices, destination rows, copy outcome, sequence and acknowledgement output. A callback acknowledges a destination only after its complete payload is ready.

These operations run on the GPU inside the prepared graph. A reset that fits the
already accessible prefixes needs no host allocation, model reconstruction or
graph capture. Physical capacity service is a separate operation, not a required
stage of every reset. Applications decide where they consume the GPU outcome;
the runtime does not require a CPU demand calculation before submission.

Prototype initialization branches access disjoint destination rows and join
before lifetime publication. Compaction copies likewise branch by prototype and
join before placement publication. After successful compaction, live rows form a
dense prefix. Admission can then select the next free rows directly rather than
choosing distant free slots that require avoidable relocation. This does not make
request-to-row assignment deterministic or remove copies needed to fill holes
left by departing lifetimes.

Independent requests may succeed even when another request denies physics advancement. Inspect per-request results together with the batch outcome. Equal-sequence replay does not consume edited commands. Retry a rejected batch with a fresh sequence. Terminal generations reject replacement but remain destroyable without wrapping; their dead identities are never reused.

Every consumed lifecycle batch invalidates transient contact indices. Until native collision runs again, zero `nacon`/`ncollision` means there are no current contact records, not that the geometry is separated. Read contact forces in `after_substep`.

## Record controls and observations

Application callbacks declare dynamic counts directly in ordinary Warp launches:

```python
def before_step(population):
    wp.launch(
        apply_controls,
        (population.execution_data.nworld, control_width),
        inputs=(population.data.ctrl, controls),
    )


# Use this call instead of the earlier capture when controls are required.
graph = mujoco_worlds_capture(runtime, commands, results, before_step=before_step, retain=(controls,))
```

`population.execution_data` shares the concrete Data arrays and carries symbolic
`nworld`, `naconmax` and `naccdmax` operands. Use these identities for dynamic
launch dimensions or scalar arguments; integer operands declare fixed work.
There is no `application_bindings` callback or per-population binding ledger.
Warp binds its canonical launch records at capture completion and creates the
executable on first replay. It owns update tables and diagnostic buffers;
Newton supplies count sources and records one error guard before physics.
Application fills/copies remain rejected until their storage admission is explicit.

`before_step` records controls once; `after_substep` records consumers after each
native substep. Preparation validates native descriptors before each step and
after the final callback. Optional final kinematics also covers valid reset-only
frames. Update completion and the error guard precede every prototype's
conditional program. Recording callbacks are released after preparation; the
graph retains count sources and payload owners for replay.

## Borrow live state and export

Population views borrow live arrays; they are not snapshots. A consumer must use
the current directory placement and wait for the producing work. A generation
identifies a lifetime, but does not preserve its slot across compaction. The
application must keep the accessed ranges valid and exclude conflicting replay,
reset, compaction or retirement until that consumer completes. Include every
consumer stream when joining maintenance or closure. Retaining Python references
or a graph alone does not establish this ordering.

A renderer may instead consume an application-owned snapshot: copy only admitted,
accessible rows after their producer completes, and release the live borrow once
the copy finishes. Rendering can then proceed independently from the snapshot.
The application owns its layout and any conversion from physics state.

Raw array `.numpy()` and MJWarp `get_data_into` copy complete array descriptors,
even when they subsequently select one world. Concrete capacity metadata does not
prove that these full ranges are physically backed. Such readback is unsupported
for partially backed population arrays; first copy the required live range into
an accessible, caller-owned snapshot. No raw foreign-pointer consumer acquires
readiness, initialization or retirement guarantees merely by receiving a pointer.

## Resize backing and retire

For monotone growth, use `mujoco_worlds_grow_backing`. It maps fresh suffixes, then queues
storage-ready updates and contact Data initialization, then the jointly admitted
C/D counts and directory admission on the current stream. Subsequent consumers must be ordered after that publication.
The caller excludes concurrent submissions and supplies every consumer stream.

```python
mujoco_worlds_grow_backing(
    runtime,
    larger_world_ready_capacities,
    streams=consumer_streams,
)
```

Fresh suffix mapping does not need to wait for readers of disjoint existing
storage. Reusing a previously mapped virtual range is different: `mujoco_worlds_grow_backing`
uses joined maintenance when historical address reuse requires it, completing
publication before returning. Both paths only add mappings: growth never releases
backing and preserves any existing cap on unmapped spares. CUDA mapping
is still a host driver operation and may itself stall; this API does not promise
asynchronous driver execution. Field readiness certifies accessible addresses;
the later directory publication admits destinations, and captured initialization
completes their world payloads before they become live instances. A clean mapping
budget failure leaves readiness unchanged and retains any newly mapped headroom
for a later retry.

To shrink while surviving worlds keep running, first withdraw the unused tail,
then poll for its reclamation. Both calls are experimental:

```python
from newton.solvers import mujoco_worlds_withdraw_backing, mujoco_worlds_reclaim_backing

mujoco_worlds_withdraw_backing(runtime, smaller_world_ready_capacities, streams=consumer_streams)
# Continue submitting the existing graph on these streams over the surviving worlds.
finished = mujoco_worlds_reclaim_backing(runtime)  # False means poll again later; never busy-wait.
```

Withdrawal enqueues the reader dependencies and validates that no live world lies
in a removed tail. It then lowers directory admission, the candidate/CCD work
counts and every persistent/transient storage prefix. Supplied streams wait for
the complete publication on the GPU. The call does not wait on the CPU or read
counts back. Exclude concurrent submissions while establishing these dependencies;
new streams must wait for the service stream before accessing the population.

Reclamation polls completion events and unmaps only completed, accepted tails.
Surviving-prefix work can continue while those driver calls run. This avoids an
explicit host wait for readers; CUDA unmapping still takes host time and may
stall GPU work. Retired handles stay in the shared pool. Only one withdrawal
batch can be pending, and growth/resizing wait until it resolves. Rejected
withdrawals preserve storage readiness and disable further physics/service.
A partial driver failure retains the remaining ranges for reclamation retry.

`mujoco_worlds_cancel_backing_retirement(runtime)` polls the same dependencies but
retains the mappings. It does not restore withdrawn readiness; later growth can
republish retained capacity. Cancellation is rejected after any unmapping starts.

The application must exclude new submissions and supply every consumer stream. `mujoco_worlds_resize_backing` joins them, withdraws inadmissible tails, returns all safe ranges before any growth, services world/contact/CCD and transient storage, and publishes only coherent accessible prefixes. It cannot retire a live tail; compact or destroy those instances first.

```python
mujoco_worlds_resize_backing(
    runtime,
    requested_world_ready_capacities,
    streams=consumer_streams,
    spare_bytes=0,
)
```

`spare_bytes=None` keeps all reusable spare handles. A nonnegative value trims available unmapped backing after successful service; it does not preallocate reserve. Unlike fresh growth, a clean budget rejection during joined resize can leave a safely backed partial ready result and be retried. Driver, initialization or publication failure quarantines dependent execution and preserves surviving resources for diagnostics and retirement.

Destroy every graph reference and join consumers before closing the runtime. Closure remains retryable after partial resource retirement. Reports identify retired subowners explicitly rather than fabricating zero usage for resources still owned elsewhere.

```python
graph = None  # Drop every other retained graph reference as well.
mujoco_worlds_close(runtime, streams=consumer_streams)
```

## Qualification and limits

The standalone package owns generic relation-oracle, byte-ledger, graph, transfer and failure tests. Newton's `test_mujoco_worlds` covers native composition, retained state, finite dense-physics parity, partial sleep, contact invalidation, failure quarantine and preparation lifetimes. It also rejects duplicate generic implementations and duplicate native binding authorities.

Newton's `_validate_prototype` currently requires native NxN contacts, sleeping,
enabled islands, graph conditionals, the Newton solver, implicit-fast integration, pyramidal cones
and disabled multi-CCD. At least one dynamic tree is required. Flex, tendons,
sensors, cameras, lights, equality constraints, body transmissions, heightfields,
activation/history state, SDF, fluids, callbacks and energy computation are
excluded. The composition also excludes enabled ball-joint limits, contact
surface velocity, postconstraint inverse dynamics, passive adhesion, dense full
Jacobians above 50 padded DOFs and unsupported implicit factorization/free-body
branches. These are qualification limits of this changing-world program; native
numerical layout and alignment requirements remain enforced in MJWarp.

External Newton collision is a future composition path. Its contact production,
state conversion and invalidation ordering would need explicit qualification at
the Newton boundary; it should not add collision policy to generic memory or graph
components, or silently widen this native-contact path.

Host VMM maintenance is outside graph replay. Existing mapped capacity and dynamic
counts can be reused without rebuilding the graph, but a new immutable topology or
an unsupported native branch requires new preparation. Task observations and
learning buffers remain application-owned.
