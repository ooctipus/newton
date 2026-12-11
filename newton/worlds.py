# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""World lifecycle: identities, generations, prototype placement, admission and compaction.

.. experimental::
    This entire module is experimental and may change without deprecation.

A :class:`WorldDirectory` admits CREATE, REPLACE and DESTROY requests for worlds of immutable prototypes
in batches recorded into one CUDA graph, and plans compaction that keeps each prototype's live worlds in a
dense prefix. It owns numeric relations only. The composing simulation owns physical state: it makes slots
accessible, initializes admitted worlds, copies compacted rows, and acknowledges both before the directory
publishes them. :class:`newton.solvers.MuJoCoWorlds` composes the directory with MuJoCo Warp populations
whose state lives in world storage tables over :mod:`warp.experimental.virtual_memory` reservations.

Importing this module does not initialize CUDA or a physics engine. The directory also runs on the CPU.
See :doc:`/design/dynamic_worlds` for complete operation sequences.
"""

from ._src.sim.worlds import (
    WorldBatchResult,
    WorldCommands,
    WorldCompaction,
    WorldDirectory,
    WorldDirectoryData,
    WorldOperation,
    WorldPhase,
    WorldResults,
    WorldStatus,
    WorldTransaction,
    create_world_commands,
    create_world_results,
    world_handle_at,
    world_location,
)

__all__ = [
    "WorldBatchResult",
    "WorldCommands",
    "WorldCompaction",
    "WorldDirectory",
    "WorldDirectoryData",
    "WorldOperation",
    "WorldPhase",
    "WorldResults",
    "WorldStatus",
    "WorldTransaction",
    "create_world_commands",
    "create_world_results",
    "world_handle_at",
    "world_location",
]
