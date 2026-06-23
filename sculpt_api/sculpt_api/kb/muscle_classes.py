"""Muscle-class partition — editable KB data for R2 hierarchical recovery-rate pooling
(Part I §15 R2, Part II §1.4, locked decision #7).

The recovery-rate hierarchy ``log ρ_m^u = γ_u + c_{class(m)} + δ_m^u`` (see
``engine/recovery_pool.py``) groups muscles into recovery classes so each muscle's rate borrows
strength from its class.  This grouping is **KB data, not engine logic** — the engine
(``RecoveryRatePooler``) is partition-agnostic and reads this map.  An expert can re-partition the
muscle universe (or add a class) here with **no code change**.

``OPEN(muscle_class_partition)`` — the partition itself is an OPEN item (Part I §13 / §1.4 flag
DIVERGENCE D2): the provisional 3-class default below is a proposal, not a ratified constant.
Provisional default (DESIGN_REFERENCE §15 R2):

* ``large_compound_mover`` — big multi-joint movers, slowest to recover (smaller ρ).
* ``small_isolator``       — small single-joint muscles, fastest to recover (larger ρ).
* ``core``                 — trunk stabilisers, intermediate.

Method citation (§16): hierarchical / partial-pooling Bayesian structure (Gelman & Hill 2007);
declarative-KB principle (R6, C6).
"""

from __future__ import annotations

from typing import Dict, List, Mapping

# Recovery-class names (the partition's classes).
LARGE_COMPOUND_MOVER = "large_compound_mover"
SMALL_ISOLATOR = "small_isolator"
CORE = "core"

RECOVERY_CLASSES: List[str] = [LARGE_COMPOUND_MOVER, SMALL_ISOLATOR, CORE]

# OPEN(muscle_class_partition) — provisional 3-class default over the catalogue muscle universe
# ({legs, glutes, chest, back, shoulders, core, triceps, biceps}).  Editable KB data.
MUSCLE_CLASS_PARTITION: Dict[str, str] = {
    "legs": LARGE_COMPOUND_MOVER,
    "glutes": LARGE_COMPOUND_MOVER,
    "back": LARGE_COMPOUND_MOVER,
    "chest": LARGE_COMPOUND_MOVER,
    "shoulders": SMALL_ISOLATOR,
    "triceps": SMALL_ISOLATOR,
    "biceps": SMALL_ISOLATOR,
    "core": CORE,
}

# Class assigned to a muscle not present in the partition (graceful default, A.6).
DEFAULT_CLASS: str = CORE


def class_of(muscle: str, partition: Mapping[str, str] = MUSCLE_CLASS_PARTITION) -> str:
    """Return the recovery class for ``muscle`` (``DEFAULT_CLASS`` if unmapped)."""
    return partition.get(muscle, DEFAULT_CLASS)


def muscle_class_map() -> Dict[str, str]:
    """Return a copy of the active muscle→class map (the engine reads this; stays partition-agnostic)."""
    return dict(MUSCLE_CLASS_PARTITION)
