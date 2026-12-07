"""mechctl -- a single-ledger control plane for RoboDojo campaigns.

Why this package exists
-----------------------
The bench's summariser defines what is scoreable: for each
(task, policy, embodiment, seed) it reads exactly ONE ``_result.json`` -- the
one under the lexicographically largest ``<seed>_<info>/<run_id>`` directory.
Everything the campaign does must be measured against that same file, or the
campaign will report progress the scorer cannot see.

This package therefore makes exactly one file authoritative per
(task, seed):

    <bench>/eval_result/<benchmark>/<task>/<policy>/<cfg>/<seed>_<info>/<ledger>/_result.json

and derives every other fact (target, shortfall, resume manifest) from it.
Nothing here patches the bench; the package only reads bench code and writes
campaign-owned data.

Modules
-------
``config``   profile -> Campaign (paths, policy, seed)
``target``   the ONE owner of "how many episodes does this task need"
``oracle``   the bench summariser, imported, so conformance is by construction
``ledger``   choose/verify the single ledger, rebuild resume manifests, lease
``plan``     immutable plan.json consumed read-only by the launcher
``journal``  append-only per-layout attempt log (transient vs deterministic)
``health``   in-run stopping rules that do not depend on log monitoring
``drive``    dry-run-by-default pass loop
``verify``   fail-closed conformance gates
"""

from . import health, journal, ledger, plan, verify
from .config import Campaign
from .oracle import Oracle
from .target import Target, build_targets, effective_target

__all__ = [
    "Campaign",
    "Target",
    "build_targets",
    "effective_target",
    "Oracle",
    "ledger",
    "plan",
    "journal",
    "health",
    "verify",
]

__version__ = "0.1.0"
