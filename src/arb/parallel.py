"""Process-level parallelism - re-exported from :mod:`filt.parallel`.

The implementation lives in the suite's core so ``arb``, ``nodal`` and
``firm`` share one pool policy, one environment variable, and one fallback
path rather than three slightly different copies.
"""

from __future__ import annotations

from filt.parallel import default_workers, map_solves

__all__ = ["map_solves", "default_workers"]
