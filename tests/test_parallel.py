"""arb re-exports the suite's shared pool; behaviour is tested in filt."""

import filt.parallel

from arb.parallel import default_workers, map_solves


def _square(x):
    return x * x


def test_reexports_the_shared_implementation():
    assert map_solves is filt.parallel.map_solves
    assert default_workers is filt.parallel.default_workers


def test_serial_and_parallel_agree():
    items = list(range(10))
    assert map_solves(_square, items, n_jobs=1) == [x * x for x in items]
    assert map_solves(_square, items, n_jobs=3) == [x * x for x in items]
