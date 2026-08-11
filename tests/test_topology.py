"""Tests for core-topology detection and splitting.

These cover the defect that motivated the module: the original code
hardcoded a 4-efficiency / 8-performance split, which is silently wrong on
any chip that is not an M2 Max.
"""
from __future__ import annotations

from devpulse.topology import CoreTopology, detect


def test_m2_max_split_efficiency_first():
    """4E + 8P, efficiency cores first — the M2 Max layout."""
    topo = CoreTopology(performance=8, efficiency=4, efficiency_first=True)
    per_core = [10.0, 10.0, 10.0, 10.0] + [90.0] * 8

    p_avg, e_avg = topo.split(per_core)

    assert e_avg == 10.0
    assert p_avg == 90.0


def test_m1_split_differs_from_hardcoded_assumption():
    """An M1 is 4E + 4P. The old hardcoded /4 and /8 divisors got this wrong."""
    topo = CoreTopology(performance=4, efficiency=4, efficiency_first=True)
    per_core = [20.0] * 4 + [80.0] * 4

    p_avg, e_avg = topo.split(per_core)

    assert e_avg == 20.0
    assert p_avg == 80.0
    # The original expression, for contrast: sum(cores[4:]) / 8 == 40.0
    assert sum(per_core[4:]) / 8 != p_avg


def test_performance_first_ordering_is_honoured():
    topo = CoreTopology(performance=8, efficiency=4, efficiency_first=False)
    per_core = [90.0] * 8 + [10.0] * 4

    p_avg, e_avg = topo.split(per_core)

    assert p_avg == 90.0
    assert e_avg == 10.0


def test_uniform_cores_return_overall_mean():
    """Non-Apple hardware has no efficiency tier; both figures collapse."""
    topo = CoreTopology(performance=8, efficiency=0)

    p_avg, e_avg = topo.split([50.0] * 8)

    assert p_avg == e_avg == 50.0


def test_length_mismatch_degrades_instead_of_raising():
    """A reading that doesn't match the topology must not crash the loop."""
    topo = CoreTopology(performance=8, efficiency=4)

    p_avg, e_avg = topo.split([50.0] * 6)  # wrong length

    assert p_avg == e_avg == 50.0


def test_empty_reading_is_zero():
    assert CoreTopology(performance=8, efficiency=4).split([]) == (0.0, 0.0)


def test_detect_returns_sane_topology_on_this_machine():
    topo = detect()

    assert topo.total >= 1
    assert topo.performance >= 1
