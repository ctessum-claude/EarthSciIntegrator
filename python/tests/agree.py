"""Comparisons of what different compiled programs made, at the tolerance of spec/device.md §15.

A replay, a program with buffers of other sizes, or one that takes its macro steps in parts
rounds in its own way. The same program run again gives the same bits, and tests of that
compare bits.
"""

from dataclasses import astuple

import numpy as np
import pytest

from earthsci_integrator.conformance.agreement import (
    RTOL,
    invariance_agreement,
    scaled_difference,
)


def assert_agree(found, expected):
    """Compare the state at one time, or states at some times, within 1e-9.

    That is relative to the largest absolute value of each component over the times.
    """
    found, expected = (np.asarray(x) for x in (found, expected))
    assert found.shape == expected.shape
    if found.ndim < 2:
        found, expected = np.atleast_1d(found)[None], np.atleast_1d(expected)[None]
    agree, largest = scaled_difference(found, expected, RTOL)
    assert agree, f"the largest scaled difference is {largest:.3g}"


def assert_checkpoints_agree(found, expected):
    """Compare the boundaries exactly, and the states and parameters there within 1e-9."""
    assert [(c.macro_index, c.t) for c in found] == [(c.macro_index, c.t) for c in expected]
    for name in ("u", "p", "integrals"):
        assert_agree(*(np.stack([getattr(c, name) for c in kept]) for kept in (found, expected)))


def assert_same_choices(found, expected):
    """Two runs with histories have the same records but for rounding, and states that agree.

    The last bits of the states move the sizes that a controller chooses, and never a count here.
    """
    agreement = invariance_agreement(found, expected, rtol_steps_differ=RTOL)
    assert agreement.passed, agreement.problems
    assert (found.accepted, found.rejected) == (expected.accepted, expected.rejected)
    records, others = found.tape.records, expected.tape.records
    assert len(records) == len(others)
    for record, other in zip(records, others, strict=True):
        assert type(record) is type(other)
        _assert_choices(astuple(record), astuple(other))


def _assert_choices(found, expected):
    """Only floating-point fields can round differently, including adaptive step sizes."""
    if isinstance(expected, tuple):
        assert len(found) == len(expected)
        for a, b in zip(found, expected, strict=True):
            _assert_choices(a, b)
    elif isinstance(expected, float):
        assert found == pytest.approx(expected, rel=1e-6, abs=1e-12)
    else:
        assert found == expected
