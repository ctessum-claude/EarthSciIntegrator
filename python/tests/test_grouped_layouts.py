"""Group-local array layouts and history permutations."""

from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np

from earthsci_integrator.host.driver import _Drained, _in_group_order
from earthsci_integrator.operators.groups import GroupDocument, GroupFrame, _Builder, _Compared
from earthsci_integrator.operators.interface import AlgebraicEquations
from earthsci_integrator.problem import StateLayout
from earthsci_integrator.program.records import CLIPS, MASKS, STEPS, ClipRecords, StepRecords
from earthsci_integrator.program.solve_attempts import _quantity


def test_bounds_follow_each_unknowns_axes():
    layout = StateLayout.of({"a": (3, 2), "b": (2, 3)})
    node = SimpleNamespace(group=("cell",), group_dims={"a": [1], "b": [2]})
    frame = GroupFrame.of(node, layout)
    equations = AlgebraicEquations(arrays={"lower": np.arange(6.0)})
    problem = SimpleNamespace(
        algebraic={"solve": equations},
        param_names=(),
        fields={},
        operators={"solve": SimpleNamespace(entry={"writes": ["a", "b"]})},
    )
    own = _Builder(problem, node, frame, None, None).equations("solve")
    lower = _quantity(
        {"a": "lower", "b": "lower"}, -np.inf, frame.layout.variables, own, problem, "solve"
    )
    np.testing.assert_array_equal(lower(jnp.empty(0), {}, (jnp.array([2]),)), [1, 4, 2, 3])


def test_norm_along_the_group_axis_has_one_slice():
    state = SimpleNamespace(name="x", shape=(2, 3))
    program = SimpleNamespace(state_layout=[state], aux_layout=[])
    document = SimpleNamespace(program=program, index_sets={"x": ("level", "cell")})
    frame = SimpleNamespace(sets=("cell",))
    sampled = GroupDocument(whole=document, frame=frame, cell_program=None)
    assert sampled.slices("x", "cell") == (2, 1)


def test_local_regime_mask_work_scales_with_cells(monkeypatch):
    # Count elements generated or searched, independent of machine speed.
    arange, isin = np.arange, np.isin
    work = 0

    def counted_range(*args, **kwargs):
        nonlocal work
        result = arange(*args, **kwargs)
        work += result.size
        return result

    def counted_isin(elements, compared):
        nonlocal work
        work += elements.size + compared.size
        return isin(elements, compared)

    monkeypatch.setattr(np, "arange", counted_range)
    monkeypatch.setattr(np, "isin", counted_isin)

    def measure(n):
        nonlocal work
        frame = SimpleNamespace(sets=("cell",), extents=(n,), count=n)
        state = SimpleNamespace(name="on", shape=(n,))
        program = SimpleNamespace(state_layout=[state], aux_layout=[])
        document = SimpleNamespace(program=program, index_sets={"on": ("cell",)})
        compared = _Compared("node", frame, document, ("on",), ("on",), (), ())
        work = 0
        (mask,) = compared.masks(GroupDocument(whole=document, frame=frame, cell_program=None))
        assert mask.shape == (n, 1) and mask.all()
        return work

    assert measure(128) <= 2 * measure(64)


def test_history_sorts_steps_once_and_remaps_clips(monkeypatch):
    groups = [np.empty((0, 2), int)] * MASKS
    groups[STEPS] = np.array([[0, 2], [0, 0], [0, 1]])
    groups[CLIPS] = groups[STEPS][[0, 2]]
    zeros = np.zeros(3, int)
    steps = StepRecords(zeros, zeros, np.arange(3), zeros, zeros)
    clips = ClipRecords(zeros[:2], np.array([0, 2]), zeros[:2])
    drained = _Drained(steps, (), clips, (), (), (), np.empty(0))
    lexsort, sizes = np.lexsort, []

    def counted(keys):
        sizes.append(keys[0].size)
        return lexsort(keys)

    monkeypatch.setattr(np, "lexsort", counted)
    ordered = _in_group_order(drained, groups)
    np.testing.assert_array_equal(ordered.steps.t, [1, 2, 0])
    np.testing.assert_array_equal(ordered.clips.step, [1, 2])
    assert sizes.count(3) == 1
