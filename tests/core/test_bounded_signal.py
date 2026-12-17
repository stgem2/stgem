import copy

import numpy as np
import pytest

from stgem import SearchSpace
from stgem.features import (BoundedPiecewiseConstantSignal, FeatureVector, PiecewiseConstantSignal, Real)
from stgem.monitor.stl import STLRobustness
from stgem.rng import RandomNumberGenerator
from stgem.task import generate_critical_tests
from stgem.limit import ExecutionCount


def test_scalar_bounds_match_piecewise_constant_signal():
    a = PiecewiseConstantSignal([10] * 4, min_value=0, max_value=100)
    b = BoundedPiecewiseConstantSignal([10] * 4, min_value=0, max_value=100)
    a.set([0, 25, 50, 100])
    b.set([0, 25, 50, 100])
    assert np.allclose(a.pack(), b.pack())
    assert b.range == [0, 100]
    a.unpack([-1, -0.5, 0.5, 1])
    b.unpack([-1, -0.5, 0.5, 1])
    assert np.allclose(a.get(), b.get())
    assert np.array_equal(a.synthesize_signal()[1], b.synthesize_signal()[1])


def test_per_point_pack_unpack():
    s = BoundedPiecewiseConstantSignal([10] * 3, min_value=[0, 60, 0], max_value=[100, 100, 10])
    s.set([50, 60, 10])
    assert np.allclose(s.pack(), [0, -1, 1])
    s.unpack([-1, 1, 0])
    assert np.allclose(s.get(), [0, 100, 5])
    # Envelope of the per-point ranges.
    assert s.range == [0, 100]
    assert s.point_ranges == [[0, 100], [60, 100], [0, 10]]
    assert np.array_equal(s.min_values, [0, 60, 0])
    assert np.array_equal(s.max_values, [100, 100, 10])


def test_every_packed_point_unpacks_within_its_range():
    s = BoundedPiecewiseConstantSignal([1] * 5, min_value=[0, 10, 20, -5, 3], max_value=[1, 50, 20, 5, 4])
    rng = np.random.default_rng(1)
    for _ in range(100):
        s.unpack(rng.uniform(-1, 1, size=5))
        v = s.get()
        assert np.all(v >= s.min_values - 1e-12) and np.all(v <= s.max_values + 1e-12)
        assert np.all(np.abs(s.pack()) <= 1)


def test_fixed_points():
    s = BoundedPiecewiseConstantSignal([10] * 3, min_value=[0, 42, 0], max_value=[100, 42, 100])
    s.unpack([0.3, -0.7, 1.0])
    assert s.get()[1] == 42
    s.set([10, 42, 20])
    packed = s.pack()
    assert packed[1] == 0 and np.all(np.isfinite(packed))


def test_clip_is_per_point():
    s = BoundedPiecewiseConstantSignal([10] * 3, min_value=[0, 60, 0], max_value=[100, 100, 10], clip=True)
    s.set([-5, 0, 50])
    assert np.array_equal(s.get(), [0, 60, 10])


def test_invalid_bounds():
    with pytest.raises(ValueError):
        BoundedPiecewiseConstantSignal([10] * 3, min_value=[0, 0], max_value=100)
    with pytest.raises(ValueError):
        BoundedPiecewiseConstantSignal([10] * 3, min_value=[0, 50, 0], max_value=[100, 40, 100])
    with pytest.raises(ValueError):
        BoundedPiecewiseConstantSignal([10] * 3, min_value=None, max_value=100)


def test_in_feature_vector_and_copy():
    fv = FeatureVector(features=[
        BoundedPiecewiseConstantSignal([10] * 3, name="u", min_value=[0, 60, 0], max_value=[100, 100, 10]),
        Real("p", 45, 55)])
    fv.set_packed(np.array([-1, -1, 1, 1]))
    d = fv.to_dict()
    assert np.allclose(d["u"], [0, 60, 10]) and d["p"] == 55
    fv2 = fv()
    fv2.set_packed(np.array([1, 1, -1, -1]))
    assert np.allclose(fv2.to_dict()["u"], [100, 100, 0])
    assert np.allclose(copy.deepcopy(fv).to_dict()["u"], [0, 60, 10])


def test_random_search_space_samples_stay_in_bounds():
    ifv = FeatureVector(features=[
        BoundedPiecewiseConstantSignal([10] * 4, name="u", min_value=[0, 60, 0, 20], max_value=[100, 100, 10, 20])])
    ss = SearchSpace(input_vector=ifv, rng=RandomNumberGenerator(seed=3))
    for _ in range(50):
        v = ss.sample_input_vector().to_dict()["u"]
        assert 60 <= v[1] <= 100 and 0 <= v[2] <= 10 and v[3] == 20


def test_stl_scaling_uses_envelope():
    ifv = FeatureVector(features=[
        BoundedPiecewiseConstantSignal([5] * 2, name="u", sampling_period=1, min_value=[0, 50], max_value=[10, 100])])
    ifv.set([[5, 80]])
    monitor = STLRobustness("always[0,10] (u < 200)")
    # Scaled with the envelope [0, 100]: no error about a missing range.
    assert monitor(ifv, scale=True) > 0
    assert monitor(ifv) == pytest.approx(200 - 80)


def test_generators_respect_per_point_bounds():
    def sut(u: BoundedPiecewiseConstantSignal([1] * 3, min_value=[0, 5, 9], max_value=[1, 6, 9])) -> Real("y", 0, 20):
        return float(np.sum(u))
    for generator in ("Random", "BO"):
        _, results, _ = generate_critical_tests(sut, "y > 100", limit=ExecutionCount(12), generator=generator, seed=1)
        for u in results["u"]:
            u = np.ravel(u)
            assert 0 <= u[0] <= 1 and 5 <= u[1] <= 6 and u[2] == 9
