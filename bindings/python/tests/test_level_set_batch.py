import numpy as np
import pytest

from manifold3d import ExecutionContext, Manifold, ManifoldCancelled

BOUNDS = [-1.2, -1.2, -1.2, 1.2, 1.2, 1.2]


def gyroid(x, y, z):
    return np.sin(x) * np.cos(y) + np.sin(y) * np.cos(z) + np.sin(z) * np.cos(x)


def same_mesh(a, b):
    mesh_a, mesh_b = a.to_mesh64(), b.to_mesh64()
    return np.array_equal(mesh_a.vert_properties, mesh_b.vert_properties) and (
        np.array_equal(mesh_a.tri_verts, mesh_b.tri_verts)
    )


@pytest.mark.parametrize("tolerance", [-1, 1e-6])
def test_matches_level_set(tolerance):
    calls = []

    def batch(points):
        assert points.shape[1] == 3 and points.dtype == np.float64
        calls.append(len(points))
        return gyroid(points[:, 0], points[:, 1], points[:, 2])

    bounds = [-5, -5, -5, 5, 5, 5]
    batched = Manifold.level_set_batch(batch, bounds, 0.5, 0.2, tolerance)
    single = Manifold.level_set(
        lambda x, y, z: float(gyroid(x, y, z)), bounds, 0.5, 0.2, tolerance
    )
    assert not batched.is_empty()
    assert same_mesh(batched, single)
    assert max(calls) <= 1 << 16
    # Refinement adds a few calls per search step, not one per point.
    assert len(calls) < 100


def test_context_matches_factory():
    def batch(points):
        return 1 - np.linalg.norm(points, axis=1)

    ctx = ExecutionContext()
    via_ctx = ctx.level_set_batch(batch, BOUNDS, 0.1, tolerance=1e-4)
    assert ctx.progress() == 1.0
    assert same_mesh(via_ctx, Manifold.level_set_batch(batch, BOUNDS, 0.1, 0, 1e-4))


def test_points_outlive_the_call():
    kept = []

    def batch(points):
        kept.append(points)
        return 1 - np.linalg.norm(points, axis=1)

    Manifold.level_set_batch(batch, BOUNDS, 0.2)
    # Each call got its own copy of the points.
    assert all(np.all(np.isfinite(p)) for p in kept)
    assert len({id(p) for p in kept}) == len(kept)


def test_values_as_list_or_float32():
    sphere = Manifold.level_set_batch(
        lambda p: (1 - np.linalg.norm(p, axis=1)).tolist(), BOUNDS, 0.2
    )
    as_float32 = Manifold.level_set_batch(
        lambda p: (1 - np.linalg.norm(p, axis=1)).astype(np.float32), BOUNDS, 0.2
    )
    assert sphere.volume() == pytest.approx(4 / 3 * np.pi, rel=0.05)
    assert as_float32.volume() == pytest.approx(sphere.volume(), rel=1e-3)


@pytest.mark.parametrize(
    "result",
    [
        lambda p: np.zeros(len(p) + 1),
        lambda p: np.zeros((len(p), 1)),
        lambda p: "not an array",
    ],
)
def test_wrong_result_raises(result):
    with pytest.raises(RuntimeError, match="sdf must return an array of"):
        Manifold.level_set_batch(result, BOUNDS, 0.5)


def test_sdf_exception_propagates():
    def batch(points):
        raise ValueError("from sdf")

    with pytest.raises(ValueError, match="from sdf"):
        Manifold.level_set_batch(batch, BOUNDS, 0.5)


def test_cancel_from_sdf():
    ctx = ExecutionContext()
    calls = 0

    def batch(points):
        nonlocal calls
        calls += 1
        ctx.cancel()
        return 1 - np.linalg.norm(points, axis=1)

    with pytest.raises(ManifoldCancelled):
        ctx.level_set_batch(batch, BOUNDS, 0.02)
    assert calls == 1
