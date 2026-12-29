import math

import numpy as np
import pytest

from manifold3d import ExecutionContext, Manifold

BOUNDS = (-2, -2, -2, 2, 2, 2)


@pytest.mark.parametrize("bool_type", [bool, np.bool_])
def test_level_set_range(bool_type):
    calls = 0

    def sdf(x, y, z):
        nonlocal calls
        calls += 1
        return 1 - math.hypot(x, y, z)

    def skip(box):
        xmin, _, _, xmax, _, _ = box
        return bool_type(xmin > 1 or xmax < -1)

    dense = Manifold.level_set(sdf, BOUNDS, 0.125).to_mesh64()
    count = calls
    ctx = ExecutionContext()
    for factory in (Manifold, ctx):
        calls = 0
        mesh = factory.level_set(sdf, BOUNDS, 0.125, range=skip).to_mesh64()
        assert calls < count
        np.testing.assert_array_equal(mesh.vert_properties, dense.vert_properties)
        np.testing.assert_array_equal(mesh.tri_verts, dense.tri_verts)
    assert ctx.progress() == 1


def test_level_set_callback_errors():
    def fail(*args):
        raise ValueError("callback failed")

    for factory in (Manifold, ExecutionContext()):
        with pytest.raises(ValueError, match="callback failed"):
            factory.level_set(lambda x, y, z: 0, BOUNDS, 0.25, range=fail)
        with pytest.raises(ValueError, match="callback failed"):
            factory.level_set(fail, BOUNDS, 0.25, range=lambda box: True)
