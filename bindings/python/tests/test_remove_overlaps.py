"""remove_overlaps() resolves the places where a solid overlaps itself."""

import numpy as np
import pytest

from manifold3d import Manifold, Mesh64


def test_remove_overlaps_after_a_warp():
    # Drags one corner of a cube through the opposite one.
    poked = Manifold.cube(center=True).warp(lambda v: (-1, -1, -1) if min(v) > 0 else v)
    assert poked.remove_overlaps().volume() == pytest.approx(0.25)


def test_remove_overlaps_joins_the_parts_of_a_mesh():
    cube = Manifold.cube().to_mesh64()
    verts, tris = cube.vert_properties, cube.tri_verts
    both = Manifold(
        Mesh64(
            np.concatenate([verts, verts + 0.5]),
            np.concatenate([tris, tris + len(verts)]),
        )
    )
    assert both.volume() == pytest.approx(2)
    assert both.remove_overlaps().volume() == pytest.approx(2 - 0.125)
