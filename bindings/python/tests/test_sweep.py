"""sweep() gives the space that a solid passes through along a path."""

import numpy as np
import pytest

from manifold3d import CrossSection, Manifold


def pose(x, y, scale=1):
    return [[scale, 0, 0, x], [0, scale, 0, y], [0, 0, scale, 0]]


def test_sweep_joins_the_poses_of_a_path():
    path = [pose(0, 0), pose(3, 0), pose(3, 2)]
    cube = Manifold.cube()
    assert cube.sweep(path).volume() == pytest.approx(6)
    assert cube.sweep(np.array(path, dtype=np.float32)).volume() == pytest.approx(6)
    assert cube.sweep([]).is_empty()


def test_sweep_scales_between_poses():
    cube = Manifold.cube(center=True)
    assert cube.sweep([pose(0, 0), pose(0, 0, 3)]).volume() == pytest.approx(27)


def test_sweep_of_a_cross_section_closes_a_loop():
    angles = np.radians(np.arange(0, 361, 30))
    # The section stands on the circle, and faces along it.
    path = [
        [
            [np.cos(a), 0, 0, 3 * np.cos(a)],
            [np.sin(a), 0, 0, 3 * np.sin(a)],
            [0, 1, 0, 0],
        ]
        for a in angles
    ]
    ring = CrossSection.square((1, 1), center=True).sweep(path)
    assert ring.genus() == 1
    assert ring.volume() == pytest.approx(12 * np.sin(np.radians(30)) * 3)
