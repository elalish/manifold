"""loft() passes through a series of cross-sections in space."""

import numpy as np
import pytest

from manifold3d import CrossSection, Manifold


def pose(z, scale=1):
    return [[scale, 0, 0, 0], [0, scale, 0, 0], [0, 0, scale, z]]


def test_loft_passes_through_its_profiles():
    square = CrossSection.square((2, 2), center=True)
    poses = [pose(0), pose(3)]
    assert Manifold.loft([square, square], poses).volume() == pytest.approx(12)
    array = np.array(poses, dtype=np.float32)
    assert Manifold.loft([square, square], array).volume() == pytest.approx(12)
    tip = Manifold.loft([square, square], [pose(0), pose(3, 0)])
    assert tip.volume() == pytest.approx(4)


def test_loft_takes_different_profiles():
    square = CrossSection.square((2, 2), center=True)
    circle = CrossSection.circle(1, 32)
    solid = Manifold.loft(
        [square, circle, square - circle.scale((0.5, 0.5))], [pose(0), pose(1), pose(2)]
    )
    assert solid.genus() == 0
    assert solid.volume() > 6
