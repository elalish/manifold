"""convex_decomposition() divides a solid without losing any of it."""

import pytest

from manifold3d import Manifold


def l_shape():
    return Manifold.cube((2, 2, 1)) - Manifold.cube((2, 2, 2)).translate((1, 1, -0.5))


def test_exact_decomposition_fills_the_same_space():
    pieces = l_shape().convex_decomposition()
    assert len(pieces) == 2
    assert sum(piece.volume() for piece in pieces) == pytest.approx(3)
    assert Manifold().convex_decomposition() == []


def test_tolerance_gives_fewer_pieces():
    assert len(l_shape().convex_decomposition(2)) == 1
    assert len(l_shape().convex_decomposition(tolerance=2)) == 1
