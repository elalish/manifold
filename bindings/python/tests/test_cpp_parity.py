"""Mesh run transforms, project(), remove_degenerates(), centroid(),
winding_number() and version() behave as they do in C++."""

import numpy as np
import pytest

from manifold3d import CrossSection, Manifold, Mesh, Mesh64, version

EXPORTS = [(Mesh, "to_mesh"), (Mesh64, "to_mesh64")]


def run_positions(mesh, run):
    start, end = mesh.run_index[run] // 3, mesh.run_index[run + 1] // 3
    return mesh.vert_properties[mesh.tri_verts[start:end].ravel(), :3]


def assert_on_vertices(points, vertices, tol):
    distance = np.linalg.norm(points[:, None, :] - vertices[None, :, :], axis=2)
    assert distance.min(axis=1).max() < tol


@pytest.mark.parametrize("mesh_type,export", EXPORTS)
def test_run_transform_reproduces_each_run(mesh_type, export):
    original = Manifold.tetrahedron().scale((1, 2, 3)).as_original()
    moved = original.rotate((10, 20, 30)).translate((5, -1, 2))
    other = original.rotate((0, 45, 0)).translate((-5, 3, 1))
    mesh = getattr(moved + other, export)()
    assert mesh.run_transform.shape == (2, 3, 4)
    for run in range(2):
        transform = mesh.run_transform[run]
        np.testing.assert_array_equal(transform, mesh.get_run_transform(run))
        expected = getattr(original.transform(transform), export)()
        assert_on_vertices(
            run_positions(mesh, run), expected.vert_properties[:, :3], 1e-5
        )


@pytest.mark.parametrize("mesh_type,export", EXPORTS)
def test_run_transform_input_uses_the_output_layout(mesh_type, export):
    source = getattr(Manifold.cube(), export)()
    transform = np.arange(24, dtype=source.vert_properties.dtype).reshape(2, 3, 4)
    size = source.tri_verts.size
    mesh = mesh_type(
        source.vert_properties,
        source.tri_verts,
        run_index=np.array([0, size // 2, size], dtype=source.tri_verts.dtype),
        run_original_id=np.array([1, 2], dtype=np.uint32),
        run_transform=transform,
    )
    np.testing.assert_array_equal(mesh.run_transform, transform)
    for run in range(2):
        np.testing.assert_array_equal(mesh.get_run_transform(run), transform[run])
    copy = mesh_type(
        mesh.vert_properties,
        mesh.tri_verts,
        run_index=mesh.run_index,
        run_original_id=mesh.run_original_id,
        run_transform=mesh.run_transform,
    )
    np.testing.assert_array_equal(copy.run_transform, transform)


@pytest.mark.parametrize("mesh_type,export", EXPORTS)
def test_unmodified_run_has_identity_transform(mesh_type, export):
    cube = Manifold.cube((1, 2, 3))
    mesh = getattr(cube, export)()
    transform = mesh.get_run_transform(0)
    np.testing.assert_array_equal(transform, np.eye(3, 4))
    applied = getattr(cube.transform(transform), export)()
    np.testing.assert_array_equal(applied.vert_properties, mesh.vert_properties)


@pytest.mark.parametrize(
    "fill_rule", [CrossSection, CrossSection.even_odd, CrossSection.non_zero]
)
def test_cross_section_accepts_single_contours(fill_rule):
    contour = [(0, 0), (2, 0), (0, 2)]

    assert fill_rule(contour).area() == pytest.approx(2)
    assert fill_rule([contour]).area() == pytest.approx(2)
    assert fill_rule([]).is_empty()


@pytest.mark.parametrize("mesh_type,export", EXPORTS)
@pytest.mark.parametrize("run", [1, 2**64 // 12, 2**64 - 1])
def test_out_of_range_run_has_identity_transform(mesh_type, export, run):
    mesh = getattr(Manifold.cube().as_original().translate((1, 2, 3)), export)()
    assert mesh.run_transform.shape == (1, 3, 4)
    np.testing.assert_array_equal(mesh.get_run_transform(run), np.eye(3, 4))


@pytest.mark.parametrize("n", [2, 4])
def test_project_keeps_outline_vertices(n):
    # Each bottom edge of the refined cube is split into n collinear segments.
    section = Manifold.cube().refine(n).project()
    assert section.num_vert() == 4 * n
    assert section.area() == pytest.approx(1)


def test_remove_degenerates_collapses_a_zero_area_triangle():
    # A tetrahedron with its bottom face split at the midpoint of one edge,
    # plus a zero-area triangle along that edge.
    verts = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0.5, 0, 0]], np.float32
    )
    tris = np.array(
        [[0, 1, 3], [0, 3, 2], [1, 2, 3], [1, 0, 4], [4, 0, 2], [1, 4, 2]],
        np.uint32,
    )
    m = Manifold(Mesh(verts, tris))
    assert m.num_tri() == 6
    result = m.remove_degenerates()
    assert result.num_tri() < 6
    assert result.genus() == 0
    assert result.volume() == pytest.approx(m.volume())


def test_nearest_point():
    cube = Manifold.cube().as_original()
    outside, inside = cube.nearest_point([(3, 0.25, 0.75), (0.125, 0.5, 0.5)])
    assert outside.original_id == cube.original_id()
    assert tuple(outside.position) == (1, 0.25, 0.75)
    assert inside.crossing == -1


def test_centroid():
    assert Manifold.cube((1, 2, 3)).centroid() == [0.5, 1, 1.5]
    assert CrossSection.square((1, 2)).centroid() == [0.5, 1]
    assert np.isnan(Manifold().centroid()).all()
    assert np.isnan(CrossSection().centroid()).all()


def test_cross_section_winding_number():
    ring = CrossSection.square((4, 4), True) - CrossSection.square((2, 2), True)
    assert ring.winding_number([(1.5, 0), (0, 0), (3, 0)]) == [1, 0, 0]


def test_version_is_three_non_negative_ints():
    v = version()
    assert isinstance(v, tuple)
    assert len(v) == 3
    assert all(type(x) is int and x >= 0 for x in v)


def test_set_normals_follow_transforms():
    ball = Manifold.sphere(1, 16).set_properties(4, lambda pos, old: [9, 9, 9, 5])

    def radial(pos, old):
        assert old.shape == (4,)
        return pos

    mesh = ball.set_normals(radial).rotate((20, 40, 60)).to_mesh64()
    assert mesh.has_normals(0)
    positions = mesh.vert_properties[:, :3]
    np.testing.assert_allclose(mesh.vert_properties[:, 3:6], positions, atol=1e-9)
    np.testing.assert_array_equal(mesh.vert_properties[:, 6], 5)


def test_set_normals_callback_errors():
    with pytest.raises(ZeroDivisionError):
        Manifold.cube().set_normals(lambda pos, old: 1 / 0)
    with pytest.raises((RuntimeError, TypeError)):
        Manifold.cube().set_normals(lambda pos, old: (1, 2))
