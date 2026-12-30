from manifold3d import *
import numpy as np


def all_root_level():
    q = CircularQuality(segments=22, min_angle=10, min_edge_length=1)
    assert q.segments_for(1) == 22
    assert CircularQuality(min_angle=30).segments_for(10) == 12
    poly = [[0, 0], [1, 0], [1, 1]]
    tris = triangulate([poly])
    tris = triangulate([np.array(poly)])
    major, minor, patch = version()


def all_cross_section():
    poly = [[0, 0], [1, 0], [1, 1]]
    c = CrossSection([np.array(poly)])
    c = CrossSection([poly])
    c = CrossSection.even_odd([poly])
    c = CrossSection() + c
    a = c.area()
    p = c.centroid()
    w = c.winding_number([(0, 0)])
    c = CrossSection.batch_boolean(
        [
            CrossSection.circle(1),
            CrossSection.square((3, 3)),
            CrossSection.circle(3).translate((1, 1)),
        ],
        OpType.Add,
    )
    c = CrossSection.batch_hull([c, c.translate((1, 0))])
    b = c.bounds()
    c = CrossSection.circle(1)
    c = CrossSection.batch_boolean([c, c.translate((1, 0))], OpType.Add)
    cs = c.decompose()
    m = c.extrude(1)
    c = c.hull()
    c = CrossSection.hull_points(poly)
    c = CrossSection.hull_points(np.array(poly))
    e = c.is_empty()
    c = c.mirror((0, 1))
    n = c.num_contour()
    n = c.num_vert()
    c = c.offset(1)
    m = c.revolve()
    c = c.rotate(90)
    c = c.scale((2, 2))
    c = c.simplify()
    c = CrossSection.square((1, 1))
    p = c.to_polygons()
    c = c.transform([[1, 0, 0], [0, 1, 0]])
    c = c.translate((1, 1))
    c = c.warp(lambda p: (p[0] + 1, p[1] / 2))
    c = c.warp_batch(lambda ps: ps * [1, 0.5] + [1, 0])


def all_manifold():
    mesh = Manifold.sphere(1).to_mesh()
    m = Manifold(mesh)
    m = Manifold() + m
    m = m.as_original()
    m = Manifold.batch_boolean(
        [
            Manifold.cylinder(4, 1),
            Manifold.cube((3, 2, 1)),
            Manifold.cylinder(5, 3).translate((1, 1, 1)),
        ],
        OpType.Add,
    )
    m = Manifold.batch_hull([m, m.translate((0, 0, 1))])
    b = m.bounding_box()
    m = m.calculate_curvature(4, 5)
    m = m.calculate_normals()
    m = m.smooth_by_normals()
    m = Manifold.cube((1, 1, 1))
    m = Manifold.cylinder(1, 1)
    ms = m.decompose()
    m = Manifold.extrude(CrossSection.circle(1), 1)
    m = Manifold.revolve(CrossSection.circle(1))
    g = m.genus()
    a = m.surface_area()
    v = m.volume()
    p = m.centroid()
    m = m.hull()
    m = m.hull_points(mesh.vert_properties)
    e = m.is_empty()
    m = m.mirror((0, 0, 1))
    n = m.num_edge()
    n = m.num_prop()
    n = m.num_prop_vert()
    n = m.num_tri()
    n = m.num_vert()
    i = m.original_id()
    m = m.simplify(0.001)
    m = m.remove_degenerates()
    c = m.project()
    m = m.refine(2)
    m = m.refine_to_length(0.1)
    m = m.refine_to_tolerance(0.01)
    i = Manifold.reserve_ids(1)
    m = m.scale((1, 2, 3))
    m = m.set_properties(3, lambda pos, prop: pos)
    m = m.set_normals(lambda pos, prop: pos)
    c = m.slice(0.5)
    m = Manifold.sphere(1)
    m, n = m.split(m.translate((1, 0, 0)))
    m, n = m.split_by_plane((0, 0, 1), 0)
    e = m.status()
    ctx = ExecutionContext()
    _ = ctx.cancelled()
    _ = ctx.progress()
    ctx.cancel()
    m = m.with_context(ctx)
    # Real cancel assertion: a pre-cancelled ctx on a CsgOpNode returns
    # Cancelled (not NoError). Leaf nodes are trivially evaluated so use a
    # fresh union to ensure an actual CSG tree is traversed.
    cancelled_ctx = ExecutionContext()
    cancelled_ctx.cancel()
    tree = (Manifold.cube() + Manifold.sphere(1)).with_context(cancelled_ctx)
    assert tree.status() == Error.Cancelled
    # ctx-aware static factories: these ops have no source Manifold to attach a
    # context to via with_context, so they run on the context directly.
    ingest_ctx = ExecutionContext()
    assert ingest_ctx.from_mesh(Manifold.cube().to_mesh()).status() == Error.NoError
    assert ingest_ctx.progress() == 1.0
    sdf_ctx = ExecutionContext()
    sphere = sdf_ctx.level_set(
        lambda x, y, z: 1 - (x * x + y * y + z * z) ** 0.5,
        [-1.1, -1.1, -1.1, 1.1, 1.1, 1.1],
        0.2,
    )
    assert sphere.status() == Error.NoError
    # A pre-cancelled ctx propagates through a factory; this proves the ctx is
    # wired, since NoError + progress==1 also hold for an untouched ctx.
    cancel_factory_ctx = ExecutionContext()
    cancel_factory_ctx.cancel()
    try:
        cancel_factory_ctx.from_mesh(Manifold.cube().to_mesh())
        raise AssertionError("from_mesh on a cancelled context should raise")
    except ManifoldCancelled as e:
        assert e.code == Error.Cancelled
    m = Manifold.tetrahedron()
    mesh = m.to_mesh()
    merged = mesh.merge()
    m = m.transform([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]])
    m = m.translate((0, 0, 0))
    m = m.trim_by_plane((0, 0, 1), 0)
    m = m.warp(lambda p: (p[0] + 1, p[1] / 2, p[2] * 2))
    m = m.warp_batch(lambda ps: ps * 2 + [1, 0, 0])
    m = Manifold.cube()
    m2 = Manifold.cube().translate([2, 0, 0])
    d = m.min_gap(m2, 2)
    mesh2 = m.to_mesh64()
    merged = mesh2.merge()


def run():
    all_root_level()
    all_cross_section()
    all_manifold()
    return Manifold()


if __name__ == "__main__":
    run()
