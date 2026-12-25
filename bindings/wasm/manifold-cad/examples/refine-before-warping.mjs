// A warp moves existing vertices, not the space between them.
// Compare the three posts with the editor's edges turned on.
import {Manifold} from 'manifold-cad/manifoldCAD';

const height = 48;
const post = Manifold.cylinder(height, 10, 10, {segments: 6});

// Shift each horizontal slice sideways. Both end caps stay in place;
// the middle of the post moves 16 mm.
function bend(vertex) {
  const t = vertex[2] / height;
  vertex[0] += 16 * 4 * t * (1 - t);
}

// Left: the hexagonal post only has vertices on the end caps, so exactly
// the same warp leaves it straight.
const coarse = post.warp(bend).translate([-42, 0, 0]);

// Middle: refine each edge into eight pieces. Now the warp can bend the
// post between its caps, but the hexagonal cross-section stays faceted.
const faceted = post.refine(8).warp(bend);

// Right: 75 degrees smooths the 60-degree side edges but keeps the
// 90-degree rims sharp. Smoothing sets tangents; refine uses them to
// place new vertices on the rounded surface before the warp moves them.
const rounded = post.calculateNormals(75).smoothByNormals().refine(8);
const bent = rounded.warp(bend).translate([42, 0, 0]);

export default [coarse, faceted, bent];
