// Copyright 2026 The Manifold Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// The examples in the JS docs, see ../../documents/examples.md. The docs show
// what is in the region of each one, and the rest makes it run as a test. So no
// example gets outdated. Where the full program in the wiki makes something
// large first, there is something simpler here.

import {afterEach, beforeEach, expect, test, vi} from 'vitest';

import {cleanup} from '../lib/garbage-collector.ts';
import {CrossSection, Manifold, Mesh, setMaterial, triangulate} from '../lib/manifoldCAD.ts';

const {PI, sin, cos, atan2, hypot} = Math;

const add = (a, b, t = 1) => a.map((x, i) => x + t * b[i]);
const dot = (a, b) => a.reduce((sum, x, i) => sum + x * b[i], 0);
const cross = (a, b) =>
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
     a[0] * b[1] - a[1] * b[0]];
const unit = (a) => a.map((x) => x / hypot(...a));

// Always the same numbers from 0 to 1
const random = (i, k = 0) => {
  const x = sin(i * 12.9898 + k * 78.233) * 43758.5453;
  return x - Math.floor(x);
};

const starPoints = (tips, outer, inner) =>
    Array.from({length: 2 * tips}, (_, i) => {
      const a = PI * i / tips, r = i % 2 ? inner : outer;
      return [r * cos(a), r * sin(a)];
    });

const toyDuck = () => Manifold.union([
  Manifold.sphere(10, 32).scale([1.3, 1, 0.8]),
  Manifold.sphere(6, 32).translate([8, 0, 10]),
  Manifold.cylinder(5, 2, 0.5, 16).rotate([0, 90, 0]).translate([13, 0, 9])
]);

const volume = (solids) => solids.reduce((sum, s) => sum + s.volume(), 0);

function expectSolid(solid, genus = 0) {
  expect(solid.status()).toBe('NoError');
  expect(solid.isEmpty()).toBe(false);
  expect(solid.genus()).toBe(genus);
}

// Some of them take a few seconds if Manifold is built for debugging.
vi.setConfig({testTimeout: 60000});

beforeEach(() => {
  vi.spyOn(console, 'log').mockImplementation(() => {});
});

afterEach(() => {
  vi.restoreAllMocks();
  cleanup();
});

// ------------------------------------------------------------- Constructors

test('Train', () => {
  const segments = 8;
  // #region Train
  const cube = (size, at) => Manifold.cube(size, true).translate(at);
  const ball = (radius, at) => Manifold.sphere(radius, segments).translate(at);
  // The two ends of a cylinder can be different.
  const cylinder = (height, bottom, top, turn, at) =>
      Manifold.cylinder(height, bottom, top, segments, true)
          .rotate(turn)
          .translate(at);
  const tetrahedron = (size, at) =>
      Manifold.tetrahedron().scale(size).rotate([0, 0, 45]).translate(at);

  const cubes = [
    cube([52, 13, 3], [4, 0, 9]), cube([15, 17, 19], [-14, 0, 19]),
    cube([19, 20, 2], [-14, 0, 29]), cube([40, 17, 3], [-50, 0, 9]),
    cube([8, 3, 2], [-26, 0, 9]), cube([136, 2.4, 2], [-20, 8.5, -1]),
    cube([136, 2.4, 2], [-20, -8.5, -1])
  ];
  const cylinders = [
    cylinder(30, 7.6, 7.6, [0, 90, 0], [8, 0, 18]),
    cylinder(10, 2.4, 4.4, [0, 0, 0], [17, 0, 29])
  ];
  for (const x of [-13, 3, 19, -61, -40]) {
    for (const y of [-8.5, 8.5]) {
      cylinders.push(cylinder(3, 6, 6, [90, 0, 0], [x, y, 6]));
    }
  }
  const balls = [ball(7.6, [23, 0, 18]), ball(4.2, [4, 0, 25])];
  const tetrahedrons = [
    tetrahedron(6, [-40, 0, 16.5]), tetrahedron(6, [-58, 0, 16.5]),
    tetrahedron(4.5, [32, 0, 6])
  ];
  // #endregion Train
  for (const solid of [...cubes, ...cylinders, ...balls, ...tetrahedrons]) {
    expectSolid(solid);
  }
});

test('Football', () => {
  const open = 0.4;
  const seams = [[0, 0, 0], [90, 0, 0], [0, 90, 0]];
  const plate = (turn) => Manifold.cube([50, 50, 0.7], true).rotate(turn);
  // #region Football
  const shell = Manifold.sphere(20, 128).subtract(Manifold.sphere(16, 96));
  const ball = shell.subtract(Manifold.union(seams.map(plate)));

  // So far, this is one solid. Now each part is one for itself.
  const parts = ball.decompose();
  console.log(parts.length, 'parts');

  // The parts with five sides are the smaller ones.
  const average = ball.volume() / parts.length;
  const black = parts.filter((part) => part.volume() < 0.9 * average);
  const white = parts.filter((part) => part.volume() >= 0.9 * average);

  const away = (part) => part.translate(part.centroid().map((x) => open * x));
  // #endregion Football
  expect(parts.length).toBe(8);
  expect(black.length + white.length).toBe(8);
  expect(volume(parts)).toBeCloseTo(ball.volume());
  expect(away(parts[0]).volume()).toBeCloseTo(parts[0].volume());
});

// ---------------------------------------------------------- Input and output

test('Mountain', () => {
  const n = 20, size = 80;
  const heights = Array.from({length: n * n}, (_, i) => {
    const x = i % n - 9, y = Math.floor(i / n) - 9;
    return 5 + 40 * Math.exp(-0.02 * (x * x + y * y));
  });
  // #region Mountain
  // 'heights' has n x n numbers, row by row. Each one becomes a vert at its
  // height, and one below it on the ground.
  const verts = [], triangles = [];
  const step = size / (n - 1);
  for (const ground of [false, true]) {
    heights.forEach(
        (height, i) => verts.push(
            step * (i % n), step * Math.floor(i / n), ground ? 0 : height));
  }
  // Two triangles for each square, with corners counterclockwise from outside
  const square = (a, b, c, d) => triangles.push(a, b, c, a, c, d);
  const top = (column, row) => row * n + column;
  const bottom = (column, row) => n * n + top(column, row);
  const last = n - 1;
  for (let i = 0; i < last; ++i) {
    for (let k = 0; k < last; ++k) {
      square(top(i, k), top(i + 1, k), top(i + 1, k + 1), top(i, k + 1));
      square(
          bottom(i, k), bottom(i, k + 1), bottom(i + 1, k + 1),
          bottom(i + 1, k));
    }
    // The four walls
    square(bottom(i, 0), bottom(i + 1, 0), top(i + 1, 0), top(i, 0));
    square(
        bottom(last, i), bottom(last, i + 1), top(last, i + 1), top(last, i));
    square(
        bottom(i + 1, last), bottom(i, last), top(i, last), top(i + 1, last));
    square(bottom(0, i + 1), bottom(0, i), top(0, i), top(0, i + 1));
  }

  const mountain = new Manifold(new Mesh({
    numProp: 3,
    vertProperties: new Float32Array(verts),
    triVerts: new Uint32Array(triangles)
  }));
  // #endregion Mountain
  expectSolid(mountain);
  expect(mountain.volume()).toBeGreaterThan(5 * size * size);
});

test('Lantern', () => {
  const thickness = 0.5;
  const solid = Manifold.sphere(10, 8);
  // #region Lantern
  const {triVerts, vertProperties, numProp} = solid.getMesh();
  const place = (v) => [0, 1, 2].map((k) => vertProperties[numProp * v + k]);

  const bars = [];
  for (let i = 0; i < triVerts.length; ++i) {
    // From this corner of the triangle to the next one
    const a = place(triVerts[i]);
    const b = place(triVerts[i % 3 === 2 ? i - 2 : i + 1]);
    // Two triangles share each edge, but one bar is enough.
    if (a.join() > b.join()) continue;
    bars.push(Manifold.hull(
        [a, b].map((p) => Manifold.sphere(thickness, 10).translate(p))));
  }
  const lantern = Manifold.union(bars);
  // #endregion Lantern
  expect(bars.length).toBe(solid.numEdge());
  expect(lantern.genus()).toBe(solid.numTri() - 1);
});

test('Bird', () => {
  const {triVerts, vertProperties, numProp} = toyDuck().getMesh();
  const corners = [...triVerts].flatMap(
      (v) => [...vertProperties.slice(numProp * v, numProp * v + 3)]);
  // #region Bird
  // Each triangle has three verts of its own, so nothing is connected.
  const loose = new Mesh({
    numProp: 3,
    vertProperties: new Float32Array(corners),
    triVerts: Uint32Array.from({length: corners.length / 3}, (_, i) => i)
  });
  // new Manifold(loose) would throw an error here: it isn't closed.

  const merged = loose.merge();  // connects verts at the same place
  const bird = new Manifold(merged);
  console.log(loose.numVert, 'verts became', bird.numVert());
  // #endregion Bird
  expect(() => new Manifold(loose)).toThrow();
  expectSolid(bird);
  expect(bird.numVert()).toBeLessThan(loose.numVert / 3);
});

// ----------------------------------------------------------------- Polygons

test('Vases', () => {
  const height = 60, twist = 150;
  const flower = new CrossSection([starPoints(6, 20, 14)]).offset(2.5);
  // #region Vases
  const wall = 1.6;
  const ring = flower.subtract(flower.offset(-wall));
  const steps = 60;  // more steps make the twist smoother

  // In the picture, 'height' and 'twist' grow from zero.
  const straight = ring.extrude(height);
  const tapered = ring.extrude(height, 0, 0, [0.45, 0.45]);
  const twisted = ring.extrude(height, steps, twist, [1.25, 1.25]);
  const turned =
      ring.scale(0.42).translate([19, 0]).revolve(120, 360 * height / 60);
  // #endregion Vases
  for (const vase of [straight, tapered, twisted]) expectSolid(vase, 1);
  expect(straight.volume()).toBeCloseTo(height * ring.area());
  expect(tapered.volume()).toBeLessThan(straight.volume());
  expect(twisted.volume()).toBeGreaterThan(straight.volume());
  expect(turned.status()).toBe('NoError');
});

test('Gears', () => {
  const teeth = {sun: 13, planet: 7, ring: 27};
  const thickness = 14, gap = 0.3;
  const outline = (count, grow) => new CrossSection([
                                     starPoints(count, count + 0.5, count - 0.5)
                                   ]).offset(grow);
  // #region Gears
  // The teeth lean one way below and the other way above, like an arrow. So the
  // gears can't slide out of each other.
  function gear(count, grow, side) {
    const lean =
        side * 360 / count;  // one tooth further from the middle to the top
    const half = outline(count, grow).extrude(thickness / 2, 12, lean);
    return half.add(half.mirror([0, 0, 1]));
  }
  const hole = Manifold.cylinder(thickness + 2, 4, 4, 48, true);
  const sun = gear(teeth.sun, -gap / 2, 1).subtract(hole);
  const planet = gear(teeth.planet, -gap / 2, -1);
  const rim = Manifold.cylinder(thickness, 32, 32, 128, true);
  const ring = rim.subtract(gear(teeth.ring, gap / 2, -1));
  // #endregion Gears
  expectSolid(sun, 1);
  expectSolid(planet);
  expectSolid(ring, 1);
  expect(planet.boundingBox().max[2]).toBeCloseTo(thickness / 2);
});

test('Chess', () => {
  const degrees = 270;
  const foot = [[0, 0], [11, 0], [11, 3], [9.5, 4], [9.5, 6], [7, 8]];
  const profiles = {
    pawn: [...foot, [4, 14], [3.4, 20], [6, 21], [6, 22.5], [3.5, 23.5]],
    bishop: [...foot, [4.5, 15], [3.5, 28], [6.8, 29], [6.8, 31], [3.6, 32]]
  };
  // #region Chess
  // Turns a profile around the axis.
  function turn(profile) {
    const outline = new CrossSection([[...profile, [0, profile.at(-1)[1]]]]);
    // Round the corners: out by 0.5, in by 1, and out again.
    const half = outline.offset(0.5).offset(-1).offset(0.5).intersect(
        CrossSection.square([20, 100]));
    return half.revolve(96);
  }

  // The heads are cut and joined with other solids.
  const pawn =
      turn(profiles.pawn).add(Manifold.sphere(5.6, 64).translate([0, 0, 27.5]));

  const notch = Manifold.cube([20, 1.4, 14]).rotate([0, -50, 0]);
  const bishop = turn(profiles.bishop)
                     .add(Manifold.sphere(5.6, 64)
                              .scale([1, 1, 1.35])
                              .translate([0, 0, 38])
                              .subtract(notch.translate([1.5, -0.7, 38])))
                     .add(Manifold.sphere(1.7, 32).translate([0, 0, 46.3]));

  // In the picture, 'degrees' goes from 0 to 360 and back.
  const slice = CrossSection.square([20, 100]).revolve(96, degrees);
  const pieces = [pawn, bishop].map((piece) => piece.intersect(slice));
  // #endregion Chess
  expectSolid(pawn);
  expectSolid(bishop, 1);  // the notch goes all the way through
  expect(pieces[0].volume() / pawn.volume()).toBeCloseTo(0.75);
});

test('Coaster', () => {
  const upTo = 1, steps = 90;
  const place =
      (t) => [60 * cos(2 * PI * t), 50 * sin(2 * PI * t), 10 * sin(4 * PI * t)];
  // #region Coaster
  // The pose of the cross-section: its x-axis goes across the track, its y-axis
  // up, and it moves along its z-axis. The track leans into the curves.
  function pose(t) {
    const p = place(t), before = place(t - 0.004), after = place(t + 0.004);
    const ahead = unit(add(after, before, -1));
    const pull = add(add(before, after), p, -2);  // to the inside of the curve
    const up = unit(add([0, 0, 1], pull, 1.6));
    const right = unit(cross(ahead, up));
    return [...right, 0, ...cross(right, ahead), 0, ...ahead, 0, ...p, 1];
  }

  const rail = CrossSection.circle(0.9, 20);
  const beam = CrossSection.square([1.4, 3], true).translate([0, -3]);
  const profile = CrossSection.union([
    rail.translate([-3.2, 0]), rail.translate([3.2, 0]), beam,
    CrossSection.square([7.6, 0.7], true).translate([0, -1.2])
  ]);

  const poses = [];
  for (let i = 0; i <= steps * upTo; ++i) poses.push(pose(i / steps));
  const track = profile.sweep(poses);
  // #endregion Coaster
  expectSolid(track, 1);
  expect(track.volume()).toBeGreaterThan(300 * profile.area());
});

test('Loops', () => {
  const molding = [[0, 0], [8.4, 0], [8.4, 2], [0, 6]];
  const star = starPoints(5, 6, 2.6);
  // The poses along a curve, with the y-axis up
  const along = (curve, steps) => Array.from({length: steps + 1}, (_, i) => {
    const t = i / steps;
    const ahead = unit(add(curve(t + 1e-5), curve(t - 1e-5), -1));
    const x = unit(cross(ahead, [0, 0, 1]));
    return pose(x, cross(x, ahead), curve(t));
  });
  // #region Loops
  // Where the x- and y-axis of the shape point, and where its origin is
  const pose = (x, y, at) => [...x, 0, ...y, 0, 0, 0, 0, 0, ...at, 1];

  // The frame: one pose at each corner, and the first one again
  const corners = [[1, -1], [1, 1], [-1, 1], [-1, -1], [1, -1]].map(
      ([x, y]) => pose([x, y, 0], [0, 0, 1], [21 * x, 15 * y, 0]));
  const frame = new CrossSection([molding]).sweep(corners);

  // The band turns by 180 degrees on its way.
  const turns = [];
  for (let i = 0; i <= 192; ++i) {
    const a = 2 * PI * i / 192, b = a / 2;
    turns.push(pose(
        [cos(a) * cos(b), sin(a) * cos(b), sin(b)],
        [-cos(a) * sin(b), -sin(a) * sin(b), cos(b)],
        [21 * cos(a), 21 * sin(a), 0]));
  }
  const band = CrossSection.square([14.4, 2.8], true).sweep(turns);

  // The star: along() turns it a bit all the way, see the full script.
  const knot = (t, a = 2 * PI * t) =>
      [9.2 * (sin(a) + 2 * sin(2 * a)), 9.2 * (cos(a) - 2 * cos(2 * a)),
       -11.5 * sin(3 * a)];
  const starry = new CrossSection([star]).sweep(along(knot, 256));
  // #endregion Loops
  expectSolid(frame, 1);
  expectSolid(band, 1);
  expectSolid(starry, 1);
});

test('Duct', () => {
  // #region Duct
  // A bend that is square at one end and round at the other one
  const sides = 64, steps = 32;
  const sections = [], path = [];
  for (let i = 0; i <= steps; ++i) {
    const t = i / steps;
    const outside = Array.from({length: sides}, (_, j) => {
      const x = cos(2 * PI * j / sides), y = sin(2 * PI * j / sides);
      const size = 10 * (t + (1 - t) / Math.max(Math.abs(x), Math.abs(y)));
      return [size * x, size * y];
    });
    const inside = outside.map(([x, y]) => [0.9 * x, 0.9 * y]);
    sections.push([outside, inside.reverse()]);  // it's a hole
    const a = PI / 2 * t, out = [cos(a), 0, sin(a)];
    path.push(
        [...out, 0, 0, 1, 0, 0, 0, 0, 0, 0, 25 * out[0], 0, 25 * out[2], 1]);
  }
  const duct = Manifold.sweepSections(sections, path);
  // #endregion Duct
  expectSolid(duct, 1);
});

test('Fork', () => {
  // #region Fork
  // Two halves of a square move apart. The first two poses have the same
  // cross-section, so the halves are connected there.
  const halves = (gap) => [
      [[-gap - 5, -5], [-gap, -5], [-gap, 5], [-gap - 5, 5]],
      [[gap, -5], [gap + 5, -5], [gap + 5, 5], [gap, 5]]];
  const at = (height) => [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, height, 1];
  const fork = Manifold.sweepSections(
      [halves(0), halves(0), halves(8)], [at(0), at(10), at(30)]);
  // #endregion Fork
  expectSolid(fork);
  expect(fork.volume()).toBeCloseTo(100 * 30);
});

test('Printer', () => {
  const upTo = 1, layer = 4, width = 0.9;
  const outline = new CrossSection([starPoints(5, 22, 13)]);
  const solid = outline.extrude(46, 10, 30, [0.55, 0.55]);
  // #region Printer
  // Straight lines, all over the plate, for the inside
  const bars = [];
  for (let x = -30; x <= 30; x += 5) {
    bars.push(CrossSection.square([width, 80], true).translate([x, 0]));
  }
  const lines = CrossSection.union(bars);

  const layers = [];
  for (let i = 0; (i + 1) * layer <= 46 * upTo; ++i) {
    const shape = solid.slice((i + 0.5) * layer);
    const walls = shape.subtract(shape.offset(-2 * width));
    const fill = lines.rotate(i % 2 ? 45 : -45).intersect(shape);
    layers.push(walls.add(fill).extrude(layer).translate([0, 0, i * layer]));
  }
  const print = Manifold.union(layers);
  // #endregion Printer
  expect(layers.length).toBe(11);
  expect(print.volume()).toBeLessThan(0.6 * solid.volume());
});

test('Peg', () => {
  const gap = 0.3;
  // #region Peg
  // Round from above, a square from the front, a triangle from the side
  const round = Manifold.cylinder(20, 10, 10, 128, true);
  const wedge = new CrossSection([[[-10, -10], [10, -10], [0, 10]]])
                    .extrude(40, 0, 0, [1, 1], true)
                    .rotate([90, 0, 0]);
  const peg = round.intersect(wedge);

  // Three ways to turn it, and the shadow of each one on the floor
  const poses = [peg, peg.rotate([0, 90, 0]), peg.rotate([90, 0, 0])];
  let plate = Manifold.cube([100, 34, 5], true);
  poses.forEach((pose, i) => {
    const shadow = pose.project().offset(gap);
    const hole = shadow.extrude(20, 0, 0, [1, 1], true);
    plate = plate.subtract(hole.translate([32 * i - 32, 0, 0]));
  });
  // #endregion Peg
  expectSolid(peg);
  expectSolid(plate, 3);
  poses.forEach((pose, i) => {
    const inHole = pose.translate([32 * i - 32, 0, 0]);
    expect(plate.intersect(inHole).isEmpty()).toBe(true);
  });
});

// ---------------------------------------------------------------- Functions

test('Lamp', () => {
  const bend = 1, width = 220, height = 60, thickness = 2;
  const holes = [30, 90, 150].map(
      (x) => CrossSection.circle(18, 24).translate([x, height / 2]));
  const pattern =
      CrossSection.square([width, height]).subtract(CrossSection.union(holes));
  // #region Lamp
  // pattern is a flat strip with holes: a CrossSection.

  // A warp only moves verts, so the surface can only bend where there are some.
  // Cut the strip into narrow ones first: then its edges run along the shade.
  const cuts = [];
  for (let x = 0; x < width; ++x) {
    const narrow = CrossSection.square([1, height]).translate([x, 0]);
    cuts.push(pattern.intersect(narrow).extrude(thickness));
  }
  const flat = Manifold.union(cuts);

  // In the picture, 'bend' goes from 0 to 1.
  const shade = flat.warp((v) => {
    const angle = 2 * Math.PI * bend * (v[0] / width - 0.5);
    const radius = width / (2 * Math.PI * bend) + v[2];
    v[0] = radius * Math.sin(angle);
    v[2] = radius * Math.cos(angle) - width / (2 * Math.PI * bend);
  });
  // #endregion Lamp
  expectSolid(flat, 3);
  expectSolid(shade, 3);
  const {min, max} = shade.boundingBox();
  expect(max[0] - min[0]).toBeLessThan(width / 2);
});

test('Rope', () => {
  const around = 2, through = 3, twists = 15, roll = 0;
  const away = (t) => {
    const a = 2 * PI * around * t, b = 2 * PI * through * t;
    return [cos(b) * cos(a), cos(b) * sin(a), sin(b)];
  };
  const way = (t) => {
    const a = 2 * PI * around * t;
    return add([27 * cos(a), 27 * sin(a), 0], away(t), 12);
  };
  // #region Rope
  // way(t) is a place on the knot, for t from 0 to 1. The knot lies on a ring,
  // and away(t) points away from it.

  // Start with a straight closed ring, and move each vert to its place.
  function strand(turn) {
    const section = CrossSection.circle(2.6, 24).translate([100, 0]);
    return section.revolve(720).warp((v) => {
      const t = Math.atan2(v[1], v[0]) / (2 * Math.PI);
      const x = Math.hypot(v[0], v[1]) - 100, y = v[2];
      // Turn it around the middle of the rope: slower inside, where the way is
      // short
      const along = t + 0.05 * Math.sin(2 * Math.PI * through * t) / through;
      const a = 2 * Math.PI * twists * along + (turn + roll) * Math.PI / 180;
      const p = x * Math.cos(a) - y * Math.sin(a) + 3 * Math.cos(a);
      const q = x * Math.sin(a) + y * Math.cos(a) + 3 * Math.sin(a);
      // Two directions across the way of the knot
      const center = way(t), out = away(t);
      const side = cross(out, unit(add(way(t + 1e-4), way(t - 1e-4), -1)));
      for (let i = 0; i < 3; ++i) v[i] = center[i] + p * out[i] + q * side[i];
    });
  }
  const strands = [0, 120, 240].map(strand);
  // #endregion Rope
  for (const strand of strands) {
    expectSolid(strand, 1);
    expect(strand.volume()).toBeGreaterThan(0);
  }
});

test('Rosette', () => {
  const upTo = 0.1;
  const plate = Manifold.cylinder(6, 46, 46, 64).translate([0, 0, -6]);
  // #region Rosette
  const bit = Manifold.cylinder(12, 0, 7, 24);  // a cone that stands on its tip

  // Where the tip is at a time from 0 to 1. After five turns the curve is
  // closed.
  function tip(t) {
    const a = 2 * Math.PI * t;
    const r = 27 + 14 * Math.cos(12 * a);
    const depth = 1.5 + 0.9 * Math.cos(24 * a);
    return [r * Math.cos(5 * a), r * Math.sin(5 * a), -depth];
  }

  const steps = Math.ceil(1200 * upTo);
  const path = [];
  for (let i = 0; i <= steps; ++i) {
    // A pose without a turn: the first three columns are the x-, y- and z-axis.
    path.push(
        [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, ...tip(upTo * i / steps), 1]);
  }
  const engraved = plate.subtract(bit.sweep(path));
  // #endregion Rosette
  expectSolid(engraved);
  expect(engraved.volume()).toBeLessThan(plate.volume());
});

test('RingCube', () => {
  // In the full program the pieces also turn, and their sides are slanted. Here
  // they are four blocks that only move away from each other.
  const clearance = 0.2, free = 30;
  const centers = [[-10, -10], [10, -10], [10, 10], [-10, 10]];
  const move = (x, y) => [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, y, 0, 1];
  const pose = (k, turned) =>
      move(...centers[k].map((x) => x * (1 + turned / free)));
  const times = (a, b) => move(a[12] + b[12], a[13] + b[13]);
  const inverse = (a) => move(-a[12], -a[13]);
  const gap = () => clearance;
  const grow = (shape, by) =>
      shape.minkowskiSum(Manifold.cube([2 * by, 2 * by, 2 * by], true));
  const quarter = (inset) =>
      Manifold.cube([20 - 2 * inset, 20 - 2 * inset, 20], true);
  const far = Manifold.cube([200, 200, 200], true);
  const farSide = () => far;
  const finger = (k) => Manifold.cube([4, 10, 4]).translate([k, 5, 2 * k]);
  const opening = () => Manifold.cube([1, 1, 1]).translate([-8, -8, 9.5]);
  // #region RingCube
  // Where piece k is for someone who sits on piece 0, when all pieces have
  // turned
  const seen = (k, turned) => times(inverse(pose(0, turned)), pose(k, turned));

  // The space that a shape on piece k needs until it is out, seen from piece 0
  function swept(shape, k) {
    const path = [], steps = Math.ceil(free / 3);
    for (let i = 0; i <= steps; ++i) path.push(seen(k, free * i / steps));
    return shape.sweep(path).simplify(0.02);
  }

  // Room for the three other pieces: a bit larger, on their whole way out
  let body = quarter(0.51 * clearance);
  const larger = grow(body, clearance);
  for (const k of [1, 2, 3]) body = body.subtract(swept(larger, k));

  // Two fingers for each piece, and holes for those of the others
  const fingers = [], holes = [];
  for (const k of [2, 3]) {
    const far = farSide(k), whole = finger(k);
    const own = whole.subtract(far.subtract(quarter(0)));
    fingers.push(own);
    for (const other of [1, 2, 3]) {
      holes.push(
          other === k ? swept(grow(whole, gap(k)), k).intersect(far) :
                        swept(grow(own, gap(k)), other));
    }
  }
  const room = Manifold.union(holes).simplify(0.02);
  const piece = body.subtract(room).subtract(opening()).add(
      Manifold.union(fingers).subtract(room));
  // #endregion RingCube
  expect(piece.status()).toBe('NoError');
  expect(piece.volume()).toBeGreaterThan(0);
  for (const turned of [0, 10, free]) {
    for (const k of [1, 2, 3]) {
      const other = piece.transform(seen(k, turned));
      expect(piece.intersect(other).volume()).toBeCloseTo(0);
    }
  }
});

test('Fish', () => {
  const until = 0.4;
  const fish = Manifold.sphere(1, 16).scale([22, 4, 7]).refineToLength(6);
  // #region Fish
  // Moves a vert of the fish to its place at a time from 0 to 1.
  function swim(v, time) {
    const s = (22 - v[0]) / 54;     // 0 at the head, 1 at the end of the tail
    const swing = 0.8 + 6 * s * s;  // the tail swings most
    const a = 2 * PI * (1.05 * s - 2.5 * time);
    const slope = -(12 * s * sin(a) + swing * 2.1 * PI * cos(a)) / 54;
    const length = hypot(1, slope);
    const [x, y] = v;
    v[0] = x - y * slope / length + 104 * (time - 0.5);
    v[1] = swing * sin(a) + y / length;
  }

  const steps = Math.ceil(120 * until);
  const tunnel = fish.sweep(steps, (v, time) => swim(v, time * until));
  const jelly = Manifold.cube([88, 34, 32], true).subtract(tunnel);
  // #endregion Fish
  expectSolid(tunnel);
  expect(jelly.volume()).toBeLessThan(88 * 34 * 32);
  expect(jelly.volume() + tunnel.volume()).toBeGreaterThan(88 * 34 * 32);
});

test('Clip', () => {
  const length = 40, degrees = 36;
  const arm =
      Manifold.cube([46, 10, 4]).translate([0, -5, -2]).refineToLength(4);
  // #region Clip
  // Bends the arm like a beam with a force at its end. 'amount' goes from 0
  // to 1.
  function bend(v, amount) {
    if (v[0] <= 0) return;
    const s = Math.min(v[0], length);
    const k = -2 * amount * degrees * Math.PI / 180 / length ** 2;
    const angle = (u) => k * (length * u - u * u / 2);
    let x = 0, z = 0;
    for (let i = 0; i < 40; ++i) {  // walks along the middle of the arm
      const a = angle((i + 0.5) * s / 40);
      x += cos(a) * s / 40;
      z += sin(a) * s / 40;
    }
    const a = angle(s), rest = v[0] - s, h = v[2];
    v[0] = x + rest * cos(a) - h * sin(a);
    v[2] = z + rest * sin(a) + h * cos(a);
  }

  const space = arm.sweep(24, bend);
  const housing =
      Manifold.cube([67, 18, 40]).translate([-15, -9, -28.4]).subtract(space);
  // #endregion Clip
  expect(housing.status()).toBe('NoError');
  for (const amount of [0, 0.5, 1]) {
    const bent = arm.warp((v) => bend(v, amount));
    const shared = housing.intersect(bent).volume();
    expect(shared).toBeLessThan(0.01 * bent.volume());
  }
});

test('Lava', () => {
  const time = 0.2, count = 11;
  // #region Lava
  // Each blob goes up and down in the lamp: its center and its radius.
  const blobs = [];
  for (let i = 0; i < count; ++i) {
    const a = 2 * Math.PI * (time * (1 + i % 2) + random(i, 1));
    const side = 2 * Math.PI * random(i, 2);
    blobs.push([
      7 * Math.cos(side) + 3 * Math.sin(a), 7 * Math.sin(side),
      45 - 36 * Math.cos(a), 5.5 + 4 * random(i, 3)
    ]);
  }

  // Positive inside of the lava. A blob is felt less further away from it, and
  // where all blobs together are felt enough, there is lava.
  function lava([x, y, z]) {
    const pool = Math.exp((3 - z) / 3);  // at the bottom
    let sum = pool;
    for (const [a, b, c, r] of blobs) {
      sum += Math.exp(
          1.6 - 1.6 * ((x - a) ** 2 + (y - b) ** 2 + (z - c) ** 2) / (r * r));
    }
    return sum - 1;
  }
  const box = {min: [-24, -24, -1], max: [24, 24, 96]};
  const liquid = Manifold.levelSet(lava, box, 1.4);
  // #endregion Lava
  expect(liquid.status()).toBe('NoError');
  expect(liquid.volume()).toBeGreaterThan(0);
});

test('Gyroid', () => {
  const shift = 0;
  // #region Gyroid
  const formulas = {
    gyroid: (x, y, z) => sin(x) * cos(y) + sin(y) * cos(z) + sin(z) * cos(x),
    schwarz: (x, y, z) => cos(x) + cos(y) + cos(z),
    diamond: (x, y, z) => sin(x) * sin(y) * sin(z) + sin(x) * cos(y) * cos(z) +
        cos(x) * sin(y) * cos(z) + cos(x) * cos(y) * sin(z)
  };

  const ball =
      setMaterial(Manifold.sphere(23, 96), {baseColorFactor: [1, 0.8, 0.4]});

  function maze(name) {
    const formula = formulas[name], size = 13;  // of one cell
    const wall = ([x, y, z]) => {
      const thickness = 0.6 + 0.25 * z / 24;  // thicker at the top
      const scale = 2 * PI / size;
      return thickness -
          Math.abs(formula(scale * x + 2 * PI * shift, scale * y, scale * z));
    };
    const box = {min: [-24, -24, -24], max: [24, 24, 24]};
    return Manifold.levelSet(wall, box, 0.9).intersect(ball);
  }
  const balls = Object.keys(formulas).map(maze);
  // #endregion Gyroid
  for (const ball of balls) {
    expect(ball.status()).toBe('NoError');
    expect(ball.genus()).toBeGreaterThan(20);
  }
});

test('Julia', () => {
  const c = [-0.2, 0.62, 0.1, 0.05], detail = 0.1;
  // #region Julia
  // Squares a number again and again and adds c. The points that never get far
  // away are in the set. The result is about how far a point is from it.
  function julia([x, y, z]) {
    let [a, b, d, e] = [x, y, z, 0];
    let slope = 1;
    for (let i = 0; i < 9; ++i) {
      const size = a * a + b * b + d * d + e * e;
      if (size > 16) break;
      slope *= 2 * Math.sqrt(size);
      [a, b, d, e] = [
        a * a - b * b - d * d - e * e + c[0], 2 * a * b + c[1],
        2 * a * d + c[2], 2 * a * e + c[3]
      ];
    }
    const r = Math.sqrt(a * a + b * b + d * d + e * e);
    return 0.012 - 0.5 * r * Math.log(r) / slope;
  }
  const box = {min: [-1.6, -1.6, -1.6], max: [1.6, 1.6, 1.6]};
  const set = Manifold.levelSet(julia, box, detail);
  // #endregion Julia
  expect(set.status()).toBe('NoError');
  expect(set.volume()).toBeGreaterThan(0.1);
});

test('Morph', () => {
  const from = 0, to = 1, t = 0.5;
  // #region Morph
  // How deep a point is inside of each shape. Outside, it's negative.
  const cube = ([x, y, z]) => 13 - (x ** 8 + y ** 8 + z ** 8) ** (1 / 8);
  const ring = ([x, y, z]) => 6 - Math.hypot(Math.hypot(x, y) - 15, z);
  const star = ([x, y, z]) => {
    const r = Math.hypot(x, y, z);
    // Six tips: where a point is close to an axis, the star is larger.
    const tip = (x ** 4 + y ** 4 + z ** 4) / Math.max(r, 0.1) ** 4;
    return (8 + 14 * tip ** 3 - r) * 0.5;
  };

  const shapes = [cube, ring, star];
  const blend = (p) => (1 - t) * shapes[from](p) + t * shapes[to](p);
  const result =
      Manifold.levelSet(blend, {min: [-24, -24, -24], max: [24, 24, 24]}, 1);
  // #endregion Morph
  expect(result.status()).toBe('NoError');
  expect(result.isEmpty()).toBe(false);
});

// ---------------------------------------------------------- Transformations

test('Duck', () => {
  const much = 1;
  const duck = toyDuck();
  // #region Duck
  const moved = duck.translate([10 * much, 0, 12 * much]);
  const turned = duck.rotate([0, 0, 360 * much]);
  const larger = duck.scale([1, 1, 1 + 0.6 * much]);
  const mirrored = duck.mirror([1, 0, 0]);
  // Any matrix, column by column. This one makes everything lean over.
  const leaning = duck.transform(
      [1, 0, 0, 0, 0, 1, 0, 0, 0.55 * much, 0, 1, 0, 0, 0, 0, 1]);
  // #endregion Duck
  for (const other of [moved, turned, mirrored, leaning]) {
    expect(other.volume()).toBeCloseTo(duck.volume());
  }
  expect(larger.volume()).toBeCloseTo(1.6 * duck.volume());
});

test('Rabbit', () => {
  const tolerance = 0.5;
  const inside = ([x, y, z]) =>
      Math.max(20 - hypot(x, y, z - 20), 12 - hypot(x - 12, y, z - 44));
  // #region Rabbit
  // inside() adds up some balls and bars, see the full script.
  const box = {min: [-32, -26, -3], max: [36, 26, 74]};
  const rabbit = Manifold.levelSet(inside, box, 1.4);

  const simple = rabbit.simplify(tolerance);
  console.log(rabbit.numTri(), 'triangles became', simple.numTri());
  // #endregion Rabbit
  expect(simple.numTri()).toBeLessThan(0.3 * rabbit.numTri());
  expect(simple.volume() / rabbit.volume()).toBeCloseTo(1);
});

test('Pyramid', () => {
  const places = [[0, 0, 0], [1, 0, 0], [0, 0, 1]];
  const stairs = [Manifold.cube([4, 2, 2]).translate([-2, -4, 0])];
  // #region Pyramid
  const block = Manifold.cube([4, 4, 4]).translate([-2, -2, 0]);
  const blocks =
      places.map(([x, y, z]) => block.translate([4 * x, 4 * y, 4 * z]));
  const pyramid = Manifold.union([...blocks, ...stairs]);

  // As long as each face knows which block it is from, the edges between them
  // stay. asOriginal() forgets that. Then the flat faces become one.
  const simple = pyramid.asOriginal().removeDegenerates();
  console.log(pyramid.numTri(), 'triangles became', simple.numTri());
  // #endregion Pyramid
  expect(simple.numTri()).toBeLessThan(pyramid.numTri());
  expect(simple.volume()).toBeCloseTo(3 * 64 + 16);
});

// ----------------------------------------------------------------- Booleans

test('Dice', () => {
  const radius = 15.2, depth = 1.4;
  const pips = {1: [[0, 0]], 2: [[-5, -5], [5, 5]]};
  const turns = {1: [0, 0, 0], 2: [90, 0, 0]};
  // #region Dice
  const cube = Manifold.cube([20, 20, 20], true);
  const ball = Manifold.sphere(radius, 160);

  const holes = [];
  for (const number in pips) {
    for (const [x, y] of pips[number]) {
      const pip = Manifold.sphere(3, 48).translate([x, y, 13 - depth]);
      holes.push(pip.rotate(turns[number]));
    }
  }

  const die = cube.intersect(ball).subtract(Manifold.union(holes));
  // #endregion Dice
  expectSolid(die);
  expect(holes.length).toBe(3);
  expect(die.volume()).toBeLessThan(cube.volume());
});

test('Bubbles', () => {
  const time = 0, count = 30;
  const colors = [[0.07, 0.19, 0.48], [0.87, 0.46, 0.02]];
  // #region Bubbles
  const balls = [];
  for (let i = 0; i < count; ++i) {
    const angle = 2 * Math.PI * (time + random(i, 1));
    const position = [
      130 * random(i, 2) - 65 + 7 * Math.cos(angle), 70 * random(i, 3) - 35,
      60 * random(i, 4) - 30 + 7 * Math.sin(angle)
    ];
    const ball = Manifold.sphere(5 + 7 * random(i, 5), 40).translate(position);
    const color = colors[i % colors.length];
    balls.push(setMaterial(ball, {baseColorFactor: color, metallic: 0}));
  }
  const block = Manifold.cube([110, 44, 48], true);
  const cheese = block.subtract(Manifold.union(balls));
  // #endregion Bubbles
  expect(cheese.volume()).toBeLessThan(block.volume());
  expect(cheese.getMesh().numRun).toBeGreaterThan(2);
});

test('Jigsaw', () => {
  const gap = 0.15;
  const heart = Manifold.cube([80, 20, 90], true);
  // #region Jigsaw
  // The space to one side of a seam: half of the plane, with a knob for each
  // piece. The knobs go out and in by turns.
  function side(place, knobs, turn) {
    let shape =
        CrossSection.square([200, 400], true).translate([place - 100, 0]);
    knobs.forEach((knob, i) => {
      const out = i % 2 ? 1 : -1;
      const circle =
          CrossSection.circle(5, 48).translate([place + 4 * out, knob]);
      shape = i % 2 ? shape.add(circle) : shape.subtract(circle);
    });
    // The heart stands upright, so the cut goes through it from the front.
    return shape.offset(-gap / 2)
        .rotate(turn)
        .extrude(200, 0, 0, [1, 1], true)
        .rotate([90, 0, 0]);
  }

  let pieces = [heart];
  const cut = (cutter) => pieces.flatMap((piece) => piece.split(cutter));
  pieces = cut(side(-19, [-22, 4, 33], 0));
  pieces = cut(side(19, [-15, 4, 33], 0));
  pieces = cut(side(-9, [-30, 0, 30], 90));
  pieces = cut(side(19, [-34, 0, 34], 90));
  pieces = pieces.filter((piece) => !piece.isEmpty());
  // #endregion Jigsaw
  expect(pieces.length).toBe(9);
  expect(volume(pieces)).toBeCloseTo(heart.volume());
});

test('Sponge', () => {
  const level = 2, height = 0;
  // #region Sponge
  // Square holes of all sizes, along one axis
  const holes = [];
  for (let n = 1; n <= level; ++n) {
    const count = 3 ** (n - 1), size = 100 / 3 ** n;
    for (let i = 0; i < count; ++i) {
      for (let k = 0; k < count; ++k) {
        const x = (3 * i + 1.5) * size - 50, y = (3 * k + 1.5) * size - 50;
        holes.push(Manifold.cube([size, size, 101], true).translate([x, y, 0]));
      }
    }
  }
  const drill = Manifold.union(holes);

  const sponge = Manifold.cube([100, 100, 100], true)
                     .subtract(drill)
                     .subtract(drill.rotate([90, 0, 0]))
                     .subtract(drill.rotate([0, 90, 0]));

  // Keeps what is below the plane. In the picture, 'height' goes up and down.
  const cut = sponge.trimByPlane([-1, -1, -1], -height);
  // #endregion Sponge
  expectSolid(sponge, 81);
  expect(cut.volume() / sponge.volume()).toBeCloseTo(0.5);
});

test('Shatter', () => {
  const count = 12;
  const vase = Manifold.cylinder(70, 12, 20, 32);
  // #region Shatter
  // Each shard is what is closer to its own point than to all other points.
  const points = [];
  for (let i = 0; i < count; ++i) {
    const a = 2 * Math.PI * random(i, 1), r = 23 * Math.sqrt(random(i, 2));
    points.push([r * Math.cos(a), r * Math.sin(a), 70 * random(i, 3)]);
  }
  const shards =
      points
          .map((p) => {
            // Near ones first: then the shard is small soon, and the rest is
            // fast.
            const far = (q) => Math.hypot(...p.map((x, k) => x - q[k]));
            const others =
                points.filter((q) => q !== p).sort((a, b) => far(a) - far(b));
            let shard = vase;
            for (const q of others) {
              // The plane in the middle between both points
              const normal = p.map((x, k) => x - q[k]);
              const middle = p.map((x, k) => (x + q[k]) / 2);
              const offset =
                  middle.reduce((sum, x, k) => sum + x * normal[k], 0) / far(q);
              shard = shard.trimByPlane(normal, offset);
            }
            return shard;
          })
          .filter((shard) => !shard.isEmpty());
  // #endregion Shatter
  expect(shards.length).toBeGreaterThan(count / 2);
  expect(volume(shards)).toBeCloseTo(vase.volume());
});

test('Melon', () => {
  const thickness = 7, apart = 4;
  const flesh = Manifold.sphere(20, 32);
  const layers = [
    {solid: Manifold.sphere(24, 32).subtract(flesh), color: [0.05, 0.25, 0.08]},
    {solid: flesh, color: [0.8, 0.07, 0.07]}
  ];
  // #region Melon
  // Cuts from the left to the right. Each cut gives a slice, and the rest.
  function slice(solid) {
    const slices = [];
    let rest = solid;
    for (let x = -3.5 * thickness; x <= 3.5 * thickness; x += thickness) {
      const [right, left] = rest.splitByPlane([1, 0, 0], x);
      slices.push(left);
      rest = right;
    }
    return [...slices, rest];
  }

  // The green, the white, the red and the seeds get the same cuts.
  const melon = layers.map(
      ({solid, color}) => slice(solid).map(
          (part, i) => setMaterial(
              part.translate([apart * (i - 4), 0, 0]),
              {baseColorFactor: color})));
  // #endregion Melon
  expect(melon.length).toBe(2);
  expect(volume(melon[1])).toBeCloseTo(flesh.volume());
});

test('Hedgehog', () => {
  const parts = [0, 8, 16].map(
      (x) => Manifold.sphere(10, 32).translate([x, 0, 0]).setProperties(
          3, (color) => color.fill(x / 16)));
  // #region Hedgehog
  // Puts all parts into one mesh, without a Boolean.
  const vertices = [], triangles = [];
  for (const part of parts) {
    const {numProp, vertProperties, triVerts} = part.getMesh();
    const first = vertices.length / numProp;
    for (const x of vertProperties) vertices.push(x);
    for (const v of triVerts) triangles.push(first + v);
  }
  const together = new Manifold(new Mesh({
    numProp: 6,  // x, y, z and the color
    vertProperties: new Float32Array(vertices),
    triVerts: new Uint32Array(triangles)
  }));

  const hedgehog = together.removeOverlaps();
  // #endregion Hedgehog
  expectSolid(hedgehog);
  expect(hedgehog.volume()).toBeLessThan(together.volume());
  expect(hedgehog.volume()).toBeCloseTo(Manifold.union(parts).volume());
});

test('Pretzel', () => {
  const rise = 1;
  // Crosses itself in the middle, and ends there
  const place = (t) => [25 * sin(PI * t), 15 * sin(2 * PI * t), 0];
  // #region Pretzel
  // The dough is thick in the middle and thin at the ends, which are round.
  function radius(t) {
    const end = Math.max(0, (Math.abs(t) - 0.95) / 0.05);
    const round = Math.sqrt(1.001 - end ** 2);
    return (2.2 + 4.6 * rise) * (1 - 0.45 * Math.abs(t)) * round;
  }

  const roll = CrossSection.circle(1, 40).extrude(1, 300);
  const dough = roll.warp((v) => {
    const [x, y] = v, t = 0.999 * (2 * v[2] - 1), r = radius(t);
    const p = place(t), q = place(t + 1e-4);  // place() is the curve
    const [a, b, c] = q.map((s, k) => s - p[k]);
    const flat = Math.hypot(a, b), length = Math.hypot(flat, c);
    const side = [-b / flat, a / flat, 0];
    const up = [-c * a / flat / length, -c * b / flat / length, flat / length];
    for (let k = 0; k < 3; ++k) v[k] = p[k] + r * (x * side[k] + y * up[k]);
  });
  const pretzel = dough.removeOverlaps();
  // #endregion Pretzel
  expect(pretzel.status()).toBe('NoError');
  expect(pretzel.volume()).toBeGreaterThan(0);
  expect(pretzel.volume()).toBeLessThan(dough.volume());
});

test('Waves', () => {
  const height = 11, phase = 0;
  // #region Waves
  const block = Manifold.cube([160, 40, 24]).refineToLength(1.2);
  const ends = (x) => Math.max(0, Math.min(1, x / 18, (160 - x) / 18));

  const waves = block.warp((v) => {
    const [x, y, z] = v;
    const size = height * ends(x) ** 2 * (3 - 2 * ends(x)) * z / 24;
    const a = 2 * Math.PI * (x / 40 - phase) + 0.35 * Math.sin(y / 15);
    // Each vert moves in a circle, as water does.
    v[0] = x - size * Math.sin(a);
    v[2] = z + size * Math.cos(a);
  });
  const sea = waves.removeOverlaps();
  // #endregion Waves
  expect(sea.status()).toBe('NoError');
  expect(sea.volume()).toBeGreaterThan(waves.volume());
});

// ----------------------------------------------------------- Minkowski sums

test('TurningTool', () => {
  const angle = 40;
  const star = starPoints(5, 11, 4.4);
  // #region TurningTool
  const tool =
      Manifold.extrude([star], 2.6, 0, 0, 1, true).rotate([68, 22, angle]);

  const hole = Manifold.cylinder(20, 4, 4, 24, true);
  const part =
      Manifold.cube([60, 40, 7], true)
          .add(Manifold.cube([60, 7, 40], true).translate([0, 16.5, 16.5]))
          .subtract(Manifold.cylinder(20, 12.4, 12.4, 40, true)
                        .rotate([90, 0, 0])
                        .translate([0, 16.5, 22.5]))
          .subtract(hole.translate([20, -9, 0]))
          .subtract(hole.translate([-20, -9, 0]));

  const result = part.minkowskiSum(tool);
  // #endregion TurningTool
  expect(result.status()).toBe('NoError');
  expect(result.volume()).toBeGreaterThan(part.volume() + tool.volume());
});

test('StarToRing', () => {
  const points = starPoints(5, 30, 12.6);
  // #region StarToRing
  const star = Manifold.extrude([points], 10, 0, 0, 1, true);
  const ring = CrossSection.circle(6, 16).translate([22, 0]).revolve(48);

  function blend(a, b, t) {
    if (t <= 0) return a;
    if (t >= 1) return b;
    return a.scale(1 - t).minkowskiSum(b.scale(t));
  }
  // #endregion StarToRing
  const half = blend(star, ring, 0.5);
  expect(half.status()).toBe('NoError');
  // The tip of the star at 30, and the outside of the ring at 28
  expect(half.boundingBox().max[0]).toBeCloseTo(29);
});

test('Bezier', () => {
  const steps = 6;
  // #region Bezier
  const cube = Manifold.cube([16, 16, 16], true).translate([-60, 0, 0]);
  const ball = Manifold.sphere(18, 32).translate([-25, 0, 70]);
  const cone = Manifold.cylinder(30, 18, 2, 32, true).translate([25, 0, -60]);
  const slab = Manifold.cube([6, 40, 24], true).translate([60, 0, 0]);

  // The curve starts at the cube and ends at the slab. In between, each solid
  // is the Minkowski sum of all four, scaled by their Bezier weights.
  const blends = [cube];
  for (let i = 1; i < steps; ++i) {
    const t = i / steps;
    const s = 1 - t;
    blends.push(cube.scale(s * s * s)
                    .minkowskiSum(ball.scale(3 * s * s * t))
                    .minkowskiSum(cone.scale(3 * s * t * t))
                    .minkowskiSum(slab.scale(t * t * t)));
  }
  blends.push(slab);

  // Fill the space between neighbors
  const hulls = [];
  for (let i = 0; i < steps; ++i) {
    hulls.push(Manifold.hull([blends[i], blends[i + 1]]));
  }

  const result = Manifold.union(hulls);
  // #endregion Bezier
  expectSolid(result);
});

test('Rounding', () => {
  const radius = 4;
  // #region Rounding
  const bar = Manifold.cube([60, 18, 18], true);
  const jack =
      Manifold.union([bar, bar.rotate([0, 0, 90]), bar.rotate([0, 90, 0])]);
  const ball = Manifold.sphere(radius, 32);

  // Smaller and larger again: only the outer edges become round.
  const outer = jack.minkowskiDifference(ball).minkowskiSum(ball);
  // Larger and smaller again: only the inner edges are filled.
  const inner = jack.minkowskiSum(ball).minkowskiDifference(ball);
  // One after the other
  const both = outer.minkowskiSum(ball).minkowskiDifference(ball);
  // #endregion Rounding
  expectSolid(outer);
  expectSolid(inner);
  expectSolid(both);
  expect(outer.volume()).toBeLessThan(jack.volume());
  expect(inner.volume()).toBeGreaterThan(jack.volume());
});

test('Machining', () => {
  const radius = 4;
  const part =
      Manifold.cube([60, 40, 10], true).add(Manifold.cylinder(15, 10, 8, 24));
  // #region Machining
  // The tip of the tool is at the origin.
  const tool = Manifold.sphere(radius, 24)
                   .add(Manifold.cylinder(40, radius, radius, 24))
                   .translate([0, 0, radius]);

  // The tip can't go into the sum of the part and the flipped tool.
  const blocked = part.minkowskiSum(tool.scale(-1));
  // The tool cuts away all that it touches while its tip stays outside of that.
  const cut = blocked.minkowskiDifference(tool);
  // #endregion Machining
  expect(cut.status()).toBe('NoError');
  expect(part.subtract(cut).volume()).toBeLessThan(1e-3 * part.volume());
});

// ------------------------------------------------------------- Convex hulls

test('Tree', () => {
  const age = 1, levels = 4;
  let seed = 0;
  const random = () => (seed = (seed + 0.618) % 1);
  const wood = [], leaves = [];
  // #region Tree
  // Grows a branch from a place, and then others from its end.
  function grow(place, direction, length, width, level, start) {
    const size = Math.min(1, Math.max(0, (age - start) * 5));  // of this branch
    const [bend, turn] = [0.5 + 0.35 * random(), 2.4 + random()];
    if (size === 0) return;
    const end = place.map((x, i) => x + size * length * direction[i]);
    const ball = (r, p) =>
        Manifold.sphere(Math.max(0.15, r * size), 16).translate(p);
    wood.push(Manifold.hull([ball(width, place), ball(0.72 * width, end)]));
    if (level === 0) leaves.push(ball(2.6, end));
    if (level === 0 || size < 1) return;
    for (let i = 0; i < (level % 2 ? 2 : 3); ++i) {
      // Leans away from the branch, to another side each time
      const a = turn * i + level * 1.3;
      const lean = [bend * Math.cos(a), bend * Math.sin(a), 0.12];
      const next = direction.map((x, k) => x + lean[k]);
      const unit = next.map((x) => x / Math.hypot(...next));
      grow(end, unit, 0.8 * length, 0.7 * width, level - 1, start + 0.11);
    }
  }
  grow([0, 0, 0], [0, 0, 1], 17, 3.2, levels - 1, 0);
  const tree = Manifold.union(wood);
  // #endregion Tree
  expect(wood.length).toBe(1 + 2 + 2 * 3 + 2 * 3 * 2);
  expect(tree.status()).toBe('NoError');
  expect(tree.decompose().length).toBe(1);
});

test('Castle', () => {
  const apart = 0.5;
  const yard = Manifold.cube([30, 30, 30], true).translate([0, 0, 10]);
  const castle = Manifold.cube([40, 40, 20], true).subtract(yard);
  // #region Castle
  const pieces = castle.convexDecomposition();

  // Moves each piece away from the middle of the castle.
  const [x, y, z] = castle.centroid();
  const exploded = pieces.map((piece) => {
    const c = piece.centroid();
    return piece.translate(
        [apart * (c[0] - x), apart * (c[1] - y), apart * c[2]]);
  });
  // #endregion Castle
  expect(exploded.length).toBeGreaterThan(4);
  expect(volume(pieces)).toBeCloseTo(castle.volume());
});

test('Lines', () => {
  const inner = 12.4;
  // #region Lines
  const ring = CrossSection.circle(20, 40)
                   .subtract(CrossSection.circle(inner, 40))
                   .extrude(3);
  const upper = ring.rotate([20, 0, 0]).translate([0, 0, 40]);

  // For convex solids it's just their hull. So split both into convex parts,
  // and make the hull of each pair.
  const ends = upper.convexDecomposition();
  const hulls = [];
  for (const a of ring.convexDecomposition()) {
    for (const b of ends) hulls.push(Manifold.hull([a, b]));
  }
  // #endregion Lines
  expect(hulls.length % ends.length).toBe(0);
  // The lines from the first part of the ring reach all of the upper one.
  const some = Manifold.union(hulls.slice(0, ends.length));
  expect(some.status()).toBe('NoError');
  expect(upper.subtract(some).volume()).toBeCloseTo(0);
});

// ---------------------------------------------------------------- Smoothing

test('SmoothGyroid', () => {
  // #region SmoothGyroid
  // Positive inside of the walls. Outside of a ball, it quickly gets negative.
  function gyroid([x, y, z]) {
    const out = Math.max(0, Math.hypot(x, y, z) - 10);
    return cos(x) * sin(y) + cos(y) * sin(z) + cos(z) * sin(x) - out * out / 2;
  }
  const box = {min: [-12, -12, -12], max: [12, 12, 12]};
  const rough = Manifold.levelSet(gyroid, box, 1, 0, 1e-5);

  // The normal of each vert points to where the formula falls the fastest.
  const smooth = rough
                     .setProperties(
                         3,
                         (normal, p) => {
                           const slope = [0, 1, 2].map(i => {
                             const before = [...p], after = [...p];
                             before[i] -= 1e-4;
                             after[i] += 1e-4;
                             return gyroid(before) - gyroid(after);
                           });
                           const length = Math.hypot(...slope);
                           for (let i = 0; i < 3; ++i)
                             normal[i] = slope[i] / length;
                         })
                     .smoothByNormals()
                     .refineToLength(0.2);
  // #endregion SmoothGyroid
  expect(smooth.status()).toBe('NoError');
  expect(smooth.genus()).toBe(rough.genus());
  expect(smooth.numTri()).toBeGreaterThan(4 * rough.numTri());
});

test('Scallop', () => {
  const scallop =
      Manifold.sphere(20, 4).calculateNormals(100).smoothByNormals().getMesh();
  // #region Scallop
  const coarse = new Manifold(scallop);  // 48 triangles, and the tangents
  const smooth = coarse.refine(40);      // 40 x 40 triangles for each of them

  // Blue where the surface is hollow, red where it bulges
  const colored = smooth.calculateCurvature(-1, 0).setProperties(
      3, (color, position, [curvature]) => {
        const t = Math.min(1, Math.abs(curvature) * 3);
        const strong = curvature > 0 ? [0.7, 0.08, 0.03] : [0.03, 0.12, 0.5];
        for (let i = 0; i < 3; ++i) color[i] = 0.8 + t * (strong[i] - 0.8);
      });
  // #endregion Scallop
  expect(smooth.numTri()).toBe(40 * 40 * coarse.numTri());
  expect(colored.numProp()).toBe(3);
});

test('Tolerance', () => {
  const tolerance = 0.5;
  // #region Tolerance
  // A ring with only a few verts
  const profile = CrossSection.square([16, 24], true).translate([26, 0]);
  const ring = profile.revolve(8);
  const smooth = ring.calculateNormals(100)  // even the right angles get round
                     .smoothByNormals()
                     .refineToTolerance(tolerance);
  // #endregion Tolerance
  expectSolid(smooth, 1);
  expect(smooth.numTri()).toBeGreaterThan(5 * ring.numTri());
});

// --------------------------------------------------------------- Properties

test('Pond', () => {
  const height = (x, y) => 3 * cos(hypot(x, y) / 4);
  // #region Pond
  // height() adds up the rings around all drops.

  const block = Manifold.cube([100, 64, 14], true).refineToLength(0.7);
  const water = block.warp((v) => {
    // The bottom stays, and the top moves by the full height.
    v[2] += height(v[0], v[1]) * (v[2] + 7) / 14;
  });

  // A color for each vert, by its height
  const painted = water.setProperties(3, (color, [x, y, z]) => {
    const t = Math.min(1, Math.max(0, (z - 4) / 6));
    color[0] = 0.02 + 0.6 * t * t;
    color[1] = 0.14 + 0.62 * t;
    color[2] = 0.4 + 0.5 * t;
  });
  // #endregion Pond
  expect(painted.numProp()).toBe(3);
  expect(painted.numTri()).toBe(water.numTri());
});

test('SpinningTop', () => {
  const angle = 60;
  // #region SpinningTop
  const profile = new CrossSection([
    [0, 0], [15, 15], [15, 19], [3, 23], [3, 34], [5, 36], [5, 39], [0, 40]
  ]);
  const rough = profile.revolve(8);

  const smooth = rough
                     .calculateNormals(angle)  // which edges stay sharp
                     .smoothByNormals()        // bend the triangles to fit
                     .refineToLength(0.7);
  // #endregion SpinningTop
  expectSolid(smooth);
  expect(smooth.volume()).toBeGreaterThan(rough.volume());
});

test('Bear', () => {
  const age = 1;
  const bear = toyDuck();
  // #region Bear
  const brown = [0.2, 0.1, 0.045], gold = [0.9, 0.55, 0.2];
  const green = [0.16, 0.5, 0.38];

  // The mean curvature of each vert: above zero on ridges, below in hollows
  const old = bear.calculateCurvature(-1, 0).setProperties(
      3, (color, position, [curvature]) => {
        const other = curvature > 0 ? gold : green;
        const t = age * Math.min(1, Math.abs(curvature));
        for (let i = 0; i < 3; ++i)
          color[i] = brown[i] + t * (other[i] - brown[i]);
      });
  // #endregion Bear
  expect(old.numProp()).toBe(3);
  expect(old.numTri()).toBe(bear.numTri());
});

test('Tools', () => {
  const box = (x, y, z, at) => Manifold.cube([x, y, z], true).translate(at);
  const drill = (r, at, turn = [0, 0, 0]) =>
      Manifold.cylinder(44, r, r, 16, true).rotate(turn).translate(at);
  const block = box(64, 36, 30, [0, 0, 15]);
  const triangleArea = (mesh, tri) => {
    const [a, b, c] = [...mesh.verts(tri)].map((v) => [...mesh.position(v)]);
    return hypot(...cross(add(b, a, -1), add(c, a, -1))) / 2;
  };
  // #region Tools
  const tools = {
    saw: box(50, 40, 26, [13, 0, 23]),
    mill: Manifold.union([
      box(18, 14, 44, [14, 0, 20]), drill(7, [5, 0, 20]), drill(7, [23, 0, 20])
    ]),
    drill: Manifold.union([
      drill(3, [-3, 12, 0]), drill(3, [-3, -12, 0]),
      drill(6, [-22, 0, 20], [0, 90, 0])
    ])
  };
  // asOriginal() gives each tool a number of its own, and the block as well.
  let part = block.asOriginal();
  const names = {[part.originalID()]: 'block'};
  for (const name in tools) {
    const tool = tools[name].asOriginal();
    names[tool.originalID()] = name;
    part = part.subtract(tool);
  }

  // The triangles of the result are sorted by these numbers.
  const mesh = part.getMesh(), area = {};
  for (let run = 0; run < mesh.numRun; ++run) {
    const name = names[mesh.runOriginalID[run]];
    for (let i = mesh.runIndex[run]; i < mesh.runIndex[run + 1]; i += 3) {
      area[name] = (area[name] ?? 0) + triangleArea(mesh, i / 3);
    }
  }
  console.log(area);
  // #endregion Tools
  expect(Object.keys(area).sort()).toEqual(['block', 'drill', 'mill', 'saw']);
  const total = Object.values(area).reduce((sum, x) => sum + x, 0);
  expect(total / part.surfaceArea()).toBeCloseTo(1);
});

// -------------------------------------------------------------- Measurement

test('Bottle', () => {
  const amount = 450;
  // #region Bottle
  // The space inside of the bottle, in cm
  const outline = [];
  for (let i = 0; i <= 60; ++i) {
    const z = 18 * i / 60;
    const r = 2.1 + 2.4 * Math.exp(-(((z - 3.6) / 2.9) ** 2)) +
        1.5 * Math.exp(-(((z - 10.6) / 1.9) ** 2));
    outline.push([r, z]);
  }
  const inside = Manifold.revolve([[[0, 0], ...outline, [0, 18]]], 96);

  // How high it stands: 1 ml is 1 cubic centimeter. Try heights until it fits.
  const below = (height) => inside.trimByPlane([0, 0, -1], -height);
  function level(ml) {
    let low = 0, high = 18;
    for (let i = 0; i < 25; ++i) {
      const middle = (low + high) / 2;
      if (below(middle).volume() < ml)
        low = middle;
      else
        high = middle;
    }
    return low;
  }

  const marks = [];
  for (let ml = 100; ml < inside.volume(); ml += 100) marks.push(level(ml));
  const water = below(level(amount));
  // #endregion Bottle
  expect(water.volume()).toBeCloseTo(amount);
  expect(marks.length).toBe(Math.floor(inside.volume() / 100));
});

test('Plane', () => {
  const plane = Manifold.cube([30, 20, 4], true).rotate([0, 0, 25]);
  // #region Plane
  // Turns the plane in steps of one degree, and keeps the smallest box.
  let best;
  for (let angle = 0; angle < 180; ++angle) {
    const {min, max} = plane.rotate([0, 0, angle]).boundingBox();
    const size = max.map((x, i) => x - min[i]);
    const space = size[0] * size[1] * size[2];
    if (!best || space < best.space) best = {angle, min, max, size, space};
  }
  console.log(best.angle, 'degrees, box', best.size, 'space', best.space);

  // How much there is to paint
  console.log('surface', plane.surfaceArea());
  // #endregion Plane
  expect(best.angle % 90).toBe(65);
  expect(best.space).toBeCloseTo(30 * 20 * 4);
});

test('Mobile', () => {
  const thickness = 1.6;
  const bow = (span) => Manifold.cube([span, 1, 1], true);
  const height = () => 0;
  const [whale, heart, fish, comet] =
      [20, 9, 6, 4].map((r) => CrossSection.circle(r, 32));
  // #region Mobile
  // A flat plate. Its string goes to its centroid.
  function plate(shape) {
    const solid = shape.offset(-0.6).offset(0.6).extrude(thickness);
    const [x, y] = solid.centroid();
    return {solid: solid.translate([-x, -y, -8]), weight: solid.volume()};
  }

  // An arm with something at each end. Where does its string have to be?
  function arm(span, rise, left, right, drop) {
    const solid = bow(span, rise);  // a thin arc
    const weight = solid.volume() + left.weight + right.weight;
    const x = span / 2 * (right.weight - left.weight) / weight;
    const top = height(span, rise, x);
    return {
      solid: solid.translate([-x, 0, -top]),
      weight,
      parts: [
        {...left, at: [-span / 2 - x, 0, -top - drop[0]], drop: drop[0]},
        {...right, at: [span / 2 - x, 0, -top - drop[1]], drop: drop[1]}
      ]
    };
  }

  // whale, heart, fish and comet are flat shapes.
  const small = arm(38, 6.4, plate(fish), plate(comet), [6, 8]);
  const middle = arm(50, 8, plate(heart), small, [7, 8]);
  const mobile = arm(70, 10, plate(whale), middle, [12, 6]);
  // #endregion Mobile
  //  The arm and what hangs from it are in balance.
  const {solid, parts: [left, right]} = mobile;
  const around = solid.volume() * solid.centroid()[0] +
      left.weight * left.at[0] + right.weight * right.at[0];
  expect(around).toBeCloseTo(0);
});

test('Geneva', () => {
  const angle = 40, slots = 6, distance = 40;
  const reach = distance * sin(PI / slots);
  const crank = Manifold.cylinder(9, 2.4, 2.4, 48).translate([-reach, 0, -4]);
  const slot = CrossSection.square([distance, 5.2]).translate([17.4, -2.6]);
  let flat = CrossSection.circle(34, 128);
  for (let i = 0; i < slots; ++i) flat = flat.subtract(slot.rotate(60 * i));
  const wheel = flat.extrude(5);
  // #region Geneva
  // Where the wheel is for each angle of the crank
  function wheelAngle(degrees) {
    const a = (((degrees + 180) % 360) + 360) % 360 - 180;
    const limit = 90 - 180 / slots;  // the pin is in a slot up to here
    if (Math.abs(a) > limit) return Math.sign(a) * -180 / slots;
    const x = distance - reach * cos(a * PI / 180);
    return atan2(-reach * sin(a * PI / 180), x) * 180 / PI;
  }

  function smallestGap(degrees) {
    const turned = crank.rotate([0, 0, degrees]).translate([distance, 0, 0]);
    return turned.minGap(wheel.rotate([0, 0, wheelAngle(degrees)]), 5);
  }
  const gap = smallestGap(angle);
  // #endregion Geneva
  //  The pin is in a slot that is 0.4 wider.
  expect(gap).toBeCloseTo(0.2);
});

test('Laser', () => {
  const rays = 5, bounces = 4, turn = 0;
  const mirrors = Manifold.cube([128, 80, 10], true)
                      .subtract(Manifold.cube([122, 74, 20], true));
  // #region Laser
  // mirrors is the room with all the solids in it.

  const paths = [];
  for (let i = 0; i < rays; ++i) {
    const angle = (turn + 360 * i / rays) * Math.PI / 180;
    let place = [0, 0, 1], direction = [Math.cos(angle), Math.sin(angle), 0];
    const path = [place];
    for (let k = 0; k < bounces; ++k) {
      const far = place.map((x, j) => x + 300 * direction[j]);
      const [hit] =
          mirrors.rayCast(place, far);  // the first one is the nearest
      if (!hit) break;
      const along = hit.normal.reduce((s, x, j) => s + x * direction[j], 0);
      direction = direction.map((x, j) => x - 2 * along * hit.normal[j]);
      // Start again just in front of the mirror.
      place = hit.position.map((x, j) => x + 1e-4 * hit.normal[j]);
      path.push(place);
    }
    paths.push(path);
  }
  // #endregion Laser
  expect(paths.length).toBe(rays);
  for (const path of paths) {
    expect(path.length).toBe(1 + bounces);
    for (const [x, y] of path) {
      expect(Math.abs(x)).toBeLessThanOrEqual(61);
      expect(Math.abs(y)).toBeLessThanOrEqual(37);
    }
  }
});

test('Fireflies', () => {
  const time = 0, count = 20;
  const shell = Manifold.sphere(20, 64);
  // #region Fireflies
  const flies = [];
  for (let i = 0; i < count; ++i) {
    const a = 2 * PI * (random(i, 1) + (i % 2 ? time : -time));
    const b = PI * (random(i, 2) - 0.5) + 0.3 * sin(2 * PI * time + i);
    const r = 33 + 12 * random(i, 3);
    flies.push([1.25 * r * cos(a) * cos(b), r * sin(a) * cos(b), r * sin(b)]);
  }

  // For each fly the nearest place on the shell, and how far away it is
  const hits = shell.nearestPoint(flies);
  const threads = hits.map(({position}, i) => Manifold.hull([
    flies[i], position
  ].map((p) => Manifold.sphere(0.12, 6).translate(p))));
  // #endregion Fireflies
  expect(threads.length).toBe(count);
  hits.forEach(({distance}, i) => {
    expect(distance).toBeCloseTo(hypot(...flies[i]) - 20, 0);
  });
});

test('Blocks', () => {
  const size = 2.5;
  const cat = Manifold.sphere(12, 32);
  // #region Blocks
  // The middle of each block that could be needed
  const {min, max} = cat.boundingBox();
  const places = [];
  for (let z = min[2] + size / 2; z < max[2]; z += size) {
    for (let y = size / 2 - 25; y < 25; y += size) {
      for (let x = size / 2 - 35; x < 30; x += size) places.push([x, y, z]);
    }
  }

  // How often the surface goes around each place: 1 is inside, and 0 is
  // outside.
  const times = cat.windingNumber(places);
  const block = Manifold.cube([size, size, size], true);
  const blocks =
      places.filter((_, i) => times[i] > 0).map((p) => block.translate(p));
  // #endregion Blocks
  expect(volume(blocks) / cat.volume()).toBeCloseTo(1, 1);
});

test('Holes', () => {
  const [bowl, cup, glasses, pretzel, button, frame] =
      [0, 1, 2, 3, 4, 5].map((count) => {
        const drills = Array.from(
            {length: count},
            (_, i) => Manifold.cylinder(9, 2).translate([10 * i, 0, -2]));
        const bar = Manifold.cube([60, 8, 5]).translate([-5, -4, 0]);
        return bar.subtract(Manifold.union(drills));
      });
  // #region Holes
  const things = [bowl, cup, glasses, pretzel, button, frame];
  const holes = things.map((thing) => thing.genus());
  console.log(holes);
  // #endregion Holes
  expect(holes).toEqual([0, 1, 2, 3, 4, 5]);
});

// ---------------------------------------------------------------- 2D shapes

test('Owl', () => {
  // #region Owl
  const circle = (radius, x, y) =>
      CrossSection.circle(radius).translate([x, y]);
  const square = (width, height, x, y) =>
      CrossSection.square([width, height], true).translate([x, y]);
  // Any other outline: its corners, counterclockwise
  const outline = (...corners) => new CrossSection([corners]);

  const circles = [
    circle(9.5, -9, 9), circle(9.5, 9, 9), circle(3.6, -7.6, 8.4),
    circle(3.6, 7.6, 8.4), circle(3.4, -7, -8), circle(3.4, 0, -8),
    circle(3.4, 7, -8), circle(3.4, -3.5, -14), circle(3.4, 3.5, -14)
  ];
  const squares = [
    square(37, 46, 0, -2), square(80, 5, 0, -29), square(7, 5, -9, -26),
    square(7, 5, 9, -26)
  ];
  const outlines = [
    outline([-3.6, 5], [0, -4], [3.6, 5]),
    outline([-18.5, 21], [-7, 21], [-20, 32]),
    outline([7, 21], [18.5, 21], [20, 32]),
    outline([-18.5, 8], [-29, -8], [-25, -23], [-18.5, -17]),
    outline([18.5, -17], [25, -23], [29, -8], [18.5, 8]),
    outline([26, -26.5], [38, -23], [42, -14], [32, -16]),
    outline([-38, -31.5], [-46, -36], [-49, -46], [-39, -42])
  ];
  // #endregion Owl
  expect(circles[0].area()).toBeCloseTo(PI * 9.5 ** 2, -1);
  expect(squares[0].area()).toBeCloseTo(37 * 46);
  expect(outlines[0].area()).toBeCloseTo(7.2 * 9 / 2);
});

test('Rules', () => {
  const swing = 8, steps = 480;
  // #region Rules
  // The line goes around the middle three times, and in and out seven times.
  const line = [];
  for (let i = 0; i < steps; ++i) {
    const a = 6 * Math.PI * i / steps;
    const r = 17 + swing * Math.cos(7 * a / 3);
    line.push([r * Math.cos(a), r * Math.sin(a)]);
  }
  // Inside is where it is around an odd number of times.
  const odd = CrossSection.evenOdd([line]);
  // Inside is wherever it is around at all. new CrossSection() does the same
  // for a line that goes around counterclockwise.
  const all = CrossSection.nonZero([line]);
  // #endregion Rules
  expect(odd.area()).toBeLessThan(all.area());
  expect(all.numContour()).toBe(1);
  expect(odd.numContour()).toBeGreaterThan(7);
});

test('Cookies', () => {
  const place = [7, 3], turn = 10;
  const flower = CrossSection.circle(18, 64);
  const points = starPoints(5, 19, 8);
  // #region Cookies
  const star = new CrossSection([points]).rotate(turn).translate(place);

  const joined = flower.add(star);
  const without = flower.subtract(star);
  const shared = flower.intersect(star);
  // #endregion Cookies
  expect(joined.area() + shared.area())
      .toBeCloseTo(flower.area() + star.area());
  expect(without.area() + shared.area()).toBeCloseTo(flower.area());
});

test('FlatDuck', () => {
  const much = 1;
  const duck = CrossSection.circle(10, 48)
                   .scale([1.4, 0.8])
                   .add(CrossSection.circle(6, 48).translate([10, 8]));
  // #region FlatDuck
  const moved = duck.translate([12 * much, 6 * much]);
  const turned = duck.rotate(360 * much);
  const larger = duck.scale([1 - 0.45 * much, 1 + 0.4 * much]);
  const mirrored = duck.mirror([1, 0]);

  // Any matrix, column by column. This one makes everything lean over.
  const leaning = duck.transform([1, 0, 0, 0.8 * much, 1, 0, 0, 0, 1]);
  // Any function, for each point of the outline
  const wavy = duck.warp((p) => {
    p[1] += 3.4 * much * Math.sin(p[0] / 3.4);
  });
  // #endregion FlatDuck
  for (const other of [moved, turned, mirrored, leaning]) {
    expect(other.area()).toBeCloseTo(duck.area());
  }
  expect(larger.area()).toBeCloseTo(0.55 * 1.4 * duck.area());
  expect(wavy.area() / duck.area()).toBeCloseTo(1, 1);
});

test('Snow', () => {
  const age = 1, branches = [[13, 0.5], [22, 0.62]];
  // #region Snow
  // A bar with a pointed end
  function bar(length, width) {
    return CrossSection.hull([
      CrossSection.circle(width / 2, 6),
      CrossSection.circle(width / 2, 6).translate([length, 0])
    ]);
  }

  const reach = 6 + 46 * age;  // of the six arms
  const arm = [bar(reach, 3.4)];
  for (const [place, speed] of branches) {
    const length = (reach - place) * speed;  // a branch grows from its place on
    if (length <= 0.2) continue;
    for (const side of [-60, 60]) {
      arm.push(bar(length, 2.4).rotate(side).translate([place, 0]));
    }
  }
  const parts = [CrossSection.circle(5 + 7 * age, 6)];
  for (let i = 0; i < 6; ++i) {
    parts.push(CrossSection.union(arm).rotate(60 * i));
  }
  // Out and back in: this rounds the corners between the bars.
  const crystal = CrossSection.union(parts).offset(0.8).offset(-0.8);
  const ridge = crystal.offset(-0.75);
  const solid = crystal.extrude(2).add(ridge.extrude(3.2));
  // #endregion Snow
  //  The gaps between the branches are the same six times.
  expect(crystal.numContour() % 6).toBe(1);
  expect(crystal.centroid()[0]).toBeCloseTo(0);
  expect(solid.status()).toBe('NoError');
});

test('Terraces', () => {
  const step = 1.6, layers = 4;
  const star = new CrossSection([starPoints(5, 24, 13)]);
  // #region Terraces
  function terraces(joinType) {
    const stack = [];
    for (let i = 0; i < layers; ++i) {
      // In the picture, 'step' goes from inward to outward and back.
      const outline = star.offset(-step * i, joinType);
      stack.push(outline.extrude(2).translate([0, 0, 2 * i]));
    }
    return Manifold.union(stack);
  }
  const types = ['Round', 'Miter', 'Bevel', 'Square'].map(terraces);
  // #endregion Terraces
  for (const solid of types) {
    expectSolid(solid);
    expect(solid.boundingBox().max[2]).toBeCloseTo(2 * layers);
  }
});

test('Triangles', () => {
  const outline = [[0, 0], [20, 0], [25, 10], [20, 20], [0, 20]];
  const eye = [[8, 8], [8, 12], [12, 12], [12, 8]];
  // #region Triangles
  // The outline goes around counterclockwise, and holes go the other way.
  const triangles = triangulate([outline, eye]);

  const verts = [...outline, ...eye];
  const tiles = triangles.map((triangle) => {
    const corners = triangle.map((i) => verts[i]);
    return new CrossSection([corners]).offset(-0.25).extrude(2);
  });
  // #endregion Triangles
  //  One more for each corner, and two more for the hole
  expect(triangles.length).toBe(verts.length);
  expect(tiles.length).toBe(verts.length);
  expectSolid(tiles[0]);
});

test('Islands', () => {
  const sea = 2;
  const land = Manifold.sphere(10, 32).add(
      Manifold.sphere(15, 32).translate([20, 0, -10]));
  // #region Islands
  // The outline of the land at the height of the sea, as one CrossSection
  const coast = land.slice(sea);

  // Each island for itself, without the smallest rocks
  const islands = coast.decompose().filter((island) => island.area() > 2);
  console.log(islands.length, 'islands');
  // #endregion Islands
  expect(islands.length).toBe(2);
});

test('Coast', () => {
  const tolerance = 0.5;
  const coast = Array.from({length: 500}, (_, i) => {
    const a = 2 * PI * i / 500, r = 30 + 0.4 * random(i);
    return [r * cos(a), r * sin(a)];
  });
  // #region Coast
  const island = new CrossSection([coast]);
  const simple = island.simplify(tolerance);
  console.log(island.numVert(), 'points became', simple.numVert());
  // #endregion Coast
  expect(simple.numVert()).toBeLessThan(0.3 * island.numVert());
  expect(simple.area() / island.area()).toBeCloseTo(1, 1);
});

test('Key', () => {
  const angle = 30;
  const key = CrossSection.circle(11, 32).translate([-16, 0]).add(
      CrossSection.square([36, 6]).translate([-8, -3]));
  // #region Key
  const shape = key.rotate(angle);

  const area = shape.area();
  const [x, y] = shape.centroid();    // where it is in balance
  const {min, max} = shape.bounds();  // the smallest upright box around it

  // How often the outline goes around each of these points: 0 is outside.
  const grid = [];
  for (let a = -32; a <= 32; a += 4) {
    for (let b = -32; b <= 32; b += 4) grid.push([a, b]);
  }
  const times = shape.windingNumber(grid);
  const inside = grid.filter((_, i) => times[i] !== 0);
  // #endregion Key
  expect(area).toBeLessThan((max[0] - min[0]) * (max[1] - min[1]));
  expect(x).toBeGreaterThan(min[0]);
  expect(y).toBeLessThan(max[1]);
  expect(16 * inside.length / area).toBeCloseTo(1, 0);
});
