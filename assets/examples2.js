const e=`const outerRadius = 20;
const beadRadius = 2;
const height = 40;
const twist = 90;

import {CrossSection, Manifold} from 'manifold-cad/manifoldCAD';
const {revolve, sphere, union, extrude} = Manifold;
const {circle} = CrossSection;
const quality = {
  minEdgeLength: 0.1
};

// 200 segments per full circle gives 50 over the 90-degree sweep.
const bead1 =
    revolve(circle(beadRadius, quality).translate([outerRadius, 0]), 200, 90)
        .add(sphere(beadRadius, quality).translate([outerRadius, 0, 0]))
        .translate([0, -outerRadius, 0]);

const beads = [];
for (let i = 0; i < 3; i++) {
  beads.push(bead1.rotate(0, 0, 120 * i));
}
const bead = union(beads);

const auger = extrude(bead.slice(0), height, 50, twist);

const result = auger.add(bead)
                   .add(bead.translate(0, 0, height).rotate(0, 0, twist))
                   .translate([0, 0, beadRadius]);
export default result;`,t=`// Demonstrate using a library.
// This example recreates the Gear Bearing by Emmett Lalish:
// https://www.thingiverse.com/thing:53451

import {getGLTFNodes, GLTFNode, Manifold} from 'manifold-cad/manifoldCAD';

import {spurGear} from './involute-gear-library';

const {round, min, cos, tan, sqrt, PI} = Math;

// Customizable parameters
const diameter = 51.7;   // mm
const thickness = 15;    // mm
const clearance = 0.15;  // mm
const planets = 5;
const planetTeeth = 7;
const sunTeeth = 9;      // approximate
const pressureDeg = 45;  // degrees
const depthRatio = 0.5;
const holeWidth = 6.7;  // mm
const quality = {
  minAngle: 2,
  minEdgeLength: 0.5
};

// Calculations
const m = round(planets);
const np = round(planetTeeth);
const k1 = round(2 / m * (sunTeeth + np));
const k = k1 * m % 2 != 0 ? k1 + 1 : k1;
const ns = k * m / 2 - np;
const nr = ns + 2 * np;
const pitchD = 0.9 * diameter /
    (1 +
     min(PI / (2 * nr * tan(pressureDeg * PI / 180)), PI * depthRatio / nr));
const circularPitch = pitchD * PI / nr;
const twist = circularPitch * 2 / thickness;
const holeRadius = holeWidth / sqrt(3);

const gearParams = {
  circularPitch,
  pressureDeg,
  clearance,
  depthRatio,
  twist,
  quality
};

function chevronGear(teeth, clearanceFactor = 1) {
  const params = {...gearParams};
  params.clearance *= clearanceFactor;
  const top = spurGear(teeth, thickness / 2, params);
  return top.add(top.mirror([0, 0, 1]));
}

const sun = chevronGear(ns).mirror([0, 1, 0]).subtract(
    Manifold.cylinder(thickness + 1, holeRadius, holeRadius, 6, true));
const ring =
    Manifold.cylinder(thickness, diameter / 2, diameter / 2, quality, true)
        .subtract(chevronGear(nr, -1));
const planet = chevronGear(np);

const shift = new GLTFNode();
shift.translation = [0, 0, thickness / 2];

const ringNode = new GLTFNode(shift);
ringNode.manifold = ring;
ringNode.material = {
  baseColorFactor: [0.3, 0.3, 0.3]
};

const sunNode = new GLTFNode(shift);
sunNode.manifold = sun;
sunNode.rotation =
    (t) => [0, 0, (np + 1) * 180 / ns + (t * 360) * (ns + np) * 2 / ns]
sunNode.material = {
  baseColorFactor: [0.7, 0.7, 0.7]
};

for (let i = 0; i < planets; ++i) {
  const planetCarrier = new GLTFNode(shift);
  planetCarrier.rotation = (t) => [0, 0, (i / m + t) * 360];

  const planetNode = new GLTFNode(planetCarrier);
  planetNode.manifold = planet;
  planetNode.rotation =
      (t) => [0, 0, i * ns / m * 360 / np - (t * 360) * (1 + (ns + np) / np)];
  planetNode.translation = [pitchD / 2 * (ns + np) / nr, 0, 0];
  planetNode.material = {
    baseColorFactor: [
      0.3 * cos(2 * PI * i / m) + 0.5,
      0.2 * cos(2 * PI * (i / m + 1 / 3)) + 0.5,
      0.8 * cos(2 * PI * (i / m + 2 / 3)) + 0.5
    ]
  };
}

setAnimationDuration(5);  // GLTF animation length in seconds

const bearing = getGLTFNodes();
export default bearing;`,o=`// This example recreates the cover of 'Gödel, Escher, Bach: an Eternal Golden
// Braid' by Douglas Hofstadter.  It demonstrates the use of CrossSections and
// CrossSectionGLTFNodes to incorporate two dimensional drawings in a model.
//
// By definition, anything 2D is not manifold and can't be 3D printed.
// CrossSections will be ignored when exporting to formats like 3MF that require
// manifold objects. When exporting to glTF, CrossSections will be visible, but
// will not have \`EXT_mesh_manifold\` applied.

import {CrossSection, CrossSectionGLTFNode, GLTFNode, Manifold, Polygons, Vec3} from 'manifold-cad/manifoldCAD';
import {pointsOnPath} from 'points-on-path';
import {Font, getGlyphPath, pathToSVG} from 'text-shaper';

// Orbitron Font from https://github.com/theleagueof/orbitron/
const localFontPath = '/fonts/orbitron-black-webfont.ttf';
const remoteFontUrl =
    'https://raw.githubusercontent.com/theleagueof/orbitron/master/webfonts/orbitron-black-webfont.ttf';
const fonturl = typeof location === 'undefined' ?
    remoteFontUrl :
    new URL(localFontPath, location.href).toString();

// Return a function that generates a CrossSection for a given letter.
// Getting the function is asynchronous as it depends on a fetch, but
// the function itself is synchronous.
const characterGenerator =
    async (fonturl: string, height = 100) => {
  const font = await Font.fromURL(fonturl);

  // Helper function to center and scale a CrossSection.
  // This particular demo looks best if characters are square, so ignore aspect
  // ratio.
  const resize = (cs: CrossSection) => {
    const {min, max} = cs.bounds();
    return cs.translate([-(min[0] + max[0]) / 2, -(min[1] + max[1]) / 2])
        .scale([height / (max[0] - min[0]), height / (max[1] - min[1])]);
  };

  return (char: string): CrossSection => {
    const glyphpath = getGlyphPath(font, font.glyphIdForChar(char));
    const svgpath = pathToSVG(glyphpath, {flipY: true, scale: 1});
    const cs = new CrossSection(pointsOnPath(svgpath) as Polygons);
    return resize(cs).mirror([0, 1]);
  }
}

export default async () => {
  const height = 100;
  const offset = height / 2;
  const char = await characterGenerator(fonturl, height);

  const csNodes: Array<CrossSectionGLTFNode> = [];
  const rootNode = new GLTFNode();
  rootNode.name = 'Root';

  // Create a cross section for the left side view.
  // And also, a display node for it.
  const leftNode = new CrossSectionGLTFNode(rootNode);
  leftNode.crossSection = CrossSection.union([
    char('G').translate([0, (height + offset) / 2]),
    char('E').translate([0, -(height + offset) / 2])
  ]);
  leftNode.name = 'Left';
  leftNode.rotation = [90, 0, 90];
  leftNode.translation = [-height - offset, 0, 0];
  leftNode.material = {baseColorFactor: [1, 1, 0], unlit: true};
  csNodes.push(leftNode);

  // And the same for the right.
  const rightNode = new CrossSectionGLTFNode(rootNode);
  rightNode.crossSection = CrossSection.union([
    char('E').translate([0, (height + offset) / 2]),
    char('G').translate([0, -(height + offset) / 2])
  ]);
  rightNode.name = 'Right';
  rightNode.rotation = [90, 0, 0];
  rightNode.translation = [0, height + offset, 0];
  rightNode.material = {baseColorFactor: [0, 1, 1], unlit: true};
  csNodes.push(rightNode);

  // Now the bottom.
  const bottomNode = new CrossSectionGLTFNode(rootNode);
  bottomNode.crossSection = char('B');
  bottomNode.name = 'Bottom';
  bottomNode.rotation = [0, 0, 0];
  bottomNode.translation = [0, 0, -height * 2];
  bottomNode.material = {baseColorFactor: [1, 0, 1], unlit: true};
  csNodes.push(bottomNode);

  // Time for some Constructive Solid Geometry.
  // Extrude each CrossSection and apply the same rotation and translation.
  // Then compute the intersection.
  const extrude = (node: CrossSectionGLTFNode) => {
    let extrusion = node.crossSection!.extrude(4 * height);
    extrusion = extrusion.rotate(node.rotation as Vec3);
    extrusion = extrusion.translate(node.translation as Vec3);
    return extrusion;
  };
  const intersect = ((acc: Manifold, cur: Manifold) => acc.intersect(cur));
  const intersection = csNodes.map(extrude).reduce(intersect);

  // Put the result into a node so it can be oriented
  // in the same context as our CrossSection nodes.
  const intersectionNode = new GLTFNode(rootNode);
  intersectionNode.name = 'Intersection';
  intersectionNode.manifold = intersection;
  intersectionNode.material = {
    metallic: 0,
    baseColorFactor: [0.1, 0.1, 0.1],
    roughness: 0.4
  };

  rootNode.translation = [0, 0, height * 2];
  return [rootNode, csNodes, intersectionNode];
}`,a=`// Recreates Modular Gyroid Puzzle by Emmett Lalish:
// https://www.thingiverse.com/thing:25477. This sample demonstrates the
// use of a Signed Distance Function (SDF) to create smooth, complex
// manifolds.

import {Box, getGLTFNodes, GLTFNode, Manifold} from 'manifold-cad/manifoldCAD';

// number of modules along pyramid edge (use 1 for print orientation)
const m = 4;
// module size
const size = 20;
// SDF resolution
const n = 20;

const pi = 3.14159;

function gyroid(p) {
  const x = p[0] - pi / 4;
  const y = p[1] - pi / 4;
  const z = p[2] - pi / 4;
  return Math.cos(x) * Math.sin(y) + Math.cos(y) * Math.sin(z) +
      Math.cos(z) * Math.sin(x);
}

function gyroidOffset(level) {
  const period = 2 * pi;
  const box = {
    min: [-period, -period, -period],
    max: [period, period, period]
  } as Box;
  return Manifold.levelSet(gyroid, box, period / n, level)
      .scale(size / period)
      .calculateNormals();
};

function rhombicDodecahedron() {
  const box = Manifold.cube([1, 1, 2], true).scale(size * Math.sqrt(2));
  const result = box.rotate([90, 45, 0]).intersect(box.rotate([90, 45, 90]));
  return result.intersect(box.rotate([0, 0, 45])).calculateNormals();
}

const gyroidModule = rhombicDodecahedron()
                         .intersect(gyroidOffset(-0.4))
                         .subtract(gyroidOffset(0.4));

const root = new GLTFNode();
root.translation = [-1.5 * size, -1.5 * size, 3 * size];

if (m > 1) {
  for (let i = 0; i < m; ++i) {
    for (let j = i; j < m; ++j) {
      for (let k = j; k < m; ++k) {
        const node = new GLTFNode(root);
        node.manifold = gyroidModule;
        node.translation = [(k + i - j) * size, (k - i) * size, (-j) * size];
        node.material = {
          baseColorFactor: [(k + i - j + 1) / m, (k - i + 1) / m, (j + 1) / m],
          attributes: ['NORMAL']  // Render with smooth normals shading.
        };
      }
    }
  }
}

// Get a list of GLTF nodes that have been created in this model.  This
// function only works at the top level; in a library it will always return
// an empty array, and nodes created in libraries will not be included in
// the result. This is intentional; libraries must not create geometry as
// a side effect.
const nodes = getGLTFNodes();
export default nodes;
`,s=`// Smooth, complex manifolds can be created using the warp() function.
// This example recreates the Exploitable Heart by Emmett Lalish:
// https://www.thingiverse.com/thing:6190
// It also demonstrates the use of setMorphStart to animate a warping function.

import {GLTFNode, Manifold, setMorphStart} from 'manifold-cad/manifoldCAD';


const func = (v) => {
  const x2 = v[0] * v[0];
  const y2 = v[1] * v[1];
  const z = v[2];
  const z2 = z * z;
  const a = x2 + 9 / 4 * y2 + z2;
  const b = z * z2 * (x2 + 9 / 80 * y2);
  const a2 = a * a;
  const a3 = a * a2;

  const step = (r) => {
    const r2 = r * r;
    const r4 = r2 * r2;
    // Taubin's function: https://mathworld.wolfram.com/HeartSurface.html
    const f = a3 * r4 * r2 - b * r4 * r - 3 * a2 * r4 + 3 * a * r2 - 1;
    // Derivative
    const df = 6 * a3 * r4 * r - 5 * b * r4 - 12 * a2 * r2 * r + 6 * a * r;
    return f / df;
  };
  // Newton's method for root finding
  let r = 1.5;
  let dr = 1;
  while (Math.abs(dr) > 0.0001) {
    dr = step(r);
    r -= dr;
  }
  // Update radius
  v[0] *= r;
  v[1] *= r;
  v[2] *= r;
};

const ball = Manifold.sphere(1, 200);

const heart = ball.warp(func);
const box = heart.boundingBox();
const scale = 100 / (box.max[0] - box.min[0]);

setMorphStart(ball, func);
const node = new GLTFNode();
node.manifold = ball;
node.scale = [scale, scale, scale];
node.translation = [0, 0, scale];

setAnimationDuration(5);  // seconds
setAnimationMode('ping-pong');

export default node;`,r=`// This example shows how to import a 3d model and
// manipulate it within manifoldCAD.
//
// There are two functions that import models with different purposes.
// \`importModel()\` will import a model for visualization purposes.
//
// \`importManifold()\`, as shown here, will make a best-effort at converting
// the source model into a fully manifold object that can be manipulated
// or combined like any other manifoldCAD object.

import {importManifold, Manifold} from 'manifold-cad/manifoldCAD';
const {union} = Manifold;

const csg = async () => {
  // glTF (.glb or .gltf) models have a defined scale of 1 unit to 1 metre.  On
  // the other hand, manifoldCAD has a defined scale of 1 unit to 1 millimetre.
  // These models are 100m and 120m wide, respectively.  Smaller than you'd
  // expect for a moon, but larger than you'd expect for a model.
  const metres = 1000;

  // Models can be imported by URL on manifoldCAD.org, or by path with the CLI.
  // \`new URL(relativeURL, import.meta.url)\` is a way of resolving relative
  // paths that works inside manifoldCAD.  It also works in node.js (after v21)
  // and most modern browsers, albeit with slightly different results.
  //
  // On disk, \`import.meta.url\` is the absolute url of the file containing the
  // reference.  For example, \`new URL('./model.glb', import.meta.url)\` will
  // resolve to a file named \`model.glb\` in the same directory as the file
  // asking for it.
  //
  // In a browser as there is no filesystem.  By default, \`import.meta.url\`
  // will be set to the tab URL.  On manifoldCAD.org, this means that relative
  // URLs are resolved using \`https://manifoldcad.org/\` as the base URL.
  const moon =
      await importManifold(new URL('./models/moon.glb', import.meta.url));
  const space =
      await importManifold(new URL('./models/space.glb', import.meta.url));

  // Demonstrate basic CSG operations.
  const geometry = [
    space.add(moon),
    space.subtract(moon),
    space.intersect(moon),
  ];

  // Space out the results.
  const arranged = geometry.reduce((acc: Manifold, cur: Manifold) => {
    // Place accumulated product to the left (x-), with the right side at x=0.
    // The left side of the current object will be on the right, after a gap.
    //
    // The end result will not be centred in model space.  That's fine as
    // the model viewer will centre it for display.
    const {max: [rightside]} = acc.boundingBox();
    const {min: [leftside]} = cur.boundingBox();

    return union([
      acc.translate([-rightside, 0, 0]),
      cur.translate([-leftside + 20 * metres, 0, 0])
    ]);
  });

  return arranged.translate([0, 0, 50 * metres]);
};

// If the default export is a function, manifoldCAD will execute it,
// expecting a Manifold object, GLTFNode, or an array containing the same.
export default csg;
`,i=`// This example shows \`importModel()\`, which imports a model for display only.
// Unlike \`importManifold()\`, the result cannot be used in CSG operations.

import {importModel, Manifold} from 'manifold-cad/manifoldCAD';

const csg = async () => {
  // \`new URL(..., import.meta.url)\` resolves this file relative to the script.
  const moon = await importModel(new URL('./models/moon.glb', import.meta.url));

  // Imported models can still be transformed.
  moon.translation = [0, 0, 50_000];

  // Return display-only and CSG geometry together.
  const platform = Manifold.cylinder(5_000, 60_000);

  return [moon, platform];
};

// If the default export is a function, manifoldCAD will execute it,
// expecting a Manifold object, GLTFNode, or an array containing the same.
export default csg;
`,c=`// Write code in JavaScript or TypeScript and this editor will show the
// API docs. Type e.g. "box." to see the Manifold API. Type
// "CrossSection." or "Manifold." to list the 2D and 3D constructors,
// respectively. Use console.log() to print output (lower-right).
// This editor defines Z as up and units of mm.

import {Manifold} from 'manifold-cad/manifoldCAD';
const {cube, sphere} = Manifold;

const box = cube([100, 100, 100], true);
const ball = sphere(60, 100);

// You must export your model as default.  It can be a Manifold object,
// a GLTFNode, an array of Manifold or GLTFNode objects, or even a function
// that returns one of those options.
// See Menger Sponge, Gyroid Module and Involute Gear Library examples.
const result = box.subtract(ball).translate([0, 0, 50]);
export default result;

// For visual debug, wrap any shape with show() and it and all of its
// copies will be shown in transparent red, akin to # in OpenSCAD. Or try
// only() to ghost out everything else, akin to * in OpenSCAD.

// All changes are automatically saved and restored between sessions.
// This PWA is purely local - there is no server communication.
// This means it will work equally well offline once loaded.
// Consider installing it (icon in the search bar) for easy access.

// See the script drop-down above ("Intro") for usage examples.

// Use GLTFNode for disjoint manifolds (rather than union() or add()),
// as this will keep them better organized in the GLB. This will also
// allow you to specify animation, material properties, and even vertex
// colors via setProperties().
// See Tetrahedron Puzzle example.
`,l=`// Demonstrate how to build a library for manifoldCAD
//
// This example is based on the involute gear modules from the Gear Bearing by
// Emmett Lalish: https://www.thingiverse.com/thing:53451

import {CircularQuality, CrossSection, segmentsFor, Vec2} from 'manifold-cad/manifoldCAD';

const {sin, cos, tan, atan2, sqrt, pow, max, PI} = Math;

/**
 * Create a 3D spur or helical gear.
 * @param {number} teeth - number of teeth
 * @param {number} height - height/thickness of the gear
 * @param {object} params - gear parameters: should match for meshing gears
 * @param {number} params.circularPitch - tooth spacing - default 10mm
 * @param {number} params.pressureDeg - contact angle - default 20 degrees
 * @param {number} params.depthRatio - tooth length / tooth spacing - default
 *     0.75
 * @param {number} params.clearance - gap between meshing teeth - default 0mm
 * @param {CircularQuality} params.quality - quality for the default n -
 *     default {}
 * @param {number} params.n - number of points per curve - default is
 * calculated from the quality according to the circularPitch
 * @param {number} params.twist - helical pitch twist / height - default 0
 * @returns {Manifold} - the spur gear manifold
 */
export function spurGear(teeth: number, height: number, {
  circularPitch = 10,
  pressureDeg = 20,
  depthRatio = 0.75,
  clearance = 0,
  quality = {} as CircularQuality,
  n = segmentsFor(circularPitch / 6, quality),
  twist = 0
} = {}) {
  const nDiv = n * twist * height / circularPitch;
  const twistDeg = twist * height * 360 / (teeth * circularPitch);
  return gear2D(teeth, {circularPitch, pressureDeg, depthRatio, clearance, n})
      .extrude(height, nDiv, twistDeg);
}

/* Create a 2D CrossSection of an involute gear.
 * @param {number} teeth - number of teeth
 * @param {object} params - gear parameters: should match for meshing gears
 * @param {number} params.circularPitch - tooth spacing (mm)
 * @param {number} params.pressureDeg - contact angle
 * @param {number} params.depthRatio - tooth length / tooth spacing
 * @param {number} params.clearance - gap between meshing teeth
 * @param {CircularQuality} params.quality - quality for the default n
 * @param {number} params.n - number of points per curve
 * @returns {CrossSection} - the spur gear cross section
 */
export function gear2D(teeth: number, {
  circularPitch = 10,
  pressureDeg = 20,
  depthRatio = 0.75,
  clearance = 0,
  quality = {} as CircularQuality,
  n = segmentsFor(circularPitch / 6, quality),
} = {}) {
  const pressureRad = pressureDeg * PI / 180;
  const pitchRadius = teeth * circularPitch / (2 * PI);
  const baseRadius = pitchRadius * cos(pressureRad);
  const depth = circularPitch / (2 * tan(pressureRad));
  const outerRadius = clearance < 0 ? pitchRadius + depth / 2 - clearance :
                                      pitchRadius + depth / 2;
  const rootRadius1 = pitchRadius - depth / 2 - clearance / 2;
  const rootRadius =
      (clearance < 0 && rootRadius1 < baseRadius) ? baseRadius : rootRadius1;

  const backlashDeg = clearance / (pitchRadius * cos(pressureRad)) * 180 / PI;
  const halfThickDeg = 90 / teeth - backlashDeg / 2;

  if (halfThickDeg <= 0) {
    throw new Error('Clearance is too large for the circular pitch.');
  }

  const pitchPoint =
      involute(baseRadius, involuteIntersectRad(baseRadius, pitchRadius));
  const pitchDeg = atan2(pitchPoint[1], pitchPoint[0]) * 180 / PI;
  const minRadius = max(baseRadius, rootRadius);

  const startRad = max(involuteIntersectRad(baseRadius, minRadius) - n, 0);
  const stopRad = involuteIntersectRad(baseRadius, outerRadius);
  const step = (stopRad - startRad) / n;

  const p = [[0, 0] as Vec2];
  for (let i = 0; i <= n; ++i) {
    p.push(involute(baseRadius, i * step + startRad));
  }

  const halftooth = new CrossSection(p)
                        .rotate(-pitchDeg - halfThickDeg)
                        .subtract(CrossSection.square(2 * outerRadius));
  const tooth = halftooth.add(halftooth.mirror([0, 1]));

  let gear =
      CrossSection
          .circle(
              max(rootRadius,
                  pitchRadius - depthRatio * circularPitch / 2 - clearance / 2),
              teeth * 2)
          .rotate(90 / teeth);
  for (let i = 0; i < teeth; ++i) {
    gear = gear.add(tooth.rotate(i * 360 / teeth));
  }
  return gear.intersect(
      CrossSection
          .circle(
              pitchRadius + depthRatio * circularPitch / 2 - clearance / 2,
              teeth * 3)
          .rotate(90 / teeth));
}

// Calculate the involute angle at a given radius larger than the base radius.
function involuteIntersectRad(baseRadius, radius) {
  return sqrt(pow(radius / baseRadius, 2) - 1);
}

// Calculate the involute position for a given base radius and involute angle.
function involute(baseRadius, involuteRad): Vec2 {
  return [
    baseRadius * (cos(involuteRad) + involuteRad * sin(involuteRad)),
    baseRadius * (sin(involuteRad) - involuteRad * cos(involuteRad))
  ]
}

// ManifoldCAD will attempt to render to the default export of a model.
// This can be a Manifold object or a function that returns a Manifold object.
// It will not run when importing this file, unless explicitly called.
export default () => {
  return spurGear(15, 5, {circularPitch: 5});
};
`,d=`// This example demonstrates how symbolic perturbation correctly creates
// holes even though the subtracted objects are exactly coplanar.

import {GLTFNode, Manifold} from 'manifold-cad/manifoldCAD';

function fractal(holes, hole, w, position, depth, maxDepth) {
  w /= 3;
  holes.push(
      hole.scale([w, w, 1.0]).translate([position[0], position[1], 0.0]));
  if (depth == maxDepth) return;
  const offsets = [
    [-w, -w], [-w, 0.0], [-w, w], [0.0, w], [w, w], [w, 0.0], [w, -w], [0.0, -w]
  ];
  for (let offset of offsets) {
    offset[0] += position[0];
    offset[1] += position[1];
    fractal(holes, hole, w, offset, depth + 1, maxDepth);
  }
}

function mengerSponge(n) {
  let result = Manifold.cube([1, 1, 1], true);
  const holes = [];
  fractal(holes, result, 1.0, [0.0, 0.0], 1, n);

  const hole = Manifold.union(holes);

  result = Manifold.difference([
    result,
    hole,
    hole.rotate([90, 0, 0]),
    hole.rotate([0, 90, 0]),
  ]);
  return result;
}

const posColors = (newProp, pos) => {
  for (let i = 0; i < 3; ++i) {
    newProp[i] = (1 - pos[i]) / 2;
  }
};

const result = mengerSponge(3)
                   .trimByPlane([1, 1, 1], 0)
                   .setProperties(3, posColors)
                   .translate([0, 0, 0.5])
                   .scale(100);

const node = new GLTFNode();
node.manifold = result;
node.material = {
  baseColorFactor: [1, 1, 1],
  attributes: ['COLOR_0']
};
export default node;`,h=`// Demonstrates how at 90-degree intersections, the sphere and cylinder
// facets match up perfectly, for any choice of circular quality.

import {getGLTFNodes, GLTFNode, Manifold} from 'manifold-cad/manifoldCAD';

const {sphere, cylinder, union, cube} = Manifold;

function roundedFrame(edgeLength, radius, quality = {}) {
  const edge = cylinder(edgeLength, radius, -1, quality);
  const corner = sphere(radius, quality);

  const edge1 = union(corner, edge).rotate([-90, 0, 0]).translate([
    -edgeLength / 2, -edgeLength / 2, 0
  ]);

  const edge2 = union(
      union(edge1, edge1.rotate([0, 0, 180])),
      edge.translate([-edgeLength / 2, -edgeLength / 2, 0]));

  const edge4 =
      union(edge2, edge2.rotate([0, 0, 90])).translate([0, 0, -edgeLength / 2]);

  return union(edge4, edge4.rotate([180, 0, 0]));
}

const result = roundedFrame(100, 10, {minAngle: 3, minEdgeLength: 0.5});
// Demonstrate how you can use the .split method to perform
// a subtraction and an intersection at once
const [inside, outside] = result.split(cube(100, true));

const root = new GLTFNode();
root.translation = [0, 0, 60];

const outsideNode = new GLTFNode(root);
outsideNode.manifold = outside;

const insideNode = new GLTFNode(root);
insideNode.manifold = inside;
insideNode.material = {
  baseColorFactor: [0, 1, 1]
};

const nodes = getGLTFNodes();
export default nodes;`,u=`// A smoothed manifold demonstrating manual smoothing by assigning tangents to
// halfedges. Use refine() before export to see the curvature.

import {GLTFNode, Manifold, Mesh} from 'manifold-cad/manifoldCAD';

const height = 10;
const radius = 30;
const offset = 20;
const wiggles = 12;
const lean = 0.3;
const frontalSharpness = 1;
const n = 50;

const lerp = (a, b, t) => a.map((value, i) => value + (b[i] - value) * t);

const positions = [];
const triangles = [];
const halfedgeTangent = [];
positions.push(-offset, 0, height, -offset, 0, -height);

const len = Math.PI * radius / (2 * wiggles);
const topNormal = [-lean, 0, Math.sqrt(1 - lean * lean)];
const delta = Math.PI / wiggles;
const centerTangents = new Array(2 * wiggles);
const edgeTangents = new Array(2 * wiggles);

for (let i = 0; i < 2 * wiggles; ++i) {
  const theta = i * delta;
  const amp = 0.5 * height * (Math.cos(theta) + 1) / 2;
  const v = [
    radius * Math.cos(theta), radius * Math.sin(theta),
    amp * (i % 2 === 0 ? 1 : -1)
  ];

  positions.push(...v);

  const centerTan = [
    (v[0] + offset) / 2,
    v[1] / 2,
    (v[2] - height) / 2,
  ];
  const dot = centerTan[0] * topNormal[0] + centerTan[1] * topNormal[1] +
      centerTan[2] * topNormal[2];
  centerTangents[i] = [
    centerTan[0] - dot * topNormal[0],
    centerTan[1] - dot * topNormal[1],
    centerTan[2] - dot * topNormal[2],
  ];

  edgeTangents[i] = [-len * Math.sin(theta), len * Math.cos(theta), 0];
}

for (let i = 0; i < 2 * wiggles; ++i) {
  const next = i + 1 === 2 * wiggles ? 0 : i + 1;

  const radial = centerTangents[i];
  const nextRadial = centerTangents[next];
  const edge = edgeTangents[i];
  const nextEdge = edgeTangents[next].map(value => -value);
  const sharpness = frontalSharpness * (Math.cos(i * delta) + 1) / 4;
  const up = lerp([0, 0, len], [nextEdge[1], -nextEdge[0], 0], sharpness);
  const down = lerp([0, 0, -len], [-edge[1], edge[0], 0], sharpness);

  triangles.push(0, 2 + i, 2 + next);
  halfedgeTangent.push(
      radial[0], radial[1], radial[2], 1, edge[0], edge[1], edge[2], 1, up[0],
      up[1], up[2], 1);

  triangles.push(1, 2 + next, 2 + i);
  halfedgeTangent.push(
      nextRadial[0], nextRadial[1], -nextRadial[2], 1, nextEdge[0], nextEdge[1],
      nextEdge[2], 1, down[0], down[1], down[2], 1);
}

const triVerts = Uint32Array.from(triangles);
const vertProperties = Float32Array.from(positions);
const scallop = new Mesh({
  numProp: 3,
  triVerts,
  vertProperties,
  halfedgeTangent: Float32Array.from(halfedgeTangent),
});

const colorCurvature = (color, pos, oldProp) => {
  const a = Math.max(0, Math.min(1, oldProp[0] / 3 + 0.5));
  const b = a * a * (3 - 2 * a);
  const red = [1, 0, 0];
  const blue = [0, 0, 1];
  for (let i = 0; i < 3; ++i) {
    color[i] = (1 - b) * blue[i] + b * red[i];
  }
};
const result =
    new Manifold(scallop).refine(n).calculateCurvature(-1, 0).setProperties(
        3, colorCurvature);

const node = new GLTFNode();
node.manifold = result;
node.translation = [0, 0, -result.boundingBox().min[2]];
node.material = {
  baseColorFactor: [1, 1, 1],
  metallic: 0,
  attributes: ['COLOR_0']
};
export default node;`,m=`// Recreates Stretchy Bracelet by Emmett Lalish:
// https://www.thingiverse.com/thing:13505

import {Manifold} from 'manifold-cad/manifoldCAD';

function rotate2D(point, angleRad) {
  const cosA = Math.cos(angleRad);
  const sinA = Math.sin(angleRad);
  return [point[0] * cosA - point[1] * sinA, point[0] * sinA + point[1] * cosA];
}

function base(
    width, radius, decorRadius, twistRadius, nDecor, innerRadius, outerRadius,
    cut, nCut, nDivision) {
  let b = Manifold.cylinder(width, radius + twistRadius / 2);
  const circle = [];
  const dPhiDeg = 180 / nDivision;
  for (let i = 0; i < 2 * nDivision; ++i) {
    circle.push([
      decorRadius * Math.cos(dPhiDeg * i * Math.PI / 180) + twistRadius,
      decorRadius * Math.sin(dPhiDeg * i * Math.PI / 180)
    ]);
  }
  let decor = Manifold.extrude(circle, width, nDivision, 180)
                  .scale([1, 0.5, 1])
                  .translate([0, radius, 0]);
  for (let i = 0; i < nDecor; i++)
    b = b.add(decor.rotate([0, 0, (360.0 / nDecor) * i]));
  const stretch = [];
  const dPhiRad = 2 * Math.PI / nCut;

  const p0 = [outerRadius, 0];
  const p1 = [innerRadius, -cut];
  const p2 = [innerRadius, cut];
  for (let i = 0; i < nCut; ++i) {
    stretch.push(rotate2D(p0, dPhiRad * i));
    stretch.push(rotate2D(p1, dPhiRad * i));
    stretch.push(rotate2D(p2, dPhiRad * i));
    stretch.push(rotate2D(p0, dPhiRad * i));
  }
  const result = Manifold.intersection(Manifold.extrude(stretch, width), b);
  return result;
}

function stretchyBracelet(
    radius = 30, height = 8, width = 15, thickness = 0.4, nDecor = 20,
    nCut = 27, nDivision = 30) {
  const twistRadius = Math.PI * radius / nDecor;
  const decorRadius = twistRadius * 1.5;
  const outerRadius = radius + (decorRadius + twistRadius) * 0.5;
  const innerRadius = outerRadius - height;
  const cut = 0.5 * (Math.PI * 2 * innerRadius / nCut - thickness);
  const adjThickness = 0.5 * thickness * height / cut;

  return Manifold.difference(
      base(
          width, radius, decorRadius, twistRadius, nDecor,
          innerRadius + thickness, outerRadius + adjThickness,
          cut - adjThickness, nCut, nDivision),
      base(
          width, radius - thickness, decorRadius, twistRadius, nDecor,
          innerRadius, outerRadius + 3 * adjThickness, cut, nCut, nDivision));
}

const result = stretchyBracelet();
export default result;`,p=`// A tetrahedron cut into two identical halves that can screw together as
// a puzzle. This demonstrates how redundant points along a polygon can be
// used to make twisted extrusions smoother. It also showcases animated
// assemblies. Based on the screw puzzle by George Hart:
// https://www.thingiverse.com/thing:186372

import {Manifold, GLTFNode, getGLTFNodes, setMaterial} from 'manifold-cad/manifoldCAD';

const edgeLength = 50;  // Length of each edge of the overall tetrahedron.
const gap = 0.2;  // Spacing between the two halves to allow sliding.
const nDivisions = 50;  // Divisions (both ways) in the screw surface.

const scale = edgeLength / (2 * Math.sqrt(2));

const tet = Manifold.tetrahedron().intersect(
    Manifold.tetrahedron().rotate([0, 0, 90]).scale(2.5));

const box = [];
box.push([2, -2], [2, 2]);
for (let i = 0; i <= nDivisions; ++i) {
  box.push([gap / (2 * scale), 2 - i * 4 / nDivisions]);
}

const cyan = [0, 1, 1];
const magenta = [1, 0, 1];
const fade = (color, pos) => {
  for (let i = 0; i < 3; ++i) {
    const x = pos[2] / 2;
    color[i] = cyan[i] * x + magenta[i] * (1 - x);
  }
};

// setProperties(3, fade) creates three channels of vertex properties
// according to the above fade function. setMaterial assigns these
// channels as colors, and sets the factor to white, since our default is
// yellow.
const screw = setMaterial(
    Manifold.extrude(box, 2, nDivisions, 270).setProperties(3, fade),
    {baseColorFactor: [1, 1, 1], attributes: ['COLOR_0']});

const result =
    tet.intersect(screw.rotate([0, 0, -45]).translate([0, 0, -1]))
        .scale(scale);

// Assigned materials are only applied to a GLTFNode. Note that material
// definitions cascade, applying recursively to all child surfaces, but
// overridden by any materials defined lower down. Animation parameters
// can be set with setAnimationDuration(), setAnimationFPS() and
// setAnimationMode().

const layFlat = new GLTFNode();
layFlat.rotation =
    [45, -(Math.atan(1 / Math.sqrt(2)) * 180 / Math.PI), 120];
layFlat.translation = [0, 0, scale * Math.sqrt(3) / 3];

const fixed = new GLTFNode(layFlat);
fixed.manifold = result;
fixed.rotation = [0, 0, 180];

// For 3MF export, only top-level objects are independently arrangeable.
const layFlat2 = layFlat.clone();

const moving = new GLTFNode(layFlat2);
moving.manifold = result;
// Use functions to create animation, which runs from t=0 to t=1.
moving.translation = (t) => {
  const a = 1 - t;
  const x = a > 0.5 ? scale * 2 * (0.5 - a) : 0;
  return [x, x, -2 * x + scale * 4 * (0.5 - Math.abs(0.5 - a))];
};
moving.rotation = (t) => [0, 0, 270 * 2 * (1 - t)];

setAnimationDuration(10); // seconds
setAnimationMode('ping-pong');

const nodes = getGLTFNodes();
export default nodes;`,f=`// Creates a classic torus knot, defined as a string wrapping periodically
// around the surface of an imaginary donut. If p and q have a common
// factor then you will get multiple separate, interwoven knots. This is
// an example of using the warp() method, thus avoiding any direct
// handling of triangles.

import {CrossSection, Manifold, segmentsFor} from 'manifold-cad/manifoldCAD';

// The number of times the thread passes through the donut hole.
const p = 1;
// The number of times the thread circles the donut.
const q = 3;
// Radius of the interior of the imaginary donut.
const majorRadius = 25;
// Radius of the small cross-section of the imaginary donut.
const minorRadius = 10;
// Radius of the small cross-section of the actual object.
const threadRadius = 3.75;
// Number of linear segments making up the threadRadius circle. Default is
// segmentsFor(threadRadius).
const circularSegments = -1;
// Number of segments along the length of the knot. Default makes roughly
// square facets.
const linearSegments = -1;
// These default values recreate Matlab Knot by Emmett Lalish:
// https://www.thingiverse.com/thing:7080

function gcd(a, b) {
  return b == 0 ? a : gcd(b, a % b);
}

const kLoops = gcd(p, q);
const pk = p / kLoops;
const qk = q / kLoops;
const n = circularSegments > 2 ? circularSegments : segmentsFor(threadRadius);
const m =
    linearSegments > 2 ? linearSegments : n * qk * majorRadius / threadRadius;

const offset = 2
const circle = CrossSection.circle(1, n).translate([offset, 0]);

function rotate2D(point, angleRad) {
  const cosA = Math.cos(angleRad);
  const sinA = Math.sin(angleRad);
  return [point[0] * cosA - point[1] * sinA, point[0] * sinA + point[1] * cosA];
}

const func = (v) => {
  const psi = qk * Math.atan2(v[0], v[1]);
  const theta = psi * pk / qk;
  const x1 = Math.sqrt(v[0] * v[0] + v[1] * v[1]);
  const phi = Math.atan2(x1 - offset, v[2]);
  let p3 = [threadRadius * Math.cos(phi), 0, threadRadius * Math.sin(phi)];
  const r = majorRadius + minorRadius * Math.cos(theta);
  let p2 = rotate2D([p3[1], p3[2]], -Math.atan2(pk * minorRadius, qk * r));
  p3 = [p3[0] + minorRadius, p2[0], p2[1]];
  p2 = rotate2D([p3[0], p3[2]], -theta);
  p3 = [p2[0] + majorRadius, p3[1], p2[1]];
  p2 = rotate2D([p3[0], p3[1]], psi);
  v[0] = p2[0];
  v[1] = p2[1];
  v[2] = p3[2];
};

const result = Manifold.revolve(circle, m).warp(func);
export default result.translate([0, 0, -result.boundingBox().min[2]]);
`,g=`// Generate an organic looking Voronoi pattern.

import {CrossSection} from 'manifold-cad/manifoldCAD';

// When run through manifoldcad.org or the \`manifold-cad\` CLI,
// imported npm packages will automatically be retrieved from
// a content delivery network (Such as jsDelivr or esm.sh) and
// bundled with this script.
// When imported directly into node, there is no bundling step.
// These packages would have to be installed via npm.
import PoissonDiskSampling from 'poisson-disk-sampling';
import {DVMesh} from '@thi.ng/geom-voronoi';

const size = 100;    // Side length
const gap = 1;       // Gap between cells
const round = 3;     // Roundover radius
const thickness = 1; // Thickness of the final object.
const boundary = CrossSection.square([size, size]);

// Generate random but evenly distributed points.
// New points will be no closer than minDistance, but no farther
// than maxDistance from each other.
const sampler = new PoissonDiskSampling({
  shape: [size, size],
  minDistance: 10,
  maxDistance: 20,
});

// Generate points until no more will fit.  Then create a Voronoi graph.
// If each point defines the centre of a bubble, a Voronoi graph is
// what happens when each bubble has expands until it meets a
// neighbouring bubble.
const mesh = new DVMesh(sampler.fill());

// For each cell, create a 2D CrossSection object from the points
// defining that cell.  Shrinking and growing the CrossSection results in gaps
// between cells, and rounded corners.  Finally, clip the results to fit
// our predetermined boundary.
const cells = mesh
  .voronoi()
  .map(points => new CrossSection([points]))
  .map(cell => cell.offset(-gap / 2 - round).offset(+round))
  .map(cs => cs.intersect(boundary));

// We now have a list of rounded cells, but it's easier to have a single
// object.  Union them together, then extrude along the Z axis.
const result = CrossSection
  .union(cells)
  .extrude(thickness);

export default result;`,n=new Map;n.set("Intro",c);n.set("Auger",e);n.set("Tetrahedron Puzzle",p);n.set("Rounded Frame",h);n.set("Heart",s);n.set("Scallop",u);n.set("Torus Knot",f);n.set("Menger Sponge",d);n.set("Stretchy Bracelet",m);n.set("Gyroid Module",a);n.set("Gear Bearing",t);n.set("involute-gear-library",l);n.set("Voronoi",g);n.set("Import Model",i);n.set("Import Manifold",r);n.set("Gödel, Escher, Bach",o);export{n as default};
