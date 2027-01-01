<!--
The examples in the JS docs. typedoc.examples.js adds each region to the
function it is named after. The code comes from manifold-cad/test/docs.test.ts,
so it is run with the tests. The pictures are stills of the videos in the wiki,
which docs/doxygen/play.js puts in their places.
-->

<!-- #region Manifold.cube(size) -->
<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/train.still.webp" width="640" height="333" loading="lazy"
alt="A toy train gets rounder, from 4 to 48 segments">

Everything in this train is one of these four. `segments` is the number of sides
of everything round. If you leave it out, Manifold takes a number that fits the
size.

{@includeCode ../manifold-cad/test/docs.test.ts#Train}

[The full program](https://github.com/elalish/manifold/wiki/Examples-Constructors#cube-cylinder-sphere-tetrahedron)
<!-- #endregion Manifold.cube(size) -->

<!-- #region Manifold.decompose() -->
<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/football.still.webp" width="640" height="358" loading="lazy"
alt="A football opens into 12 black and 20 white parts">

Gives each part that doesn't touch the others as a solid of its own. The seams
of this football go all the way through, so there are 32 parts, and each one can
move away from the middle.

{@includeCode ../manifold-cad/test/docs.test.ts#Football}

[The full program](https://github.com/elalish/manifold/wiki/Examples-Constructors#decompose)
<!-- #endregion Manifold.decompose() -->

<!-- #region Manifold.constructor(mesh) -->
<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/mountain.still.webp" width="640" height="333" loading="lazy"
alt="The heights of a grid grow into a mountain">

Makes a solid from any mesh that is closed. Here the verts are a grid of
heights, with the same grid flat on the ground. If the mesh isn't closed, you
get an error, and `merge` may help.

{@includeCode ../manifold-cad/test/docs.test.ts#Mountain}

[The full program](https://github.com/elalish/manifold/wiki/Examples-Input-and-Output#new-manifold)
<!-- #endregion Manifold.constructor(mesh) -->

<!-- #region Manifold.getMesh() -->
<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/lantern.still.webp" width="640" height="384" loading="lazy"
alt="The edges of a solid become the bars of a lantern">

Gives the verts and triangles of a solid, to draw it, to save it, or to make
something else from it. Here each edge becomes a bar of a lantern.

{@includeCode ../manifold-cad/test/docs.test.ts#Lantern}

[The full program](https://github.com/elalish/manifold/wiki/Examples-Input-and-Output#getmesh)
<!-- #endregion Manifold.getMesh() -->

<!-- #region Mesh.merge(tolerance) -->
<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/bird.still.webp" width="640" height="358" loading="lazy"
alt="Loose triangles fly together and become a bird">

In many files, for example STL, each triangle has its own three verts, so
nothing is connected. `merge` connects the verts that are at the same place.
Only then can it become a solid.

{@includeCode ../manifold-cad/test/docs.test.ts#Bird}

[The full program](https://github.com/elalish/manifold/wiki/Examples-Input-and-Output#merge)
<!-- #endregion Mesh.merge(tolerance) -->

<!-- #region CrossSection.extrude(height) -->
**Straight, tapered or twisted**

<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/vases.still.webp" width="640" height="275" loading="lazy"
alt="The outline of a flower grows into a straight, a tapered and a twisted vase, and into a ring">

Pulls a flat shape up. It can get smaller or turn on its way. The ring on the
right is made with `revolve`.

{@includeCode ../manifold-cad/test/docs.test.ts#Vases}

[The full program](https://github.com/elalish/manifold/wiki/Examples-Polygons#straight-tapered-or-twisted)

**Two halves with opposite twists**

<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/gears.still.webp" width="640" height="333" loading="lazy"
alt="Planet gears roll between a sun gear and a ring">

Each gear is one outline, extruded with a twist, and its mirror image. So the
teeth look like arrows and hold each other. You can print it in one go, and it
turns. The idea is from Emmett Lalish's [gear
bearing](https://www.thingiverse.com/thing:53451).

{@includeCode ../manifold-cad/test/docs.test.ts#Gears}

[The full program](https://github.com/elalish/manifold/wiki/Examples-Polygons#two-halves-with-opposite-twists)
<!-- #endregion CrossSection.extrude(height) -->

<!-- #region CrossSection.revolve(quality) -->
<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/chess.still.webp" width="640" height="320" loading="lazy"
alt="Four chess pieces grow around their axes">

Turns half of an outline around an axis, all the way or only a part of it. Here
`offset` rounds the corners first, and the notch, the crown and the cross are
Booleans.

{@includeCode ../manifold-cad/test/docs.test.ts#Chess}

[The full program](https://github.com/elalish/manifold/wiki/Examples-Polygons#revolve)
<!-- #endregion CrossSection.revolve(quality) -->

<!-- #region CrossSection.sweep(path) -->
Moves a flat shape along a path. Each pose says where the shape is and how it is
turned. For solids, see {@link Manifold.sweep}.

**Along a curve**

<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/coaster.still.webp" width="640" height="333" loading="lazy"
alt="A track grows along its path, and a small train drives on it">

The shape can lean into the curves, like this track of a roller coaster.

{@includeCode ../manifold-cad/test/docs.test.ts#Coaster}

[The full program](https://github.com/elalish/manifold/wiki/Examples-Polygons#along-a-curve)

**In a closed loop**

<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/loops.still.webp" width="640" height="256" loading="lazy"
alt="A picture frame, a band with half a turn, and a star that moves along a knot">

If the last pose is the first one again, the loop closes. A frame with sharp
corners needs only five poses.

{@includeCode ../manifold-cad/test/docs.test.ts#Loops}

[The full program](https://github.com/elalish/manifold/wiki/Examples-Polygons#in-a-closed-loop)
<!-- #endregion CrossSection.sweep(path) -->

<!-- #region Manifold.sweepSections(crossSections) -->
Moves a flat shape along a path, but each pose has its own shape. The points of
the outlines say what becomes what.

**From square to round**

Both outlines have the same number of points at the same angles, and so has each
one in between.

{@includeCode ../manifold-cad/test/docs.test.ts#Duct}

**One part becomes two**

There are two outlines from the start, which share an edge.

{@includeCode ../manifold-cad/test/docs.test.ts#Fork}
<!-- #endregion Manifold.sweepSections(crossSections) -->

<!-- #region Manifold.slice(height) -->
<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/printer.still.webp" width="640" height="333" loading="lazy"
alt="A twisted star is printed layer by layer, next to its current layer">

The flat shape of a solid at a height. This is what a program for 3D printers
does: two offsets of each slice make the walls, and some lines fill the inside.

{@includeCode ../manifold-cad/test/docs.test.ts#Printer}

[The full program](https://github.com/elalish/manifold/wiki/Examples-Polygons#slice)
<!-- #endregion Manifold.slice(height) -->

<!-- #region Manifold.project() -->
<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/peg.still.webp" width="640" height="333" loading="lazy"
alt="The same peg falls through a round, a square and a triangular hole">

The shadow of a solid. The shadows of the same peg from three sides are the
three holes.

{@includeCode ../manifold-cad/test/docs.test.ts#Peg}

[The full program](https://github.com/elalish/manifold/wiki/Examples-Polygons#project)
<!-- #endregion Manifold.project() -->

<!-- #region Manifold.warp(warpFunc) -->
Moves each vert to a new place.

**Bend a flat pattern**

<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/lamp.still.webp" width="640" height="307" loading="lazy"
alt="A flat pattern of holes bends until its ends meet">

The pattern is flat first, where it is easy to draw. Then `warp` bends it into a
tube. It only moves verts, so the surface can only bend where there are some.
That's why the pattern is cut into narrow strips first.

{@includeCode ../manifold-cad/test/docs.test.ts#Lamp}

[The full program](https://github.com/elalish/manifold/wiki/Examples-Functions#bend-a-flat-pattern)

**Lay it along a curve**

<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/rope.still.webp" width="640" height="346" loading="lazy"
alt="Three strands roll along a knot">

Three thin rings, and each vert of them goes to its place on the knot.

{@includeCode ../manifold-cad/test/docs.test.ts#Rope}

[The full program](https://github.com/elalish/manifold/wiki/Examples-Functions#lay-it-along-a-curve)
<!-- #endregion Manifold.warp(warpFunc) -->

<!-- #region Manifold.sweep(path) -->
All the space that a solid needs while it moves. Each pose says where it is and
how it is turned. Take the result away from another solid, and you get the path
of a tool, or a part with just enough room. There is also one for flat shapes,
{@link CrossSection.sweep}.

**What a tool cuts**

<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/rosette.still.webp" width="640" height="384" loading="lazy"
alt="A bit cuts a rosette into a blue plate">

A V-shaped bit follows a closed curve, and goes deeper and higher on its way. So
the lines get wider and thinner.

{@includeCode ../manifold-cad/test/docs.test.ts#Rosette}

[The full program](https://github.com/elalish/manifold/wiki/Examples-Functions#what-a-tool-cuts)

**Room for parts that move**

<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/ring-cube.still.webp" width="640" height="384" loading="lazy"
alt="Four identical pieces with two fingers each leave a cube">

This puzzle only opens if all four pieces move and turn at the same time. The
holes are the sweeps of the other pieces' fingers, a bit larger, so everything
fits by construction. It is by bramcohen, who also printed it. There is also the
[original
program](https://github.com/elalish/manifold/pull/2399#issuecomment-8142602097),
with all details for printing.

{@includeCode ../manifold-cad/test/docs.test.ts#RingCube}

[The full program](https://github.com/elalish/manifold/wiki/Examples-Functions#room-for-parts-that-move)
<!-- #endregion Manifold.sweep(path) -->

<!-- #region Manifold.sweep(numSteps) -->
The function moves each vert, for each point in time. So the solid can also
change its shape.

**A solid that bends on its way**

<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/fish.still.webp" width="640" height="358" loading="lazy"
alt="A fish swims through a block and leaves a tunnel">

The fish bends while it swims, and its tunnel shows it.

{@includeCode ../manifold-cad/test/docs.test.ts#Fish}

[The full program](https://github.com/elalish/manifold/wiki/Examples-Functions#a-solid-that-bends-on-its-way)

**Room for a part that bends**

<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/clip.still.webp" width="640" height="346" loading="lazy"
alt="An arm bends in a housing that has just enough room for it">

The arm bends down and up again when you push it in. The housing gets a hole for
exactly the space that it needs.

{@includeCode ../manifold-cad/test/docs.test.ts#Clip}

[The full program](https://github.com/elalish/manifold/wiki/Examples-Functions#room-for-a-part-that-bends)
<!-- #endregion Manifold.sweep(numSteps) -->

<!-- #region Manifold.levelSet(sdf) -->
A solid from a formula. Everywhere your function is positive, there is material.
This is the easiest way to get shapes that flow or repeat.

**Blobs that flow together**

<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/lava.still.webp" width="640" height="384" loading="lazy"
alt="Blobs rise, join and part in three lamps">

Each blob adds a bit to the function, less with the distance. Where two of them
come close, they flow together.

{@includeCode ../manifold-cad/test/docs.test.ts#Lava}

[The full program](https://github.com/elalish/manifold/wiki/Examples-Functions#blobs-that-flow-together)

**Patterns that repeat**

<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/gyroid.still.webp" width="640" height="256" loading="lazy"
alt="Balls cut out of a gyroid, a Schwarz P and a diamond surface">

A short formula with sines divides space into two mazes that never meet. A
Boolean with a ball gives it a clean outside. Such walls are light and stiff, so
they are often used inside 3D prints.

{@includeCode ../manifold-cad/test/docs.test.ts#Gyroid}

[The full program](https://github.com/elalish/manifold/wiki/Examples-Functions#patterns-that-repeat)

**Fractals**

<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/julia.still.webp" width="640" height="371" loading="lazy"
alt="A Julia set changes its shape">

The function can be anything, also a small program. This one squares a number
with four parts again and again, and looks whether it stays small.

{@includeCode ../manifold-cad/test/docs.test.ts#Julia}

[The full program](https://github.com/elalish/manifold/wiki/Examples-Functions#fractals)

**A blend of two shapes**

<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/morph.still.webp" width="640" height="307" loading="lazy"
alt="A cube turns into a ring, a star with six tips, and a cube again">

Each shape is a function that says how deep a point is inside. The average of
two such functions is a shape in between, and a hole can open on the way.

{@includeCode ../manifold-cad/test/docs.test.ts#Morph}

[The full program](https://github.com/elalish/manifold/wiki/Examples-Functions#a-blend-of-two-shapes)
<!-- #endregion Manifold.levelSet(sdf) -->

<!-- #region Manifold.translate(v) -->
<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/duck.still.webp" width="640" height="218" loading="lazy"
alt="Five rubber ducks: moved, turned, stretched, flipped and leaning">

Moves, turns, stretches or flips a solid. `transform` does all of this at once,
with a matrix.

{@includeCode ../manifold-cad/test/docs.test.ts#Duck}

[The full program](https://github.com/elalish/manifold/wiki/Examples-Transformations#translate-rotate-scale-mirror-transform)
<!-- #endregion Manifold.translate(v) -->

<!-- #region Manifold.simplify(tolerance) -->
<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/rabbit.still.webp" width="640" height="384" loading="lazy"
alt="A rabbit gets fewer and larger triangles">

Removes triangles as long as the surface stays within a tolerance. From 18,384
triangles to 436, it is still a rabbit.

{@includeCode ../manifold-cad/test/docs.test.ts#Rabbit}

[The full program](https://github.com/elalish/manifold/wiki/Examples-Transformations#simplify)
<!-- #endregion Manifold.simplify(tolerance) -->

<!-- #region Manifold.removeDegenerates() -->
<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/pyramid.still.webp" width="640" height="282" loading="lazy"
alt="A stepped pyramid with many triangles, and the same one with few">

Removes triangles that are too thin to matter, and edges that change nothing.
Together with `asOriginal`, it makes one face of all that lies in the same
plane: 284 triangles instead of 1,890, for exactly the same pyramid.

{@includeCode ../manifold-cad/test/docs.test.ts#Pyramid}

[The full program](https://github.com/elalish/manifold/wiki/Examples-Transformations#removedegenerates)
<!-- #endregion Manifold.removeDegenerates() -->

<!-- #region Manifold.add(other) -->
`union`, `difference` and `intersection` do the same for a whole list of solids.

**All three together**

<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/dice.still.webp" width="640" height="282" loading="lazy"
alt="A cube loses its corners to a ball, and 21 hollows appear">

The corners go away where the cube and a ball `intersect`. 21 small balls make
the pips: a `union` joins them, and one `subtract` takes them away.

{@includeCode ../manifold-cad/test/docs.test.ts#Dice}

[The full program](https://github.com/elalish/manifold/wiki/Examples-Booleans#all-three-together)

**Each face keeps its material**

<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/bubbles.still.webp" width="640" height="307" loading="lazy"
alt="Colored bubbles move through a block and leave colored hollows">

130 balls are cut out of a block. Each hollow keeps the material of the ball
that made it, because a Boolean keeps track of where each face came from.

{@includeCode ../manifold-cad/test/docs.test.ts#Bubbles}

[The full program](https://github.com/elalish/manifold/wiki/Examples-Booleans#each-face-keeps-its-material)
<!-- #endregion Manifold.add(other) -->

<!-- #region Manifold.split(cutter) -->
<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/jigsaw.still.webp" width="640" height="333" loading="lazy"
alt="A heart falls apart into nine puzzle pieces, and closes again">

Gives both parts at once: what is inside the cutter, and what is outside. The
heart is [the one from Emmett Lalish](https://www.thingiverse.com/thing:6190).

{@includeCode ../manifold-cad/test/docs.test.ts#Jigsaw}

[The full program](https://github.com/elalish/manifold/wiki/Examples-Booleans#split)
<!-- #endregion Manifold.split(cutter) -->

<!-- #region Manifold.trimByPlane(normal) -->
Keeps what is on one side of a plane.

**One plane**

<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/sponge.still.webp" width="640" height="333" loading="lazy"
alt="A plane moves through a Menger sponge and shows star-shaped holes">

A cut across the diagonal of a Menger sponge shows stars.

{@includeCode ../manifold-cad/test/docs.test.ts#Sponge}

[The full program](https://github.com/elalish/manifold/wiki/Examples-Booleans#one-plane)

**Many planes**

<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/shatter.still.webp" width="640" height="358" loading="lazy"
alt="A vase breaks into shards and becomes whole again">

Each shard is what is closest to one of some points, so all its sides are
planes. The shards together have exactly the volume of the vase.

{@includeCode ../manifold-cad/test/docs.test.ts#Shatter}

[The full program](https://github.com/elalish/manifold/wiki/Examples-Booleans#many-planes)
<!-- #endregion Manifold.trimByPlane(normal) -->

<!-- #region Manifold.splitByPlane(normal) -->
<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/melon.still.webp" width="640" height="333" loading="lazy"
alt="A melon falls apart into slices, and closes again">

Cuts with a plane, and gives both sides at once: first the one that the normal
points to. Here one side is the next slice, and the other one is cut again.

{@includeCode ../manifold-cad/test/docs.test.ts#Melon}

[The full program](https://github.com/elalish/manifold/wiki/Examples-Booleans#splitbyplane)
<!-- #endregion Manifold.splitByPlane(normal) -->

<!-- #region Manifold.removeOverlaps() -->
Makes one clean solid of a mesh that runs into itself.

**Parts that stick into each other**

<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/hedgehog.still.webp" width="640" height="307" loading="lazy"
alt="Two hedgehogs are cut open: one has walls inside, the other one is solid">

Many models are made of parts that just stick into each other. That is fine for
a picture, but not for a printer.

{@includeCode ../manifold-cad/test/docs.test.ts#Hedgehog}

[The full program](https://github.com/elalish/manifold/wiki/Examples-Booleans#parts-that-stick-into-each-other)

**A surface that runs into itself**

<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/pretzel.still.webp" width="640" height="333" loading="lazy"
alt="The dough of a pretzel rises until it runs into itself, and is cut open">

A roll of dough gets thicker until it runs into itself. The walls inside (red)
are gone afterwards.

{@includeCode ../manifold-cad/test/docs.test.ts#Pretzel}

[The full program](https://github.com/elalish/manifold/wiki/Examples-Booleans#a-surface-that-runs-into-itself)

**A surface that folds over**

<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/waves.still.webp" width="640" height="384" loading="lazy"
alt="Waves rise until their crests turn inside out, which is cut off below">

If `warp` moves the verts too far, parts of the surface fold over and turn
inside out (red). They are taken away.

{@includeCode ../manifold-cad/test/docs.test.ts#Waves}

[The full program](https://github.com/elalish/manifold/wiki/Examples-Booleans#a-surface-that-folds-over)
<!-- #endregion Manifold.removeOverlaps() -->

<!-- #region Manifold.minkowskiSum(other) -->
All the space that one solid covers while its center is somewhere in the other
one.

**A part and a tool**

<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/turning-tool.still.webp" width="640" height="282" loading="lazy"
alt="A part, a turning tool, and their Minkowski sum">

All places that the tool covers while its center is somewhere in the part.

{@includeCode ../manifold-cad/test/docs.test.ts#TurningTool}

[The full program](https://github.com/elalish/manifold/wiki/Examples-Minkowski-Sums#a-part-and-a-tool)

**A blend of two solids**

<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/star-to-ring.still.webp" width="640" height="282" loading="lazy"
alt="A star turns into a ring">

If each solid is scaled down first, the sum is a blend of both.

{@includeCode ../manifold-cad/test/docs.test.ts#StarToRing}

[The full program](https://github.com/elalish/manifold/wiki/Examples-Minkowski-Sums#a-blend-of-two-solids)

**A curve of solids**

<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/bezier.still.webp" width="640" height="307" loading="lazy"
alt="A solid moves along a curve from a cube to a slab, pulled by a ball and a cone, and leaves a pale body behind">

With four solids and the usual Bézier weights, the blend becomes a curve with
solids as its control points. It goes from the cube to the slab, and the ball
and the cone only pull at it.

{@includeCode ../manifold-cad/test/docs.test.ts#Bezier}

[The full program](https://github.com/elalish/manifold/wiki/Examples-Minkowski-Sums#a-curve-of-solids)
<!-- #endregion Manifold.minkowskiSum(other) -->

<!-- #region Manifold.minkowskiDifference(other) -->
What is left of a solid if the other one may not touch its outside. Together
with the sum, it rounds edges.

**Round only the outer or the inner edges**

<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/rounding.still.webp" width="640" height="282" loading="lazy"
alt="Three crosses: the outer edges get round, the inner edges get filled, or both">

Smaller by a ball and larger again: only the outer edges become round. Larger
and smaller again fills the inner ones.

{@includeCode ../manifold-cad/test/docs.test.ts#Rounding}

[The full program](https://github.com/elalish/manifold/wiki/Examples-Minkowski-Sums#round-only-the-outer-or-the-inner-edges)

**What a tool leaves over**

<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/machining.still.webp" width="640" height="282" loading="lazy"
alt="The path of a milling tool, and the stock it cuts">

The Minkowski sum of a part and the flipped tool is the surface that the tip of
the tool has to follow (left). The example computes what is left when the tool
goes everywhere it may. In narrow corners some material stays, because the tool
is too thick for them.

{@includeCode ../manifold-cad/test/docs.test.ts#Machining}

[The full program](https://github.com/elalish/manifold/wiki/Examples-Minkowski-Sums#what-a-tool-leaves-over)
<!-- #endregion Manifold.minkowskiDifference(other) -->

<!-- #region Manifold.hull(points) -->
<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/tree.still.webp" width="640" height="384" loading="lazy"
alt="A tree grows, branch by branch">

The tightest convex solid around some points or solids. Each branch of this tree
is the hull of two balls, a thick one and a thin one. This makes smooth bars
with round ends, for wire models as well.

{@includeCode ../manifold-cad/test/docs.test.ts#Tree}

[The full program](https://github.com/elalish/manifold/wiki/Examples-Convex-Hulls#hull)
<!-- #endregion Manifold.hull(points) -->

<!-- #region Manifold.convexDecomposition(tolerance) -->
**Divide a solid**

<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/castle.still.webp" width="640" height="358" loading="lazy"
alt="A castle comes apart into convex pieces and closes again">

The convex pieces fit exactly. Physics engines need such pieces to find
collisions.

{@includeCode ../manifold-cad/test/docs.test.ts#Castle}

[The full program](https://github.com/elalish/manifold/wiki/Examples-Convex-Hulls#divide-a-solid)

**Hulls of solids with hollows**

<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/lines.still.webp" width="640" height="307" loading="lazy"
alt="All straight lines from a small ball to a star, and from a ring to a ring">

All straight lines from one solid to another: the light that gets from one
opening to the next, or the shadow of a small lamp. For convex solids it's just
the hull of both. So split them first, and join the hulls of all pairs.

{@includeCode ../manifold-cad/test/docs.test.ts#Lines}

[The full program](https://github.com/elalish/manifold/wiki/Examples-Convex-Hulls#hulls-of-solids-with-hollows)
<!-- #endregion Manifold.convexDecomposition(tolerance) -->

<!-- #region Manifold.smoothByNormals() -->
<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/smooth-gyroid.still.webp" width="640" height="288" loading="lazy"
alt="A gyroid of flat triangles next to the same one with a smooth surface">

Bends the triangles, so that they fit to the normals of their verts. Here the
normals come from the formula itself. Then `refineToLength` divides the
triangles, and the surface is 20 times closer to the formula than before. If you
don't have any normals, use `calculateNormals`. This is a simpler version of an
example by Emmett Lalish.

{@includeCode ../manifold-cad/test/docs.test.ts#SmoothGyroid}

[The full program](https://github.com/elalish/manifold/wiki/Examples-Smoothing#smoothbynormals)
<!-- #endregion Manifold.smoothByNormals() -->

<!-- #region Manifold.refine(n) -->
<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/scallop.still.webp" width="640" height="282" loading="lazy"
alt="A scallop whose ridges get sharper and softer, with hollows in blue and ridges in red">

Divides each triangle into equal parts, here 40 x 40. The scallop starts with 48
triangles, and each edge has a sharpness of its own: here the ridges change from
sharp to soft. The colors show the mean curvature, from `calculateCurvature`.
The shape is from Manifold's own samples, by Emmett Lalish.

{@includeCode ../manifold-cad/test/docs.test.ts#Scallop}

[The full program](https://github.com/elalish/manifold/wiki/Examples-Smoothing#refine)
<!-- #endregion Manifold.refine(n) -->

<!-- #region Manifold.refineToTolerance(tolerance) -->
<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/tolerance.still.webp" width="640" height="294" loading="lazy"
alt="A ring gets more and more triangles where it bends">

Adds triangles only until the surface is close enough to the ideal one. So the
number of triangles follows from the error that you allow.

{@includeCode ../manifold-cad/test/docs.test.ts#Tolerance}

[The full program](https://github.com/elalish/manifold/wiki/Examples-Smoothing#refinetotolerance)
<!-- #endregion Manifold.refineToTolerance(tolerance) -->

<!-- #region Manifold.setProperties(numProp) -->
<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/pond.still.webp" width="640" height="294" loading="lazy"
alt="Rings run over the water of a small pond">

Gives each vert more data, for example a color. Here it comes from the height of
the water, which a `warp` made.

{@includeCode ../manifold-cad/test/docs.test.ts#Pond}

[The full program](https://github.com/elalish/manifold/wiki/Examples-Properties#setproperties)
<!-- #endregion Manifold.setProperties(numProp) -->

<!-- #region Manifold.calculateNormals(minSharpAngle) -->
<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/spinning-top.still.webp" width="640" height="282" loading="lazy"
alt="Three spinning tops: with flat sides, round with some sharp edges, and all round">

Decides which edges are round: those that are sharper than the angle stay sharp.
Then `smoothByNormals` bends the triangles to fit. All three tops start with the
same 96 triangles.

{@includeCode ../manifold-cad/test/docs.test.ts#SpinningTop}

[The full program](https://github.com/elalish/manifold/wiki/Examples-Properties#calculatenormals)
<!-- #endregion Manifold.calculateNormals(minSharpAngle) -->

<!-- #region Manifold.calculateCurvature(gaussianIdx) -->
<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/bear.still.webp" width="640" height="333" loading="lazy"
alt="A bronze bear gets shiny on its ridges and green in its hollows">

How much the surface bends at each vert. The mean curvature is above zero on
ridges and below in hollows, so this bear gets shiny where many hands touch it,
and green elsewhere. You can also get the Gaussian curvature.

{@includeCode ../manifold-cad/test/docs.test.ts#Bear}

[The full program](https://github.com/elalish/manifold/wiki/Examples-Properties#calculatecurvature)
<!-- #endregion Manifold.calculateCurvature(gaussianIdx) -->

<!-- #region Manifold.asOriginal(id) -->
<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/tools.still.webp" width="640" height="346" loading="lazy"
alt="A bracket is cut out of a block, and each face has the color of its tool">

`asOriginal` gives a solid a number, and `originalID` tells you which. After any
number of Booleans, the mesh still knows for each triangle which solid it is
from. So you can color the faces, or find out how much each tool has cut.

{@includeCode ../manifold-cad/test/docs.test.ts#Tools}

[The full program](https://github.com/elalish/manifold/wiki/Examples-Properties#asoriginal-originalid)
<!-- #endregion Manifold.asOriginal(id) -->

<!-- #region Manifold.volume() -->
<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/bottle.still.webp" width="640" height="384" loading="lazy"
alt="Water fills an uneven bottle, with a mark for each 100 ml">

Where is the mark for 200 ml? Cut the inside of the bottle at a height, ask for
the `volume`, and try again until it fits.

{@includeCode ../manifold-cad/test/docs.test.ts#Bottle}

[The full program](https://github.com/elalish/manifold/wiki/Examples-Measurement#volume)
<!-- #endregion Manifold.volume() -->

<!-- #region Manifold.surfaceArea() -->
<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/plane.still.webp" width="640" height="358" loading="lazy"
alt="A toy plane turns in a box, and a graph shows how much space the box needs">

`boundingBox` is the smallest upright box around a solid. Turn the solid step by
step, and you find the smallest one of all. `surfaceArea` tells how much there
is to paint.

{@includeCode ../manifold-cad/test/docs.test.ts#Plane}

[The full program](https://github.com/elalish/manifold/wiki/Examples-Measurement#surfacearea-boundingbox)
<!-- #endregion Manifold.surfaceArea() -->

<!-- #region Manifold.centroid() -->
<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/mobile.still.webp" width="640" height="410" loading="lazy"
alt="A mobile with a whale, a heart, a fish and a comet turns slowly">

The point at which a solid is in balance (white). Each plate hangs from there,
and each arm from the common one of all that it carries. So everything hangs
level.

{@includeCode ../manifold-cad/test/docs.test.ts#Mobile}

[The full program](https://github.com/elalish/manifold/wiki/Examples-Measurement#centroid)
<!-- #endregion Manifold.centroid() -->

<!-- #region Manifold.minGap(other) -->
<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/geneva.still.webp" width="640" height="333" loading="lazy"
alt="A Geneva drive turns, and a graph shows the smallest gap between its parts">

The smallest distance between two solids. Checked over a whole turn, it shows
that these two never touch, and never have more play than they should.

{@includeCode ../manifold-cad/test/docs.test.ts#Geneva}

[The full program](https://github.com/elalish/manifold/wiki/Examples-Measurement#mingap)
<!-- #endregion Manifold.minGap(other) -->

<!-- #region Manifold.rayCast(origin) -->
<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/laser.still.webp" width="640" height="358" loading="lazy"
alt="Rays in all colors bounce between walls and mirrors">

Where a ray meets a solid, and which way the surface points there. That is all
you need to follow light between mirrors.

{@includeCode ../manifold-cad/test/docs.test.ts#Laser}

[The full program](https://github.com/elalish/manifold/wiki/Examples-Measurement#raycast)
<!-- #endregion Manifold.rayCast(origin) -->

<!-- #region Manifold.nearestPoint(points) -->
<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/fireflies.still.webp" width="640" height="384" loading="lazy"
alt="Fireflies fly around a shell, each with a thread to the closest place on it">

The closest place on the surface, and how far away it is, for many points at
once.

{@includeCode ../manifold-cad/test/docs.test.ts#Fireflies}

[The full program](https://github.com/elalish/manifold/wiki/Examples-Measurement#nearestpoint)
<!-- #endregion Manifold.nearestPoint(points) -->

<!-- #region Manifold.windingNumber(points) -->
<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/blocks.still.webp" width="640" height="371" loading="lazy"
alt="A cat is built from small blocks, layer by layer">

How often the surface goes around a point: 1 is inside, 0 is outside. Asked for
the middle of each block, it tells which 1,410 blocks make this cat.

{@includeCode ../manifold-cad/test/docs.test.ts#Blocks}

[The full program](https://github.com/elalish/manifold/wiki/Examples-Measurement#windingnumber)
<!-- #endregion Manifold.windingNumber(points) -->

<!-- #region Manifold.genus() -->
<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/holes.still.webp" width="640" height="371" loading="lazy"
alt="A bowl, a cup, glasses, a pretzel, a button and the frame of a cube, with 0 to 5 holes">

How many holes go all the way through a solid. A bowl has none, and a cup has
one, in its handle. The solid has to be in one piece, so use `decompose` first
if there are several.

{@includeCode ../manifold-cad/test/docs.test.ts#Holes}

[The full program](https://github.com/elalish/manifold/wiki/Examples-Measurement#genus)
<!-- #endregion Manifold.genus() -->

<!-- #region CrossSection.constructor(contours) -->
<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/owl.still.webp" width="640" height="358" loading="lazy"
alt="An owl on a branch is put together from flat tiles">

A `square` can have two different sides, and a `circle` can have any number of
corners. For everything else, `new CrossSection` takes the corners of an
outline, or of several.

{@includeCode ../manifold-cad/test/docs.test.ts#Owl}

[The full program](https://github.com/elalish/manifold/wiki/Examples-2D-Shapes#new-crosssection-circle-square)
<!-- #endregion CrossSection.constructor(contours) -->

<!-- #region CrossSection.evenOdd(contours) -->
<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/rules.still.webp" width="640" height="250" loading="lazy"
alt="One line crosses itself again and again, and becomes a flower with holes or without">

What is inside when a line crosses itself? For `evenOdd`, it is where the line
goes around an odd number of times, so there are holes. For `nonZero`, it is
wherever the line goes around at all.

{@includeCode ../manifold-cad/test/docs.test.ts#Rules}

[The full program](https://github.com/elalish/manifold/wiki/Examples-2D-Shapes#evenodd-nonzero)
<!-- #endregion CrossSection.evenOdd(contours) -->

<!-- #region CrossSection.add(other) -->
<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/cookies.still.webp" width="640" height="250" loading="lazy"
alt="A star moves around over a flower: both together, the flower without the star, and what they share">

The same three Booleans as for solids: both shapes together, one without the
other, and what they share. `union`, `difference` and `intersection` do it for a
whole list of shapes.

{@includeCode ../manifold-cad/test/docs.test.ts#Cookies}

[The full program](https://github.com/elalish/manifold/wiki/Examples-2D-Shapes#add-subtract-intersect)
<!-- #endregion CrossSection.add(other) -->

<!-- #region CrossSection.translate(v) -->
<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/flat-duck.still.webp" width="640" height="384" loading="lazy"
alt="Six flat ducks: moved, turned, stretched, flipped, leaning and wavy">

Moves, turns, stretches or flips a shape. `transform` does all of this at once
with a matrix, and `warp` moves each point with a function of your own.

{@includeCode ../manifold-cad/test/docs.test.ts#FlatDuck}

[The full program](https://github.com/elalish/manifold/wiki/Examples-2D-Shapes#translate-rotate-scale-mirror-transform-warp)
<!-- #endregion CrossSection.translate(v) -->

<!-- #region CrossSection.hull(polygons) -->
<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/snow.still.webp" width="640" height="371" loading="lazy"
alt="A snow crystal grows and shrinks">

The tightest outline around some shapes. Each bar of this snow crystal is the
hull of two small circles. `offset` out and back in then rounds the corners
between the bars.

{@includeCode ../manifold-cad/test/docs.test.ts#Snow}

[The full program](https://github.com/elalish/manifold/wiki/Examples-2D-Shapes#hull)
<!-- #endregion CrossSection.hull(polygons) -->

<!-- #region CrossSection.offset(delta) -->
<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/terraces.still.webp" width="640" height="256" loading="lazy"
alt="Four stacks of stars, with round, pointed, cut and square corners">

Moves the outline in or out. When it goes out, you choose what happens at the
corners: `Round`, `Miter`, `Bevel` or `Square`.

{@includeCode ../manifold-cad/test/docs.test.ts#Terraces}

[The full program](https://github.com/elalish/manifold/wiki/Examples-2D-Shapes#offset)
<!-- #endregion CrossSection.offset(delta) -->

<!-- #region triangulate(polygons) -->
<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/triangles.still.webp" width="640" height="448" loading="lazy"
alt="A fish with an eye is divided into triangles, step by step">

Divides an outline with any number of holes into triangles. Each flat face of a
solid gets its triangles this way. The picture shows how that works.

{@includeCode ../manifold-cad/test/docs.test.ts#Triangles}

[The full program](https://github.com/elalish/manifold/wiki/Examples-2D-Shapes#triangulate)
<!-- #endregion triangulate(polygons) -->

<!-- #region CrossSection.decompose() -->
<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/islands.still.webp" width="640" height="256" loading="lazy"
alt="The sea rises around an island with hills, until only four small islands are left">

Gives each part as a shape of its own. The outline of the land is one
`CrossSection`, no matter how many islands there are. Here each one gets its own
color.

{@includeCode ../manifold-cad/test/docs.test.ts#Islands}

[The full program](https://github.com/elalish/manifold/wiki/Examples-2D-Shapes#decompose)
<!-- #endregion CrossSection.decompose() -->

<!-- #region CrossSection.simplify(tolerance) -->
<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/coast.still.webp" width="640" height="333" loading="lazy"
alt="The coast of an island gets fewer and fewer points">

Removes points that change the outline by less than the tolerance. From 1,408
points, 85 are enough for this island if its coast may move by about half a
millimeter.

{@includeCode ../manifold-cad/test/docs.test.ts#Coast}

[The full program](https://github.com/elalish/manifold/wiki/Examples-2D-Shapes#simplify)
<!-- #endregion CrossSection.simplify(tolerance) -->

<!-- #region CrossSection.area() -->
<img src="https://raw.githubusercontent.com/wiki/elalish/manifold/images/key.still.webp" width="640" height="346" loading="lazy"
alt="A key turns in a box that always fits, next to a grid of points that shows where it is">

How large a shape is, where it is in balance (white), and the smallest upright
box around it (blue). `windingNumber` tells for any points how often the outline
goes around them. If it isn't 0, the point is inside.

{@includeCode ../manifold-cad/test/docs.test.ts#Key}

[The full program](https://github.com/elalish/manifold/wiki/Examples-2D-Shapes#area-centroid-bounds-windingnumber)
<!-- #endregion CrossSection.area() -->
