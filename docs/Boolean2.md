# Boolean2 CrossSection Core

Boolean2 is the 2D engine behind `CrossSection`. It applies fill rules and
Boolean operations to polygons. It is always built in-tree and has no outside
dependency.

## Files

| File | Role |
| --- | --- |
| `src/boolean2.h` | The internal API. |
| `src/boolean2.cpp` | Converts `Polygons` to vertices and directed edges, runs the fill rule and the Boolean, and walks the kept edges back into `Polygons`. Also signed area and `EpsilonFromScale`. |
| `src/boolean2_arrangement.cpp` | `Arrange2D`: the exact arrangement and the winding numbers. `ArrangeAndClean2D`: the same, then the cleanup. |
| `src/boolean2_strips.h` | The strips that find the edges near each other, and the sort of runs. |
| `src/boolean2_offset.cpp` | `Offset` and `DecomposeByContainment`. |
| `src/exact.h` | The fixed-width integers that `Arrange2D` uses. |

## How a Boolean runs

1. `Boolean2D` puts the contours of both operands into one set of directed
   edges. Each edge has a multiplicity: +1, or -1 for the second operand of a
   subtraction.
2. `Arrange2D` cuts the edges where they meet and finds the winding number on
   each side of every piece.
3. A piece is kept if the fill rule gives a different answer on its two sides.
   It is directed so that the filled side is on its left.
4. The cleanup joins what is nearer than the precision. See below.
5. `OutEdgesToPolygons` walks the kept pieces into closed loops. Regions that
   touch only at a point become separate loops.

`ApplyFillRule` is the same with one operand. Construction, `Warp`, `Simplify`
and `Offset` use it.

## The arrangement

`Arrange2D` makes every decision exactly. It has no tolerance. Pieces whose
multiplicities sum to zero stay in the arrangement and are never kept.

1. **Grid.** It rounds each vertex to a grid of integers. The grid step is
   2^-53 times the largest absolute coordinate, with that coordinate rounded
   up to a power of two. So the largest coordinates don't move, and smaller
   ones move by at most half a step. Vertices on the same grid point become
   one point. The output keeps the original double of one of them.
2. **Edges.** Each edge runs from its lower point to its higher point, in the
   order of x, then y. Equal edges become one edge whose multiplicity is the
   sum. An edge with a sum of zero is dropped.
3. **Crossings.** Horizontal strips (`src/boolean2_strips.h`) find the pairs
   that can meet. Each strip lists the edges that reach into it, in the order
   of where they start in x, with the box of the edge's part in that strip.
   The strips are of equal height, chosen from the whole input. A strip
   where a box lies over more than 256 others on average is then cut into
   lower strips between the rows that hold its boxes, and the strips are
   built again, at most three times. A cut adds at most two strips more than
   one for each 64 boxes of the strip, so the strips stay far fewer than the
   boxes. A pair is given once, in the lowest strip where its boxes overlap.
   Two edges that share an end are no pair. In a strip, the edges with the
   same first end follow each other, and so do those with the same last end,
   unless other edges start between them. In a strip where the boxes lie
   deep, the search steps over such a run at once, so many edges at one
   point cost a step each, not one for every two of them. For each pair, the
   signs of four cross products of grid vectors say whether the edges cross,
   whether an end of one lies on the other, or neither.
4. **Cutting.** The points on each edge are sorted by their place along it.
   The place is a fraction of two cross products, so two places compare
   exactly. Equal points on an edge become one point. The edge is cut into
   pieces between neighboring points. Equal pieces again become one piece with
   the sum of the multiplicities.
5. **Order around a point.** The pieces that leave each point are sorted by
   direction, counter-clockwise. Two pieces that leave a point the same way
   overlap. That happens only where two edges share an end and leave it the
   same way, which no pair of step 3 holds: a triangle without area is the
   usual case. Then, for edges with the same first end, the far end of each
   shorter edge is added to the longer ones (`CrossAtEnds`), and steps 4 and
   5 run once more. Edges that share only their last end need no such look
   when the edges close: see the comment there. Other input pays
   nothing for this.
6. **Winding.** The winding number changes by a piece's multiplicity from its
   right side to its left side. From one known sector, the order around each
   point gives the winding of every sector of a connected part. The start is
   the lowest point of the part, in the order of x, then y. Nothing of its
   own part is left of it or below it, so the winding just below and left of
   it comes from the other edges alone. For the first part it is zero. For
   each later part a walk counts it: along the level line half a grid row
   below the strip of that point, from the far left to just left of the
   point's x, and from there straight up to the point. No grid point is on
   that level line or on the way up. The winding grows by an edge's
   multiplicity where the walk crosses the edge from its right to its left.
   The walk uses the input edges, not the pieces, and every edge that it
   crosses has a span in that strip. The parts come in the order of x, so
   each strip keeps how far its walk has come and the winding there, and the
   next walk in the strip goes on from that place.

   The walk's ties, all exact:
   - An edge that meets the level line at the point's x is right of the
     walk's corner. If it falls to the right, it is above the corner, and the
     way up crosses it. If it rises, the walk does not cross it, and the next
     walk in the strip crosses it on the level line.
   - An edge that ends at the point's x from the left, below the point,
     counts on the way up. One that starts at that x, or is upright at it,
     does not.
   - A level edge is never on the level line. It counts on the way up if it
     is below the point and spans its x.

   A walk looks at the spans of its strip that start left of its point and
   reach from the last walk's x to this one's. It skips the ones that end
   before the last walk's x, and links them so that no later walk of the
   strip steps through them again. So the walks cost little more than one
   step for each span, plus the spans that do reach. Those are few unless
   many wide edges share one strip with many parts.

   That is the weak spot of strips along one fixed axis, and the pair search
   of step 3 shares it. The usual case is a tall thin shape beside a low
   band of long level edges, which makes the strips as high as the whole
   band. The cut of step 3 takes that case, however thin the band is. See
   the limits below for what it does not take.

Each exact test first tries doubles with an error bound and uses wide integers
only when the sign is in doubt.

The position of a crossing is computed from the grid points and rounded. It
is within 12 * 2^-53 of the exact value, relative to it, so it is not always
the nearest double.

## The cleanup

A crossing is a rounded point, so it is a little off the edges that made it.
The next operation sees those edges as near each other and not as the same, and
its exact result has strips of no width. So every call ends with a cleanup, as
the 3D Boolean ends with `RemoveDegenerates`. `ArrangeAndClean2D` does it:

1. **Length.** `CleanupLength` is `kMinRelativePrecision` (1e-12) times the
   largest absolute coordinate of the call's input. This is the finest
   precision of the 3D Boolean, and the only place that sets the length. A
   Boolean takes it from both operands, also for the contours that its fast
   path does not arrange.
2. **Check.** The first arrangement notes whether any point of it may be
   within the length of another point, or of a piece that it is not an end of.
   It needs no pass of its own: `CrossPair` tests the ends of the pairs of
   edges it visits, and `FindNearAround` tests the pieces around each point.
   An input edge no longer than the length settles it at once, and the
   search then looks no further than for an arrangement without a cleanup.
   Clean input stops here.
3. **Snap.** Otherwise `Snap` takes the output, and puts it on a grid and in
   strips as an arrangement does. Its searches look at the pairs of edges
   that share no end, as the arrangement's does, and find the corner of a
   triangle near the side across by a look of their own. It keeps no list
   of the vertices that are near each other, since those can be every two
   of them. Where a strip holds many pairs, it takes every vertex there as
   near another without a look at the pairs. It works in two steps:
   - **Vertices.** In order of x, then y: a vertex stays where it is unless
     an earlier vertex that stays is within the length of it. Then it becomes
     the first such vertex. So no vertex moves further than the length, and a
     row of vertices that are each within the length of the next does not
     become one vertex: about every second one stays.
   - **Edges.** Each edge then runs between the vertices that its ends
     became. It is split at each vertex that stays within the length of it.
     This is tested against the moved edge, not the original one: a vertex
     that was only near an end that moved away is not on the edge any more.
     An edge whose ends became one vertex is gone. If neither end stays, the
     search for the vertices beside the edges leaves it out.
   Edges that are then equal and opposite cancel.
4. **Arrange again.** If the snap changed anything, the snapped edges are
   arranged once more with the `Add` rule. This result is not checked again.

**The guarantee.** A point further than two lengths from the boundary of the
exact result is inside the cleaned result if and only if it is inside the
exact result. An end of an edge moves by one length at most, and a vertex put
into an edge moves the edge by one more.

So features below the length are joined or dropped on purpose: a contour
thinner than it vanishes, and two contours closer than it join. A shape that
holds a point further than two lengths from its boundary stays, also when all
its edges are shorter than the length: it loses vertices and keeps its outline
to within two lengths. The length grows with the distance from the origin, as
in 3D.

The cleanup runs once. It removes equal points and the strips of no width
between rounded crossings and the edges they came from. It does not promise
that nothing is nearer than the length afterwards:

- A snap moves edges by up to the length, which can put one next to a vertex
  that was further away before.
- Two vertices closer than the length can become two different vertices, up
  to two lengths apart, when an earlier vertex that stays is within the length
  of one of them and not of the other. A strip between them is then a wedge.

Both are valid results, joined or not.

## What the output can contain

- A vertex on a straight edge, where another edge touched or crossed it. This
  includes edges that cancelled out.
- After the second arrangement, a vertex within the length of an edge or of
  another vertex, where the snap moved one of them towards the other. The
  next operation on the result may join them.
- After the second arrangement, features about a grid step in size, in the
  rare case that its own rounded crossings make one.

`CrossSection::Simplify` removes vertices on straight edges and contours
thinner than its tolerance.

The set of output contours does not depend on the order of the input contours
or on which vertex a contour starts from. Their order can: the fast path
below copies contours in input order.

## Limits of cost

These are slower than the pipeline before this one, or as slow:

- **Many edges at one point.** The arrangement steps over them: 16,000
  edges at one corner (8000 thin triangles) take it 40 ms. The walk that
  joins the output edges into contours (`OutEdgesToPolygons`) then looks at
  every edge that leaves a vertex each time it comes there, which takes
  150 ms, and four times as long for twice the edges. The whole call takes
  0.18 s, about as long as before. The cleanup's searches step over them
  too: the same input with two squares that nearly touch, which makes the
  cleanup run, takes 0.22 s.
- **Two such corners half the cleanup's length apart.** Every edge of one
  corner is near every edge of the other, and those are pairs. The first
  arrangement, the cleanup and the second arrangement each list them: 4.6 s,
  against 0.2 s before.
- **Many long edges within the cleanup's length of each other.** The strips
  of the first arrangement give every two of them, as the search before this
  one did. If one input edge is no longer than the length, they do not: 1920
  triangles that cross each other, all within the length, take about 16 ms.
  The snap does not list them either way: it takes every end in a deep
  strip as near another, and after the vertices are joined it searches only
  the edges that are left or end at a vertex that stays.
- **A deep stack that is not cut.** A strip keeps its height where as many
  tall edges pass through a stack of long level edges as the stack has
  edges, since a cut would give each tall edge a span in every lower strip.
  The pair search and the walks then try every two edges of the stack.
- **Memory at rest.** Most of the arrangement's buffers are kept between
  calls, for speed alone, and stay as large as the largest call so far
  needed: about 200 bytes for each input edge, so about 400 MB after a union
  of two million edges, until the process ends. Five scratch buffers of
  single steps are kept only while small: each is freed after a call that
  left it with more than 4096 entries.
- **Counts.** Spans, pieces and points are counted in `int`. Nothing checks
  this. See `src/boolean2.h`.

## Fill rules

| Rule | Filled where | Used by |
| --- | --- | --- |
| `Add` | `w > 0` | Union, and construction by default. Subtraction is `Add` with the second operand's multiplicity negated. |
| `Intersect` | `w > 1` | Intersection of two operands that each have winding 1. |
| `EvenOdd` | `w` is odd | `CrossSection::EvenOdd` |
| `NonZero` | `w != 0` | `CrossSection::NonZero` |

A Boolean always uses `Add` or `Intersect`. The other rules only apply when a
`CrossSection` is constructed. The stored contours are positive and
normal-oriented either way.

## The Boolean's fast path

A contour whose bounding box is more than the cleanup's length from the other
operand's bounding box can neither meet the other operand nor be joined to it.
If its own operand came out of an operation that cleaned at half this
operation's length or more, the contour does not overlap its siblings either.
`Boolean2D` copies such a contour to the output, or drops it, without
arranging it. So a copied contour keeps a feature between half the length and
the length, which the arrangement might have joined. Within the length both
results are valid. The output lists the
copies from the first operand, then the arranged contours, then the copies
from the second operand.

If the cleanup joins anything in the arranged contours, it may have moved an
edge across a copied contour of the same operand. `Boolean2D` then arranges
all contours of both operands.

A `CrossSection` records the length that its contours were cleaned at, as
`CleanedLength`: the least `CleanupLength` of the scales between the same two
powers of two. So operands of about the same size compare equal, and a copied
contour was cleaned at half the operation's length or more. A transform
clears the record, because it can round contours into each other or flatten
them. So does `Offset`, and `Decompose`.

## Where another tolerance is used

`EpsilonFromScale(L)` is about 1e4 ulps of `L`, between 1.4 and 2.7 times the
cleanup's length. The Boolean and the fill rule don't use it. These do:

- `CrossSection::Simplify` uses it, at the scale of the bounds, as the lower
  limit of its tolerance.
- `Offset` uses it to treat very short edges as having no direction of their
  own, to test for straight corners, and as a margin near a collapse.
- `DecomposeByContainment` uses it to decide whether a hole that touches an
  outline is inside it.

## Tests

```sh
cmake -S . -B build -DMANIFOLD_TEST=ON -DMANIFOLD_DEBUG=ON -DMANIFOLD_ASSERT=ON
cmake --build build --target manifold_test
build/test/manifold_test --gtest_filter='CrossSection*:Boolean2Arrangement*'
```
