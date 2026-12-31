# Boolean2 CrossSection Core

Boolean2 is the 2D engine behind `CrossSection`. It applies fill rules and
Boolean operations to polygons. It is always built in-tree and has no outside
dependency.

It decides everything exactly on an integer grid, with the fixed-width
integers of `src/exact.h` that the 3D overlap removal also uses. Only the
cleanup at the end has a tolerance. The details and the proofs are in the
comments of the source files listed at the end.

The pictures are schematics, not output of the code.
`python3 docs/assets/boolean2/make_pictures.py` draws them again.

## How it works

**1. Grid.** Each vertex gets an integer copy on a grid with 53 bits for the
largest coordinate, so the step is about 1e-16 of the size. The copy is used
for decisions, and the output keeps the original doubles. A double is already
a fraction, so it does not matter how the input was computed.

![Two polygons with numbered vertices, and one vertex with its integer copy on the grid](assets/boolean2/boolean2-1-grid.svg)

**2. Strips.** The crossing tests of step 3 need a short list of pairs of
edges that can meet. The plane is cut into horizontal strips. In each strip an
edge gets a box around only its part in that strip, so a long slanted edge has
many small boxes and not one large one. A strip sorts its boxes by x and scans
them once, and only boxes that overlap are tested. The strips are independent,
so threads share them. Where many boxes stack up in one strip, that strip is
cut into lower ones.

![Horizontal strips with a box per edge, and a deep strip that is cut](assets/boolean2/boolean2-2-strips.svg)

**3. Crossings.** For a pair of edges, the signs of four cross products of
grid vectors say if they cross, touch or miss. A crossing is kept as its two
edges, not as a rounded position. Each sign is tried in doubles with an error
bound first, and in wide integers only when it is in doubt. A cross product of
grid vectors fits in two words, so the widths are fixed and cannot overflow.

![The two crossings of the polygons, and the sign tests for a pair of edges](assets/boolean2/boolean2-3-crossings.svg)

**4. Split and sort.** The place of a point along an edge is a fraction of two
cross products, so two places compare exactly, by one product of each with the
other. The points on an edge are sorted that way, the edge is cut at each of
them, and pieces that coincide become one. Then the pieces around each point
are sorted by direction.

![An edge cut into pieces at its crossings, and the pieces around one crossing in order](assets/boolean2/boolean2-4-split.svg)

**5. Winding.** An edge counts as 1, or -1 if its polygon is subtracted. The
winding number changes by that count across it, and the order around each
point carries it through everything connected. A separate part gets its start
from a walk: along a level line from the far left, then straight up to its
leftmost point. A piece is kept if the fill rule gives a different answer on
its two sides.

![Winding numbers in each region, and the walk to a hole](assets/boolean2/boolean2-5-winding.svg)

**6. Cleanup.** Output is in doubles, so a crossing ends up a little off its
edges, and the next operation would see slivers of no width. So each operation
cleans up at the end, as the 3D Boolean does. A vertex within the cleanup
length of an earlier one becomes that one. An edge that passes that near a
vertex is bent through it. Then the result is arranged once more. Clean input
skips all of this: the first arrangement notes whether anything is that near.

![A vertex joins a near vertex, and an edge is bent through a near vertex](assets/boolean2/boolean2-6-cleanup.svg)

## The cleanup length

The cleanup length is `kMinRelativePrecision` (1e-12) times the largest
absolute coordinate of the operation's input. It is the finest precision a 3D
mesh can ask for. It is a choice, not something the algorithm needs.

**The guarantee.** A point further than two cleanup lengths from the boundary
of the exact result is inside the result if and only if it is inside the exact
result.

So features below the length are joined or dropped on purpose: a contour
thinner than it vanishes, and two contours closer than it join. The length
grows with the distance from the origin, as in 3D. The cleanup runs once, so
it does not promise that nothing is nearer than the length afterwards.

The output can hold a vertex on a straight edge, where another edge touched or
crossed it. `CrossSection::Simplify` removes those.

## Fill rules

| Rule | Filled where the winding `w` is | Used by |
| --- | --- | --- |
| `Add` | `w > 0` | Union, subtraction (second operand counted as -1), and construction by default |
| `Intersect` | `w > 1` | Intersection |
| `EvenOdd` | odd | `CrossSection::EvenOdd` |
| `NonZero` | `w != 0` | `CrossSection::NonZero` |

## Limits

- **Many long edges within the cleanup length of each other** are pairs, and
  the searches can list every two of them. Two corners of 4000 thin triangles
  each, half a cleanup length apart, take about 4 s. One corner of 8000
  takes 0.2 s.
- **A deep stack that is not cut.** A strip keeps its height where as many
  tall edges pass through a stack of long level edges as the stack has edges.
  The pair search then tries every two edges of the stack.
- **Memory at rest.** The arrangement keeps its buffers between calls, for
  speed: about 200 bytes for each input edge of the largest call so far.
- **Counts** of spans, pieces and points are `int`, and nothing checks this.

## Files

| File | Role |
| --- | --- |
| `src/boolean2.h` | The internal API. |
| `src/boolean2.cpp` | Converts `Polygons` to edges and back, runs the fill rule and the Boolean. A Boolean copies contours that are far from the other operand without arranging them. |
| `src/boolean2_arrangement.cpp` | `Arrange2D`: steps 1 to 5. `ArrangeAndClean2D`: the same, then the cleanup. |
| `src/boolean2_strips.h` | The strips of step 2. |
| `src/boolean2_offset.cpp` | `Offset` and `DecomposeByContainment`. |
| `src/exact.h` | The fixed-width integers. |

## Tests

```sh
cmake -S . -B build -DMANIFOLD_TEST=ON -DMANIFOLD_DEBUG=ON -DMANIFOLD_ASSERT=ON
cmake --build build --target manifold_test
build/test/manifold_test --gtest_filter='CrossSection*:Boolean2Arrangement*'
```
