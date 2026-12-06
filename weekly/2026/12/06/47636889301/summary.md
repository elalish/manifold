### Weekly Benchmarks

Commit: `60d379096f70588461b9094230de6798355f5e00`
Runner: `GitHub Actions 1000096111`
OS: `macOS`
Compiler: `AppleClang 17.0.0.17000013`
CPU: `Apple M1 (Virtual)`
CPU count: `3`
CPU model identifier: `VirtualMac2,1`
CPU physical cores: `3`
CPU performance cores: `3`
Repeats: `5`

#### Ember Phase Timings

| Case | Dominant phase | Full mean (ms) | Intersect12 share | P->Q | Q->P | Winding P | Winding Q | Runs |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 667 | Intersect12 Q->P | 1022.20 | 0.997 | 413.40 | 605.40 | 0.00 | 3.40 | 5 |
| 695 | Intersect12 P->Q | 720.00 | 0.993 | 470.60 | 244.40 | 5.00 | 0.00 | 5 |
| 551 | Intersect12 P->Q | 501.40 | 0.989 | 292.40 | 203.20 | 5.60 | 0.20 | 5 |
| 260 | Intersect12 Q->P | 409.60 | 0.986 | 175.20 | 228.60 | 2.00 | 3.80 | 5 |
| 582 | Intersect12 Q->P | 313.00 | 0.998 | 148.20 | 164.00 | 0.60 | 0.20 | 5 |
| 16 | Intersect12 Q->P | 238.00 | 0.995 | 99.60 | 137.20 | 0.20 | 1.00 | 5 |
| 84 | Intersect12 P->Q | 212.40 | 0.975 | 112.40 | 94.60 | 4.00 | 1.40 | 5 |
| 406 | Intersect12 P->Q | 61.80 | 0.939 | 39.20 | 18.80 | 3.80 | 0.00 | 5 |

Note: phase timings cover `Intersect12` and `Winding03` only; `Intersections (total)` is excluded from the denominator.

#### perfTest Size Sweep

| nTri | Mean (ms) | Median (ms) | Min (ms) | Max (ms) | Peak RSS mean (MB) | Peak RSS min (MB) | Peak RSS max (MB) | Runs |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 2.99 | 2.08 | 0.84 | 6.31 | 4.91 | 4.84 | 5.03 | 5 |
| 2048 | 5.51 | 4.12 | 2.03 | 11.89 | 6.56 | 6.22 | 7.14 | 5 |
| 8192 | 11.94 | 8.98 | 5.66 | 23.95 | 12.09 | 11.08 | 12.81 | 5 |
| 32768 | 40.57 | 41.14 | 15.32 | 80.22 | 34.26 | 33.38 | 34.77 | 5 |
| 131072 | 125.09 | 107.88 | 68.94 | 203.55 | 120.17 | 109.00 | 137.19 | 5 |
| 524288 | 1221.52 | 1277.95 | 350.39 | 2114.62 | 532.61 | 523.69 | 547.28 | 5 |
| 2097152 | 4198.43 | 4009.81 | 1271.42 | 8281.28 | 2015.58 | 1667.75 | 2104.70 | 5 |
| 8388608 | 31076.20 | 23659.10 | 19127.70 | 57822.80 | 3844.41 | 3093.84 | 4133.08 | 5 |

#### Existing Regression Tests

| Test | Mean (ms) | Median (ms) | Min (ms) | Max (ms) | Runs |
|---|---:|---:|---:|---:|---:|
| Triangulation.LargeSmoothContour | 33.00 | 31.00 | 30.00 | 40.00 | 5 |
| Triangulation.LargeConvexContour | 21.00 | 23.00 | 16.00 | 25.00 | 5 |
| Manifold.DeepChainDoesNotOverflowNumLeaves | 2011.40 | 2073.00 | 1856.00 | 2122.00 | 5 |
| Boolean.SmoothExtrusionCrossing | 30.20 | 30.00 | 25.00 | 37.00 | 5 |
| Boolean.ConvexExtrusionCrossing | 58.20 | 59.00 | 52.00 | 64.00 | 5 |
| Boolean.OverlappingZExtrusions | 488.20 | 451.00 | 444.00 | 551.00 | 5 |
| Boolean.IntersectingVGrooves | 203.40 | 199.00 | 171.00 | 229.00 | 5 |
| Boolean.BatchBoolean | 1.80 | 2.00 | 1.00 | 3.00 | 5 |
| CrossSection.BatchBoolean | 0.20 | 0.00 | 0.00 | 1.00 | 5 |
| CrossSectionComplex.MergeVertsSharedColumns | 18.00 | 19.00 | 15.00 | 22.00 | 5 |
| CrossSectionComplex.MergeVertsGrid | 60.60 | 60.00 | 50.00 | 78.00 | 5 |
| CrossSectionComplex.IncidenceClusterInRandomOrder | 126.20 | 121.00 | 105.00 | 157.00 | 5 |
| CrossSectionComplex.IncidenceParallelDiagonalSlivers | 613.40 | 623.00 | 541.00 | 725.00 | 5 |
| CrossSectionComplex.IncidenceUnevenLayout | 116.60 | 103.00 | 86.00 | 179.00 | 5 |
| CrossSectionComplex.IncidenceBrickWall | 148.60 | 129.00 | 114.00 | 209.00 | 5 |
| CrossSectionComplex.OutEdgesToPolygonsLongLoop2048 | 6.40 | 6.00 | 6.00 | 7.00 | 5 |
| CrossSectionComplex.OutEdgesToPolygonsLongLoop8192 | 6.80 | 7.00 | 6.00 | 8.00 | 5 |
| CrossSectionComplex.OutEdgesToPolygonsManySmallContours | 7.40 | 8.00 | 6.00 | 8.00 | 5 |
| CrossSectionComplex.SweepManySeparatedContours | 68.00 | 66.00 | 61.00 | 80.00 | 5 |
| CrossSectionComplex.SweepManySeparatedContoursRotated90 | 24.60 | 25.00 | 21.00 | 28.00 | 5 |
| CrossSectionComplex.SweepCrossingContours | 31.20 | 29.00 | 28.00 | 37.00 | 5 |
| CrossSectionComplex.SweepManyContoursFewCrossings | 57.80 | 55.00 | 52.00 | 65.00 | 5 |
| CrossSectionComplex.OffsetRoundMergingContours | 17.60 | 17.00 | 16.00 | 20.00 | 5 |
| CrossSectionComplex.OffsetMiterWavyRing | 27.80 | 25.00 | 24.00 | 34.00 | 5 |
| CrossSectionComplex.OffsetMiterCleanupChain | 96.40 | 84.00 | 81.00 | 123.00 | 5 |
| CrossSectionComplex.DifferenceManyContoursFewCrossings | 79.20 | 84.00 | 62.00 | 92.00 | 5 |
| Polygon.Sponge4 | 0.00 | 0.00 | 0.00 | 0.00 | 5 |
| Polygon.Zebra1 | 1.80 | 2.00 | 1.00 | 2.00 | 5 |
| Polygon.Zebra3 | 1011.00 | 1012.00 | 883.00 | 1109.00 | 5 |

