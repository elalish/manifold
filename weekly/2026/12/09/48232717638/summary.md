### Weekly Benchmarks

Commit: `2800e3b453e4c16b4c28530d8cdaa6451d423369`
Runner: `GitHub Actions 1000099776`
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
| 667 | Intersect12 Q->P | 1016.20 | 0.996 | 405.40 | 607.00 | 0.00 | 3.80 | 5 |
| 695 | Intersect12 P->Q | 734.60 | 0.993 | 475.80 | 253.40 | 5.40 | 0.00 | 5 |
| 551 | Intersect12 P->Q | 471.80 | 0.988 | 280.00 | 186.20 | 5.40 | 0.20 | 5 |
| 260 | Intersect12 Q->P | 464.80 | 0.986 | 207.40 | 250.80 | 2.40 | 4.20 | 5 |
| 582 | Intersect12 Q->P | 280.00 | 1.000 | 127.40 | 152.60 | 0.00 | 0.00 | 5 |
| 16 | Intersect12 Q->P | 232.20 | 0.996 | 95.00 | 136.20 | 0.00 | 1.00 | 5 |
| 84 | Intersect12 P->Q | 203.00 | 0.984 | 107.00 | 92.80 | 2.20 | 1.00 | 5 |
| 406 | Intersect12 P->Q | 78.80 | 0.945 | 49.00 | 25.40 | 4.40 | 0.00 | 5 |

Note: phase timings cover `Intersect12` and `Winding03` only; `Intersections (total)` is excluded from the denominator.

#### perfTest Size Sweep

| nTri | Mean (ms) | Median (ms) | Min (ms) | Max (ms) | Peak RSS mean (MB) | Peak RSS min (MB) | Peak RSS max (MB) | Runs |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 1.97 | 1.26 | 0.94 | 4.65 | 4.74 | 4.53 | 4.84 | 5 |
| 2048 | 3.41 | 3.62 | 2.88 | 3.91 | 6.42 | 6.14 | 6.78 | 5 |
| 8192 | 11.19 | 10.88 | 7.49 | 18.03 | 12.45 | 11.02 | 14.34 | 5 |
| 32768 | 31.45 | 31.75 | 17.87 | 39.72 | 33.00 | 31.31 | 35.33 | 5 |
| 131072 | 130.00 | 123.34 | 74.63 | 215.94 | 125.07 | 120.72 | 129.34 | 5 |
| 524288 | 586.81 | 578.46 | 518.71 | 713.40 | 532.45 | 519.42 | 548.89 | 5 |
| 2097152 | 1895.56 | 1860.80 | 1747.20 | 2176.21 | 1985.57 | 1494.08 | 2113.75 | 5 |
| 8388608 | 17006.76 | 15350.10 | 12856.70 | 23334.50 | 3845.72 | 3234.95 | 4272.55 | 5 |

#### Existing Regression Tests

| Test | Mean (ms) | Median (ms) | Min (ms) | Max (ms) | Runs |
|---|---:|---:|---:|---:|---:|
| Triangulation.LargeSmoothContour | 38.80 | 38.00 | 36.00 | 43.00 | 5 |
| Triangulation.LargeConvexContour | 26.00 | 29.00 | 16.00 | 30.00 | 5 |
| Manifold.SimplifyPartialCollapse | 313.20 | 303.00 | 222.00 | 434.00 | 5 |
| Manifold.SimplifyNoOp | 78.80 | 64.00 | 55.00 | 143.00 | 5 |
| Manifold.DeepChainDoesNotOverflowNumLeaves | 2440.80 | 2306.00 | 2130.00 | 3122.00 | 5 |
| Boolean.SmoothExtrusionCrossing | 37.60 | 38.00 | 28.00 | 52.00 | 5 |
| Boolean.ConvexExtrusionCrossing | 80.20 | 71.00 | 69.00 | 120.00 | 5 |
| Boolean.OverlappingZExtrusions | 634.80 | 589.00 | 578.00 | 793.00 | 5 |
| Boolean.IntersectingVGrooves | 271.60 | 251.00 | 222.00 | 324.00 | 5 |
| Boolean.BatchBoolean | 3.20 | 3.00 | 1.00 | 5.00 | 5 |
| CrossSection.BatchBoolean | 0.20 | 0.00 | 0.00 | 1.00 | 5 |
| CrossSectionComplex.MergeVertsSharedColumns | 23.40 | 22.00 | 21.00 | 27.00 | 5 |
| CrossSectionComplex.MergeVertsGrid | 70.40 | 68.00 | 62.00 | 82.00 | 5 |
| CrossSectionComplex.IncidenceClusterInRandomOrder | 131.80 | 135.00 | 118.00 | 147.00 | 5 |
| CrossSectionComplex.IncidenceParallelDiagonalSlivers | 751.00 | 762.00 | 611.00 | 829.00 | 5 |
| CrossSectionComplex.IncidenceUnevenLayout | 135.60 | 138.00 | 119.00 | 147.00 | 5 |
| CrossSectionComplex.IncidenceBrickWall | 178.20 | 177.00 | 149.00 | 205.00 | 5 |
| CrossSectionComplex.DecomposeContainmentManyHoledParts | 113.80 | 108.00 | 90.00 | 167.00 | 5 |
| CrossSectionComplex.DecomposeContainmentPerforatedPlate | 96.00 | 78.00 | 67.00 | 176.00 | 5 |
| CrossSectionComplex.DecomposeContainmentConcentricRings | 0.00 | 0.00 | 0.00 | 0.00 | 5 |
| CrossSectionComplex.OutEdgesToPolygonsLongLoop2048 | 8.40 | 7.00 | 6.00 | 13.00 | 5 |
| CrossSectionComplex.OutEdgesToPolygonsLongLoop8192 | 9.60 | 10.00 | 7.00 | 12.00 | 5 |
| CrossSectionComplex.OutEdgesToPolygonsManySmallContours | 10.20 | 10.00 | 7.00 | 15.00 | 5 |
| CrossSectionComplex.SweepManySeparatedContours | 78.80 | 74.00 | 65.00 | 111.00 | 5 |
| CrossSectionComplex.SweepManySeparatedContoursRotated90 | 28.40 | 24.00 | 20.00 | 39.00 | 5 |
| CrossSectionComplex.SweepCrossingContours | 38.80 | 37.00 | 33.00 | 47.00 | 5 |
| CrossSectionComplex.SweepManyContoursFewCrossings | 58.80 | 58.00 | 50.00 | 67.00 | 5 |
| CrossSectionComplex.OffsetRoundMergingContours | 19.60 | 18.00 | 14.00 | 27.00 | 5 |
| CrossSectionComplex.OffsetMiterWavyRing | 30.20 | 28.00 | 27.00 | 37.00 | 5 |
| CrossSectionComplex.OffsetMiterCleanupChain | 126.00 | 108.00 | 97.00 | 211.00 | 5 |
| CrossSectionComplex.DifferenceManyContoursFewCrossings | 86.60 | 79.00 | 69.00 | 129.00 | 5 |
| Polygon.Sponge4 | 0.40 | 0.00 | 0.00 | 1.00 | 5 |
| Polygon.Zebra1 | 2.20 | 2.00 | 2.00 | 3.00 | 5 |
| Polygon.Zebra3 | 1117.60 | 1114.00 | 1017.00 | 1270.00 | 5 |

