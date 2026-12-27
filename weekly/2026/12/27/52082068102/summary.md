### Weekly Benchmarks

Commit: `6c27dfd3f3100da3e1776a63c6f6f08aa8488274`
Runner: `GitHub Actions 1000113662`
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
| 667 | Intersect12 Q->P | 192.20 | 0.981 | 89.00 | 99.60 | 0.00 | 3.60 | 5 |
| 695 | Intersect12 P->Q | 179.60 | 0.972 | 110.20 | 64.40 | 5.00 | 0.00 | 5 |
| 551 | Intersect12 P->Q | 93.80 | 0.951 | 52.40 | 36.80 | 4.60 | 0.00 | 5 |
| 260 | Intersect12 Q->P | 84.60 | 0.943 | 34.40 | 45.40 | 1.40 | 3.40 | 5 |
| 84 | Intersect12 P->Q | 47.00 | 0.909 | 21.80 | 20.80 | 3.00 | 1.40 | 5 |
| 582 | Intersect12 Q->P | 46.60 | 1.000 | 22.60 | 24.00 | 0.00 | 0.00 | 5 |
| 16 | Intersect12 Q->P | 45.80 | 0.974 | 20.20 | 24.40 | 0.00 | 1.20 | 5 |
| 406 | Intersect12 P->Q | 21.00 | 0.854 | 13.40 | 4.60 | 3.00 | 0.00 | 5 |

Note: phase timings cover `Intersect12` and `Winding03` only; `Intersections (total)` is excluded from the denominator.

#### perfTest Size Sweep

| nTri | Mean (ms) | Median (ms) | Min (ms) | Max (ms) | Peak RSS mean (MB) | Peak RSS min (MB) | Peak RSS max (MB) | Runs |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 1.47 | 1.49 | 0.83 | 2.02 | 4.95 | 4.73 | 5.11 | 5 |
| 2048 | 2.26 | 2.21 | 1.83 | 2.86 | 6.25 | 5.83 | 6.42 | 5 |
| 8192 | 7.57 | 7.01 | 5.72 | 9.87 | 12.10 | 10.86 | 14.14 | 5 |
| 32768 | 26.54 | 23.85 | 15.10 | 40.87 | 31.75 | 29.58 | 33.72 | 5 |
| 131072 | 103.53 | 84.47 | 59.36 | 167.32 | 124.92 | 110.66 | 136.92 | 5 |
| 524288 | 448.88 | 403.87 | 363.27 | 596.54 | 541.62 | 533.77 | 550.61 | 5 |
| 2097152 | 2064.11 | 2059.33 | 1850.94 | 2309.23 | 2109.24 | 1888.06 | 2172.52 | 5 |
| 8388608 | 19102.18 | 19421.70 | 16061.10 | 22082.50 | 3691.54 | 3414.80 | 3912.44 | 5 |

#### Existing Regression Tests

| Test | Mean (ms) | Median (ms) | Min (ms) | Max (ms) | Runs |
|---|---:|---:|---:|---:|---:|
| TriangulatorReuse.SmallFacesAfterLargeFace | 183.80 | 189.00 | 149.00 | 204.00 | 5 |
| Triangulation.LargeSmoothContour | 53.80 | 56.00 | 41.00 | 65.00 | 5 |
| Triangulation.LargeConvexContour | 34.60 | 27.00 | 23.00 | 56.00 | 5 |
| Triangulation.GridOfSquareHoles | 49.00 | 48.00 | 47.00 | 54.00 | 5 |
| Triangulation.ScatteredRoundHoles | 252.00 | 255.00 | 198.00 | 299.00 | 5 |
| Triangulation.ConcentricRings | 138.60 | 140.00 | 104.00 | 179.00 | 5 |
| Triangulation.IslandsWithHoles | 33.40 | 36.00 | 21.00 | 51.00 | 5 |
| Manifold.SimplifyPartialCollapse | 341.40 | 299.00 | 275.00 | 536.00 | 5 |
| Manifold.SimplifyNoOp | 92.40 | 77.00 | 74.00 | 134.00 | 5 |
| Manifold.FromMeshGLMergedSoup | 144.40 | 147.00 | 96.00 | 191.00 | 5 |
| Manifold.FromMeshGLIndexed | 104.20 | 90.00 | 72.00 | 184.00 | 5 |
| Manifold.FromMeshGLPropertySeams | 189.80 | 161.00 | 121.00 | 353.00 | 5 |
| Manifold.DeepChainDoesNotOverflowNumLeaves | 2680.20 | 2103.00 | 1869.00 | 4005.00 | 5 |
| Boolean.SmoothExtrusionCrossing | 32.60 | 26.00 | 21.00 | 47.00 | 5 |
| Boolean.ConvexExtrusionCrossing | 64.20 | 57.00 | 42.00 | 98.00 | 5 |
| Boolean.OverlappingZExtrusions | 363.00 | 356.00 | 268.00 | 469.00 | 5 |
| Boolean.IntersectingVGrooves | 225.20 | 224.00 | 167.00 | 304.00 | 5 |
| Boolean.GyroidDifference | 1220.40 | 1147.00 | 918.00 | 1676.00 | 5 |
| Boolean.BatchBoolean | 2.00 | 2.00 | 1.00 | 3.00 | 5 |
| CrossSection.BatchBoolean | 0.00 | 0.00 | 0.00 | 0.00 | 5 |
| CrossSectionComplex.MergeVertsSharedColumns | 24.60 | 24.00 | 21.00 | 32.00 | 5 |
| CrossSectionComplex.MergeVertsGrid | 77.80 | 74.00 | 59.00 | 112.00 | 5 |
| CrossSectionComplex.IncidenceClusterInRandomOrder | 118.40 | 117.00 | 107.00 | 136.00 | 5 |
| CrossSectionComplex.IncidenceParallelDiagonalSlivers | 458.40 | 469.00 | 376.00 | 524.00 | 5 |
| CrossSectionComplex.IncidenceUnevenLayout | 136.00 | 136.00 | 95.00 | 171.00 | 5 |
| CrossSectionComplex.IncidenceBrickWall | 161.40 | 147.00 | 99.00 | 241.00 | 5 |
| CrossSectionComplex.DecomposeContainmentManyHoledParts | 124.00 | 107.00 | 94.00 | 208.00 | 5 |
| CrossSectionComplex.DecomposeContainmentPerforatedPlate | 88.00 | 88.00 | 68.00 | 114.00 | 5 |
| CrossSectionComplex.DecomposeContainmentConcentricRings | 0.00 | 0.00 | 0.00 | 0.00 | 5 |
| CrossSectionComplex.OutEdgesToPolygonsLongLoop2048 | 8.40 | 7.00 | 7.00 | 13.00 | 5 |
| CrossSectionComplex.OutEdgesToPolygonsLongLoop8192 | 11.20 | 8.00 | 7.00 | 24.00 | 5 |
| CrossSectionComplex.OutEdgesToPolygonsManySmallContours | 12.80 | 12.00 | 8.00 | 21.00 | 5 |
| CrossSectionComplex.SweepManySeparatedContours | 52.80 | 51.00 | 41.00 | 66.00 | 5 |
| CrossSectionComplex.SweepManySeparatedContoursRotated90 | 21.40 | 18.00 | 12.00 | 39.00 | 5 |
| CrossSectionComplex.SweepCrossingContours | 48.00 | 48.00 | 36.00 | 57.00 | 5 |
| CrossSectionComplex.SweepManyContoursFewCrossings | 77.40 | 81.00 | 63.00 | 88.00 | 5 |
| CrossSectionComplex.OffsetRoundMergingContours | 28.60 | 27.00 | 20.00 | 40.00 | 5 |
| CrossSectionComplex.OffsetMiterWavyRing | 70.40 | 68.00 | 59.00 | 84.00 | 5 |
| CrossSectionComplex.OffsetMiterCleanupChain | 47.20 | 46.00 | 36.00 | 65.00 | 5 |
| CrossSectionComplex.DifferenceManyContoursFewCrossings | 78.80 | 75.00 | 58.00 | 97.00 | 5 |
| CrossSectionComplex.ZebraUnionZebraBeside | 153.00 | 152.00 | 137.00 | 168.00 | 5 |
| CrossSectionComplex.ZebraUnionSmallShape | 317.40 | 295.00 | 256.00 | 444.00 | 5 |
| CrossSectionComplex.ZebraSubtractDots | 399.80 | 382.00 | 344.00 | 485.00 | 5 |
| CrossSectionComplex.ZebraIntersectEllipse | 610.00 | 592.00 | 532.00 | 689.00 | 5 |
| CrossSectionComplex.ZebraUnionFrame | 623.60 | 588.00 | 534.00 | 784.00 | 5 |
| Polygon.Sponge4 | 0.60 | 1.00 | 0.00 | 1.00 | 5 |
| Polygon.Zebra1 | 2.20 | 2.00 | 2.00 | 3.00 | 5 |
| Polygon.Zebra3 | 1201.60 | 1195.00 | 1043.00 | 1437.00 | 5 |

