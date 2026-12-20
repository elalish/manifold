### Weekly Benchmarks

Commit: `3bc8a933adaab0f1c13c41d59ab4909917b51c64`
Runner: `GitHub Actions 1000107666`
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
| 667 | Intersect12 Q->P | 955.00 | 0.996 | 398.00 | 553.00 | 0.00 | 4.00 | 5 |
| 695 | Intersect12 P->Q | 620.20 | 0.992 | 387.80 | 227.20 | 5.20 | 0.00 | 5 |
| 551 | Intersect12 P->Q | 418.80 | 0.984 | 236.80 | 175.40 | 6.40 | 0.20 | 5 |
| 260 | Intersect12 Q->P | 361.80 | 0.983 | 163.40 | 192.20 | 1.60 | 4.60 | 5 |
| 582 | Intersect12 Q->P | 259.60 | 1.000 | 116.40 | 143.20 | 0.00 | 0.00 | 5 |
| 16 | Intersect12 Q->P | 194.40 | 0.995 | 84.00 | 109.40 | 0.00 | 1.00 | 5 |
| 84 | Intersect12 P->Q | 175.60 | 0.982 | 93.80 | 78.60 | 2.20 | 1.00 | 5 |
| 406 | Intersect12 P->Q | 57.20 | 0.944 | 34.00 | 20.00 | 3.20 | 0.00 | 5 |

Note: phase timings cover `Intersect12` and `Winding03` only; `Intersections (total)` is excluded from the denominator.

#### perfTest Size Sweep

| nTri | Mean (ms) | Median (ms) | Min (ms) | Max (ms) | Peak RSS mean (MB) | Peak RSS min (MB) | Peak RSS max (MB) | Runs |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 1.43 | 1.38 | 0.78 | 2.09 | 4.91 | 4.84 | 4.97 | 5 |
| 2048 | 3.09 | 2.23 | 1.89 | 5.81 | 6.44 | 6.34 | 6.73 | 5 |
| 8192 | 8.18 | 8.28 | 5.78 | 12.11 | 12.15 | 11.30 | 12.91 | 5 |
| 32768 | 23.16 | 23.80 | 15.15 | 31.06 | 36.19 | 29.94 | 38.20 | 5 |
| 131072 | 95.27 | 104.80 | 60.74 | 127.95 | 130.47 | 125.97 | 135.55 | 5 |
| 524288 | 602.05 | 628.83 | 445.05 | 771.22 | 542.01 | 536.25 | 551.53 | 5 |
| 2097152 | 1986.14 | 2071.32 | 1461.03 | 2382.11 | 2108.88 | 1858.86 | 2176.92 | 5 |
| 8388608 | 17533.46 | 17027.00 | 14600.30 | 24257.70 | 3851.45 | 3461.44 | 4078.31 | 5 |

#### Existing Regression Tests

| Test | Mean (ms) | Median (ms) | Min (ms) | Max (ms) | Runs |
|---|---:|---:|---:|---:|---:|
| Triangulation.LargeSmoothContour | 38.00 | 37.00 | 32.00 | 44.00 | 5 |
| Triangulation.LargeConvexContour | 24.20 | 24.00 | 16.00 | 37.00 | 5 |
| Manifold.SimplifyPartialCollapse | 218.80 | 200.00 | 170.00 | 284.00 | 5 |
| Manifold.SimplifyNoOp | 59.00 | 61.00 | 42.00 | 76.00 | 5 |
| Manifold.FromMeshGLMergedSoup | 108.00 | 109.00 | 92.00 | 127.00 | 5 |
| Manifold.FromMeshGLIndexed | 78.20 | 77.00 | 55.00 | 108.00 | 5 |
| Manifold.FromMeshGLPropertySeams | 135.40 | 139.00 | 100.00 | 171.00 | 5 |
| Manifold.DeepChainDoesNotOverflowNumLeaves | 2154.20 | 1944.00 | 1695.00 | 3155.00 | 5 |
| Boolean.SmoothExtrusionCrossing | 32.00 | 35.00 | 23.00 | 41.00 | 5 |
| Boolean.ConvexExtrusionCrossing | 59.60 | 70.00 | 39.00 | 76.00 | 5 |
| Boolean.OverlappingZExtrusions | 603.00 | 662.00 | 430.00 | 774.00 | 5 |
| Boolean.IntersectingVGrooves | 211.20 | 199.00 | 167.00 | 311.00 | 5 |
| Boolean.GyroidDifference | 1764.00 | 1830.00 | 1391.00 | 2063.00 | 5 |
| Boolean.BatchBoolean | 1.60 | 1.00 | 1.00 | 3.00 | 5 |
| CrossSection.BatchBoolean | 0.20 | 0.00 | 0.00 | 1.00 | 5 |
| CrossSectionComplex.MergeVertsSharedColumns | 19.20 | 20.00 | 16.00 | 21.00 | 5 |
| CrossSectionComplex.MergeVertsGrid | 67.40 | 66.00 | 62.00 | 76.00 | 5 |
| CrossSectionComplex.IncidenceClusterInRandomOrder | 116.40 | 118.00 | 97.00 | 141.00 | 5 |
| CrossSectionComplex.IncidenceParallelDiagonalSlivers | 517.00 | 400.00 | 347.00 | 999.00 | 5 |
| CrossSectionComplex.IncidenceUnevenLayout | 122.40 | 124.00 | 105.00 | 150.00 | 5 |
| CrossSectionComplex.IncidenceBrickWall | 144.00 | 145.00 | 128.00 | 167.00 | 5 |
| CrossSectionComplex.DecomposeContainmentManyHoledParts | 95.80 | 98.00 | 67.00 | 126.00 | 5 |
| CrossSectionComplex.DecomposeContainmentPerforatedPlate | 73.80 | 72.00 | 66.00 | 85.00 | 5 |
| CrossSectionComplex.DecomposeContainmentConcentricRings | 0.20 | 0.00 | 0.00 | 1.00 | 5 |
| CrossSectionComplex.OutEdgesToPolygonsLongLoop2048 | 6.00 | 6.00 | 6.00 | 6.00 | 5 |
| CrossSectionComplex.OutEdgesToPolygonsLongLoop8192 | 8.40 | 8.00 | 6.00 | 13.00 | 5 |
| CrossSectionComplex.OutEdgesToPolygonsManySmallContours | 8.40 | 8.00 | 8.00 | 9.00 | 5 |
| CrossSectionComplex.SweepManySeparatedContours | 49.80 | 46.00 | 38.00 | 74.00 | 5 |
| CrossSectionComplex.SweepManySeparatedContoursRotated90 | 21.40 | 18.00 | 15.00 | 40.00 | 5 |
| CrossSectionComplex.SweepCrossingContours | 38.20 | 38.00 | 35.00 | 44.00 | 5 |
| CrossSectionComplex.SweepManyContoursFewCrossings | 66.40 | 64.00 | 56.00 | 79.00 | 5 |
| CrossSectionComplex.OffsetRoundMergingContours | 25.00 | 23.00 | 16.00 | 44.00 | 5 |
| CrossSectionComplex.OffsetMiterWavyRing | 62.60 | 58.00 | 53.00 | 81.00 | 5 |
| CrossSectionComplex.OffsetMiterCleanupChain | 41.20 | 38.00 | 33.00 | 61.00 | 5 |
| CrossSectionComplex.DifferenceManyContoursFewCrossings | 69.80 | 62.00 | 59.00 | 102.00 | 5 |
| CrossSectionComplex.ZebraUnionZebraBeside | 127.40 | 120.00 | 108.00 | 152.00 | 5 |
| CrossSectionComplex.ZebraUnionSmallShape | 290.60 | 286.00 | 260.00 | 326.00 | 5 |
| CrossSectionComplex.ZebraSubtractDots | 332.20 | 327.00 | 315.00 | 361.00 | 5 |
| CrossSectionComplex.ZebraIntersectEllipse | 473.00 | 447.00 | 444.00 | 575.00 | 5 |
| CrossSectionComplex.ZebraUnionFrame | 550.00 | 535.00 | 498.00 | 617.00 | 5 |
| Polygon.Sponge4 | 0.00 | 0.00 | 0.00 | 0.00 | 5 |
| Polygon.Zebra1 | 2.00 | 2.00 | 2.00 | 2.00 | 5 |
| Polygon.Zebra3 | 1211.00 | 1171.00 | 1051.00 | 1435.00 | 5 |

