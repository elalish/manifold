### Weekly Benchmarks

Commit: `6141fa33dc0f8581ca07c8e30a85c2002b4d5f69`
Runner: `GitHub Actions 1000101703`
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
| 667 | Intersect12 Q->P | 1224.40 | 0.996 | 494.80 | 724.80 | 0.00 | 4.80 | 5 |
| 695 | Intersect12 P->Q | 751.00 | 0.993 | 497.80 | 248.20 | 5.00 | 0.00 | 5 |
| 551 | Intersect12 P->Q | 557.20 | 0.988 | 354.00 | 197.00 | 6.00 | 0.20 | 5 |
| 260 | Intersect12 Q->P | 520.00 | 0.986 | 225.60 | 287.00 | 2.20 | 5.20 | 5 |
| 582 | Intersect12 Q->P | 322.00 | 0.999 | 146.80 | 174.80 | 0.40 | 0.00 | 5 |
| 16 | Intersect12 Q->P | 275.60 | 0.995 | 110.40 | 163.80 | 0.00 | 1.40 | 5 |
| 84 | Intersect12 P->Q | 240.20 | 0.980 | 125.40 | 110.00 | 3.40 | 1.40 | 5 |
| 406 | Intersect12 P->Q | 70.00 | 0.951 | 45.20 | 21.40 | 3.40 | 0.00 | 5 |

Note: phase timings cover `Intersect12` and `Winding03` only; `Intersections (total)` is excluded from the denominator.

#### perfTest Size Sweep

| nTri | Mean (ms) | Median (ms) | Min (ms) | Max (ms) | Peak RSS mean (MB) | Peak RSS min (MB) | Peak RSS max (MB) | Runs |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 4.38 | 2.30 | 1.22 | 12.88 | 4.81 | 4.70 | 4.95 | 5 |
| 2048 | 3.24 | 2.73 | 2.32 | 6.00 | 6.30 | 6.19 | 6.44 | 5 |
| 8192 | 10.19 | 8.59 | 6.72 | 19.11 | 12.08 | 10.88 | 13.80 | 5 |
| 32768 | 37.62 | 36.64 | 17.81 | 71.21 | 35.29 | 33.41 | 37.94 | 5 |
| 131072 | 129.21 | 154.66 | 61.80 | 175.98 | 119.39 | 111.17 | 126.14 | 5 |
| 524288 | 767.82 | 726.35 | 683.22 | 938.65 | 534.87 | 531.44 | 539.23 | 5 |
| 2097152 | 2290.80 | 2251.10 | 2000.81 | 2713.27 | 2033.93 | 1769.39 | 2107.31 | 5 |
| 8388608 | 21667.46 | 18822.60 | 17695.90 | 27001.20 | 3635.82 | 3237.27 | 3761.56 | 5 |

#### Existing Regression Tests

| Test | Mean (ms) | Median (ms) | Min (ms) | Max (ms) | Runs |
|---|---:|---:|---:|---:|---:|
| Triangulation.LargeSmoothContour | 53.00 | 53.00 | 43.00 | 60.00 | 5 |
| Triangulation.LargeConvexContour | 47.80 | 45.00 | 44.00 | 54.00 | 5 |
| Manifold.SimplifyPartialCollapse | 435.60 | 431.00 | 326.00 | 519.00 | 5 |
| Manifold.SimplifyNoOp | 94.80 | 108.00 | 49.00 | 115.00 | 5 |
| Manifold.DeepChainDoesNotOverflowNumLeaves | 3253.80 | 3200.00 | 2962.00 | 3701.00 | 5 |
| Boolean.SmoothExtrusionCrossing | 55.00 | 63.00 | 31.00 | 69.00 | 5 |
| Boolean.ConvexExtrusionCrossing | 105.80 | 116.00 | 63.00 | 134.00 | 5 |
| Boolean.OverlappingZExtrusions | 863.00 | 872.00 | 731.00 | 1026.00 | 5 |
| Boolean.IntersectingVGrooves | 402.80 | 426.00 | 307.00 | 488.00 | 5 |
| Boolean.BatchBoolean | 2.20 | 2.00 | 1.00 | 3.00 | 5 |
| CrossSection.BatchBoolean | 0.20 | 0.00 | 0.00 | 1.00 | 5 |
| CrossSectionComplex.MergeVertsSharedColumns | 29.80 | 31.00 | 19.00 | 39.00 | 5 |
| CrossSectionComplex.MergeVertsGrid | 89.20 | 95.00 | 68.00 | 98.00 | 5 |
| CrossSectionComplex.IncidenceClusterInRandomOrder | 158.20 | 152.00 | 114.00 | 243.00 | 5 |
| CrossSectionComplex.IncidenceParallelDiagonalSlivers | 487.80 | 474.00 | 434.00 | 565.00 | 5 |
| CrossSectionComplex.IncidenceUnevenLayout | 164.00 | 178.00 | 119.00 | 204.00 | 5 |
| CrossSectionComplex.IncidenceBrickWall | 169.00 | 168.00 | 136.00 | 204.00 | 5 |
| CrossSectionComplex.DecomposeContainmentManyHoledParts | 125.60 | 132.00 | 104.00 | 137.00 | 5 |
| CrossSectionComplex.DecomposeContainmentPerforatedPlate | 81.60 | 78.00 | 76.00 | 90.00 | 5 |
| CrossSectionComplex.DecomposeContainmentConcentricRings | 0.00 | 0.00 | 0.00 | 0.00 | 5 |
| CrossSectionComplex.OutEdgesToPolygonsLongLoop2048 | 7.80 | 7.00 | 6.00 | 12.00 | 5 |
| CrossSectionComplex.OutEdgesToPolygonsLongLoop8192 | 7.60 | 8.00 | 6.00 | 9.00 | 5 |
| CrossSectionComplex.OutEdgesToPolygonsManySmallContours | 12.00 | 12.00 | 9.00 | 16.00 | 5 |
| CrossSectionComplex.SweepManySeparatedContours | 52.00 | 55.00 | 37.00 | 66.00 | 5 |
| CrossSectionComplex.SweepManySeparatedContoursRotated90 | 22.20 | 22.00 | 12.00 | 37.00 | 5 |
| CrossSectionComplex.SweepCrossingContours | 50.60 | 50.00 | 31.00 | 69.00 | 5 |
| CrossSectionComplex.SweepManyContoursFewCrossings | 82.80 | 78.00 | 63.00 | 115.00 | 5 |
| CrossSectionComplex.OffsetRoundMergingContours | 31.60 | 34.00 | 18.00 | 42.00 | 5 |
| CrossSectionComplex.OffsetMiterWavyRing | 43.00 | 42.00 | 30.00 | 54.00 | 5 |
| CrossSectionComplex.OffsetMiterCleanupChain | 146.60 | 136.00 | 128.00 | 175.00 | 5 |
| CrossSectionComplex.DifferenceManyContoursFewCrossings | 106.60 | 101.00 | 60.00 | 171.00 | 5 |
| Polygon.Sponge4 | 0.80 | 1.00 | 0.00 | 2.00 | 5 |
| Polygon.Zebra1 | 2.40 | 2.00 | 2.00 | 3.00 | 5 |
| Polygon.Zebra3 | 1589.20 | 1544.00 | 1532.00 | 1674.00 | 5 |

