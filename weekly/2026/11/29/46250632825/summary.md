### Weekly Benchmarks

Commit: `8b54948c7bb71cff20cdaf12c92898a33d183b0c`
Runner: `GitHub Actions 1000090248`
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
| 667 | Intersect12 Q->P | 1650.60 | 0.998 | 622.00 | 1025.20 | 0.00 | 3.40 | 5 |
| 695 | Intersect12 P->Q | 1157.60 | 0.996 | 741.60 | 410.80 | 5.20 | 0.00 | 5 |
| 551 | Intersect12 P->Q | 738.20 | 0.993 | 447.60 | 285.60 | 5.00 | 0.00 | 5 |
| 260 | Intersect12 Q->P | 679.60 | 0.991 | 298.60 | 375.00 | 2.00 | 4.00 | 5 |
| 582 | Intersect12 Q->P | 450.00 | 1.000 | 196.60 | 253.40 | 0.00 | 0.00 | 5 |
| 16 | Intersect12 Q->P | 375.40 | 0.997 | 149.40 | 225.00 | 0.00 | 1.00 | 5 |
| 84 | Intersect12 P->Q | 316.80 | 0.987 | 174.00 | 138.80 | 3.00 | 1.00 | 5 |
| 406 | Intersect12 P->Q | 94.20 | 0.968 | 60.80 | 30.40 | 3.00 | 0.00 | 5 |

Note: phase timings cover `Intersect12` and `Winding03` only; `Intersections (total)` is excluded from the denominator.

#### perfTest Size Sweep

| nTri | Mean (ms) | Median (ms) | Min (ms) | Max (ms) | Peak RSS mean (MB) | Peak RSS min (MB) | Peak RSS max (MB) | Runs |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 1.69 | 1.15 | 1.11 | 3.57 | 4.80 | 4.48 | 5.09 | 5 |
| 2048 | 3.63 | 3.13 | 2.21 | 6.89 | 6.29 | 6.00 | 6.73 | 5 |
| 8192 | 8.99 | 8.87 | 5.80 | 13.69 | 12.55 | 11.28 | 13.78 | 5 |
| 32768 | 28.72 | 20.27 | 17.78 | 44.78 | 34.94 | 29.86 | 37.34 | 5 |
| 131072 | 119.69 | 77.42 | 56.75 | 204.52 | 128.39 | 121.94 | 132.81 | 5 |
| 524288 | 365.54 | 321.25 | 295.05 | 553.83 | 537.73 | 532.80 | 542.89 | 5 |
| 2097152 | 1568.47 | 1553.91 | 1073.17 | 1933.23 | 2036.24 | 1563.59 | 2162.36 | 5 |
| 8388608 | 15558.20 | 14427.80 | 11164.70 | 20545.60 | 3808.47 | 3231.67 | 4124.67 | 5 |

#### Existing Regression Tests

| Test | Mean (ms) | Median (ms) | Min (ms) | Max (ms) | Runs |
|---|---:|---:|---:|---:|---:|
| Triangulation.LargeSmoothContour | 52.60 | 52.00 | 45.00 | 64.00 | 5 |
| Triangulation.LargeConvexContour | 21.00 | 22.00 | 17.00 | 23.00 | 5 |
| Manifold.DeepChainDoesNotOverflowNumLeaves | 2067.40 | 2211.00 | 1760.00 | 2228.00 | 5 |
| Boolean.SmoothExtrusionCrossing | 37.40 | 39.00 | 29.00 | 47.00 | 5 |
| Boolean.ConvexExtrusionCrossing | 75.20 | 73.00 | 57.00 | 102.00 | 5 |
| Boolean.BatchBoolean | 2.40 | 2.00 | 1.00 | 4.00 | 5 |
| CrossSection.BatchBoolean | 0.20 | 0.00 | 0.00 | 1.00 | 5 |
| CrossSectionComplex.MergeVertsSharedColumns | 19.80 | 20.00 | 15.00 | 23.00 | 5 |
| CrossSectionComplex.MergeVertsGrid | 61.80 | 64.00 | 51.00 | 74.00 | 5 |
| CrossSectionComplex.IncidenceClusterInRandomOrder | 130.60 | 122.00 | 115.00 | 163.00 | 5 |
| CrossSectionComplex.IncidenceParallelDiagonalSlivers | 637.80 | 630.00 | 563.00 | 753.00 | 5 |
| CrossSectionComplex.IncidenceUnevenLayout | 146.40 | 152.00 | 117.00 | 173.00 | 5 |
| CrossSectionComplex.IncidenceBrickWall | 186.20 | 192.00 | 151.00 | 215.00 | 5 |
| CrossSectionComplex.OutEdgesToPolygonsLongLoop2048 | 6.60 | 7.00 | 6.00 | 7.00 | 5 |
| CrossSectionComplex.OutEdgesToPolygonsLongLoop8192 | 7.00 | 7.00 | 6.00 | 8.00 | 5 |
| CrossSectionComplex.OutEdgesToPolygonsManySmallContours | 7.60 | 8.00 | 7.00 | 8.00 | 5 |
| CrossSectionComplex.SweepManySeparatedContours | 78.80 | 82.00 | 72.00 | 84.00 | 5 |
| CrossSectionComplex.SweepManySeparatedContoursRotated90 | 31.00 | 29.00 | 27.00 | 38.00 | 5 |
| CrossSectionComplex.SweepCrossingContours | 36.80 | 39.00 | 29.00 | 42.00 | 5 |
| CrossSectionComplex.OffsetRoundMergingContours | 33.40 | 37.00 | 25.00 | 40.00 | 5 |
| CrossSectionComplex.OffsetMiterWavyRing | 36.40 | 36.00 | 29.00 | 44.00 | 5 |
| CrossSectionComplex.OffsetMiterCleanupChain | 126.60 | 136.00 | 98.00 | 151.00 | 5 |
| CrossSectionComplex.DifferenceManyContoursFewCrossings | 113.60 | 117.00 | 92.00 | 139.00 | 5 |
| Polygon.Sponge4 | 0.00 | 0.00 | 0.00 | 0.00 | 5 |
| Polygon.Zebra1 | 2.00 | 2.00 | 2.00 | 2.00 | 5 |
| Polygon.Zebra3 | 1160.00 | 1140.00 | 805.00 | 1572.00 | 5 |

