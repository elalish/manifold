// Copyright 2024 The Manifold Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <algorithm>
#include <cmath>
#ifndef MANIFOLD_NO_FILESYSTEM
#include <filesystem>
#include <fstream>
#endif
#include <limits>

#include "gtest/gtest.h"
#include "manifold/cross_section.h"
#include "manifold/manifold.h"
#include "test.h"

using namespace manifold;

TEST(Smooth, Tetrahedron) {
  Manifold tet = Manifold::Tetrahedron();
  Manifold smooth = tet.CalculateNormals(180).SmoothByNormals();
  int n = 100;
  smooth = smooth.Refine(n);
  ExpectMeshes(smooth, {{2 * n * n + 2, 4 * n * n, 3}});
  EXPECT_NEAR(smooth.Volume(), 17.0, 0.1);
  EXPECT_NEAR(smooth.SurfaceArea(), 32.9, 0.1);

  MeshGL out = smooth.CalculateCurvature(-1, 3).GetMeshGL();
  float maxMeanCurvature = 0;
  for (size_t i = 6; i < out.vertProperties.size(); i += 7) {
    maxMeanCurvature =
        std::max(maxMeanCurvature, std::abs(out.vertProperties[i]));
  }
  EXPECT_NEAR(maxMeanCurvature, 4.73, 0.01);

  if (options.exportModels) WriteTestOBJ("smoothTet.obj", smooth);
}

TEST(Smooth, RefinePreservesMaterialBoundary) {
  MeshGL64 mesh = Manifold::Cube().GetMeshGL64();
  // Only the last triangle has the second material.
  const auto id = Manifold::ReserveIDs(2);
  mesh.runOriginalID = {id, id + 1};
  mesh.runIndex = {0, 33, 36};
  mesh.runFlags = {0, 0};
  const Manifold smooth = Manifold(mesh).CalculateNormals().SmoothByNormals();
  const MeshGL64 out = smooth.Refine(2).GetMeshGL64();
  EXPECT_EQ(out.runOriginalID, mesh.runOriginalID);
  ASSERT_EQ(out.runIndex.size(), 3u);
  EXPECT_EQ(out.runIndex[2] - out.runIndex[1], 4 * 3);
}

TEST(Smooth, RefinePreservesFaceIDs) {
  MeshGL64 mesh = Manifold::Cube().GetMeshGL64();
  for (size_t i = 0; i < mesh.NumTri(); ++i) mesh.faceID.push_back(i);
  const Manifold smooth = Manifold(mesh).CalculateNormals().SmoothByNormals();
  const MeshGL64 out = smooth.Refine(2).GetMeshGL64();
  ASSERT_EQ(out.NumTri(), 4 * mesh.NumTri());
  for (auto id : mesh.faceID) {
    EXPECT_EQ(std::count(out.faceID.begin(), out.faceID.end(), id), 4);
  }
}

TEST(Smooth, RefineQuads) {
  Manifold source = Manifold::Cylinder(2, 1, -1, {12}).CalculateNormals();
  const Box bbox = source.BoundingBox();
  const vec3 size = bbox.Size();
  Manifold cylinder =
      source
          .SetProperties(
              6,
              [bbox, size](double* newProp, vec3 pos, const double* oldProp) {
                for (const int i : {0, 1, 2}) {
                  newProp[i] = oldProp[i];
                  newProp[i + 3] = (pos[i] - bbox.min[i]) / size[i];
                }
              })
          .SmoothByNormals()
          .RefineToLength(0.05)
          .SetProperties(3,
                         [](double* newProp, vec3 pos, const double* oldProp) {
                           for (const int i : {0, 1, 2})
                             newProp[i] = oldProp[i + 3];
                         });
  EXPECT_EQ(cylinder.NumTri(), 16504);
  EXPECT_NEAR(cylinder.Volume(), 2 * kPi, 0.003);
  EXPECT_NEAR(cylinder.SurfaceArea(), 6 * kPi, 0.004);
  const MeshGL out = cylinder.GetMeshGL();
  CheckGL(out);

  const MeshGL baseline = WithPositionColors(cylinder).GetMeshGL();
  EXPECT_EQ(out.NumVert(), baseline.NumVert());
  float maxDiff = 0;
  for (size_t i = 0; i < out.vertProperties.size(); ++i) {
    maxDiff = std::max(
        maxDiff, std::abs(out.vertProperties[i] - baseline.vertProperties[i]));
  }
  // This has a wide tolerance because the triangle colors on the ends are still
  // being stretched out into circular arcs, which introduces unavoidable error.
  EXPECT_LE(maxDiff, 0.07);

  if (options.exportModels) WriteTestOBJ("refineQuads.obj", cylinder);
}

TEST(Smooth, TruncatedCone) {
  Manifold cone = Manifold::Cylinder(5, 10, 5, {12});
  Manifold smooth = cone.CalculateNormals()
                        .SmoothByNormals()
                        .RefineToLength(0.5)
                        .CalculateNormals();
  EXPECT_NEAR(smooth.Volume(), 1020.90, 0.01);
  EXPECT_NEAR(smooth.SurfaceArea(), 737.64, 0.01);
  CheckGL(smooth, false);

  if (options.exportModels) WriteTestOBJ("smoothTruncatedCone.obj", smooth);
}

TEST(Smooth, ToLength) {
  Manifold cone = Manifold::Extrude(
      CrossSection::Circle(10, {10}).Translate({10, 0}).ToPolygons(), 2, 0, 0,
      {0, 0});
  cone += cone.Scale({1, 1, -5});
  EXPECT_EQ(cone.NumVert(), 11);
  Manifold smooth =
      cone.CalculateNormals(180).SmoothByNormals().RefineToLength(0.1);
  ExpectMeshes(smooth, {{85250, 170496, 3}});
  EXPECT_NEAR(smooth.Volume(), 4570, 1);
  EXPECT_NEAR(smooth.SurfaceArea(), 1348, 1);

  MeshGL out = smooth.CalculateCurvature(-1, 3).GetMeshGL();
  float maxMeanCurvature = 0;
  for (size_t i = 6; i < out.vertProperties.size(); i += 7) {
    maxMeanCurvature =
        std::max(maxMeanCurvature, std::abs(out.vertProperties[i]));
  }
  EXPECT_NEAR(maxMeanCurvature, 1.63, 0.01);

  if (options.exportModels) WriteTestOBJ("smoothToLength.obj", smooth);
}

TEST(Smooth, Sphere) {
  int n[5] = {4, 8, 16, 32, 64};
  // Tests vertex precision of interpolation
  double precision[5] = {0.04, 0.015, 0.003, 0.0005, 0.00006};
  for (int i = 0; i < 5; ++i) {
    Manifold sphere = Manifold::Sphere(1, {n[i]});
    // Refine(3*x) makes a center point, which is the worst case.
    Manifold smoothed =
        sphere.CalculateNormals(180).SmoothByNormals().Refine(6);
    // Refine(3*x) puts a center point in the triangle, which is the worst
    // case.
    MeshGL64 out = smoothed.GetMeshGL64();
    const int numVert = out.NumVert();
    double maxR2 = 0;
    double minR2 = 2;
    for (int v = 0; v < numVert; ++v) {
      const vec3 a = out.GetVertPos(v);
      const double r2 = dot(a, a);
      maxR2 = std::max(maxR2, r2);
      minR2 = std::min(minR2, r2);
    }
    EXPECT_NEAR(std::sqrt(minR2), 1, precision[i]);
    EXPECT_NEAR(std::sqrt(maxR2), 1, precision[i]);
  }
}

TEST(Smooth, Precision) {
  // Tests face tolerance of refinement
  const double tolerance = 0.001;
  const double radius = 10;
  const double height = 10;
  Manifold cylinder = Manifold::Cylinder(height, radius, radius, {8});
  Manifold smoothed =
      cylinder.CalculateNormals().SmoothByNormals().RefineToTolerance(
          tolerance);
  // Makes an edge bisector, which is the worst case.
  MeshGL64 out = smoothed.Refine(2).GetMeshGL64();
  const int numVert = out.NumVert();
  double maxR2 = 0;
  double minR2 = 2 * radius * radius;
  for (int v = 0; v < numVert; ++v) {
    const vec3 a = out.GetVertPos(v);
    const vec2 a1(a);
    // Ignore end caps.
    const double r2 = (std::abs(a.z) < 0.001 || std::abs(a.z - height) < 0.001)
                          ? radius * radius
                          : la::dot(a1, a1);
    maxR2 = std::max(maxR2, r2);
    minR2 = std::min(minR2, r2);
  }
  EXPECT_NEAR(std::sqrt(minR2), radius - tolerance, 1e-4);
  EXPECT_NEAR(std::sqrt(maxR2), radius, 1e-8);
  EXPECT_EQ(smoothed.NumTri(), 8152);
  if (options.exportModels) WriteTestOBJ("refineCylinder.obj", smoothed);
}

TEST(Smooth, FacetedNormals) {
  // calculateNormals with minSharpAngle=0 should produce a faceted result
  // where smoothing and refinement do not change the volume or surface area.
  // Regression test for https://github.com/elalish/manifold/issues/1577
  Manifold cylinder = Manifold::Cylinder(10, 10);
  Manifold faceted =
      cylinder.CalculateNormals(0).SmoothByNormals().RefineToLength(0.1);
  EXPECT_EQ(faceted.Status(), Manifold::Error::NoError);
  EXPECT_FLOAT_EQ(cylinder.Volume(), faceted.Volume());
  EXPECT_FLOAT_EQ(cylinder.SurfaceArea(), faceted.SurfaceArea());

  // The fix must survive rotation and translation, which change the face
  // normals and shift the dot products into different float neighborhoods.
  Manifold rotated = cylinder.Rotate(30, 45, 60).Translate({5, 10, 15});
  Manifold facetedRot =
      rotated.CalculateNormals(0).SmoothByNormals().RefineToLength(0.1);
  EXPECT_EQ(facetedRot.Status(), Manifold::Error::NoError);
  EXPECT_FLOAT_EQ(rotated.Volume(), facetedRot.Volume());
  EXPECT_FLOAT_EQ(rotated.SurfaceArea(), facetedRot.SurfaceArea());
}

TEST(Smooth, NormalTransform) {
  Manifold cube1 = Manifold::Cube().Rotate(30).CalculateNormals();
  Manifold cube2 =
      Manifold::Cube().CalculateNormals().Rotate(30).Translate({3, 0, 0});
  Manifold combo = cube1 + cube2;
  Manifold out1 = combo.SmoothByNormals().Refine(10);
  EXPECT_FLOAT_EQ(out1.Volume(), 2);
  EXPECT_FLOAT_EQ(out1.SurfaceArea(), 12);
  Manifold out2 = Manifold(combo.GetMeshGL()).SmoothByNormals().Refine(10);
  EXPECT_FLOAT_EQ(out2.Volume(), 2);
  EXPECT_FLOAT_EQ(out2.SurfaceArea(), 12);
}

TEST(Smooth, NormalTransformExponentRange) {
  const Manifold source =
      Manifold::Cube().Rotate(17, 29, 43).CalculateNormals();
  const MeshGL64 reference = source.GetMeshGL64();
  for (const int exponent : {0, -500, -400, 400, 500}) {
    for (const vec3 ratios : {vec3(1), vec3(2, 3, 4)}) {
      SCOPED_TRACE(testing::Message() << exponent << ", " << ratios.x << ", "
                                      << ratios.y << ", " << ratios.z);
      const vec3 scale = ratios * std::ldexp(1.0, exponent);
      const Manifold scaled = source.Scale(scale);
      const MeshGL64 mesh = scaled.GetMeshGL64();
      ASSERT_EQ(mesh.NumVert(), reference.NumVert());
      ASSERT_EQ(mesh.numProp, reference.numProp);
      for (size_t vertex = 0; vertex < mesh.NumVert(); ++vertex) {
        const size_t start = vertex * mesh.numProp + 3;
        const vec3 normal(mesh.vertProperties[start],
                          mesh.vertProperties[start + 1],
                          mesh.vertProperties[start + 2]);
        const vec3 original(reference.vertProperties[start],
                            reference.vertProperties[start + 1],
                            reference.vertProperties[start + 2]);
        const vec3 expected = la::normalize(original / ratios);
        EXPECT_NEAR(la::length(normal - expected), 0, 1e-12);
      }
      const Manifold restored = scaled.Scale(vec3(1) / scale);
      EXPECT_EQ(restored.Status(), Manifold::Error::NoError);
      EXPECT_NEAR(restored.Volume(), source.Volume(), 1e-12);
      EXPECT_TRUE(restored.MatchesTriNormals());
    }
  }
}

TEST(Smooth, ComposedNormalTransformExponentRange) {
  const Manifold source =
      Manifold::Cube().Rotate(17, 29, 43).CalculateNormals();
  for (const int exponent : {0, -500, -400, 400, 500}) {
    SCOPED_TRACE(exponent);
    const double scale = std::ldexp(1.0, exponent);
    const Manifold combined = source.Scale(vec3(scale)) +
                              source.Translate({3, 0, 0}).Scale(vec3(scale));
    // Realize the disjoint-union path before undoing the scale.
    EXPECT_EQ(combined.NumTri(), 2 * source.NumTri());
    const Manifold restored = combined.Scale(vec3(1.0 / scale));
    EXPECT_EQ(restored.Status(), Manifold::Error::NoError);
    EXPECT_NEAR(restored.Volume(), 2 * source.Volume(), 1e-12);
    EXPECT_TRUE(restored.MatchesTriNormals());
    const MeshGL64 mesh = restored.GetMeshGL64();
    ASSERT_EQ(mesh.numProp, 6);
    for (size_t vertex = 0; vertex < mesh.NumVert(); ++vertex) {
      const size_t start = vertex * mesh.numProp + 3;
      const vec3 normal(mesh.vertProperties[start],
                        mesh.vertProperties[start + 1],
                        mesh.vertProperties[start + 2]);
      EXPECT_NEAR(la::length(normal), 1, 1e-12);
    }
  }
}

TEST(Smooth, SingularNormalTransform) {
  const Manifold source = Manifold::Cube().CalculateNormals();
  for (const mat3x4& transform :
       {mat3x4(vec3(0.0), vec3(0.0), vec3(0.0), vec3(0.0)),
        mat3x4({1, 0, 0}, {0, 1, 0}, {0, 0, 0}, {0, 0, 0}),
        mat3x4({1, -8, -7}, {-5, -7, -12}, {3, 8, 11}, {0, 0, 0})}) {
    const MeshGL64 mesh = source.Transform(transform).GetMeshGL64();
    ASSERT_GT(mesh.NumVert(), 0);
    for (size_t vertex = 0; vertex < mesh.NumVert(); ++vertex) {
      for (int axis = 0; axis < 3; ++axis)
        EXPECT_EQ(mesh.vertProperties[vertex * mesh.numProp + 3 + axis], 0);
    }
  }
}

TEST(Smooth, NormalTransformWideAnisotropy) {
  const Manifold source = Manifold::Cube().CalculateNormals();
  const MeshGL64 reference = source.GetMeshGL64();
  for (const double scale : {1e-200, 1e200}) {
    const MeshGL64 mesh = source.Scale({scale, 1.0 / scale, 1}).GetMeshGL64();
    ASSERT_EQ(mesh.NumVert(), reference.NumVert());
    for (size_t vertex = 0; vertex < mesh.NumVert(); ++vertex) {
      const size_t zNormal = vertex * mesh.numProp + 5;
      if (std::abs(reference.vertProperties[zNormal]) == 1) {
        EXPECT_EQ(mesh.vertProperties[zNormal],
                  reference.vertProperties[zNormal]);
      }
    }
  }
}

TEST(Smooth, MissingNormals) {
  Manifold tetNorm = Manifold::Tetrahedron().CalculateNormals();
  Manifold diff = tetNorm - Manifold::Tetrahedron().Translate(vec3(0.5));
  Manifold out = diff.SmoothByNormals().Refine(10);
  EXPECT_NEAR(out.Volume(), 2.46, 0.01);
  EXPECT_NEAR(out.SurfaceArea(), 12.45, 0.01);
  if (options.exportModels) WriteTestOBJ("missingNormals.obj", out);
}

TEST(Smooth, MissingNormalChannels) {
  const Manifold cube = Manifold::Cube();
  // Fewer than three properties means no normal slot, equivalent to an
  // explicitly-zero normal slot. This guards GetNormal's short-circuit before
  // it reads properties 0..2.
  const double zeroNormals =
      cube.SetProperties(3, nullptr).SmoothByNormals().Refine(4).Volume();
  EXPECT_DOUBLE_EQ(cube.SmoothByNormals().Refine(4).Volume(), zeroNormals);
}

TEST(Smooth, GetMeshGLNormalizesNormals) {
  // Interpolation and a non-uniform transform both leave recorded normals
  // non-unit before GetMeshGL converts them into graphics output.
  const Manifold ellipsoid =
      Manifold::Sphere(1, {8}).CalculateNormals().Scale({2, 3, 4});
  const Manifold source = ellipsoid + ellipsoid.Translate({1, 0, 0});
  auto check = [](const auto& mesh, double tolerance) {
    ASSERT_GE(mesh.numProp, 6);
    ASSERT_GT(mesh.NumVert(), 0u);
    ASSERT_TRUE(mesh.HasNormals(0));
    for (size_t vert = 0; vert < mesh.NumVert(); ++vert) {
      const vec3 normal(mesh.vertProperties[vert * mesh.numProp + 3],
                        mesh.vertProperties[vert * mesh.numProp + 4],
                        mesh.vertProperties[vert * mesh.numProp + 5]);
      EXPECT_NEAR(la::length(normal), 1.0, tolerance);
    }
  };
  check(source.GetMeshGL(), 1e-5);
  check(source.GetMeshGL64(), 1e-12);
}

TEST(Smooth, MissingNormalsCone) {
  Manifold cone = Manifold::Cylinder(5, 10, 7, {6}).CalculateNormals(60);
  Manifold peak = Manifold::Cylinder(4, 7, 0, {6});
  Manifold biCone = cone + peak.Translate({0, 0, 5});
  Manifold out = biCone.SmoothByNormals().RefineToTolerance(0.01);
  EXPECT_NEAR(out.Volume(), 1480, 1);
  EXPECT_NEAR(out.SurfaceArea(), 828, 1);
  if (options.exportModels) WriteTestOBJ("missingNormalsCone.obj", out);
}

TEST(Smooth, OperandOrder) {
  auto mk = [](bool unique) {
    Manifold a = Manifold::Sphere(10, {16}).Scale({3, 1, 1});
    Manifold b = Manifold::Sphere(6, {16});
    if (unique) {
      a = a.AsOriginal();
      b = b.AsOriginal();
    }
    a = a.CalculateNormals(180).Rotate(0, 0, 45);
    b = b.Rotate(60, 0, 0).Translate({0, 0, 9});
    return std::make_pair(a, b);
  };
  auto smooth = [](const Manifold& m) {
    return m.SmoothByNormals().RefineToTolerance(0.01);
  };

  auto [a, b] = mk(false);
  auto [ua, ub] = mk(true);

  Manifold ref = smooth(ua + ub);
  Manifold good = smooth(a + b);
  Manifold bad = smooth(b + a);

  EXPECT_NEAR(good.Volume(), ref.Volume(), 0.01 * ref.Volume());
  EXPECT_NEAR(good.SurfaceArea(), ref.SurfaceArea(), 0.01 * ref.SurfaceArea());
  EXPECT_NEAR(bad.Volume(), ref.Volume(), 0.01 * ref.Volume());
  EXPECT_NEAR(bad.SurfaceArea(), ref.SurfaceArea(), 0.01 * ref.SurfaceArea());
  if (options.exportModels) {
    WriteTestOBJ("operandOrderRef.obj", ref);
    WriteTestOBJ("operandOrderGood.obj", good);
    WriteTestOBJ("operandOrderBad.obj", bad);
  }
}

TEST(Smooth, Fillet) {
  float depth = 3;
  float radius = 10;
  float filletScale = 1 + depth / radius;
  Manifold cylinder = Manifold::Cylinder(20, radius, radius, {6}, true)
                          .AsOriginal()
                          .CalculateNormals(80)
                          .Rotate(20);
  CrossSection section = cylinder.Slice(0);
  Manifold chamfer =
      Manifold::Extrude(section.Simplify().ToPolygons(), depth, 0, 0,
                        vec2(filletScale, 1.1 * filletScale))
          .Mirror({0, 0, 1});
  EXPECT_EQ(chamfer.NumTri(), 20);
  Manifold base = Manifold::Cylinder(10, 15, 15, {6})
                      .Translate({0, 0, -10 - depth})
                      .Scale({1, 1.2, 1})
                      .CalculateNormals(80);
  Manifold chamfered = cylinder + chamfer + base;
  EXPECT_EQ(chamfered.NumTri(), 56);
  Manifold fillet = chamfered.SmoothByNormals().RefineToTolerance(0.01);
  EXPECT_EQ(fillet.Status(), Manifold::Error::NoError);
  EXPECT_NEAR(fillet.Volume(), 12805, 1);
  EXPECT_NEAR(fillet.SurfaceArea(), 3452, 1);
  if (options.exportModels) WriteTestOBJ("fillet.obj", fillet);
}

TEST(Smooth, Fillet2) {
  float depth = 3;
  float radius = 10;
  float filletScale = 1 + depth / radius;
  Manifold cylinder = Manifold::Cylinder(40, radius, radius, {6}, true)
                          .AsOriginal()
                          .Rotate(0, 30)
                          .CalculateNormals(80);
  CrossSection section = cylinder.Slice(0);

  Manifold chamfer = Manifold::Extrude(section.Simplify().ToPolygons(), depth,
                                       0, 0, vec2(1.3, 1.2))
                         .Mirror({0, 0, 1});
  EXPECT_EQ(chamfer.NumTri(), 20);
  Manifold base = Manifold::Cube(vec3(40), true)
                      .Translate({0, 0, -20 - depth})
                      .CalculateNormals();
  Manifold chamfered = cylinder + chamfer + base;
  EXPECT_EQ(chamfered.NumTri(), 48);
  Manifold fillet = chamfered.SmoothByNormals().RefineToTolerance(0.01);
  EXPECT_EQ(fillet.Status(), Manifold::Error::NoError);
  EXPECT_NEAR(fillet.Volume(), 71507, 1);
  EXPECT_NEAR(fillet.SurfaceArea(), 10936, 1);
  if (options.exportModels) WriteTestOBJ("fillet2.obj", fillet);
}

TEST(Smooth, Manual) {
  // Unit Octahedron
  const auto oct = Manifold::Sphere(1, {4});
  MeshGL smooth = oct.CalculateNormals(180).SmoothByNormals().GetMeshGL();
  // Sharpen the edge from vert 4 to 5
  smooth.halfedgeTangent[4 * 6 + 3] = 0;
  smooth.halfedgeTangent[4 * 22 + 3] = 0;
  smooth.halfedgeTangent[4 * 16 + 3] = 0;
  smooth.halfedgeTangent[4 * 18 + 3] = 0;
  Manifold interp(smooth);
  interp = interp.Refine(100);

  ExpectMeshes(interp, {{40002, 80000, 3}});
  EXPECT_NEAR(interp.Volume(), 3.74, 0.01);
  EXPECT_NEAR(interp.SurfaceArea(), 11.78, 0.01);

  if (options.exportModels) {
    interp = interp.CalculateCurvature(-1, 3).SetProperties(
        3, [](double* newProp, vec3 pos, const double* oldProp) {
          const vec3 red(1, 0, 0);
          const vec3 purple(1, 0, 1);
          vec3 color = la::lerp(purple, red, smoothstep(0.0, 2.0, oldProp[3]));
          for (const int i : {0, 1, 2}) newProp[i] = color[i];
        });
    WriteTestOBJ("manual.obj", interp);
  }
}

TEST(Smooth, ExportTangentsFollowTriangleRuns) {
  const Manifold sphere =
      Manifold::Sphere(1, {12}).CalculateNormals(180).SmoothByNormals();
  const Manifold ellipsoid = sphere.Scale({1, 2, 3}).Translate({6, 0, 0});
  const Manifold tetrahedron =
      Manifold::Tetrahedron().CalculateNormals(180).SmoothByNormals().Translate(
          {-6, 0, 0});
  const std::vector<Manifold> cases = {
      sphere,
      ellipsoid,
      Manifold::BatchBoolean({sphere, ellipsoid}, OpType::Add),
      Manifold::BatchBoolean({ellipsoid, sphere}, OpType::Add),
      Manifold::BatchBoolean({ellipsoid, tetrahedron, sphere}, OpType::Add),
      Manifold::BatchBoolean(
          {ellipsoid, Manifold::Cube().Translate({-5, 0, 0})}, OpType::Add)};

  for (size_t i = 0; i < cases.size(); ++i) {
    SCOPED_TRACE(i);
    const Manifold& source = cases[i];
    const Manifold expected = source.Refine(3);
    ASSERT_EQ(expected.Status(), Manifold::Error::NoError);
    const auto check = [&](const auto& mesh, double tolerance) {
      const Manifold restored(mesh);
      ASSERT_EQ(restored.Status(), Manifold::Error::NoError);
      const Manifold actual = restored.Refine(3);
      ASSERT_EQ(actual.Status(), Manifold::Error::NoError);
      EXPECT_EQ(actual.NumTri(), expected.NumTri());
      EXPECT_NEAR(actual.Volume(), expected.Volume(), tolerance);
      EXPECT_NEAR(actual.SurfaceArea(), expected.SurfaceArea(), tolerance);
      const Manifold extra = actual - expected;
      const Manifold missing = expected - actual;
      ASSERT_EQ(extra.Status(), Manifold::Error::NoError);
      ASSERT_EQ(missing.Status(), Manifold::Error::NoError);
      EXPECT_NEAR(extra.Volume(), 0, tolerance);
      EXPECT_NEAR(missing.Volume(), 0, tolerance);
    };
    check(source.GetMeshGL(), 1e-4);
    check(source.GetMeshGL64(), 1e-9);
  }
}

TEST(Smooth, DisjointPlainMeshesRefineLinearly) {
  for (const Manifold& shape :
       {Manifold::Cube(vec3(1, 2, 3)),
        Manifold::Cube(vec3(1, 2, 3)).Rotate(12, 23, 34).Mirror({1, 0, 0}),
        Manifold::Tetrahedron()}) {
    const Manifold source =
        shape.SetProperties(3, [](double* prop, vec3 pos, const double*) {
          for (int axis : {0, 1, 2}) prop[axis] = pos[axis];
        });
    const auto original = source.GetMeshGL64();
    ASSERT_TRUE(original.halfedgeTangent.empty());
    for (bool evaluated : {false, true}) {
      for (int count : {2, 4}) {
        SCOPED_TRACE(testing::Message()
                     << count << " inputs, evaluated=" << evaluated);
        std::vector<Manifold> parts;
        for (int i = 0; i < count; ++i) {
          parts.push_back(source.Translate({10.0 * i, 0, 0}));
          if (evaluated) parts.back().GetMeshGL64();
        }
        parts.push_back(Manifold());
        const Manifold joined = Manifold::BatchBoolean(parts, OpType::Add);
        ASSERT_EQ(joined.Status(), Manifold::Error::NoError);
        EXPECT_TRUE(joined.GetMeshGL64().halfedgeTangent.empty());
        EXPECT_TRUE(joined.GetMeshGL().halfedgeTangent.empty());
        for (const Manifold& refined :
             {joined.Refine(3), joined.RefineToLength(0.3),
              joined.RefineToTolerance(0.01)}) {
          ASSERT_EQ(refined.Status(), Manifold::Error::NoError);
          const auto mesh = refined.GetMeshGL64();
          ASSERT_EQ(mesh.numProp, 6);
          double maxError = 0;
          for (size_t i = 0; i < mesh.NumVert(); ++i) {
            // The per-part translation changes x only. Linear interpolation
            // must keep y/z position properties aligned with the geometry.
            const double* prop = &mesh.vertProperties[i * mesh.numProp];
            maxError = std::max({maxError, std::abs(prop[1] - prop[4]),
                                 std::abs(prop[2] - prop[5])});
          }
          EXPECT_LT(maxError, 1e-12);
          EXPECT_NEAR(refined.Volume(), joined.Volume(), 1e-9);
          EXPECT_NEAR(refined.SurfaceArea(), joined.SurfaceArea(), 1e-9);
        }
      }
    }
    EXPECT_EQ(source.GetMeshGL64().vertProperties, original.vertProperties);
    EXPECT_TRUE(source.GetMeshGL64().halfedgeTangent.empty());
  }
}

TEST(Smooth, ComposeKeepsExplicitZeroTangents) {
  MeshGL64 mesh = Manifold::Cube().AsOriginal().GetMeshGL64();
  mesh.halfedgeTangent.resize(4 * mesh.triVerts.size(), 0.0);
  const Manifold explicitTangents(mesh);
  const auto joined = Manifold::BatchBoolean(
      {Manifold::Cube().Translate({-3, 0, 0}), explicitTangents,
       explicitTangents.Translate({3, 0, 0})},
      OpType::Add);
  ASSERT_EQ(joined.Status(), Manifold::Error::NoError);
  const auto result = joined.GetMeshGL64();
  ASSERT_EQ(result.halfedgeTangent.size(), 4 * result.triVerts.size());
  ASSERT_EQ(mesh.runOriginalID.size(), 1u);
  ASSERT_EQ(result.runIndex.size(), result.runOriginalID.size() + 1);
  size_t checked = 0;
  for (size_t run = 0; run < result.runOriginalID.size(); ++run) {
    if (result.runOriginalID[run] != mesh.runOriginalID[0]) continue;
    for (size_t i = 4 * result.runIndex[run]; i < 4 * result.runIndex[run + 1];
         ++i) {
      EXPECT_EQ(result.halfedgeTangent[i], 0.0);
      ++checked;
    }
  }
  EXPECT_EQ(checked, 2 * mesh.halfedgeTangent.size());
}

TEST(Smooth, InvalidTangents) {
  Manifold cube = Manifold::Cube().CalculateNormals(180).SmoothByNormals();
  MeshGL withTangents = cube.GetMeshGL();
  size_t sizeHalfedges = withTangents.halfedgeTangent.size();
  for (size_t i = (sizeHalfedges / 8) * 4 + 3; i < sizeHalfedges; i += 4) {
    // mark the second half of the tangents as missing, which is incorrect.
    withTangents.halfedgeTangent[i] = -1;
  }
  Manifold cube2(withTangents);
  Manifold smooth = cube2.Refine(10);
  EXPECT_EQ(smooth.Status(), Manifold::Error::InvalidTangents);
}

TEST(Smooth, Mirrored) {
  const auto tet = Manifold::Tetrahedron().Scale({1, 2, 3});
  Manifold smooth = tet.CalculateNormals().SmoothByNormals();
  Manifold mirror = smooth.Scale({-2, 2, 2}).Refine(10);
  smooth = smooth.Refine(10).Scale({2, 2, 2});

  EXPECT_NEAR(smooth.Volume(), mirror.Volume(), 0.1);
  EXPECT_NEAR(smooth.SurfaceArea(), mirror.SurfaceArea(), 0.1);

  if (options.exportModels) WriteTestOBJ("smoothMirrored.obj", mirror);
}

TEST(Smooth, Csaszar) {
  Manifold csaszar(Csaszar());
  csaszar = csaszar.CalculateNormals(180).SmoothByNormals().Refine(100);
  ExpectMeshes(csaszar, {{70000, 140000, 3}});
  EXPECT_NEAR(csaszar.Volume(), 74757, 10);
  EXPECT_NEAR(csaszar.SurfaceArea(), 11313, 10);

  if (options.exportModels) WriteTestOBJ("smoothCsaszar.obj", csaszar);
}

vec4 CircularTangent(const vec3& tangent, const vec3& edgeVec) {
  const vec3 dir = la::normalize(tangent);

  double weight = std::abs(la::dot(dir, la::normalize(edgeVec)));
  if (weight == 0) {
    weight = 1;
  }
  // Quadratic weighted bezier for circular interpolation
  const vec4 bz2 = weight * vec4(dir * la::length(edgeVec) / (2 * weight), 1);
  // Equivalent cubic weighted bezier
  const vec4 bz3 = la::lerp(vec4(0, 0, 0, 1), bz2, 2 / 3.0);
  // Convert from homogeneous form to geometric form
  return vec4(vec3(bz3) / bz3.w, bz3.w);
}

TEST(Smooth, Torus) {
  MeshGL64 torusMesh =
      Manifold::Revolve(
          CrossSection::Circle(1, {8}).Translate({2, 0}).ToPolygons(), {6})
          .GetMeshGL64();
  const int numTri = torusMesh.NumTri();

  // Create correct toroidal halfedge tangents - SmoothOut() is too generic to
  // do this perfectly.
  torusMesh.halfedgeTangent.resize(4 * 3 * numTri);
  for (int tri = 0; tri < numTri; ++tri) {
    const auto triVerts = torusMesh.GetTriVerts(tri);
    for (const int i : {0, 1, 2}) {
      vec4 tangent;
      const vec3 v = torusMesh.GetVertPos(triVerts[i]);
      const vec3 v1 = torusMesh.GetVertPos(triVerts[(i + 1) % 3]);
      const vec3 edge = v1 - v;
      if (edge.z == 0) {
        vec3 tan(v.y, -v.x, 0);
        tan *= la::dot(tan, edge) < 0 ? -1.0 : 1.0;
        tangent = CircularTangent(tan, edge);
      } else if (std::abs(la::determinant(mat2(vec2(v), vec2(edge)))) < 1e-5) {
        const double theta = std::asin(v.z);
        vec2 xy(v);
        const double r = la::length(xy);
        xy = xy / r * v.z * (r > 2 ? -1.0 : 1.0);
        vec3 tan(xy.x, xy.y, std::cos(theta));
        tan *= la::dot(tan, edge) < 0 ? -1.0 : 1.0;
        tangent = CircularTangent(tan, edge);
      } else {
        tangent = {0, 0, 0, -1};
      }
      const int e = 3 * tri + i;
      for (const int j : {0, 1, 2, 3})
        torusMesh.halfedgeTangent[4 * e + j] = tangent[j];
    }
  }

  Manifold smooth = Manifold(torusMesh)
                        .RefineToLength(0.1)
                        .CalculateNormals()
                        .CalculateCurvature(-1, 3);
  MeshGL out = smooth.GetMeshGL();
  float maxMeanCurvature = 0;
  for (size_t i = 0; i < out.vertProperties.size(); i += 7) {
    vec3 v(out.vertProperties[i], out.vertProperties[i + 1],
           out.vertProperties[i + 2]);
    vec3 p(v.x, v.y, 0);
    p = la::normalize(p) * 2.0;
    double r = la::length(v - p);
    ASSERT_NEAR(r, 1, 0.006);
    maxMeanCurvature =
        std::max(maxMeanCurvature, std::abs(out.vertProperties[i + 6]));
  }
  EXPECT_NEAR(maxMeanCurvature, 1.63, 0.01);

  if (options.exportModels) WriteTestOBJ("smoothTorus.obj", smooth);
}

TEST(Smooth, SDF) {
  const double r = 10;
  const double extra = 2;

  auto sphericalGyroid = [r](vec3 p) {
    const double gyroid =
        cos(p.x) * sin(p.y) + cos(p.y) * sin(p.z) + cos(p.z) * sin(p.x);
    const double d = la::min(0.0, r - la::length(p));
    return gyroid - d * d / 2;
  };

  auto gradient = [r](vec3 pos) {
    const double rad = la::length(pos);
    const double d = la::min(0.0, r - rad) / (rad > 0 ? rad : 1);
    const vec3 sphereGrad = d * pos;
    const vec3 gyroidGrad(cos(pos.z) * cos(pos.x) - sin(pos.x) * sin(pos.y),
                          cos(pos.x) * cos(pos.y) - sin(pos.y) * sin(pos.z),
                          cos(pos.y) * cos(pos.z) - sin(pos.z) * sin(pos.x));
    return gyroidGrad + sphereGrad;
  };

  auto error = [sphericalGyroid](double* newProp, vec3 pos,
                                 const double* oldProp) {
    newProp[0] = std::abs(sphericalGyroid(pos));
  };

  Manifold gyroid = Manifold::LevelSet(
      sphericalGyroid, {vec3(-r - extra), vec3(r + extra)}, 0.5, 0, 0.00001);

  EXPECT_LT(gyroid.NumTri(), 76000);

  Manifold interpolated = gyroid.Refine(3).SetProperties(1, error);

  Manifold smoothed = gyroid
                          .SetNormals([gradient](vec3 pos, const double*) {
                            return -la::normalize(gradient(pos));
                          })
                          .SmoothByNormals()
                          .RefineToLength(0.1)
                          .SetProperties(1, error);

  MeshGL out = smoothed.GetMeshGL();
  EXPECT_NEAR(GetMaxProperty(out, 3), 0, 0.035);
  EXPECT_NEAR(GetMaxProperty(interpolated.GetMeshGL(), 3), 0, 0.083);

  if (options.exportModels) WriteTestOBJ("smoothGyroid.obj", smoothed);
}

// Normals are read in the current frame, however they were written.
TEST(Smooth, NormalsAfterRotation) {
  const Manifold ball = Manifold::Sphere(1, {12}).Rotate(30, 50, 0);
  const auto radius = [](const Manifold& smooth) {
    const MeshGL64 mesh = smooth.Refine(6).GetMeshGL64();
    vec2 range(std::numeric_limits<double>::infinity(), 0);
    for (size_t v = 0; v < mesh.NumVert(); ++v) {
      const double r = la::length(mesh.GetVertPos(v));
      range = {std::min(range.x, r), std::max(range.y, r)};
    }
    return range;
  };
  const auto check = [&](const Manifold& withNormals) {
    const vec2 range = radius(withNormals.SmoothByNormals());
    EXPECT_NEAR(range.x, 1, 0.01);
    EXPECT_NEAR(range.y, 1, 0.01);
  };
  check(ball.SetNormals([](vec3 pos, const double*) { return pos; }));
  check(ball.SetProperties(3, [](double* newProp, vec3 pos, const double*) {
    for (const int i : {0, 1, 2}) newProp[i] = pos[i];
  }));
}

TEST(Smooth, RefineInvalid) {
  const Manifold cube = Manifold::Cube();
  for (const double length : {0.0, -0.0, std::nan("")}) {
    EXPECT_EQ(cube.RefineToLength(length).Status(),
              Manifold::Error::InvalidConstruction);
  }
  EXPECT_EQ(
      cube.RefineToLength(std::numeric_limits<double>::infinity()).NumTri(),
      cube.NumTri());

  const Manifold smooth = cube.CalculateNormals(30).SmoothByNormals();
  for (const double tolerance : {0.0, -0.0, std::nan("")}) {
    EXPECT_EQ(smooth.RefineToTolerance(tolerance).Status(),
              Manifold::Error::InvalidConstruction);
  }
  EXPECT_EQ(smooth.RefineToTolerance(std::numeric_limits<double>::infinity())
                .NumTri(),
            smooth.NumTri());
}

TEST(Smooth, RefineTooLarge) {
  const Manifold cube = Manifold::Cube();
  EXPECT_EQ(cube.RefineToLength(1e-9).Status(),
            Manifold::Error::ResultTooLarge);
  EXPECT_EQ(cube.RefineToLength(1e-300).Status(),
            Manifold::Error::ResultTooLarge);
  EXPECT_EQ(cube.Refine(1 << 20).Status(), Manifold::Error::ResultTooLarge);
  const Manifold smooth =
      Manifold::Cylinder(1, 1, 1, {8}).CalculateNormals().SmoothByNormals();
  ASSERT_GT(smooth.RefineToTolerance(0.01).NumTri(), smooth.NumTri());
  EXPECT_EQ(smooth.RefineToTolerance(1e-30).Status(),
            Manifold::Error::ResultTooLarge);
}

TEST(Smooth, RefinePropertiesTooLarge) {
  const Manifold props =
      Manifold::Cube().SetProperties(1000, [](double*, vec3, const double*) {});
  EXPECT_EQ(props.Refine(1000).Status(), Manifold::Error::ResultTooLarge);
}

TEST(Smooth, SphereTooLarge) {
  EXPECT_EQ(Manifold::Sphere(1, {1 << 20}).Status(),
            Manifold::Error::ResultTooLarge);
}

TEST(Smooth, RefineFlatTriangles) {
  // The wedge's caps are long, nearly flat triangles.
  const Manifold wedge = Manifold::Extrude({{{0, 0}, {2, 0}, {1, 1e-3}}}, 1e-3);
  const Manifold refined = wedge.RefineToLength(7e-5);
  EXPECT_EQ(refined.Status(), Manifold::Error::NoError);
  EXPECT_GT(refined.NumTri(), 1000000);
}

TEST(Smooth, RefineLongEdges) {
  // 46342 divisions per long edge, where squaring an int division count
  // overflows.
  const Manifold refined =
      Manifold::Cube({46342, 1, 1}, true).RefineToLength(1);
  EXPECT_EQ(refined.Status(), Manifold::Error::NoError);
  EXPECT_NEAR(refined.Volume(), 46342, 1e-6);
  EXPECT_EQ(refined.Genus(), 0);
  EXPECT_GT(refined.NumTri(), 1112208);
}

namespace {

Manifold WithSourceCoordinates(const Manifold& source, double tag) {
  return source.SetProperties(
      4, [tag](double* properties, vec3 position, const double*) {
        for (int i = 0; i < 3; ++i) properties[i] = position[i];
        properties[3] = tag;
      });
}

Manifold RefineJoinInput(const Manifold& source, int method) {
  if (method == 0) return source.Refine(3);
  if (method == 1) return source.RefineToLength(0.6);
  return source.RefineToTolerance(0.01);
}

// Match by the interpolated source coordinates, since joining can reorder
// vertices. Check every property vertex exactly once, including property seams.
void ExpectJoinedComponent(const MeshGL64& joined, const MeshGL64& separate,
                           double tag, double positionTolerance) {
  ASSERT_EQ(joined.numProp, 7u);
  ASSERT_EQ(separate.numProp, joined.numProp);
  std::vector<bool> matched(separate.NumVert(), false);
  size_t count = 0;
  double maxPositionError = 0;
  for (size_t v = 0; v < joined.NumVert(); ++v) {
    const double* actual = &joined.vertProperties[v * joined.numProp];
    if (std::abs(actual[6] - tag) > 1e-12) continue;
    for (int p = 0; p < 7; ++p) ASSERT_TRUE(std::isfinite(actual[p]));
    ++count;
    size_t match = separate.NumVert();
    double positionError = std::numeric_limits<double>::infinity();
    for (size_t w = 0; w < separate.NumVert(); ++w) {
      if (matched[w]) continue;
      const double* expected = &separate.vertProperties[w * separate.numProp];
      double propertyError = 0;
      double error = 0;
      for (int p = 0; p < 3; ++p)
        error = std::max(error, std::abs(actual[p] - expected[p]));
      for (int p = 3; p < 7; ++p)
        propertyError =
            std::max(propertyError, std::abs(actual[p] - expected[p]));
      if (propertyError <= 1e-12 && error < positionError) {
        match = w;
        positionError = error;
      }
    }
    ASSERT_LT(match, separate.NumVert());
    matched[match] = true;
    maxPositionError = std::max(maxPositionError, positionError);
  }
  EXPECT_EQ(count, separate.NumVert());
  EXPECT_LE(maxPositionError, positionTolerance);
}

void ExpectJoinedTangents(const MeshGL64& joined, const MeshGL64& source,
                          double tag) {
  size_t count = 0;
  for (size_t edge = 0; edge < joined.triVerts.size(); ++edge) {
    const auto start = joined.triVerts[edge];
    const auto end = joined.triVerts[edge / 3 * 3 + (edge + 1) % 3];
    if (joined.vertProperties[7 * start + 6] != tag) continue;
    ++count;
    size_t match = source.triVerts.size();
    for (size_t other = 0; other < source.triVerts.size(); ++other) {
      const auto otherStart = source.triVerts[other];
      const auto otherEnd = source.triVerts[other / 3 * 3 + (other + 1) % 3];
      bool same = true;
      for (int p = 3; p < 7; ++p)
        same &= joined.vertProperties[7 * start + p] ==
                    source.vertProperties[7 * otherStart + p] &&
                joined.vertProperties[7 * end + p] ==
                    source.vertProperties[7 * otherEnd + p];
      if (same) {
        match = other;
        break;
      }
    }
    ASSERT_LT(match, source.triVerts.size());
    for (int p = 0; p < 4; ++p)
      EXPECT_EQ(joined.halfedgeTangent[4 * edge + p],
                source.halfedgeTangent[4 * match + p]);
  }
  EXPECT_EQ(count, source.triVerts.size());
}

}  // namespace

TEST(Smooth, ComposeMixedRefinement) {
  const Manifold smoothSource =
      WithSourceCoordinates(Manifold::Cube({1, 2, 3}).SmoothByNormals(), 2);
  MeshGL64 zeroMesh = Manifold::Cube({1, 2, 3}).GetMeshGL64();
  zeroMesh.halfedgeTangent.resize(4 * zeroMesh.triVerts.size(), 0);
  const Manifold zeroSource = WithSourceCoordinates(Manifold(zeroMesh), 3);
  const mat3x4 shear({1, 0, 0}, {0.3, 1, 0}, {0.1, -0.2, 1}, {0, 0, 0});

  for (const Manifold& shape :
       {Manifold::Cube({1, 2, 3}), Manifold::Tetrahedron()}) {
    SCOPED_TRACE(shape.NumTri());
    const Manifold source = WithSourceCoordinates(shape, 1);
    for (int transform = 0; transform < 3; ++transform) {
      SCOPED_TRACE(transform);
      const auto transformed = [&](const Manifold& input) {
        if (transform == 1)
          return input.Scale({-1, 2, 0.5}).Rotate(17, 31, -11);
        if (transform == 2) return input.Transform(shear);
        return input;
      };
      for (const bool evaluate : {false, true}) {
        SCOPED_TRACE(evaluate);
        for (const bool reverse : {false, true}) {
          SCOPED_TRACE(reverse);
          const Manifold flat = transformed(source);
          const Manifold smooth =
              transformed(smoothSource).Translate({12, 0, 0});
          const Manifold explicitZero =
              transformed(zeroSource).Translate({-12, 0, 0});
          if (evaluate) {
            ASSERT_EQ(flat.Status(), Manifold::Error::NoError);
            ASSERT_EQ(smooth.Status(), Manifold::Error::NoError);
            ASSERT_EQ(explicitZero.Status(), Manifold::Error::NoError);
          }
          const Manifold joined = Manifold::BatchBoolean(
              reverse ? std::vector<Manifold>{explicitZero, smooth, flat,
                                              Manifold()}
                      : std::vector<Manifold>{flat, smooth, explicitZero,
                                              Manifold()},
              OpType::Add);
          ASSERT_EQ(joined.Status(), Manifold::Error::NoError);
          const auto joinedMesh = joined.GetMeshGL64();
          ExpectJoinedTangents(joinedMesh, smooth.GetMeshGL64(), 2);
          ExpectJoinedTangents(joinedMesh, explicitZero.GetMeshGL64(), 3);
          for (int method = 0; method < 3; ++method) {
            SCOPED_TRACE(method);
            const Manifold actual = RefineJoinInput(joined, method);
            const Manifold flatExpected = RefineJoinInput(flat, method);
            const Manifold smoothExpected = RefineJoinInput(smooth, method);
            const Manifold zeroExpected = RefineJoinInput(explicitZero, method);
            ASSERT_EQ(actual.Status(), Manifold::Error::NoError);
            ASSERT_EQ(flatExpected.Status(), Manifold::Error::NoError);
            ASSERT_EQ(smoothExpected.Status(), Manifold::Error::NoError);
            ASSERT_EQ(zeroExpected.Status(), Manifold::Error::NoError);
            EXPECT_EQ(actual.NumTri(), flatExpected.NumTri() +
                                           smoothExpected.NumTri() +
                                           zeroExpected.NumTri());
            const MeshGL64 mesh = actual.GetMeshGL64();
            // A straight Bezier patch retains the existing interpolation
            // roundoff; the authored patches follow the same path as before.
            ExpectJoinedComponent(mesh, flatExpected.GetMeshGL64(), 1, 1e-8);
            ExpectJoinedComponent(mesh, smoothExpected.GetMeshGL64(), 2, 1e-12);
            ExpectJoinedComponent(mesh, zeroExpected.GetMeshGL64(), 3, 1e-12);
          }
        }
      }
    }
    EXPECT_TRUE(source.GetMeshGL64().halfedgeTangent.empty());
  }
}

TEST(Smooth, TangentBoundsAndRemoveDegeneratesPreservation) {
  const Manifold smoothTet =
      Manifold::Tetrahedron().CalculateNormals(180).SmoothByNormals();
  MeshGL64 longTangents = smoothTet.GetMeshGL64();
  longTangents.halfedgeTangent.resize(4 * longTangents.triVerts.size() + 4,
                                      0.0);
  const Manifold fromLong(longTangents);
  ASSERT_EQ(fromLong.Status(), Manifold::Error::NoError);
  EXPECT_EQ(fromLong.GetMeshGL64().halfedgeTangent.size(),
            4 * fromLong.GetMeshGL64().triVerts.size());
  EXPECT_GT(fromLong.Refine(4).NumTri(), fromLong.NumTri());

  // Prepending a degenerate triangle that Impl(MeshGL) drops must also drop its
  // tangents rather than shifting them onto surviving faces.
  MeshGL64 withDegenerateTri = smoothTet.GetMeshGL64();
  withDegenerateTri.triVerts.insert(withDegenerateTri.triVerts.begin(),
                                    {0, 0, 1});
  withDegenerateTri.halfedgeTangent.insert(
      withDegenerateTri.halfedgeTangent.begin(), 12, 100.0);
  if (!withDegenerateTri.runIndex.empty()) {
    withDegenerateTri.runIndex.back() = withDegenerateTri.triVerts.size();
  }
  const Manifold fromDegenerate(withDegenerateTri);
  ASSERT_EQ(fromDegenerate.Status(), Manifold::Error::NoError);
  EXPECT_NEAR(fromDegenerate.Refine(4).Volume(), smoothTet.Refine(4).Volume(),
              1e-9);

#ifndef MANIFOLD_NO_FILESYSTEM
  // Duplicate edges repaired by DedupeEdges() inside CleanupTopology() grow
  // halfedge_.size(); stale input tangents must be cleared rather than read
  // past bounds during SortGeometry().
#ifdef __EMSCRIPTEN__
  const std::string dupPath = "/models/dedupe_stale_duplicate.obj";
#else
  const auto dupPath = std::filesystem::path(__FILE__).parent_path() /
                       "models" / "dedupe_stale_duplicate.obj";
#endif
  std::ifstream dupFile(dupPath);
  ASSERT_TRUE(dupFile.is_open());
  MeshGL64 dupEdgeGL = ReadOBJ(dupFile);
  dupEdgeGL.halfedgeTangent.assign(4 * dupEdgeGL.triVerts.size(), 0.25);
  const Manifold fromDupEdge(dupEdgeGL);
  ASSERT_EQ(fromDupEdge.Status(), Manifold::Error::NoError);
  EXPECT_TRUE(fromDupEdge.GetMeshGL64().halfedgeTangent.empty());
#endif

  ASSERT_FALSE(smoothTet.GetMeshGL64().halfedgeTangent.empty());

  // When nothing collapses, RemoveDegenerates and Simplify must retain
  // tangents.
  const Manifold cleaned = smoothTet.RemoveDegenerates();
  EXPECT_EQ(cleaned.Status(), Manifold::Error::NoError);
  EXPECT_EQ(cleaned.GetMeshGL64().halfedgeTangent.size(),
            4 * cleaned.GetMeshGL64().triVerts.size());
  EXPECT_GT(cleaned.Refine(4).NumTri(), cleaned.NumTri());

  const Manifold uncollapsedSimplify = smoothTet.Simplify(0.0);
  EXPECT_EQ(uncollapsedSimplify.Status(), Manifold::Error::NoError);
  EXPECT_EQ(uncollapsedSimplify.GetMeshGL64().halfedgeTangent.size(),
            4 * uncollapsedSimplify.GetMeshGL64().triVerts.size());

  // When edges actually collapse on a mesh that still carries halfedgeTangent_,
  // Simplify must clear stale tangents rather than leaving pre-collapse vectors
  // on the decimated mesh.
  const Manifold smoothSphere =
      Manifold::Sphere(1.0, {16}).CalculateNormals(180).SmoothByNormals();
  ASSERT_FALSE(smoothSphere.GetMeshGL64().halfedgeTangent.empty());
  const Manifold collapsed = smoothSphere.Simplify(0.2);
  ASSERT_EQ(collapsed.Status(), Manifold::Error::NoError);
  ASSERT_LT(collapsed.NumTri(), smoothSphere.NumTri());
  EXPECT_TRUE(collapsed.GetMeshGL64().halfedgeTangent.empty());
}

TEST(Smooth, RefineToToleranceZeroEdgeAndNonPositiveTolerance) {
  const Manifold smoothTet =
      Manifold::Tetrahedron().CalculateNormals(180).SmoothByNormals();
  const Manifold nanTol =
      smoothTet.RefineToTolerance(std::numeric_limits<double>::quiet_NaN());
  EXPECT_NE(nanTol.Status(), Manifold::Error::NoError);
  EXPECT_EQ(nanTol.NumTri(), 0);

  // Singular Scale collapses vertical edges to zero length while Transform
  // retains non-zero horizontal halfedgeTangent_ vectors; without SafeNormalize
  // and the ToDivisions guard, 0/0 -> NaN -> INT_MAX divisions fails with
  // Error::ResultTooLarge.
  const Manifold flatSmooth = Manifold::Cube({1.0, 1.0, 1.0})
                                  .CalculateNormals(180)
                                  .SmoothByNormals()
                                  .Scale({1.0, 1.0, 0.0});
  ASSERT_EQ(flatSmooth.Status(), Manifold::Error::NoError);
  ASSERT_FALSE(flatSmooth.GetMeshGL64().halfedgeTangent.empty());
  const Manifold refined = flatSmooth.RefineToTolerance(0.05);
  EXPECT_EQ(refined.Status(), Manifold::Error::NoError);
  EXPECT_GT(refined.NumTri(), flatSmooth.NumTri());
}
