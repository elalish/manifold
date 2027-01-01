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

#include <cmath>
#include <limits>

#include "../src/utils.h"
#include "gtest/gtest.h"
#include "manifold/manifold.h"
#include "test.h"

using namespace manifold;

/**
 * These tests verify the calculation of a manifold's geometric properties.
 */
TEST(Properties, Measurements) {
  Manifold cube = Manifold::Cube();
  EXPECT_FLOAT_EQ(cube.Volume(), 1.0);
  EXPECT_FLOAT_EQ(cube.SurfaceArea(), 6.0);

  cube = cube.Scale(vec3(-1.0));
  EXPECT_FLOAT_EQ(cube.Volume(), 1.0);
  EXPECT_FLOAT_EQ(cube.SurfaceArea(), 6.0);
}

namespace {
void ExpectNear(vec3 a, vec3 b, double precision) {
  for (const int i : {0, 1, 2}) EXPECT_NEAR(a[i], b[i], precision);
}

// A unit cube, and a bigger or equal one beside it that is inside out.
Manifold CubeAndInverse(double size) {
  const Manifold both =
      Manifold::Cube() + Manifold::Cube(vec3(size)).Translate({5, 0, 0});
  const MeshGL64 in = both.GetMeshGL64();
  MeshGL64 out;
  out.vertProperties = in.vertProperties;
  out.triVerts = in.triVerts;
  for (size_t tri = 0; tri < in.NumTri(); ++tri)
    if (in.GetVertPos(in.triVerts[3 * tri]).x > 2)
      std::swap(out.triVerts[3 * tri], out.triVerts[3 * tri + 1]);
  return Manifold(out);
}
}  // namespace

TEST(Properties, Centroid) {
  ExpectNear(Manifold::Cube({1, 2, 3}).Centroid(), {0.5, 1, 1.5}, 1e-15);
  const std::vector<vec3> corner = {{0, 0, 0}, {4, 0, 0}, {0, 4, 0}, {0, 0, 4}};
  ExpectNear(Manifold::Hull(corner).Centroid(), {1, 1, 1}, 1e-15);
  // A cone's centroid is at a quarter of its height, and that of a half ball at
  // 3/8 of its radius.
  ExpectNear(Manifold::Cylinder(8, 3, 0).Centroid(), {0, 0, 2}, 1e-14);
  const Manifold half = Manifold::Sphere(8, {512}).TrimByPlane({0, 0, 1}, 0);
  ExpectNear(half.Centroid(), {0, 0, 3}, 1e-3);
  // An L from boxes that overlap in a corner. The union isn't evaluated yet.
  const Manifold l = Manifold::Cube({3, 1, 1}) + Manifold::Cube({1, 2, 1});
  ExpectNear(l.Centroid(), {1.25, 0.75, 0.5}, 1e-15);
  // A cube of volume 8 with a cavity of volume 1.
  const Manifold cavity =
      Manifold::Cube(vec3(2)) - Manifold::Cube().Translate(vec3(0.25));
  ExpectNear(cavity.Centroid(), vec3((8 - 0.75) / 7), 1e-15);
  // Separate parts of volumes 1 and 8.
  const Manifold parts =
      Manifold::Cube() + Manifold::Cube(vec3(2)).Translate({9, 0, 0});
  ExpectNear(parts.Centroid(), {80.5 / 9, 8.5 / 9, 8.5 / 9}, 1e-14);
}

TEST(Properties, CentroidFar) {
  // The verts of the small cone are exact here, so only the last digit of the
  // coordinates may be lost.
  const vec3 offset(1048576, -2097152, 4194304);
  const Manifold cone = Manifold::Cylinder(1.0 / 64, 1.0 / 128, 0, {4});
  ExpectNear(cone.Translate(offset).Centroid(), offset + vec3(0, 0, 1.0 / 256),
             1e-9);
}

TEST(Properties, CentroidTransform) {
  const Manifold part = Manifold::Cube({3, 1, 1}) + Manifold::Sphere(1, {16});
  const vec3 centroid = part.Centroid();
  // Turned, sheared, mirrored and moved.
  mat3x4 m = {{0.5, 2, 1}, {-1, 0.3, 0.7}, {0.2, 1, -2}, {10, 20, 30}};
  ExpectNear(part.Transform(m).Centroid(), m * vec4(centroid, 1), 1e-13);
  m[0] = -m[0];
  ExpectNear(part.Transform(m).Centroid(), m * vec4(centroid, 1), 1e-13);
  for (const double s : {1e-150, 1e-90, 1e-9, 1e90, 1e150})
    ExpectNear(part.Scale(vec3(s)).Centroid(), s * centroid, 1e-14 * s);
}

TEST(Properties, CentroidThin) {
  // A plate and a rod, turned so that no coordinate is exact.
  const Manifold cube = Manifold::Cube(vec3(1));
  for (const vec3 size : {vec3(1, 1, 1e-9), vec3(1, 1e-5, 1e-5)}) {
    const Manifold thin = cube.Scale(size).Rotate(10, 20, 30);
    ExpectNear(thin.Centroid(), thin.BoundingBox().Center(), 1e-6);
  }
}

TEST(Properties, CentroidWithoutVolume) {
  auto expectNaN = [](const Manifold& solid) {
    const vec3 centroid = solid.Centroid();
    for (const int i : {0, 1, 2}) EXPECT_TRUE(std::isnan(centroid[i]));
  };
  expectNaN(Manifold());
  expectNaN(Manifold::Cube() - Manifold::Cube(vec3(2)));
  const Manifold invalid = Manifold::Cube(vec3(-1));
  EXPECT_NE(invalid.Status(), Manifold::Error::NoError);
  expectNaN(invalid);
  expectNaN(Manifold::Cube().Scale(vec3(0.0)));
  // Rounding gives some of the flat ones a tiny volume.
  for (const double degrees : {0, 10, 20, 30, 40}) {
    expectNaN(Manifold::Sphere(1, {32}).Scale({1, 1, 0}).Rotate(
        degrees, 2 * degrees, 3 * degrees));
    expectNaN(CubeAndInverse(1).Rotate(degrees, 2 * degrees, 3 * degrees));
  }
  // Volumes of 1 and -8 count with their sign.
  ExpectNear(CubeAndInverse(2).Centroid(), {47.5 / 7, 7.5 / 7, 7.5 / 7}, 1e-14);
}

TEST(Properties, BooleanBarycentricWeightsRemainFinite) {
  const double height = std::sqrt(3.0);
  const Manifold prism =
      Manifold::Extrude(Polygons{{{0, 0}, {2, 0}, {1, height}}}, 2)
          .WithPrecision(1e-12)
          .SetProperties(3, [height](double* color, vec3 p, const double*) {
            color[2] = p.y / height;
            color[1] = (p.x - color[2]) / 2;
            color[0] = 1 - color[1] - color[2];
          });
  // A distant component raises epsilon to about 0.7. Interpolation at newly
  // created vertices can then snap every weight to zero.
  const Manifold input =
      prism + Manifold::Cube({10, 10, 10}, true).Translate({7e11, 0, 0});
  const Manifold tool = Manifold::Cube({2, 2, 4}).Translate({0.7, 0.7, -1});
  ASSERT_EQ(prism.Status(), Manifold::Error::NoError);
  ASSERT_EQ(input.Status(), Manifold::Error::NoError);
  ASSERT_EQ(tool.Status(), Manifold::Error::NoError);

  const Manifold result = input - tool;
  ASSERT_EQ(result.Status(), Manifold::Error::NoError);
  ASSERT_GT(result.NumTri(), 0);
  const MeshGL64 mesh = result.GetMeshGL64();
  ASSERT_EQ(mesh.numProp, 6);
  for (size_t i = 0; i < mesh.vertProperties.size(); ++i) {
    EXPECT_TRUE(std::isfinite(mesh.vertProperties[i]))
        << "property index " << i;
  }
  EXPECT_EQ(Manifold(mesh).Status(), Manifold::Error::NoError);
}

TEST(Properties, Epsilon) {
  Manifold cube = Manifold::Cube();
  EXPECT_FLOAT_EQ(cube.GetEpsilon(), cube.GetPrecision());
  cube = cube.Scale({0.1, 1, 10});
  EXPECT_FLOAT_EQ(cube.GetEpsilon(), 10 * cube.GetPrecision());
  cube = cube.Translate({-100, -10, -1});
  EXPECT_FLOAT_EQ(cube.GetEpsilon(), 100 * cube.GetPrecision());
}

TEST(Properties, Epsilon2) {
  Manifold cube = Manifold::Cube();
  cube = cube.Translate({-0.5, 0, 0}).Scale({2, 1, 1});
  EXPECT_FLOAT_EQ(cube.GetEpsilon(), cube.GetPrecision());
}

TEST(Properties, Tolerance) {
  double degrees = 1;
  double tol = sind(degrees);
  Manifold cube = Manifold::Cube({1, 1, 1}, true);
  Manifold imperfect = cube ^ cube.Rotate(degrees);
  EXPECT_EQ(imperfect.NumTri(), 28);

  Manifold imperfect2 = imperfect.Simplify(tol);
  EXPECT_EQ(imperfect2.NumTri(), 12);

  MeshGL mesh = imperfect.GetMeshGL();
  Manifold imperfect3(mesh);
  EXPECT_EQ(imperfect3.NumTri(), 28);  // Don't automatically simplify

  EXPECT_NEAR(imperfect.Volume(), imperfect2.Volume(), 0.01);
  EXPECT_NEAR(imperfect.SurfaceArea(), imperfect2.SurfaceArea(), 0.02);
  EXPECT_NEAR(imperfect2.Volume(), imperfect3.Volume(), 0.01);
  EXPECT_NEAR(imperfect2.SurfaceArea(), imperfect3.SurfaceArea(), 0.02);

  if (options.exportModels) {
    WriteTestOBJ("tolerance.obj", imperfect2);
    WriteTestOBJ("tolerance2.obj", imperfect3);
  }
}

TEST(Properties, ToleranceSphere) {
  const int n = 500;
  Manifold sphere = Manifold::Sphere(1, {4 * n});
  EXPECT_EQ(sphere.NumTri(), 8 * n * n);

  Manifold sphere2 = sphere.Simplify(0.01);
  EXPECT_LT(sphere2.NumTri(), 1250);
  EXPECT_EQ(sphere2.Genus(), 0);
  EXPECT_NEAR(sphere.Volume(), sphere2.Volume(), 0.002);
  EXPECT_NEAR(sphere.SurfaceArea(), sphere2.SurfaceArea(), 0.015);
  if (options.exportModels) WriteTestOBJ("sphere.obj", sphere2);
}

TEST(Properties, ToleranceCylinder) {
  const int n = 40;
  Manifold cylinder = Manifold::Cylinder(2, 1, 1, {4 * n});
  Manifold cylinder2 = cylinder.Simplify(0.01);
  EXPECT_LT(cylinder2.NumTri(), 165);
  EXPECT_EQ(cylinder2.Genus(), 0);
  EXPECT_NEAR(cylinder.Volume(), cylinder2.Volume(), 0.014);
  EXPECT_NEAR(cylinder.SurfaceArea(), cylinder2.SurfaceArea(), 0.02);
  if (options.exportModels) WriteTestOBJ("cylinder.obj", cylinder2);
}

TEST(Properties, ToleranceCube) {
  Manifold cube = Manifold::Cube().Refine(5);
  EXPECT_EQ(cube.NumTri(), 300);
  Manifold cube2 = cube.Simplify();
  EXPECT_EQ(cube2.NumTri(), 12);
  EXPECT_EQ(cube2.Genus(), 0);
  EXPECT_DOUBLE_EQ(cube.Volume(), cube2.Volume());
  EXPECT_DOUBLE_EQ(cube.SurfaceArea(), cube2.SurfaceArea());
  if (options.exportModels) WriteTestOBJ("cube.obj", cube2);
}

/**
 * Curvature is the inverse of the radius of curvature, and signed such that
 * positive is convex and negative is concave. There are two orthogonal
 * principal curvatures at any point on a manifold, with one maximum and the
 * other minimum. Gaussian curvature is their product, while mean
 * curvature is their sum. Here we check our discrete approximations
 * calculated at each vertex against the constant expected values of spheres
 * of different radii and at different mesh resolutions.
 */
TEST(Properties, CalculateCurvature) {
  const float precision = 0.015;
  for (int n = 4; n < 100; n *= 2) {
    const int gaussianIdx = 3;
    const int meanIdx = 4;
    Manifold sphere = Manifold::Sphere(1, {64}).CalculateCurvature(
        gaussianIdx - 3, meanIdx - 3);
    MeshGL sphereGL = sphere.GetMeshGL();
    ASSERT_EQ(sphereGL.numProp, 5);
    EXPECT_NEAR(GetMinProperty(sphereGL, meanIdx), 2, 2 * precision);
    EXPECT_NEAR(GetMaxProperty(sphereGL, meanIdx), 2, 2 * precision);
    EXPECT_NEAR(GetMinProperty(sphereGL, gaussianIdx), 1, precision);
    EXPECT_NEAR(GetMaxProperty(sphereGL, gaussianIdx), 1, precision);

    sphere = sphere.Scale(vec3(2.0)).CalculateCurvature(gaussianIdx - 3,
                                                        meanIdx - 3);
    sphereGL = sphere.GetMeshGL();
    ASSERT_EQ(sphereGL.numProp, 5);
    EXPECT_NEAR(GetMinProperty(sphereGL, meanIdx), 1, precision);
    EXPECT_NEAR(GetMaxProperty(sphereGL, meanIdx), 1, precision);
    EXPECT_NEAR(GetMinProperty(sphereGL, gaussianIdx), 0.25, 0.25 * precision);
    EXPECT_NEAR(GetMaxProperty(sphereGL, gaussianIdx), 0.25, 0.25 * precision);
  }
}

TEST(Properties, MeanCurvatureObtuseConvexDihedrals) {
  // A regular tetrahedron has edge length sqrt(8), face area 2*sqrt(3),
  // vertex degree 3, and an exterior dihedral angle acos(-1/3) > pi/2.
  // With the existing vertex-area weighting, its mean curvature is
  // sqrt(6)/4 * acos(-1/3). asin(sin(angle)) incorrectly uses acos(1/3).
  const double expected = std::sqrt(6.0) / 4 * std::acos(-1.0 / 3);
  for (const double scale : {0.1, 1.0, 10.0}) {
    const Manifold tetra = Manifold::Tetrahedron()
                               .Scale(vec3(scale))
                               .Rotate(17, 29, 43)
                               .Translate({scale, -2 * scale, 3 * scale});
    ASSERT_EQ(tetra.Status(), Manifold::Error::NoError);
    ASSERT_EQ(tetra.NumTri(), 4);
    const MeshGL64 mean = tetra.CalculateCurvature(-1, 0).GetMeshGL64();
    const MeshGL64 both = tetra.CalculateCurvature(1, 0).GetMeshGL64();
    ASSERT_EQ(mean.NumVert(), 4);
    for (size_t v = 0; v < mean.NumVert(); ++v) {
      EXPECT_NEAR(mean.vertProperties[v * mean.numProp + 3], expected / scale,
                  1e-12 / scale);
      EXPECT_DOUBLE_EQ(mean.vertProperties[v * mean.numProp + 3],
                       both.vertProperties[v * both.numProp + 3]);
    }
  }
}

TEST(Properties, MeanCurvatureObtuseConcaveDihedrals) {
  const Manifold cube = Manifold::Cube(vec3(6), true);
  const Manifold hollow = cube - Manifold::Tetrahedron();
  ASSERT_EQ(hollow.Status(), Manifold::Error::NoError);
  const MeshGL64 mesh = hollow.CalculateCurvature(-1, 0).GetMeshGL64();
  const MeshGL64 outer = cube.CalculateCurvature(-1, 0).GetMeshGL64();
  const double expected = -std::sqrt(6.0) / 4 * std::acos(-1.0 / 3);
  int cavityVerts = 0;
  int outerVerts = 0;
  for (size_t v = 0; v < mesh.NumVert(); ++v) {
    const vec3 p = mesh.GetVertPos(v);
    const double mean = mesh.vertProperties[v * mesh.numProp + 3];
    if (std::abs(p.x) < 2) {
      ++cavityVerts;
      EXPECT_NEAR(mean, expected, 1e-12);
    } else {
      // Right-angle exterior edges retain their existing curvature.
      for (size_t w = 0; w < outer.NumVert(); ++w) {
        if (la::all(la::equal(p, outer.GetVertPos(w)))) {
          ++outerVerts;
          EXPECT_NEAR(mean, outer.vertProperties[w * outer.numProp + 3], 1e-12);
        }
      }
    }
  }
  EXPECT_EQ(cavityVerts, 4);
  EXPECT_EQ(outerVerts, 8);
}

TEST(Properties, CurvatureZeroLengthEdge) {
  const Manifold collapsed = Manifold::Cube().Warp([](vec3& v) {
    if (v == vec3(1, 1, 1)) v = vec3(1, 1, 0);
  });
  ASSERT_EQ(collapsed.Status(), Manifold::Error::NoError);
  const MeshGL64 mesh = collapsed.CalculateCurvature(0, 1).GetMeshGL64();
  for (size_t v = 0; v < mesh.NumVert(); ++v) {
    EXPECT_TRUE(std::isfinite(mesh.vertProperties[v * mesh.numProp + 3]));
    EXPECT_TRUE(std::isfinite(mesh.vertProperties[v * mesh.numProp + 4]));
  }
}

TEST(Properties, MeanCurvatureRotatedCube) {
  for (const double side : {0.1, 1.0, 10.0}) {
    for (const vec3 rotation : {vec3(0.0), vec3(17, 29, 43), vec3(30, 60, 0)}) {
      const MeshGL64 mesh = Manifold::Cube(vec3(side), true)
                                .Rotate(rotation.x, rotation.y, rotation.z)
                                .CalculateCurvature(-1, 0)
                                .GetMeshGL64();
      ASSERT_EQ(mesh.NumVert(), 8);
      ASSERT_EQ(mesh.NumTri(), 12);
      std::vector<double> area(mesh.NumVert(), 0);
      std::vector<int> degree(mesh.NumVert(), 0);
      for (size_t t = 0; t < mesh.triVerts.size(); t += 3) {
        const vec3 a = mesh.GetVertPos(mesh.triVerts[t]);
        const vec3 b = mesh.GetVertPos(mesh.triVerts[t + 1]);
        const vec3 c = mesh.GetVertPos(mesh.triVerts[t + 2]);
        const double thirdArea = la::length(la::cross(b - a, c - a)) / 6;
        for (int i = 0; i < 3; ++i) {
          const size_t v = mesh.triVerts[t + i];
          area[v] += thirdArea;
          ++degree[v];
        }
      }
      double integrated = 0;
      for (size_t v = 0; v < mesh.NumVert(); ++v) {
        const double mean = mesh.vertProperties[v * mesh.numProp + 3];
        ASSERT_TRUE(std::isfinite(mean));
        integrated += mean * 6 * area[v] / degree[v];
      }
      // Remove the estimator's vertex weights: twelve edges of length side
      // each contribute an exterior angle of pi/2.
      EXPECT_NEAR(integrated, 6 * kPi * side, 1e-12 * side);
    }
  }
}

TEST(Properties, GaussianCurvatureNearlyCollinearEdges) {
  for (const double delta : {1e-5, 1e-8, 1e-10}) {
    for (const double scale : {1e-3, 1.0, 1e3}) {
      SCOPED_TRACE(testing::Message() << delta << ", " << scale);
      MeshGL64 mesh;
      mesh.vertProperties = {0, 0, 0, 1, 1, 1, 2, 2 + delta, 2, 0, 0, -1};
      mesh.triVerts = {0, 1, 2, 0, 3, 1, 0, 2, 3, 1, 3, 2};
      for (double& value : mesh.vertProperties) value *= scale;
      const Manifold solid(mesh);
      ASSERT_EQ(solid.Status(), Manifold::Error::NoError);
      ASSERT_EQ(solid.NumTri(), 4);
      ASSERT_EQ(solid.NumDegenerateTris(), 0);
      ASSERT_GT(solid.Volume(), 0.0);

      // Use atan2 on the unnormalized edges as an independent angle reference.
      const MeshGL64 reference = solid.GetMeshGL64();
      std::vector<double> defect(reference.NumVert(), kTwoPi);
      std::vector<double> area(reference.NumVert(), 0.0);
      std::vector<int> degree(reference.NumVert(), 0);
      for (size_t tri = 0; tri < reference.NumTri(); ++tri) {
        for (int corner = 0; corner < 3; ++corner) {
          const auto v = reference.triVerts[3 * tri + corner];
          const vec3 origin = reference.GetVertPos(v);
          const vec3 a = reference.GetVertPos(
                             reference.triVerts[3 * tri + (corner + 1) % 3]) -
                         origin;
          const vec3 b = reference.GetVertPos(
                             reference.triVerts[3 * tri + (corner + 2) % 3]) -
                         origin;
          const double twiceArea = la::length(la::cross(a, b));
          ASSERT_GT(twiceArea / std::max(la::length(a), la::length(b)),
                    10 * solid.GetEpsilon());
          defect[v] -= std::atan2(twiceArea, la::dot(a, b));
          area[v] += twiceArea / 6.0;
          ++degree[v];
        }
      }

      const MeshGL64 result = solid.CalculateCurvature(0, -1).GetMeshGL64();
      ASSERT_EQ(result.NumVert(), reference.NumVert());
      for (size_t v = 0; v < result.NumVert(); ++v) {
        const double gaussian = result.vertProperties[result.numProp * v + 3];
        ASSERT_TRUE(std::isfinite(gaussian));
        // Adding properties can change the exported property-vertex order.
        size_t original = 0;
        while (original < reference.NumVert() &&
               reference.GetVertPos(original) != result.GetVertPos(v)) {
          ++original;
        }
        ASSERT_LT(original, reference.NumVert());
        const double expected =
            defect[original] * degree[original] / (6 * area[original]);
        EXPECT_NEAR(gaussian, expected, 1e-7 / (scale * scale));
      }
    }
  }
}

TEST(Properties, ThinFaceCurvaturePreservesOtherChannels) {
  MeshGL64 mesh;
  mesh.vertProperties = {0, 0, 0, 1, 1, 1, 2, 2 + 1e-8, 2, 0, 0, -1};
  mesh.triVerts = {0, 1, 2, 0, 3, 1, 0, 2, 3, 1, 3, 2};
  const Manifold solid =
      Manifold(mesh).SetProperties(3, [](double* props, vec3 p, const double*) {
        props[0] = 10 + p.x;
        props[1] = 20 + p.y;
        props[2] = 30 + p.z;
      });
  const MeshGL64 before = solid.GetMeshGL64();
  const MeshGL64 gaussian = solid.CalculateCurvature(1, -1).GetMeshGL64();
  const MeshGL64 both = solid.CalculateCurvature(1, 4).GetMeshGL64();
  const MeshGL64 mean = solid.CalculateCurvature(-1, 4).GetMeshGL64();
  ASSERT_EQ(gaussian.NumVert(), before.NumVert());
  ASSERT_EQ(both.NumVert(), before.NumVert());
  ASSERT_EQ(mean.NumVert(), before.NumVert());
  for (size_t v = 0; v < before.NumVert(); ++v) {
    const double value = gaussian.vertProperties[gaussian.numProp * v + 4];
    ASSERT_TRUE(std::isfinite(value));
    EXPECT_DOUBLE_EQ(value, both.vertProperties[both.numProp * v + 4]);
    EXPECT_DOUBLE_EQ(both.vertProperties[both.numProp * v + 7],
                     mean.vertProperties[mean.numProp * v + 7]);
    for (int p : {0, 1, 2, 3, 5}) {
      EXPECT_DOUBLE_EQ(gaussian.vertProperties[gaussian.numProp * v + p],
                       before.vertProperties[before.numProp * v + p]);
    }
  }
  EXPECT_EQ(solid.GetMeshGL64().vertProperties, before.vertProperties);
}

TEST(Properties, CurvatureChannels) {
  for (const Manifold& shape :
       {Manifold::Sphere(1, {24}), Manifold::Cube(vec3(1), true),
        Manifold::Sphere(1, {24}) -
            Manifold::Cube(vec3(1), true).Translate({0.8, 0, 0})}) {
    const Manifold input =
        shape.SetProperties(3, [](double* props, vec3 p, const double*) {
          for (int i = 0; i < 3; ++i) props[i] = 10 * (i + 1) + p[i];
        });
    ASSERT_EQ(input.Status(), Manifold::Error::NoError);
    const MeshGL64 before = input.GetMeshGL64();
    ASSERT_GT(before.NumVert(), 0);
    for (const int gaussianIdx : {1, 3}) {
      const int meanIdx = gaussianIdx + 1;
      const MeshGL64 both =
          input.CalculateCurvature(gaussianIdx, meanIdx).GetMeshGL64();
      ASSERT_EQ(both.NumVert(), before.NumVert());
      for (const bool gaussian : {false, true}) {
        const int channel = gaussian ? gaussianIdx : meanIdx;
        const MeshGL64 single = input
                                    .CalculateCurvature(gaussian ? channel : -1,
                                                        gaussian ? -1 : channel)
                                    .GetMeshGL64();
        ASSERT_EQ(single.NumVert(), both.NumVert());
        EXPECT_EQ(single.triVerts, both.triVerts);
        EXPECT_EQ(single.numProp, std::max<uint64_t>(6, channel + 4));
        for (size_t v = 0; v < single.NumVert(); ++v) {
          const double expected =
              both.vertProperties[v * both.numProp + 3 + channel];
          EXPECT_NEAR(single.vertProperties[v * single.numProp + 3 + channel],
                      expected, 1e-12 * std::max(1.0, std::abs(expected)));
          for (int p = 0; p < 6; ++p) {
            if (p != channel + 3) {
              EXPECT_DOUBLE_EQ(single.vertProperties[v * single.numProp + p],
                               before.vertProperties[v * before.numProp + p]);
            }
          }
        }
      }
    }
    EXPECT_EQ(input.CalculateCurvature(-1, -1).GetMeshGL64().vertProperties,
              before.vertProperties);
    EXPECT_EQ(input.GetMeshGL64().vertProperties, before.vertProperties);
  }
}

TEST(Properties, CalculateNormals) {
  Manifold sphere = Manifold::Sphere(10);
  vec3 center(10);
  Manifold cut = (sphere - sphere.Translate(center));
  cut.Status();
  Manifold cut2(cut.GetMeshGL64());
  EXPECT_TRUE(cut.MatchesTriNormals());
  EXPECT_TRUE(cut2.MatchesTriNormals());
  MeshGL64 out = cut.CalculateNormals().GetMeshGL64();
  MeshGL64 out2 = cut2.CalculateNormals().GetMeshGL64();
  ASSERT_EQ(out.NumTri(), out2.NumTri());
  ASSERT_EQ(out.NumVert(), out2.NumVert());
  ASSERT_EQ(out.numProp, out2.numProp);
  const int np = out.numProp;
  int numBad = 0;
  int numBad2 = 0;
  for (int v = 0; v < out.NumVert(); ++v) {
    auto pos = out.GetVertPos(v);
    auto pos2 = out2.GetVertPos(v);
    auto norm = pos;
    auto norm2 = pos2;
    for (int j : {0, 1, 2}) {
      norm[j] = out.vertProperties[np * v + 3 + j];
      norm2[j] = out2.vertProperties[np * v + 3 + j];
      ASSERT_FLOAT_EQ(pos[j], pos2[j]);
      ASSERT_NEAR(norm[j], norm2[j], 1e-14);
    }
    if (dot(pos, norm) <= 0) ++numBad;
    if (dot(pos2, norm2) <= 0) ++numBad2;
    EXPECT_FLOAT_EQ(la::length(norm), 1.0);
    EXPECT_TRUE(dot(la::normalize(pos), norm) > 0.99 ||
                dot(la::normalize(center - pos), norm) > 0.99);
  }
  EXPECT_EQ(numBad, 0);
  EXPECT_EQ(numBad2, 0);
}

TEST(Properties, CalculateNormalsWithPropertySeams) {
  const MeshGL64 cube = Manifold::Cube().GetMeshGL64();
  MeshGL64 mesh = cube;
  mesh.numProp = 7;
  mesh.vertProperties.clear();
  for (size_t v = 0; v < cube.NumVert(); ++v) {
    const vec3 p = cube.GetVertPos(v);
    mesh.vertProperties.insert(mesh.vertProperties.end(),
                               {p.x, p.y, p.z, 0, 0, 0, 0});
  }
  // Give one triangle a different color. The remaining color property is
  // shared across several sharp normal groups around each of its vertices.
  vec3 coloredCenter(0.0);
  for (int corner : {0, 1, 2}) {
    const auto original = cube.triVerts[corner];
    const vec3 p = cube.GetVertPos(original);
    coloredCenter += p / 3.0;
    const size_t duplicate = mesh.NumVert();
    mesh.vertProperties.insert(mesh.vertProperties.end(),
                               {p.x, p.y, p.z, 0, 0, 0, 1});
    mesh.mergeFromVert.push_back(duplicate);
    mesh.mergeToVert.push_back(original);
    mesh.triVerts[corner] = duplicate;
  }
  const Manifold input(mesh);
  ASSERT_EQ(input.Status(), Manifold::Error::NoError);
  for (double sharpAngle : {0.0, 52.5}) {
    SCOPED_TRACE(sharpAngle);
    const Manifold result = input.CalculateNormals(sharpAngle);
    ASSERT_EQ(result.Status(), Manifold::Error::NoError);
    EXPECT_DOUBLE_EQ(result.Volume(), 1.0);
    EXPECT_NEAR(result.SmoothByNormals().Refine(3).Volume(), 1.0, 1e-12);
    const MeshGL64 out = result.GetMeshGL64();
    ASSERT_EQ(out.NumTri(), 12);
    ASSERT_EQ(out.numProp, 7);
    for (size_t tri = 0; tri < out.NumTri(); ++tri) {
      const vec3 a = out.GetVertPos(out.triVerts[3 * tri]);
      const vec3 b = out.GetVertPos(out.triVerts[3 * tri + 1]);
      const vec3 c = out.GetVertPos(out.triVerts[3 * tri + 2]);
      const vec3 expected = la::normalize(la::cross(b - a, c - a));
      const double color =
          la::length((a + b + c) / 3.0 - coloredCenter) < 1e-12 ? 1 : 0;
      for (int corner : {0, 1, 2}) {
        const auto v = out.triVerts[3 * tri + corner];
        for (int axis : {0, 1, 2}) {
          EXPECT_NEAR(out.vertProperties[7 * v + 3 + axis], expected[axis],
                      1e-12);
        }
        EXPECT_DOUBLE_EQ(out.vertProperties[7 * v + 6], color);
      }
    }
  }
}

TEST(Properties, PropertyIndexTooLarge) {
  const Manifold cube = Manifold::Cube();
  EXPECT_EQ(
      cube.CalculateCurvature(std::numeric_limits<int>::max(), -1).Status(),
      Manifold::Error::ResultTooLarge);
  EXPECT_EQ(cube.SetProperties(1 << 30, nullptr).Status(),
            Manifold::Error::ResultTooLarge);
}

TEST(Properties, SetPropertiesNegative) {
  EXPECT_EQ(Manifold::Cube().SetProperties(-1, nullptr).Status(),
            Manifold::Error::InvalidConstruction);
}

TEST(Properties, Coplanar) {
  Manifold peg = Manifold::Cube({1, 1, 2}).Translate({1, 1, 0}).AsOriginal();
  const size_t pegID = peg.OriginalID();
  Manifold hole = Manifold::Cube({3, 3, 1}) - peg;
  hole = hole.AsOriginal();
  std::vector<MeshGL> input = {hole.GetMeshGL(), peg.GetMeshGL()};
  EXPECT_EQ(peg.Genus(), 0);
  EXPECT_EQ(hole.Genus(), 1);

  Manifold result = hole + peg;
  EXPECT_EQ(result.Genus(), 0);
  RelatedGL(result, input);

  MeshGL resultGL = result.GetMeshGL();
  float minPegZ = std::numeric_limits<float>::max();
  for (size_t run = 0; run < resultGL.runOriginalID.size(); run++) {
    if (resultGL.runOriginalID[run] == pegID) {
      for (size_t t3 = resultGL.runIndex[run]; t3 < resultGL.runIndex[run + 1];
           t3++) {
        const size_t v = resultGL.triVerts[t3];
        minPegZ = std::min(minPegZ,
                           resultGL.vertProperties[v * resultGL.numProp + 2]);
      }
    }
  }
  EXPECT_EQ(minPegZ, 0);

  if (options.exportModels) WriteTestOBJ("coplanar.obj", result);
}

TEST(Properties, CalculateCurvatureDeterministic) {
  // Above the parallel threshold, where the per-vertex sums used to depend on
  // thread scheduling.
  const Manifold sphere = Manifold::Sphere(1, {256});
  ASSERT_GT(sphere.NumTri(), 10000);
  const MeshGL64 first = sphere.CalculateCurvature(3, 4).GetMeshGL64();
  for (int i = 0; i < 3; ++i) {
    const MeshGL64 again = sphere.CalculateCurvature(3, 4).GetMeshGL64();
    ASSERT_EQ(again.vertProperties.size(), first.vertProperties.size());
    for (size_t j = 0; j < first.vertProperties.size(); ++j)
      ASSERT_EQ(again.vertProperties[j], first.vertProperties[j])
          << "run " << i << " property " << j;
  }
}

namespace {
// Every input triangle has one value at its three corners, so each triangle of
// the result has to have one, too.
void ExpectOneValuePerTriangle(const Manifold& result) {
  EXPECT_EQ(result.Status(), Manifold::Error::NoError);
  const MeshGL64 out = result.GetMeshGL64();
  ASSERT_EQ(out.numProp, 4);
  for (size_t tri = 0; tri < out.NumTri(); ++tri) {
    const auto value = [&](int i) {
      return out.vertProperties[4 * out.triVerts[3 * tri + i] + 3];
    };
    EXPECT_NEAR(value(0), value(1), 1e-9) << "triangle " << tri;
    EXPECT_NEAR(value(0), value(2), 1e-9) << "triangle " << tri;
  }
}
}  // namespace

// Two tetrahedra share an edge. The order of their triangles pairs each with
// the other at that edge, so splitting it adds two triangles without an area.
// Each has to take the properties of the face it extends.
TEST(Properties, SplitSharedEdgeKeepsPropertiesApart) {
  const std::vector<vec3> pos = {{0, 0, 0},  {1, 0, 0},  {0, 1, 0},
                                 {0, 0, -1}, {0, -1, 0}, {0, 0, 1}};
  const std::vector<ivec3> tris = {{0, 1, 2}, {1, 0, 5}, {1, 0, 3}, {0, 1, 4},
                                   {2, 1, 3}, {0, 2, 3}, {4, 1, 5}, {0, 4, 5}};
  MeshGL64 mesh;
  mesh.numProp = 4;
  std::vector<int> firstVert(pos.size(), -1);
  for (size_t tri = 0; tri < tris.size(); ++tri) {
    for (int i : {0, 1, 2}) {
      const int p = tris[tri][i];
      const int vert = 3 * tri + i;
      for (int j : {0, 1, 2}) mesh.vertProperties.push_back(pos[p][j]);
      mesh.vertProperties.push_back(tri);
      mesh.triVerts.push_back(vert);
      if (firstVert[p] < 0) {
        firstVert[p] = vert;
      } else {
        mesh.mergeFromVert.push_back(vert);
        mesh.mergeToVert.push_back(firstVert[p]);
      }
    }
  }
  const Manifold result(mesh);
  EXPECT_GT(result.Volume(), 0);
  EXPECT_EQ(result.NumTri(), tris.size() + 2);
  ExpectOneValuePerTriangle(result);
}

// Boxes whose faces almost coincide, each with its own value. Removing a flat
// triangle splits an edge between two of them.
TEST(Properties, SplitFlatTriangleKeepsPropertiesApart) {
  const auto box = [](vec3 pos, vec3 size, double value) {
    return Manifold::Cube(size)
        .Translate(pos)
        .SetProperties(1, [value](double* newProp, vec3,
                                  const double*) { newProp[0] = value; })
        .WithPrecision(0.05);
  };
  Manifold result = box({2.04, 2.96, 0}, {1, 3, 2}, 1);
  for (const Manifold& next :
       {box({1.04, 2.98, 3.02}, {3, 1, 1}, 2), box({3, 3, 2}, {2, 1, 2}, 3),
        box({2.02, 2.98, 0.04}, {2, 3, 2}, 4)}) {
    result += next;
    // Evaluate each step, since a batch of unions has another order.
    EXPECT_EQ(result.Status(), Manifold::Error::NoError);
  }
  ExpectOneValuePerTriangle(result);
}

// The bottom of a tetrahedron has a thin triangle from another original. They
// share the property verts of their common edge, but the third vert of the thin
// one has another value, which must not get into the other original.
TEST(Properties, SplitFlatTriangleKeepsOriginalsApart) {
  MeshGL64 mesh;
  mesh.numProp = 4;
  mesh.vertProperties = {-0.3, 0.1, 0, 0,  //
                         1,    0,   0, 0,  //
                         0,    0,   0, 0,  //
                         0.02, 0,   0, 1,  //
                         0,    0,   1, 0,  //
                         0.02, 0,   0, 0};
  mesh.triVerts = {2, 1, 3, 0, 1, 2, 1, 0, 4, 0, 2, 4, 2, 5, 4, 5, 1, 4};
  mesh.mergeFromVert = {5};
  mesh.mergeToVert = {3};
  const uint32_t thinID = Manifold::ReserveIDs(2);
  mesh.runOriginalID = {thinID, thinID + 1};
  mesh.runIndex = {0, 3, 18};
  const MeshGL64 out =
      Manifold(mesh).WithPrecision(0.01).RemoveDegenerates().GetMeshGL64();
  ASSERT_EQ(out.numProp, 4);
  EXPECT_GT(out.NumTri(), 0);
  for (size_t run = 0; run < out.NumRun(); ++run) {
    if (out.runOriginalID[run] == thinID) continue;
    for (size_t i = out.runIndex[run]; i < out.runIndex[run + 1]; ++i)
      EXPECT_NEAR(out.vertProperties[4 * out.triVerts[i] + 3], 0, 1e-9);
  }
}
