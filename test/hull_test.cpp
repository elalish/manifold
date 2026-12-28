// Copyright 2021 The Manifold Authors.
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
#include <utility>

#include "gtest/gtest.h"
#include "manifold/manifold.h"
#include "samples.h"
#include "test.h"

using namespace manifold;

// Check if the mesh remains convex after adding new faces
bool isMeshConvex(Manifold hullManifold, double epsilon = 0.0000001) {
  // Get the mesh from the manifold
  MeshGL64 mesh = hullManifold.GetMeshGL64();

  const auto numTri = mesh.NumTri();
  const auto numVert = mesh.NumVert();

  // Iterate over each triangle
  for (size_t t = 0; t < numTri; ++t) {
    // Get the vertices of the triangle
    auto tri = mesh.GetTriVerts(t);
    vec3 v0 = mesh.GetVertPos(tri[0]);
    vec3 v1 = mesh.GetVertPos(tri[1]);
    vec3 v2 = mesh.GetVertPos(tri[2]);

    // Compute the normal of the triangle, unless it is too narrow to have one
    vec3 normal = la::cross(v1 - v0, v2 - v0);
    const double longest =
        std::max(la::distance(v0, v1),
                 std::max(la::distance(v1, v2), la::distance(v2, v0)));
    if (la::length(normal) < epsilon * longest) continue;
    normal = la::normalize(normal);

    // Check all other vertices
    for (size_t i = 0; i < numVert; ++i) {
      if (i == tri[0] || i == tri[1] || i == tri[2])
        continue;  // Skip vertices of the current triangle

      // Get the vertex
      vec3 v = mesh.GetVertPos(i);

      // Compute the signed distance from the plane
      double distance = la::dot(normal, v - v0);

      // If any vertex lies on the opposite side of the normal direction
      if (distance > epsilon) {
        std::cout << distance << std::endl;
        // The manifold is not convex
        return false;
      }
    }
  }
  // If we didn't find any vertex on the opposite side for any triangle, it's
  // convex
  return true;
}

// Check that no input point is outside any face of the hull
bool isEveryPointInside(const Manifold& hull, const std::vector<vec3>& points,
                        double epsilon = 0.0000001) {
  const MeshGL64 mesh = hull.GetMeshGL64();
  for (size_t t = 0; t < mesh.NumTri(); ++t) {
    const auto tri = mesh.GetTriVerts(t);
    const vec3 v0 = mesh.GetVertPos(tri[0]);
    const vec3 normal = la::normalize(
        la::cross(mesh.GetVertPos(tri[1]) - v0, mesh.GetVertPos(tri[2]) - v0));
    for (const vec3& point : points) {
      if (la::dot(normal, point - v0) > epsilon) return false;
    }
  }
  return !hull.IsEmpty();
}

TEST(Hull, Tictac) {
  const double tictacRad = 100;
  const double tictacHeight = 500;
  const int tictacSeg = 500;
  const double tictacMid = tictacHeight - 2 * tictacRad;
  const auto sphere = Manifold::Sphere(tictacRad, {tictacSeg});
  const std::vector<Manifold> spheres{sphere,
                                      sphere.Translate({0, 0, tictacMid})};
  const auto tictac = Manifold::Hull(spheres);

  if (options.exportModels) WriteTestOBJ("tictac_hull.obj", tictac);

  EXPECT_NEAR(sphere.NumVert() + tictacSeg, tictac.NumVert(), 1);
}

TEST(Hull, Hollow) {
  auto sphere = Manifold::Sphere(100, {360});
  auto hollow = sphere - sphere.Scale({0.8, 0.8, 0.8});
  const double sphere_vol = sphere.Volume();
  EXPECT_FLOAT_EQ(hollow.Hull().Volume(), sphere_vol);
}

TEST(Hull, Cube) {
  std::vector<vec3> cubePts = {
      {0, 0, 0},       {1, 0, 0},   {0, 1, 0},      {0, 0, 1},  // corners
      {1, 1, 0},       {0, 1, 1},   {1, 0, 1},      {1, 1, 1},  // corners
      {0.5, 0.5, 0.5}, {0.5, 0, 0}, {0.5, 0.7, 0.2}  // internal points
  };
  auto cube = Manifold::Hull(cubePts);
  EXPECT_FLOAT_EQ(cube.Volume(), 1);
}

TEST(Hull, PointCloudInputOwnership) {
  std::vector<vec3> points = {{2, 3, 4}, {0, 0, 0}, {2, 0, 0}, {0, 3, 0},
                              {0, 0, 4}, {2, 3, 0}, {0, 3, 4}, {2, 0, 4},
                              {1, 1, 1}, {0, 0, 0}};
  const std::vector<vec3> original = points;
  const Manifold hull = Manifold::Hull(points);
  EXPECT_EQ(points, original);

  // The result owns its vertices before the input is changed or released.
  points.assign(points.size(), vec3(1000.0));
  points.clear();
  points.shrink_to_fit();
  EXPECT_EQ(hull.Status(), Manifold::Error::NoError);
  EXPECT_EQ(hull.NumVert(), 8);
  EXPECT_EQ(hull.NumTri(), 12);
  EXPECT_DOUBLE_EQ(hull.Volume(), 24);
  EXPECT_DOUBLE_EQ(hull.SurfaceArea(), 52);

  const Manifold temporary = Manifold::Hull(std::vector<vec3>(original));
  EXPECT_EQ(temporary.GetMeshGL64().vertProperties,
            hull.GetMeshGL64().vertProperties);
  EXPECT_EQ(temporary.GetMeshGL64().triVerts, hull.GetMeshGL64().triVerts);

  const std::vector<vec3> coplanar = {
      {0, 0, 0}, {2, 0, 0}, {2, 3, 0}, {0, 3, 0}, {1, 1, 0}};
  points = coplanar;
  EXPECT_TRUE(Manifold::Hull(points).IsEmpty());
  EXPECT_EQ(points, coplanar);
}

TEST(Hull, MemberUsesFinePrecision) {
  for (const auto& fixture :
       {std::make_pair(1e-8, vec3(0.0)),
        std::make_pair(1.0 / 128, vec3(1048576.0, 0, 0))}) {
    const double thickness = fixture.first;
    const Manifold box = Manifold::Cube()
                             .WithPrecision(kMinRelativePrecision)
                             .Scale({1, 1, thickness})
                             .Translate(fixture.second);
    ASSERT_EQ(box.Status(), Manifold::Error::NoError);
    ASSERT_EQ(box.NumTri(), 12);
    for (const Manifold& source : {box, Manifold(box.GetMeshGL64())}) {
      const Manifold hull = source.Hull();
      EXPECT_EQ(hull.Status(), Manifold::Error::NoError);
      EXPECT_EQ(hull.GetPrecision(), kMinRelativePrecision);
      EXPECT_EQ(hull.NumTri(), 12);
      EXPECT_EQ(hull.NumVert(), 8);
      EXPECT_NEAR(hull.Translate(-fixture.second).Volume(), thickness,
                  1e-12 * thickness);
    }
  }
}

TEST(Hull, BatchUsesFinePrecision) {
  const double thickness = 1e-8;
  const Manifold fine = Manifold::Cube()
                            .WithPrecision(kMinRelativePrecision)
                            .Scale({1, 1, thickness});
  const Manifold coarse = fine.Translate({2, 0, 0}).WithPrecision(1e-3);
  for (const auto& operands :
       {std::vector<Manifold>{fine, coarse},
        std::vector<Manifold>{coarse, Manifold(), fine}}) {
    const Manifold hull = Manifold::Hull(operands);
    EXPECT_EQ(hull.Status(), Manifold::Error::NoError);
    EXPECT_EQ(hull.GetPrecision(), kMinRelativePrecision);
    EXPECT_EQ(hull.NumTri(), 12);
    EXPECT_NEAR(hull.Volume(), 3 * thickness, 1e-12 * thickness);
  }
}

TEST(Hull, ThinOctahedronKeepsAllExtremePoints) {
  for (const double width : {1e-6, 1e-9, 1e-10, 1e-11}) {
    for (const double scale : {1e-3, 1.0, 1e3}) {
      for (const vec3 stretch : {vec3(1, width, width), vec3(width, 1, width),
                                 vec3(width, width, 1)}) {
        const Manifold source = Manifold::Sphere(1, {4})
                                    .WithPrecision(kMinRelativePrecision)
                                    .Scale(scale * stretch);
        ASSERT_EQ(source.Status(), Manifold::Error::NoError);
        ASSERT_EQ(source.NumVert(), 6);
        ASSERT_EQ(source.NumTri(), 8);
        const MeshGL64 mesh = source.GetMeshGL64();
        std::vector<vec3> points;
        for (size_t i = 0; i < mesh.NumVert(); ++i)
          points.push_back(mesh.GetVertPos(i));
        // Repeated inputs also exercise the batch hull's initial simplex.
        for (const Manifold& hull :
             {source.Hull(), Manifold::Hull({source, source})}) {
          EXPECT_EQ(hull.Status(), Manifold::Error::NoError);
          EXPECT_EQ(hull.GetPrecision(), kMinRelativePrecision);
          EXPECT_EQ(hull.NumVert(), 6);
          EXPECT_EQ(hull.NumTri(), 8);
          EXPECT_NEAR(hull.Volume() / source.Volume(), 1.0, 1e-12);
          EXPECT_TRUE(isEveryPointInside(hull, points, 2 * hull.GetEpsilon()));
        }
      }
    }
  }
}

TEST(Hull, MinkowskiUsesFinePrecision) {
  const double thickness = 1e-8;
  const Manifold box = Manifold::Cube()
                           .WithPrecision(kMinRelativePrecision)
                           .Scale({1, 1, thickness});
  const Manifold sum = box.MinkowskiSum(box);
  EXPECT_EQ(sum.Status(), Manifold::Error::NoError);
  EXPECT_EQ(sum.GetPrecision(), kMinRelativePrecision);
  EXPECT_EQ(sum.NumTri(), 12);
  EXPECT_NEAR(sum.Volume(), 8 * thickness, 1e-12 * thickness);
}

TEST(Hull, NearCoplanarSimplexVerticesAreNotReinserted) {
  // A thin face can round one of its own vertices above the face plane.
  // Loading through MeshGL64 keeps the precision needed for this solid.
  MeshGL64 mesh;
  mesh.numProp = 3;
  mesh.vertProperties = {
      -0.021666086320269905,   -0.0090054322606567087, -0.027177538019944526,
      -3.5652512359661623e-11, 2.8628529346374267e-10, -6.6439881561969688e-11,
      -0.021666086355922418,   -0.0090054319743714147, -0.027177538086384408,
      -0.0012878569114219305,  -0.0059810153077275458, -0.025080740069225657,
      0.0023605150890784795,   -0.0040952800456180395, -0.018912990227670772};
  mesh.triVerts = {3, 0, 1, 3, 1, 2, 3, 2, 0, 4, 1, 0, 4, 2, 1, 4, 0, 2};
  const Manifold input(mesh);
  ASSERT_EQ(input.Status(), Manifold::Error::NoError);
  ASSERT_EQ(input.NumVert(), 5);
  ASSERT_EQ(input.GetPrecision(), kMinRelativePrecision);

  const Manifold hull = input.Hull();
  EXPECT_EQ(hull.Status(), Manifold::Error::NoError);
  EXPECT_EQ(hull.GetPrecision(), kMinRelativePrecision);
  EXPECT_EQ(hull.NumVert(), 5);
  EXPECT_EQ(hull.NumTri(), 6);
  EXPECT_EQ(hull.Genus(), 0);
  EXPECT_EQ(hull.Decompose().size(), 1);
  EXPECT_NEAR(hull.Volume(), 4.6934392923626526e-14, 1e-20);
  std::vector<vec3> points;
  for (size_t i = 0; i < mesh.NumVert(); ++i)
    points.push_back(mesh.GetVertPos(i));
  const double tolerance = hull.GetPrecision() * hull.BoundingBox().Scale();
  EXPECT_TRUE(isEveryPointInside(hull, points, tolerance));
  EXPECT_TRUE(isMeshConvex(hull, tolerance));
}

TEST(Hull, Empty) {
  const std::vector<vec3> tooFew{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}};
  EXPECT_TRUE(Manifold::Hull(tooFew).Simplify().IsEmpty());

  const std::vector<vec3> coplanar{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0}};
  EXPECT_TRUE(Manifold::Hull(coplanar).Simplify().IsEmpty());
}

TEST(Hull, MengerSponge) {
  Manifold sponge = MengerSponge(4);
  sponge = sponge.Rotate(10, 20, 30);
  Manifold spongeHull = sponge.Hull();
  EXPECT_EQ(spongeHull.NumTri(), 12);
  EXPECT_FLOAT_EQ(spongeHull.SurfaceArea(), 6);
  EXPECT_FLOAT_EQ(spongeHull.Volume(), 1);
}

TEST(Hull, Sphere) {
  Manifold sphere = Manifold::Sphere(1, {1500});
  sphere = sphere.Translate(vec3(0.5));
  Manifold sphereHull = sphere.Hull();
  EXPECT_EQ(sphereHull.NumTri(), sphere.NumTri());
  EXPECT_FLOAT_EQ(sphereHull.Volume(), sphere.Volume());
}

TEST(Hull, FailingTest1) {
  // 39202.stl
  const std::vector<vec3> hullPts = {
      {-24.983196259f, -43.272167206f, 52.710712433f},
      {-25.0f, -12.7726717f, 49.907142639f},
      {-23.016393661f, 39.865562439f, 79.083930969f},
      {-24.983196259f, -40.272167206f, 52.710712433f},
      {-4.5177311897f, -28.633184433f, 50.405872345f},
      {11.176083565f, -22.357545853f, 45.275596619f},
      {-25.0f, 21.885698318f, 49.907142639f},
      {-17.633232117f, -17.341972351f, 89.96282196f},
      {26.922552109f, 10.344738007f, 57.146999359f},
      {-24.949174881f, 1.5f, 54.598075867f},
      {9.2058267593f, -23.47851944f, 55.334011078f},
      {13.26748085f, -19.979951859f, 28.117856979f},
      {-18.286884308f, 31.673814774f, 2.1749999523f},
      {18.419618607f, -18.215343475f, 52.450099945f},
      {-24.983196259f, 43.272167206f, 52.710712433f},
      {-1.6232370138f, -29.794223785f, 48.394889832f},
      {49.865573883f, -0.0f, 55.507141113f},
      {-18.627283096f, -39.544368744f, 55.507141113f},
      {-20.442623138f, -35.407661438f, 8.2749996185f},
      {10.229375839f, -14.717799187f, 10.508025169f}};
  auto hull = Manifold::Hull(hullPts);
  if (options.exportModels) WriteTestOBJ("failing_test1.obj", hull);
  EXPECT_TRUE(isMeshConvex(hull, 1.09375e-05));
}

TEST(Hull, FailingTest2) {
  // 1750623.stl
  const std::vector<vec3> hullPts = {
      {174.17001343f, -12.022000313f, 29.562002182f},
      {174.51400757f, -10.858000755f, -3.3340001106f},
      {187.50801086f, 22.826000214f, 23.486001968f},
      {172.42800903f, 12.018000603f, 28.120000839f},
      {180.98001099f, -26.866001129f, 6.9100003242f},
      {172.42800903f, -12.022000313f, 28.120000839f},
      {174.17001343f, 19.498001099f, 29.562002182f},
      {213.96600342f, 2.9400000572f, -11.100000381f},
      {182.53001404f, -22.49200058f, 23.644001007f},
      {175.89401245f, 19.900001526f, 16.118000031f},
      {211.38601685f, 3.0200002193f, -14.250000954f},
      {183.7440033f, 12.018000603f, 18.090000153f},
      {210.51000977f, 2.5040001869f, -11.100000381f},
      {204.13601685f, 34.724002838f, -11.250000954f},
      {193.23400879f, -24.704000473f, 17.768001556f},
      {171.62800598f, -19.502000809f, 27.320001602f},
      {189.67401123f, 8.486000061f, -5.4080004692f},
      {193.23800659f, 24.704000473f, 17.758001328f},
      {165.36801147f, -6.5600004196f, -14.250000954f},
      {174.17001343f, -19.502000809f, 29.562002182f},
      {190.06401062f, -0.81000006199f, -14.250000954f}};
  auto hull = Manifold::Hull(hullPts);
  if (options.exportModels) WriteTestOBJ("failing_test2.obj", hull);
  EXPECT_TRUE(isMeshConvex(hull, 2.13966e-05));
}

TEST(Hull, CoplanarClusters) {
  // A convex polygon swept by an octahedron (a Minkowski sum): every corner
  // of the polygon shifted by each octahedron vertex. Large exactly coplanar
  // clusters; the visibility test used to remove faces the new point merely
  // lay on, leaving inward-facing faces and points far outside the hull.
  const std::vector<vec3> hullPts = {
      {2.2965078353881836, 1.8417460918426514, 2.041705846786499},
      {2.3199396133422852, 1.8417460918426514, 2.041705846786499},
      {2.3082237243652344, 1.8300302028656006, 2.041705846786499},
      {2.3082237243652344, 1.8534619808197021, 2.041705846786499},
      {2.3082237243652344, 1.8417460918426514, 2.0299899578094482},
      {2.3082237243652344, 1.8417460918426514, 2.0534217357635498},
      {2.2965078353881836, 1.7583343982696533, 2.041705846786499},
      {2.3199396133422852, 1.7583343982696533, 2.041705846786499},
      {2.3082237243652344, 1.7466185092926025, 2.041705846786499},
      {2.3082237243652344, 1.7700502872467041, 2.041705846786499},
      {2.3082237243652344, 1.7583343982696533, 2.0299899578094482},
      {2.3082237243652344, 1.7583343982696533, 2.0534217357635498},
      {2.8965883255004883, 1.1582539081573486, 2.6417863368988037},
      {2.9200201034545898, 1.1582539081573486, 2.6417863368988037},
      {2.9083042144775391, 1.1465380191802979, 2.6417863368988037},
      {2.9083042144775391, 1.1699697971343994, 2.6417863368988037},
      {2.9083042144775391, 1.1582539081573486, 2.6300704479217529},
      {2.9083042144775391, 1.1582539081573486, 2.6535022258758545},
      {2.9465782642364502, 1.1582539081573486, 2.6917762756347656},
      {2.9700100421905518, 1.1582539081573486, 2.6917762756347656},
      {2.958294153213501, 1.1465380191802979, 2.6917762756347656},
      {2.958294153213501, 1.1699697971343994, 2.6917762756347656},
      {2.958294153213501, 1.1582539081573486, 2.6800603866577148},
      {2.958294153213501, 1.1582539081573486, 2.7034921646118164},
      {2.9465782642364502, 1.2416656017303467, 2.6917762756347656},
      {2.9700100421905518, 1.2416656017303467, 2.6917762756347656},
      {2.958294153213501, 1.2299497127532959, 2.6917762756347656},
      {2.958294153213501, 1.2533814907073975, 2.6917762756347656},
      {2.958294153213501, 1.2416656017303467, 2.6800603866577148},
      {2.958294153213501, 1.2416656017303467, 2.7034921646118164},
      {2.3464977741241455, 1.8417460918426514, 2.0916957855224609},
      {2.3699295520782471, 1.8417460918426514, 2.0916957855224609},
      {2.3582136631011963, 1.8300302028656006, 2.0916957855224609},
      {2.3582136631011963, 1.8534619808197021, 2.0916957855224609},
      {2.3582136631011963, 1.8417460918426514, 2.0799798965454102},
      {2.3582136631011963, 1.8417460918426514, 2.1034116744995117},
  };
  auto hull = Manifold::Hull(hullPts);
  if (options.exportModels) WriteTestOBJ("coplanar_clusters.obj", hull);
  EXPECT_TRUE(isMeshConvex(hull));
  EXPECT_NEAR(hull.Volume(), 0.002259329608, 1e-12);
}

TEST(Hull, NearCoplanarFold) {
  // A point within epsilon above a face, on the inner side of one of its edges.
  // Keeping that face folded the new triangle back over it.
  const std::vector<vec3> hullPts = {
      {-0x1.4ee12a11cf174p-4, -0x1.54f3a76ac6401p-2, -0x1.f000bf2f2f9c5p-2},
      {-0x1.4ecbc87cb1179p-4, 0x1.8a96e99eda124p-4, -0x1.f923c4e27e38ep-2},
      {-0x1.4eaef28b4d685p-4, -0x1.5bed770629debp-2, -0x1.f0150e32d645bp-2},
      {-0x1.4e64d1230c345p-4, -0x1.817ceb61c0841p-2, -0x1.e1122d52d828fp-2},
      {-0x1.4dcc517664b17p-4, 0x1.e10bfaa7998c1p-2, -0x1.965107a45f08ap-2},
      {-0x1.4ca0401984232p-4, 0x1.e3c2aab017514p-2, -0x1.986dae5e5ec5dp-2},
      {-0x1.49d8282619b71p-4, -0x1.e3c2a684ddd9p-2, -0x1.b6010f66d62d4p-2},
      {-0x1.2e84095d867bdp-4, -0x1.51613a8b9f827p-2, -0x1.f27bc3c913456p-2},
      {-0x1.293ffb61e9c6p-4, -0x1.5b782bd003b8ap-2, -0x1.f033cf476fe1fp-2},
      {-0x1.0037fd87c2667p-4, 0x1.502742c3321cbp-4, -0x1.fcdcdb7c2f6d1p-2},
      {-0x1.001ede75832b6p-4, -0x1.5557e99548e9ap-2, -0x1.f28d7cb16ed5bp-2},
      {-0x1.fcccc7cf1850bp-5, 0x1.57e4fe6dd25ebp-4, -0x1.fce925a53b944p-2},
      {-0x1.f5c599f6874e3p-5, -0x1.54bb60a44277ep-2, -0x1.f2c912dd66f3ep-2},
      {-0x1.a78efeecd05dfp-5, 0x1.db88f2caacf16p-2, 0x1.fffffbd4c8dbp-2},
      {-0x1.a0d005257579cp-5, 0x1.58264c6396bd7p-4, -0x1.fb9b79efef2bep-2},
      {-0x1.976edc1180893p-5, -0x1.e1a6dce8e74f1p-2, -0x1.b9a4efc10f291p-2},
      {-0x1.93f158cb2a18fp-5, -0x1.8241e0257232ep-2, -0x1.e0beff162d33dp-2},
      {0x1.3e3ace9f2b869p-8, 0x1.8125132b8e86fp-2, -0x1.b2d261ffff0e5p-2},
      {0x1.507a39ae251c8p-8, -0x1.4298ab00e9de6p-2, -0x1.f980149e8ee6cp-2},
      {0x1.5ff810094da5p-8, 0x1.1b740b120c501p-4, -0x1.0000024e80a4bp-1},
      {0x1.0e5a7ed137cadp-4, -0x1.b9ba3be96352fp-2, 0x1.dbcc72343909cp-2},
      {0x1.0f38c9fb6f6dep-4, -0x1.b5bebab8a8276p-2, -0x1.c1f8dd4d0920bp-2},
      {0x1.4d56820f1e318p-4, 0x1.58b2b09fd8e31p-2, 0x1.f0251f71aa1acp-2},
      {0x1.4d65df1096f0cp-4, 0x1.537ea666762f1p-2, -0x1.ad33618cf4ca3p-2},
      {0x1.4ecc7d6a254d2p-4, -0x1.98fb1d84ef894p-2, -0x1.ccba4c60d3242p-2},
  };
  auto hull = Manifold::Hull(hullPts);
  if (options.exportModels) WriteTestOBJ("near_coplanar_fold.obj", hull);
  EXPECT_TRUE(isMeshConvex(hull));
  EXPECT_TRUE(isEveryPointInside(hull, hullPts));
}

TEST(Hull, NearCoplanarFoldSecondEdge) {
  // As above, but the face is first reached across an edge that does not fold.
  const std::vector<vec3> hullPts = {
      {-0x1.6102379d5c083p-6, -0x1.17bc079edcf4dp-2, 0x1.3a88a7214d888p-6},
      {-0x1p-4, -0x1.db5c49ccbb67p-5, 0x1.a86c03926efa8p-2},
      {-0x1p-4, 0x1.cd60574187958p-2, -0x1.18cdf12a9c652p-2},
      {-0x1.fdc66576cdf94p-5, 0x1.ce0a03a128b8p-2, -0x1.18934d8ff79aap-2},
      {0x1.00000bd4c86ecp-4, 0x1.c3b46259b547cp-4, -0x1.3607eebf9fffp-2},
      {0x1.5555270cfcdabp-5, -0x1.95d22eea3f368p-2, -0x1.6d5f91501d8e7p-3},
      {-0x1p-4, -0x1.e8ff2e59ce758p-4, -0x1.5f4a547baa548p-5},
      {-0x1.59ae538e35d69p-5, -0x1.1161b1036d90fp-3, -0x1.ca11ae796f81cp-2},
      {-0x1.00000682d34bap-4, -0x1.f74ca59a66c38p-3, -0x1.51df270a377c9p-6},
      {-0x1.00000b3e6363cp-4, -0x1.fc0a8d7c000fdp-3, 0x1.ef7b3552e6021p-3},
      {0x1.589d96a27ca94p-6, 0x1.5173c6cea866p-2, 0x1.b59bc7598479cp-2},
  };
  auto hull = Manifold::Hull(hullPts);
  if (options.exportModels) WriteTestOBJ("near_coplanar_fold_edge.obj", hull);
  EXPECT_TRUE(isMeshConvex(hull));
  EXPECT_TRUE(isEveryPointInside(hull, hullPts));
}

TEST(Hull, NearCoplanarFoldBelowFace) {
  // The point is just below the kept face, which shares a slightly concave edge
  // with a visible face.
  const std::vector<vec3> hullPts = {
      {0x1.a42eacd4f05fep+0, 0x1.0aff9fc8d7a1ep+1, 0x1.afd4da152e446p+0},
      {-0x1.65d4d098670e8p-2, 0x1.4a7fb159934ccp+1, 0x1.67b1509a787e9p-1},
      {0x1.ac3693fff3229p+0, 0x1.0a1dd07130f2fp+1, 0x1.b40322b58debbp+0},
      {0x1.d886b69e6e07dp+0, 0x1.f8ce9b44af10ep+0, 0x1.c09144a33a2a2p+0},
      {-0x1.076a2c94a8038p+1, 0x1.43b699575a8eep+1, -0x1.ac71ca70c0dbap-2},
      {-0x1.0923e1d544db2p+1, 0x1.45361d06d19a7p+1, -0x1.ac487844d34c2p-2},
      {0x1.260793fd04cfcp+1, 0x1.ac2ad1d9e37d9p+0, 0x1.dfea18b878755p+0},
      {0x1.9ab4a19675a85p+0, 0x1.0a8f1add3913bp+1, 0x1.b770390bb9701p+0},
      {0x1.a5aaa680c1b9dp+0, 0x1.0785f5bf892fdp+1, 0x1.bd3674b763666p+0},
      {-0x1.55660a22d628bp-2, 0x1.450421fe0dba1p+1, 0x1.a4f438af49e85p-1},
      {0x1.97de1634de3c8p+0, 0x1.06b340f846cf7p+1, 0x1.c56fa635b3ac5p+0},
      {-0x1.5f8b7c5f3f526p-2, 0x1.452a11b7913dbp+1, 0x1.a3a8ddf467dbcp-1},
      {0x1.96495849a7163p+0, 0x1.0688286fd0454p+1, 0x1.c68a13593fcd8p+0},
      {0x1.95c6008ced7c3p+0, 0x1.066f69a103ccbp+1, 0x1.c70564f4890dfp+0},
      {-0x1.e78679db80ceap+0, -0x1.b568bddee700ep+0, -0x1.490088c106b1p+1},
      {-0x1.7cfd1d6208ddcp-2, 0x1.4112197d86779p+1, 0x1.b8f6e2e7c590fp-1},
      {0x1.1a99392dd95d1p+1, 0x1.9e95c40c26ba5p+0, 0x1.00515d981accep+1},
      {0x1.c436fdbbb7ed7p+0, 0x1.e4f7fdbfc68e8p+0, 0x1.e202316c3a7dcp+0},
      {-0x1.da108cafb3246p+0, 0x1.2dd63f42e6266p+1, 0x1.bfaa09af55a95p-3},
      {0x1.5553433ecbb56p+0, 0x1.f2208e7575772p+0, 0x1.022b9b2948192p+1},
      {-0x1.cb6d8dc5124acp-2, 0x1.30db0513a59ffp+1, 0x1.21f2a5ceed799p+0},
      {0x1.ef6f2a7bdfe55p+0, -0x1.6236e6d86b5fep+1, 0x1.7e7af89fa83c6p-4},
      {0x1.b5c3ffaccaa6ap+0, 0x1.6ec7e7444a164p+0, 0x1.31a174f4c8e18p+1},
      {-0x1.a8415ea76b1bcp+0, -0x1.0a7adcc03d27p+1, -0x1.b2822ca184c61p+0},
      {-0x1.d71b439495c8ap+0, 0x1.0dbabeb2b4763p+1, 0x1.3b857a16a4b1cp-1},
      {0x1.89a62ca820d42p+0, 0x1.79a406a92aaecp+0, 0x1.349784725b7a6p+1},
  };
  auto hull = Manifold::Hull(hullPts);
  if (options.exportModels) WriteTestOBJ("near_coplanar_fold_below.obj", hull);
  EXPECT_TRUE(isMeshConvex(hull, 1e-6));
  EXPECT_TRUE(isEveryPointInside(hull, hullPts, 1e-6));
}

TEST(Hull, DisabledFaceTest) {
  // 101213.stl
  const std::vector<vec3> hullPts = {
      {65.398902893, 58.303115845, 58.765388489},
      {42.147319794, 44.512584686, 75.703102112},
      {89.208251953, 97.092460632, 41.632453918},
      {69.860748291, 69.860748291, 56.492958069},
      {45.375354767, 39.067985535, 64.844772339},
      {26.555616379, 18.671405792, 81.067504883},
      {88.179382324, 81.083595276, 43.981628418},
      {51.823883057, 50.247039795, 70.359062195},
      {58.489616394, 72.681190491, 51.274829865},
      {110, 10, 65},
      {29.590316772, 20.917686462, 73.143547058},
      {101.61526489, 98.461585999, 30.909877777}};
  auto hull = Manifold::Hull(hullPts);
  if (options.exportModels) WriteTestOBJ("disabledFaceTest.obj", hull);
  EXPECT_TRUE(!hull.IsEmpty());
  EXPECT_TRUE(isMeshConvex(hull));
}

TEST(Hull, Degenerate2D) {
  // issue 1491
  // note that we need 5 points to trigger this bug
  Manifold hull = Manifold::Hull({
      {0.0, 0.0, 0.0},
      {0.0, 0.0, 1.0},
      {0.5, 0.0, 0.0},
      {0.5, 0.0, 0.0},
      {0.5, 0.0, 1.0},
  });
  EXPECT_TRUE(hull.IsEmpty());
}

TEST(Hull, Degenerate1D) {
  Manifold hull = Manifold::Hull({
      {0.0, 0.0, 0.0},
      {0.0, 0.0, 0.0},
      {0.5, 0.0, 0.0},
      {0.5, 0.0, 0.0},
      {0.5, 0.0, 0.0},
  });
  EXPECT_TRUE(hull.IsEmpty());
}

TEST(Hull, SamePoint) {
  for (const vec3 point : {vec3(0.0), vec3(1, 2, 3)}) {
    const Manifold hull = Manifold::Hull(std::vector<vec3>(5, point));
    EXPECT_EQ(hull.Status(), Manifold::Error::NoError);
    EXPECT_TRUE(hull.IsEmpty());
  }
}

TEST(Hull, NotEnoughPoints) {
  Manifold hull = Manifold::Hull({
      {0.0, 0.0, 0.0},
      {0.5, 0.0, 0.0},
  });
  EXPECT_TRUE(hull.IsEmpty());
}

TEST(Hull, EmptyHull) {
  Manifold hull = Manifold::Hull(std::vector<vec3>());
  EXPECT_TRUE(hull.IsEmpty());
}

TEST(Hull, NonFinite) {
  for (const vec3 bad :
       {vec3(NAN), vec3(INFINITY, 0, 0), vec3(0, 0, -INFINITY)}) {
    for (const int i : {0, 4}) {
      std::vector<vec3> points{
          {0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {1, 1, 1}};
      points[i] = bad;
      EXPECT_EQ(Manifold::Hull(points).Status(),
                Manifold::Error::NonFiniteVertex)
          << i;
    }
  }
}

TEST(Hull, CoarseDeterministic) {
  // Coarse precision makes RemoveDegenerates collapse edges, which depends on
  // the halfedge order of the hull. The hull needs enough halfedges to
  // run in parallel.
  for (const double precision : {1e-3, 1e-2}) {
    const Manifold s = Manifold::Sphere(0.02, {96}).WithPrecision(precision);
    std::vector<Manifold> parts;
    for (const vec3 v : {vec3(0, 0, 0), vec3(1, 0, 0), vec3(0, 1, 0)})
      parts.push_back(s.Translate(v));
    const MeshGL64 first = Manifold::Hull(parts).GetMeshGL64();
    for (int i = 0; i < 5; ++i) {
      const MeshGL64 mesh = Manifold::Hull(parts).GetMeshGL64();
      EXPECT_EQ(mesh.vertProperties, first.vertProperties) << precision;
      EXPECT_EQ(mesh.triVerts, first.triVerts) << precision;
    }
  }
}

TEST(Hull, NearParallelPlanesContainEveryInput) {
  // Regression data from #2182: two near-parallel planes lost an outer point.
  const std::vector<vec3> points = {
      {0x1.494fa9e942c44p-3, -0x1.0596595ad6612p-2, 0x1.38e4d3891affp-1},
      {0x1.77ca7dafc9db8p-3, 0x1.b5952b0d64cd4p-2, -0x1.4de31c1ca111p-4},
      {-0x1.8c8bd79b1d773p-4, -0x1.0af10d7570ae9p-1, -0x1.dd0fe960ae8c4p-4},
      {0x1.ca13818f54edp-1, 0x1.4aa69cab829ap-3, -0x1.a535880d4d568p-2},
      {-0x1.083a75dad1c88p-1, -0x1.5675bc1d1547cp-3, 0x1.92e258821ca21p-1},
      {0x1.e754360525d52p-3, -0x1.15fc8210f71ebp+0, 0x1.09c1fc7d4d34p-5},
      {0x1.bf4c4b4e7e091p-4, 0x1.d86bfcd93b27cp-1, 0x1.3f310262cc053p-2},
      {0x1.dc7b3c4ae841bp-3, -0x1.22e57a449e88fp-1, -0x1.6735d8664ee5bp-1},
      {-0x1.343fd857e1049p-2, -0x1.b2e4ffdceff6fp-5, 0x1.ee894656e6d0dp-2},
      {-0x1.445ecb6ee63bp-5, -0x1.f256135a17aa6p-4, 0x1.060fa548a2928p+0},
      {0x1.65a9a6b39035dp-2, 0x1.4359402fa8df4p-4, 0x1.e2528821ecb53p-2},
      {-0x1.9bccff8aebd82p-3, 0x1.b65fe7e1f65e5p-2, 0x1.2515122f27c88p-1},
      {0x1.599ae10931f7cp-1, -0x1.5d315246a835bp-2, -0x1.3c3f3b689e41ap-2},
      {0x1.4fa35af8cb058p-3, 0x1.27028a8d548a5p-1, 0x1.06662179f8012p-5},
      {0x1.ad01521d8202p-2, -0x1.34bea3502ba6bp-3, -0x1.961f60f4e1e52p-1},
      {0x1.c1e1a96f5c2e3p-1, 0x1.2d0d7da849bbp-2, -0x1.40350e9c65075p-2},
      {0x1.04c22ac7405cdp-1, 0x1.d5c81961c737p-1, 0x1.4d56beb5d8c28p-1},
      {0x1.d1b48fd866eaap-2, -0x1.2d0ea46ba3c3ep-4, 0x1.ad36ae24027ebp-3},
      {0x1.05175d98103f8p-2, -0x1.723ec14c421ebp-4, 0x1.147a06c2b4db4p-1},
      {0x1.f74946986dfc9p-2, -0x1.00ed1ac084223p+0, -0x1.6a93a30d3edaap-2},
      {0x1.dce5e8b083928p-1, 0x1.599d8c8b4b62p-4, -0x1.07dbcdeda268cp-1},
      {0x1.3b53b56260239p-2, 0x1.8919ef423a583p-1, -0x1.c08d4a815d0d6p-4},
      {-0x1.1ef2286ceb1bcp-2, -0x1.bbbdb86172d1fp-3, 0x1.700e15a732f8dp-2},
      {0x1.04c5dbc603edcp-4, -0x1.dd9ca84908aeep-2, 0x1.53316af45cd65p-1},
      {-0x1.c4591bf4dd53dp-2, -0x1.9134253757143p-3, 0x1.4a4cd3d0df332p-1},
      {0x1.8c60d57976f31p-5, 0x1.4ebb7b2c007cfp-2, 0x1.80cff6f370d0fp-4},
      {0x1.5b9cb1297893p-2, 0x1.35c2625699411p-1, -0x1.00d6608dd9752p-2},
      {-0x1.8034f972d2e6cp-3, -0x1.9bcd76d8df8a3p-1, -0x1.d5b2ecc00d9d2p-4},
      {0x1.55113043cae55p-3, 0x1.92599625c4fffp-1, 0x1.1fc85bfa51b52p-3},
      {-0x1.555610bebd35dp-4, 0x1.3b4ecd0d5cddcp-1, 0x1.e4e2fb6ecdb62p-2},
      {-0x1.062224db6bb2ep-3, 0x1.6ee6cc08618adp-1, 0x1.351bce5b9221dp-1},
      {0x1.b41cb562e51b4p-3, -0x1.352974a3ff22p-2, 0x1.fd632a39ac61p-2},
      {-0x1.3f3f273b545fp-3, -0x1.3b4451957473bp-1, 0x1.e9017ab8da8bp-1},
      {0x1.2d8bd662edc93p-2, -0x1.3333c45521e0dp+0, -0x1.000e02aad1e07p-3},
      {0x1.62f2ad9098cep-4, -0x1.d96ffc7e9bb32p-4, 0x1.9fff7eb8b9eeap-1},
      {0x1.05506b0320875p-4, -0x1.e252d2cf97443p-3, -0x1.e1ee5c1dc238cp-3},
      {-0x1.b4d3b32b298acp-2, -0x1.40e1100277a3ep-3, 0x1.47ef4549f39b7p-1},
      {0x1.033a00dfaa3eep-7, 0x1.d6dfb456c7d74p-1, 0x1.edca253e2669dp-2},
      {0x1.24334ff32f938p-1, 0x1.b0071c376bbe3p-4, -0x1.d370893020ab7p-1},
      {-0x1.6adacb253102fp-2, -0x1.434684edfc0e3p-1, 0x1.0c2bdf51e3041p-2},
      {0x1.7453817927abbp-1, -0x1.1d99482a6e6ffp-2, -0x1.74cab4a7ec4d8p-2},
      {0x1.01c0814153071p+0, 0x1.365644030626p-8, -0x1.5f69c557d030dp-1},
      {0x1.0ebcd890d8644p-1, 0x1.1528f56fdf3a4p-1, -0x1.36b66c01d7e4bp-1},
      {0x1.abc4587a1f9eap-3, -0x1.18ac0e8dfedaap-1, 0x1.7c938f0a81111p-2},
  };
  for (const double scale : {0.25, 1.0, 8.0}) {
    SCOPED_TRACE(scale);
    std::vector<vec3> scaled;
    for (const vec3& point : points) scaled.push_back(point * scale);
    const Manifold hull = Manifold::Hull(scaled);
    ASSERT_EQ(hull.Status(), Manifold::Error::NoError);
    EXPECT_NEAR(hull.Volume(), 1.306532766530369 * scale * scale * scale,
                1e-6 * scale * scale * scale);
    EXPECT_TRUE(isMeshConvex(hull, 2e-6 * scale));
    EXPECT_TRUE(isEveryPointInside(hull, scaled, 2e-6 * scale));
  }
}

TEST(Hull, NearCoplanarHorizonRemainsConvex) {
  // Regression from #2190: recovering an outside point left 17 hull vertices
  // above a face by up to 0.012.
  const std::vector<vec3> points = {
      {0x1.57d944199458cp-2, -0x1.e3e8261d1b273p-2, -0x1.ac9bb620d3e1cp-5},
      {0x1.437b1f9a22a07p-1, 0x1.41d5b9e6a9502p-1, -0x1.204875c149e29p-3},
      {-0x1.bf1f36b878432p-13, 0x1.3abafe0b7f96cp-4, 0x1.f0acdc6326d9ap-4},
      {0x1.aa5db857eb9p-4, -0x1.e47d04f4ab91p-1, -0x1.88757f71c0dfcp-2},
      {0x1.0de5fdd63d2bp-4, -0x1.34c8f6a2288f9p-2, -0x1.2f337a98d488ep-1},
      {-0x1.27fce780163bcp-1, -0x1.e2431aea1c0f6p-3, 0x1.5389d9cefce45p-1},
      {0x1.cb46c04dbc46ap-1, -0x1.28c2a26b368p-4, -0x1.b49d518ac9da1p-2},
      {0x1.cc8c0743ef5e2p-1, -0x1.65e31cab62d4p-3, -0x1.2ef32189ec911p-1},
      {-0x1.ab7578e82f939p-2, -0x1.f4b00a0d5a064p-2, -0x1.7629938959a78p-6},
      {0x1.c9b085e6a934fp-1, 0x1.5098b1c7fbc5p-4, -0x1.6b9bc4b445006p-3},
      {0x1.69f10b729c848p-1, 0x1.8ece36b6957eep-2, 0x1.47c9e21e19802p-1},
      {-0x1.588e1c7095092p-1, -0x1.311d8b3c1b02ep-1, 0x1.101a1aa9b795ep-2},
      {0x1.81940b0ae129p-4, -0x1.678b028b71ed9p-1, 0x1.2fab12f1086e8p-6},
      {0x1.62f015b27f382p-2, 0x1.940d79aa6a72p-2, 0x1.06ef4760ff4c4p-10},
      {0x1.1d33cd7e7c919p-1, -0x1.3a805351e370ap-1, -0x1.5772f1df636fep-1},
      {0x1.c47bfc18d2346p-1, -0x1.0cf91f5abb47ep-3, -0x1.fb2d70e6e4e2ap-2},
      {0x1.9d24cb50896c6p-1, -0x1.441d348790a78p-2, -0x1.4c62283cbdb7bp-1},
      {-0x1.97f8ef86fa0bp-6, -0x1.02014814b0554p+0, -0x1.feee85fc817a7p-3},
      {-0x1.4af6ab6769ec9p-2, -0x1.91b0bf912301dp-1, 0x1.452e5125b2263p-1},
      {-0x1.6b0107edf451bp-1, -0x1.26c1c0ca0a9fap-2, 0x1.a12d8b21d4fe7p-1},
      {0x1.39cce6ce05de4p-2, -0x1.1629b01c74028p-2, -0x1.f351e77a3b52fp-1},
      {0x1.946c89679f115p-4, 0x1.e8a32a38f2b13p-2, 0x1.25f629d0e546p-1},
      {0x1.0491ae6a08dabp-1, 0x1.2b896bca0006ep-1, 0x1.556144774e7c3p-7},
      {0x1.19ccc0854e8c8p-2, -0x1.35a8e8d14de5dp-2, 0x1.4b7a1e9aa2b31p-2},
      {-0x1.42d7f121f9a39p-4, 0x1.a7ab023737506p-5, 0x1.c73b6479039bp-3},
      {0x1.856ff481ac5p-6, 0x1.c74dfa406e8ffp-5, 0x1.701d1976c072dp-5},
      {-0x1.0eb3a2bec07aap-1, -0x1.e1b2be045f6a7p-1, -0x1.11ba516189fd4p-1},
      {-0x1.0ef9c72235f99p-2, -0x1.2f05e77030fadp-1, 0x1.aac5e6da536ddp-1},
      {-0x1.1a6f9475d8abp-2, -0x1.519652a1c79dep-2, 0x1.4416b55176897p+0},
      {-0x1.be812dc25f124p-2, -0x1.8a17b62727bcep-1, -0x1.b99b109623ecdp-2},
      {0x1.04bc351fae23ep+0, 0x1.2d610801e4dfap-1, 0x1.95f89893623eap-2},
      {0x1.3ccdd2242dee9p-2, 0x1.76e882e73d2c6p-2, 0x1.75c1880d1a33fp-6},
      {-0x1.00b12fdd8f83ap-4, -0x1.f64c370d67c73p-2, -0x1.51b917072d8cdp-1},
      {0x1.4b8e69d1f4939p-2, 0x1.7a3d15883c26fp-1, 0x1.2a9f319e00523p-1},
      {0x1.80ca2606ed96fp-3, 0x1.dd65c1481b498p-8, -0x1.4c411580fa84cp-2},
      {-0x1.b7f32b4751d84p-2, -0x1.73287e4bcfcdfp-2, 0x1.95753774ecde8p-3},
      {-0x1.fc5141cdf42fep-3, -0x1.35ac672c0089p+0, -0x1.5732a2d09d986p-3},
      {0x1.62d9f532693b6p-3, -0x1.84fbba8422387p-2, -0x1.d0931759c27d2p-1},
      {-0x1.c59fb6068d7a8p-5, -0x1.2bf343c07416p-1, 0x1.e01bb762a808ep-2},
      {0x1.887542d71f899p-1, -0x1.6b20b36cf201dp-2, -0x1.46161c69ddf2p-1},
      {-0x1.621cad7142144p-2, -0x1.d1fd976ec89b2p-4, 0x1.c1dbfcbabdc72p-2},
      {0x1.5b9d9cb6a14bfp-1, 0x1.8e0483bc22908p-3, 0x1.887f3ec0e7435p-2},
      {0x1.7d82973e127dp-5, -0x1.3f1ecdd5e468p-5, 0x1.259bd1d360502p+0},
  };
  for (const double scale : {0.25, 1.0, 8.0}) {
    SCOPED_TRACE(scale);
    std::vector<vec3> scaled;
    for (const vec3& point : points) scaled.push_back(point * scale);
    const Manifold hull = Manifold::Hull(scaled);
    ASSERT_EQ(hull.Status(), Manifold::Error::NoError);
    EXPECT_NEAR(hull.Volume(), 1.4262858824616125 * scale * scale * scale,
                1e-6 * scale * scale * scale);
    EXPECT_TRUE(isMeshConvex(hull, 2e-6 * scale));
    EXPECT_TRUE(isEveryPointInside(hull, scaled, 2e-6 * scale));
  }
}

// The faces on both sides of a thin cloud are nearly parallel, and those around
// its rim are narrow, so rounding errors can easily fold or split the hull or
// leave out points (#2295).
TEST(Hull, ThinClouds) {
  std::vector<vec3> random;
  for (int i = 1; i <= 300; ++i) {
    random.push_back({std::fmod(i * 0.6180339887498949, 1.0),
                      std::fmod(i * 0.7548776662466927, 1.0),
                      std::fmod(i * 0.5698402909980532, 1.0)});
  }
  std::vector<vec3> grid, disk;
  for (const vec3& p : random) {
    grid.push_back({std::floor(9 * p.x) / 8, std::floor(9 * p.y) / 8, p.z});
    disk.push_back({cosd(360 * p.x), sind(360 * p.x), p.z});
  }
  for (const std::vector<vec3>& cloud : {random, grid, disk}) {
    for (const double thickness : {3e-7, 5e-7, 1e-6, 1e-5, 1e-4}) {
      for (const double degrees : {0, 34}) {
        SCOPED_TRACE(testing::Message() << thickness << " " << degrees);
        std::vector<vec3> points;
        for (const vec3& p : cloud) {
          const double z = thickness * p.z;
          points.push_back({cosd(degrees) * p.x - sind(degrees) * z, p.y,
                            sind(degrees) * p.x + cosd(degrees) * z});
        }
        const Manifold hull = Manifold::Hull(points);
        ASSERT_EQ(hull.Status(), Manifold::Error::NoError);
        EXPECT_GT(hull.Volume(), 0);
        EXPECT_EQ(hull.Genus(), 0);
        EXPECT_EQ(hull.Decompose().size(), 1);
        EXPECT_TRUE(isMeshConvex(hull));

        const std::vector<int> winding = hull.WindingNumber(points);
        const std::vector<RayHit> nearest = hull.NearestPoint(points);
        for (size_t i = 0; i < points.size(); ++i) {
          if (winding[i] == 1) continue;
          EXPECT_LE(nearest[i].distance, 1.001 * hull.GetEpsilon());
        }
      }
    }
  }
}

// Each point is less than epsilon farther from the axis than the one before it,
// but together they are far enough from it to have a hull.
TEST(Hull, Needle) {
  std::vector<vec3> points = {{1, 0, 0}, {0, 0, 0}};
  for (int i = 0; i <= 100; ++i) {
    const double radius = 5e-8 * i;
    points.push_back({0.5, radius * cosd(137.5 * i), radius * sind(137.5 * i)});
  }
  const Manifold hull = Manifold::Hull(points);
  EXPECT_EQ(hull.Genus(), 0);
  EXPECT_TRUE(isMeshConvex(hull));
  // A bit less than two cones with a radius of 5e-6.
  const double cones = kPi * 25e-12 / 3;
  EXPECT_GT(hull.Volume(), 0.8 * cones);
  EXPECT_LT(hull.Volume(), cones);
}

// Points in the middle of the edges and faces should not end up in the hull.
TEST(Hull, RefinedCube) {
  const Manifold cube = Manifold::Cube().Refine(20);
  for (const Manifold& input : {cube, cube.Rotate(12, 34, 56)}) {
    const Manifold hull = input.Hull();
    EXPECT_EQ(hull.NumVert(), 8);
    EXPECT_NEAR(hull.Volume(), 1, 1e-12);
  }
}

// Two points are too far apart to be within epsilon of any plane. The point
// that is farther to the side, but closer than epsilon, should not hide that.
TEST(Hull, BarelyNotFlat) {
  const double epsilon = kDefaultRelativePrecision;
  const std::vector<vec3> points = {{0, 0, 0},
                                    {1, 0, 0},
                                    {0, 1, 0},
                                    {0.3, 0.3, 1.2 * epsilon},
                                    {0.3, 0.3, -1.2 * epsilon},
                                    {0.2, 0.4, 0.8 * epsilon}};
  const Manifold hull = Manifold::Hull(points);
  EXPECT_EQ(hull.Status(), Manifold::Error::NoError);
  EXPECT_FALSE(hull.IsEmpty());
  EXPECT_EQ(hull.Genus(), 0);
  EXPECT_TRUE(isEveryPointInside(hull, points));
}

// With rounding errors, the normals of these faces can tilt by more than the
// width of the needle.
TEST(Hull, FineNeedle) {
  for (const double width : {4e-12, 1e-11, 1e-10}) {
    for (const double degrees : {10, 20, 30, 40, 50}) {
      SCOPED_TRACE(testing::Message() << width << " " << degrees);
      const Manifold source = Manifold::Sphere(1, {4})
                                  .WithPrecision(kMinRelativePrecision)
                                  .Scale({1, width, width})
                                  .Rotate(degrees, 2 * degrees, 3 * degrees);
      const Manifold hull = source.Hull();
      EXPECT_EQ(hull.NumVert(), 6);
      EXPECT_EQ(hull.NumTri(), 8);
      EXPECT_EQ(hull.Genus(), 0);
    }
  }
}

// The points in the middle of an edge can be a bit off it once the grid is
// turned, which makes thin triangles. Their normals still have to be right.
TEST(Hull, TurnedGrid) {
  for (int i = 1; i <= 100; ++i) {
    SCOPED_TRACE(i);
    const mat3 turn = la::qmat(
        la::rotation_quat(la::normalize(vec3(3, 2, 1)), radians(3.0 * i)));
    std::vector<vec3> points;
    for (const int x : {0, 1})
      for (const int y : {0, 1, 2, 3})
        for (const int z : {0, 1, 2}) points.push_back(turn * vec3(x, y, z));
    const Manifold hull = Manifold::Hull(points);
    EXPECT_NEAR(hull.Volume(), 6, 1e-12);
    EXPECT_TRUE(hull.MatchesTriNormals());
  }
}

TEST(Hull, ExtremeScales) {
  for (const double scale : {1e-300, 1e-100, 1e100, 1e300}) {
    std::vector<vec3> points;
    for (const double x : {0, 1, 2})
      for (const double y : {0, 1, 2})
        for (const double z : {0, 1, 2})
          points.push_back(scale * vec3(x, y, z));
    const Manifold hull = Manifold::Hull(points);
    EXPECT_EQ(hull.Status(), Manifold::Error::NoError);
    EXPECT_EQ(hull.NumVert(), 8) << scale;
    EXPECT_EQ(hull.NumTri(), 12) << scale;
  }
}

// Each corner takes the properties of the triangle there that faces most like
// the hull.
TEST(Hull, KeepsProperties) {
  const Manifold cube = Manifold::Cube(vec3(2), true);
  // The corner that is cut off gets a triangle that isn't on the part.
  const Manifold part =
      (cube - Manifold::Cube(vec3(2)).Translate({0.1, 0.3, 0.6}))
          .CalculateNormals(0)
          .SetProperties(7, [](double* prop, vec3 pos, const double* normal) {
            for (const int i : {0, 1, 2}) {
              prop[i] = normal[i];
              prop[3 + i] = pos[i];
            }
            prop[6] = normal[0] + 2 * normal[1] + 3 * normal[2];
          });
  // The other cube has no properties.
  for (const Manifold& hull :
       {part.Hull(), Manifold::Hull({cube.Translate({5, 0, 0}), part})}) {
    const MeshGL64 mesh = hull.GetMeshGL64();
    ASSERT_EQ(mesh.numProp, 10);
    const bool isAlone = hull.NumVert() == 10;
    int numWithout = 0;
    for (size_t run = 0; run + 1 < mesh.runIndex.size(); ++run) {
      for (size_t t = mesh.runIndex[run] / 3; t < mesh.runIndex[run + 1] / 3;
           ++t) {
        const auto v = mesh.GetTriVerts(t);
        const vec3 v0 = mesh.GetVertPos(v[0]);
        const vec3 normal = la::normalize(
            la::cross(mesh.GetVertPos(v[1]) - v0, mesh.GetVertPos(v[2]) - v0));
        const int axis = la::argmax(la::abs(normal));
        if (!mesh.HasNormals(run)) ++numWithout;
        for (const int i : {0, 1, 2}) {
          const vec3 pos = mesh.GetVertPos(v[i]);
          const double* prop = &mesh.vertProperties[10 * v[i] + 3];
          const bool isPart = pos.x < 2;
          for (const int j : {0, 1, 2}) {
            EXPECT_NEAR(prop[j], mesh.HasNormals(run) ? normal[j] : 0, 1e-12);
            EXPECT_EQ(prop[3 + j], isPart ? pos[j] : 0);
          }
          if (isAlone) {
            EXPECT_EQ(prop[6], std::copysign(axis + 1, normal[axis]));
          }
        }
      }
    }
    EXPECT_EQ(numWithout, isAlone ? 1 : 10);
  }
  // A flat part has no hull.
  EXPECT_TRUE(part.Scale({1, 1, 0}).Hull().IsEmpty());
}
