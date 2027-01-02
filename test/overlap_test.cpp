// Copyright 2026 The Manifold Authors.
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

#include <random>

#include "gtest/gtest.h"
#include "manifold/manifold.h"
#include "test.h"

namespace {
// Closed meshes put together without a Boolean, so that they can overlap.
struct Soup {
  MeshGL64 mesh;

  explicit Soup(int numProp = 3) { mesh.numProp = numProp; }
  Soup(const std::vector<vec3>& verts, const std::vector<ivec3>& tris)
      : Soup() {
    for (const vec3& v : verts)
      for (const int i : {0, 1, 2}) mesh.vertProperties.push_back(v[i]);
    for (const ivec3& tri : tris)
      for (const int i : {0, 1, 2}) mesh.triVerts.push_back(tri[i]);
  }

  Soup& Add(const Manifold& part, bool isInsideOut = false) {
    const MeshGL64 in = part.GetMeshGL64();
    EXPECT_EQ(in.numProp, mesh.numProp);
    const size_t first = mesh.NumVert();
    for (const double x : in.vertProperties) mesh.vertProperties.push_back(x);
    for (size_t tri = 0; tri < in.NumTri(); ++tri)
      for (const int i : {0, isInsideOut ? 2 : 1, isInsideOut ? 1 : 2})
        mesh.triVerts.push_back(first + in.triVerts[3 * tri + i]);
    for (size_t i = 0; i < in.mergeFromVert.size(); ++i) {
      mesh.mergeFromVert.push_back(first + in.mergeFromVert[i]);
      mesh.mergeToVert.push_back(first + in.mergeToVert[i]);
    }
    return *this;
  }

  Manifold Get() const {
    const Manifold out(mesh);
    EXPECT_EQ(out.Status(), Manifold::Error::NoError);
    return out;
  }
};

// How often the surface winds around a point: the sum of the solid angles of
// the triangles (Van Oosterom and Strackee).
double Winding(const MeshGL64& mesh, vec3 p) {
  double sum = 0;
  for (size_t tri = 0; tri < mesh.NumTri(); ++tri) {
    vec3 v[3];
    double l[3];
    for (const int i : {0, 1, 2}) {
      v[i] = mesh.GetVertPos(mesh.triVerts[3 * tri + i]) - p;
      l[i] = la::length(v[i]);
    }
    sum +=
        std::atan2(la::dot(v[0], la::cross(v[1], v[2])),
                   l[0] * l[1] * l[2] + la::dot(v[0], v[1]) * l[2] +
                       la::dot(v[1], v[2]) * l[0] + la::dot(v[2], v[0]) * l[1]);
  }
  return sum / kTwoPi;
}

// Removes the overlaps and compares the result with the winding of the input,
// at random points in its box and near its surface.
Manifold Check(const Manifold& in, int numPoint = 300) {
  const Manifold out = in.RemoveOverlaps();
  EXPECT_EQ(out.Status(), Manifold::Error::NoError);
  EXPECT_TRUE(out.MatchesTriNormals());
  const MeshGL64 before = in.GetMeshGL64(), after = out.GetMeshGL64();
  const Box box = in.BoundingBox();
  std::mt19937 random(before.NumTri());
  const auto uniform = [&random] { return random() / 4294967296.0; };
  int numWrong = 0, numTested = 0;
  for (int i = 0; i < numPoint; ++i) {
    vec3 p;
    for (const int k : {0, 1, 2})
      p[k] = box.min[k] + uniform() * (box.max[k] - box.min[k]);
    if (i % 2 == 0) {
      const size_t tri = random() % before.NumTri();
      vec3 v[3];
      for (const int k : {0, 1, 2})
        v[k] = before.GetVertPos(before.triVerts[3 * tri + k]);
      p += (la::lerp(la::lerp(v[0], v[1], uniform()), v[2], uniform()) - p) *
           0.999;
    }
    const double winding = Winding(before, p);
    if (std::abs(winding - std::round(winding)) > 1e-3) continue;
    ++numTested;
    const double expected = std::round(winding) > 0 ? 1 : 0;
    if (std::abs(Winding(after, p) - expected) > 1e-3) ++numWrong;
  }
  EXPECT_EQ(numWrong, 0);
  EXPECT_GT(numTested, numPoint / 2);
  // Nothing is left to remove.
  const Manifold again = out.RemoveOverlaps();
  EXPECT_NEAR(again.Volume(), out.Volume(), 1e-9 * std::pow(box.Scale(), 3));
  EXPECT_NEAR(again.SurfaceArea(), out.SurfaceArea(),
              1e-6 * std::pow(box.Scale(), 2));
  return out;
}

Manifold Box3(vec3 min, vec3 max) {
  return Manifold::Cube(max - min).Translate(min);
}

// A box with a top that is not flat along any axis, but exact.
Manifold SlantedBox(vec2 min, vec2 max, double tilt = 0) {
  return Box3({min.x, min.y, 0}, {max.x, max.y, 1}).Warp([=](vec3& v) {
    if (v.z > 0) v.z = 1 + 0.5 * v.x + 0.25 * v.y + tilt * (v.x - min.x);
  });
}
}  // namespace

TEST(Overlap, KeepsCleanSolids) {
  const Manifold ball = Manifold::Sphere(1, {32});
  const Manifold colored = WithPositionColors(
      ball - Manifold::Cube(vec3(1.0)).Translate({0, 0, -0.5}));
  for (const Manifold& solid :
       {Manifold::Cube(), ball, ball - ball.Scale(vec3(0.5)), colored,
        colored.CalculateNormals(0), ball + ball.Translate({5, 0, 0})}) {
    const MeshGL64 in = solid.GetMeshGL64();
    const MeshGL64 out = solid.RemoveOverlaps().GetMeshGL64();
    EXPECT_EQ(in.vertProperties, out.vertProperties);
    EXPECT_EQ(in.triVerts, out.triVerts);
    EXPECT_EQ(in.runOriginalID, out.runOriginalID);
    EXPECT_EQ(in.faceID, out.faceID);
  }
  EXPECT_TRUE(Manifold().RemoveOverlaps().IsEmpty());
}

TEST(Overlap, JoinsParts) {
  const Manifold ball = Manifold::Sphere(1, {24}).Rotate(10, 20, 30);
  Soup soup;
  std::vector<Manifold> parts;
  for (int i = 0; i < 8; ++i)
    parts.push_back(ball.Translate({0.7 * i, 0.3 * (i % 3), 0.2 * (i % 2)}));
  for (const Manifold& part : parts) soup.Add(part);
  // One in the middle of another.
  soup.Add(ball.Scale(vec3(0.5)));
  const Manifold out = Check(soup.Get());
  const Manifold expected = Manifold::BatchBoolean(parts, OpType::Add);
  EXPECT_NEAR(out.Volume(), expected.Volume(), 1e-9);
  EXPECT_NEAR(out.SurfaceArea(), expected.SurfaceArea(), 1e-9);
  EXPECT_EQ(out.Decompose().size(), 1);
}

TEST(Overlap, InsideOut) {
  const Manifold cube = Manifold::Cube(vec3(2.0), true);
  const Manifold ball = Manifold::Sphere(0.8, {24});
  EXPECT_TRUE(Soup().Add(cube, true).Get().RemoveOverlaps().IsEmpty());
  // A part that is inside out takes away, also where it reaches outside.
  for (const vec3 offset : {vec3(0.0), vec3(0.9, 0.8, 0.7)}) {
    const Manifold tool = ball.Translate(offset);
    const Manifold out = Check(Soup().Add(cube).Add(tool, true).Get());
    EXPECT_NEAR(out.Volume(), (cube - tool).Volume(), 1e-9);
    EXPECT_NEAR(out.SurfaceArea(), (cube - tool).SurfaceArea(), 1e-9);
  }
}

// Boxes with integer corners share many faces, edges and verts. The space in
// each unit cube is known, and so are the volume and the area.
TEST(Overlap, Voxels) {
  constexpr int kSize = 6;
  std::mt19937 random(1);
  for (int run = 0; run < 100; ++run) {
    int winding[kSize + 2][kSize + 2][kSize + 2] = {};
    Soup soup;
    const int numBox = 2 + random() % 12;
    for (int i = 0; i < numBox; ++i) {
      ivec3 min, max;
      for (const int k : {0, 1, 2}) {
        min[k] = random() % kSize;
        max[k] = min[k] + 1 + random() % (kSize - min[k]);
      }
      const bool isInsideOut = random() % 4 == 0;
      soup.Add(Box3(vec3(min), vec3(max)), isInsideOut);
      for (int x = min.x; x < max.x; ++x)
        for (int y = min.y; y < max.y; ++y)
          for (int z = min.z; z < max.z; ++z)
            winding[x + 1][y + 1][z + 1] += isInsideOut ? -1 : 1;
    }
    int volume = 0, area = 0;
    for (int x = 0; x < kSize + 1; ++x)
      for (int y = 0; y < kSize + 1; ++y)
        for (int z = 0; z < kSize + 1; ++z) {
          const bool isIn = winding[x][y][z] > 0;
          volume += isIn;
          area += isIn != (winding[x + 1][y][z] > 0);
          area += isIn != (winding[x][y + 1][z] > 0);
          area += isIn != (winding[x][y][z + 1] > 0);
        }
    const Manifold out = soup.Get().RemoveOverlaps();
    EXPECT_EQ(out.Status(), Manifold::Error::NoError);
    EXPECT_NEAR(out.Volume(), volume, 1e-9);
    EXPECT_NEAR(out.SurfaceArea(), area, 1e-9);
  }
}

// Solids that touch only in an edge or a vert stay apart.
TEST(Overlap, TouchingEdges) {
  const Manifold cube = Manifold::Cube();
  for (const vec3 offset : {vec3(1, 1, 0), vec3(1, 1, 1), vec3(1, 1, 0.5)}) {
    const Manifold out =
        Check(Soup().Add(cube).Add(cube.Translate(offset)).Get());
    EXPECT_NEAR(out.Volume(), 2, 1e-12);
    EXPECT_NEAR(out.SurfaceArea(), 12, 1e-12);
    EXPECT_EQ(out.Decompose().size(), 2);
  }
}

// Faces that should touch leave no gap and no film, however the coordinates are
// rounded.
TEST(Overlap, TouchingFaces) {
  for (int i = 0; i < 50; ++i) {
    const auto turn = [i](const Manifold& m) {
      return m.Rotate(7.3 * i, 3.1 * i, 5.7 * i).Translate(vec3(0.7, 0.3, i));
    };
    const Manifold big = turn(Box3(vec3(0.0), vec3(3.0)));
    const Manifold out =
        Check(Soup().Add(big).Add(turn(Box3({3, 1, 1}, {4, 2, 2}))).Get(), 50);
    EXPECT_NEAR(out.Volume(), 28, 1e-9);
    EXPECT_NEAR(out.SurfaceArea(), 58, 1e-9);
    const Manifold less = Check(
        Soup().Add(big).Add(turn(Box3({2, 1, 1}, {3, 2, 2})), true).Get(), 50);
    EXPECT_NEAR(less.Volume(), 26, 1e-9);
    EXPECT_NEAR(less.SurfaceArea(), 58, 1e-9);
  }
}

// Closing the gaps between these can leave a triangle with all corners on one
// line. It must not stay, with a normal that is only rounding error.
TEST(Overlap, TurnedBoxes) {
  const struct {
    vec3 angles;
    std::vector<Box> boxes;
    double volume;
  } cases[] = {
      {{60, 20, 60}, {{{3, 2, 1}, {5, 3, 2}}, {{3, 3, 1}, {6, 5, 4}}}, 20},
      {{70, 20, 50}, {{{3, 2, 2}, {6, 3, 4}}, {{3, 1, 2}, {5, 2, 3}}}, 8},
      {{30, 50, 50},
       {{{1, 2, 1}, {4, 5, 2}}, {{2, 0, 2}, {5, 2, 5}}, {{1, 1, 2}, {4, 4, 4}}},
       41},
  };
  for (const auto& c : cases) {
    Soup soup;
    for (const Box& box : c.boxes)
      soup.Add(
          Box3(box.min, box.max).Rotate(c.angles.x, c.angles.y, c.angles.z));
    EXPECT_NEAR(Check(soup.Get()).Volume(), c.volume, 1e-9);
  }
}

// Warps that turn parts of a solid inside out, or press walls onto each other.
TEST(Overlap, Warp) {
  const Manifold ball = Manifold::Sphere(1, {32});
  const Manifold twist = ball.Scale({3, 1, 1}).Warp([](vec3& v) {
    v = vec3(v.x + 2 * std::sin(3 * v.y), v.y + std::sin(2 * v.x), v.z * v.x);
  });
  EXPECT_GT(Check(twist).Volume(), 1);

  const Manifold block = Manifold::Cube(vec3(4.0)).Refine(4);
  // A slot that closes to nothing, and a fin without a volume.
  const Manifold slot = block.Warp([](vec3& v) {
    if (v.z == 4 && v.x == 2 && v.y > 0 && v.y < 4) v.z = 1;
    if (v.z == 4 && v.x == 1 && v.y == 2) v.z = 9;
  });
  Check(slot);
  const Manifold fin = block.Warp([](vec3& v) {
    if (v.x > 2) v.z = 2;
  });
  EXPECT_NEAR(Check(fin).Volume(), 2 * 4 * 4 + 4 * 4 / 2, 1e-9);
  // All of it is flat.
  EXPECT_TRUE(block.Warp([](vec3& v) { v.z = 0; }).RemoveOverlaps().IsEmpty());
}

// Verts at random places.
TEST(Overlap, Noise) {
  std::mt19937 random(1);
  for (int i = 0; i < 40; ++i) {
    // On a small grid, many of them coincide.
    const int range = i % 2 == 0 ? 4 : 1 << 20;
    Check(Manifold::Cube().Refine(2).Warp([&](vec3& v) {
      for (const int k : {0, 1, 2}) v[k] = random() % range;
    }),
          100);
  }
}

TEST(Overlap, TinyHugeAndFar) {
  const Manifold ball = Manifold::Sphere(1, {16}).Rotate(10, 20, 30);
  const Manifold pair = Soup().Add(ball).Add(ball.Translate(vec3(0.5))).Get();
  const double volume = Check(pair).Volume();
  for (const double scale : {1e-60, 1e-9, 1e9, 1e60}) {
    const Manifold out = Check(pair.Scale(vec3(scale)));
    EXPECT_NEAR(out.Volume() / std::pow(scale, 3), volume, 1e-9);
  }
  const Manifold moved = pair.Translate({1e5, -2e5, 3e5});
  EXPECT_NEAR(moved.RemoveOverlaps().Volume(), volume, 1e-6);
}

// A tube along a trefoil knot, thick enough to run into itself.
TEST(Overlap, Tube) {
  const int numRing = 120, numSide = 12;
  const auto knot = [](double t) {
    return vec3(std::sin(t) + 2 * std::sin(2 * t),
                std::cos(t) - 2 * std::cos(2 * t), -std::sin(3 * t));
  };
  MeshGL64 mesh;
  mesh.numProp = 3;
  for (int i = 0; i < numRing; ++i) {
    const double t = kTwoPi * i / numRing;
    const vec3 along = la::normalize(knot(t + 1e-4) - knot(t - 1e-4));
    const vec3 x = la::normalize(la::cross(along, vec3(0, 0, 1)));
    const vec3 y = la::cross(along, x);
    for (int j = 0; j < numSide; ++j) {
      const double a = kTwoPi * j / numSide;
      const vec3 p = knot(t) + 1.2 * (std::cos(a) * x + std::sin(a) * y);
      for (const int k : {0, 1, 2}) mesh.vertProperties.push_back(p[k]);
      const uint64_t right = (j + 1) % numSide, next = (i + 1) % numRing;
      const uint64_t v[] = {
          uint64_t(i * numSide + j), uint64_t(i * numSide + right),
          uint64_t(next * numSide + j), uint64_t(next * numSide + right)};
      for (const int k : {0, 1, 2, 1, 3, 2}) mesh.triVerts.push_back(v[k]);
    }
  }
  const Manifold tube(mesh);
  ASSERT_EQ(tube.Status(), Manifold::Error::NoError);
  ASSERT_EQ(tube.Decompose().size(), 1);
  const Manifold out = Check(tube);
  EXPECT_LT(out.Volume(), 0.95 * tube.Volume());

  // The steps run in parallel, which must not show.
  const MeshGL64 first = out.GetMeshGL64();
  for (int i = 0; i < 5; ++i) {
    const MeshGL64 again = tube.RemoveOverlaps().GetMeshGL64();
    EXPECT_EQ(first.vertProperties, again.vertProperties);
    EXPECT_EQ(first.triVerts, again.triVerts);
  }
}

// The same surface gives the same mesh, however its verts and triangles are
// numbered.
TEST(Overlap, AnyOrder) {
  std::mt19937 random(1);
  Soup turned, balls;
  for (int i = 0; i < 6; ++i) {
    // Faces that touch, up to rounding.
    const vec3 min(i % 3, i % 2, i / 2);
    turned.Add(Box3(min, min + vec3(2, 1 + i % 2, 2)).Rotate(30, 50, 70),
               i == 4);
    balls.Add(Manifold::Sphere(1, {16}).Translate(0.3 * i * min));
  }
  for (const Manifold& in : {turned.Get(), balls.Get()}) {
    const MeshGL64 mesh = in.GetMeshGL64();
    const MeshGL64 expected = Check(in).GetMeshGL64();
    const auto shuffled = [&random](size_t num) {
      std::vector<size_t> order(num);
      for (size_t i = 0; i < num; ++i) order[i] = i;
      for (size_t i = num; i > 1; --i)
        std::swap(order[i - 1], order[random() % i]);
      return order;
    };
    for (int run = 0; run < 10; ++run) {
      const std::vector<size_t> vert = shuffled(mesh.NumVert());
      MeshGL64 other = mesh;
      for (size_t v = 0; v < vert.size(); ++v)
        for (const int i : {0, 1, 2})
          other.vertProperties[3 * vert[v] + i] =
              mesh.vertProperties[3 * v + i];
      other.triVerts.clear();
      for (const size_t tri : shuffled(mesh.NumTri())) {
        const int first = random() % 3;
        for (const int i : {0, 1, 2})
          other.triVerts.push_back(
              vert[mesh.triVerts[3 * tri + (first + i) % 3]]);
      }
      const Manifold input(other);
      ASSERT_EQ(input.Status(), Manifold::Error::NoError);
      const MeshGL64 out = input.RemoveOverlaps().GetMeshGL64();
      EXPECT_EQ(expected.vertProperties, out.vertProperties);
      EXPECT_EQ(expected.triVerts, out.triVerts);
    }
  }
}

// From a fuzzer by zmerlynn. Some faces of these shells lie on each other only
// up to rounding, which left sheets without a volume.
TEST(Overlap, Sheets) {
  Check(Soup({{1, 2, 2},
              {1, 1, 0},
              {0, 1.9999999999999925, 0},
              {0, 1.9999999999999925, 2},
              {1, -7.5495165674510645e-15, 2},
              {0, 1, 1},
              {2, 2, 1},
              {0, 2, 0.99999999999999911},
              {2, 1, 0.99999999999999911}},
             {{0, 1, 2},
              {1, 0, 3},
              {1, 3, 2},
              {0, 2, 4},
              {0, 4, 3},
              {2, 3, 5},
              {2, 5, 4},
              {3, 4, 6},
              {3, 6, 5},
              {4, 5, 7},
              {4, 7, 8},
              {5, 6, 7},
              {6, 4, 8},
              {6, 8, 7}})
            .Get());
  // The clean-up made one of these sheets larger, so that it went through
  // another face.
  const Manifold small =
      Check(Soup({{2.000000000003638, 1, 0},
                  {2.000000000003638, 0, 1},
                  {0, 1, 2.000000000003638},
                  {2.000000000003638, 2.000000000003638, 0},
                  {1.0000000000109139, 2.0000000000218279, 2.0000000000218279},
                  {0, 0, 2.0000000000218279},
                  {1.0000000000109139, 0, 1.0000000000109139},
                  {-1, 0, 3},
                  {0, 2, 3}},
                 {{0, 1, 2},
                  {2, 1, 3},
                  {3, 1, 0},
                  {4, 0, 5},
                  {5, 6, 4},
                  {0, 2, 5},
                  {2, 3, 6},
                  {2, 6, 5},
                  {3, 0, 6},
                  {4, 6, 7},
                  {4, 7, 0},
                  {6, 0, 8},
                  {7, 6, 8},
                  {7, 8, 0}})
                .Get());
  EXPECT_NEAR(small.SurfaceArea(), 19.746485262, 1e-8);
  // Boxes that touch in several planes, one inside out.
  const auto turned = [](vec3 min, vec3 size) {
    return Box3(min, min + size).Rotate(25, 0, 25);
  };
  const Manifold out = Check(Soup()
                                 .Add(turned({2, 1, 1}, {2, 2, 2}))
                                 .Add(turned({0, 0, 2}, {1, 2, 1}))
                                 .Add(turned({2, 0, 2}, {1, 2, 2}), true)
                                 .Add(turned({1, 2, 2}, {1, 1, 1}))
                                 .Get());
  EXPECT_NEAR(out.Volume(), 10, 1e-9);
  EXPECT_NEAR(out.SurfaceArea(), 38, 1e-9);
}

TEST(Overlap, KeepsProperties) {
  const auto setPos = [](double* prop, vec3 pos, const double*) {
    for (const int i : {0, 1, 2}) prop[i] = pos[i];
  };
  const Manifold a = Manifold::Sphere(1, {24}).SetProperties(3, setPos);
  const Manifold b =
      Manifold::Cube().Translate(vec3(0.3)).SetProperties(3, setPos);
  // Two runs with an ID each, like after a Boolean.
  Soup soup(6);
  soup.Add(a).Add(b).Add(b.Translate(vec3(-1)).SetProperties(3, setPos), true);
  const uint32_t id = Manifold::ReserveIDs(2);
  soup.mesh.runOriginalID = {id, id + 1};
  soup.mesh.runIndex = {0, 3 * a.NumTri(), soup.mesh.triVerts.size()};
  const Manifold out = Check(soup.Get());
  const MeshGL64 mesh = out.GetMeshGL64();
  ASSERT_EQ(mesh.numProp, 6);
  for (size_t v = 0; v < mesh.NumVert(); ++v)
    for (const int i : {0, 1, 2})
      EXPECT_NEAR(mesh.vertProperties[6 * v + i],
                  mesh.vertProperties[6 * v + 3 + i], 1e-9);
  EXPECT_EQ(mesh.runOriginalID, soup.mesh.runOriginalID);
  // The triangles of the ball are still on it.
  for (size_t i = mesh.runIndex[0]; i < mesh.runIndex[1]; ++i)
    EXPECT_GT(la::length(mesh.GetVertPos(mesh.triVerts[i])), 0.97);
}

// Triangles that touch nothing but their neighbors take a shorter way, next to
// others that are cut.
TEST(Overlap, KeepsWhatIsNotTouched) {
  const auto setPos = [](double* prop, vec3 pos, const double*) {
    for (const int i : {0, 1, 2}) prop[i] = pos[i];
  };
  const auto ball = [&](double radius, vec3 center) {
    return Manifold::Sphere(radius, {64})
        .Rotate(10, 20, 30)
        .Translate(center)
        .SetProperties(3, setPos);
  };
  const Manifold a = ball(1, vec3(0.0)), b = ball(1, {1.8, 0, 0});
  const Manifold hole = ball(0.3, {0, 0.2, 0}), apart = ball(1, {5, 0, 0});
  // The last two go as a whole: one is inside of a ball, one is inside out.
  const Manifold in = Soup(6)
                          .Add(a)
                          .Add(b)
                          .Add(hole, true)
                          .Add(apart)
                          .Add(ball(0.2, {5, 0, 0}))
                          .Add(ball(0.5, {0, 5, 0}), true)
                          .Get();
  const Manifold out = Check(in);
  const Manifold expected = a + b - hole + apart;
  EXPECT_NEAR(out.Volume(), expected.Volume(), 1e-9);
  EXPECT_NEAR(out.SurfaceArea(), expected.SurfaceArea(), 1e-9);
  EXPECT_EQ(out.Decompose().size(), expected.Decompose().size());
  const MeshGL64 mesh = out.GetMeshGL64();
  ASSERT_EQ(mesh.numProp, 6);
  size_t numApart = 0;
  for (size_t v = 0; v < mesh.NumVert(); ++v) {
    numApart += mesh.GetVertPos(v).x > 3;
    for (const int i : {0, 1, 2})
      EXPECT_NEAR(mesh.vertProperties[6 * v + i],
                  mesh.vertProperties[6 * v + 3 + i], 1e-9);
  }
  EXPECT_EQ(numApart, apart.NumVert());
}

// Many triangles, where most touch or cross others.
TEST(Overlap, TouchesMuch) {
  Soup balls, boxes;
  for (const int i : {0, 1, 2})
    balls.Add(Manifold::Sphere(1, {96}).Rotate(11 * i, 23 * i, 31 * i));
  Check(balls.Get());
  // Rounding leaves gaps between these, which must still be found.
  const auto turned = [](vec3 min, vec3 max, int n) {
    return Box3(min, max).Refine(n).Rotate(30, 50, 70);
  };
  const Manifold out = Check(boxes.Add(turned({2, 2, 1}, {3, 3, 3}, 20))
                                 .Add(turned({1, 1, 2}, {2, 3, 3}, 21))
                                 .Add(turned({2, 2, 2}, {4, 4, 3}, 22))
                                 .Add(turned({0, 1, 1}, {1, 3, 2}, 23), true)
                                 .Get());
  EXPECT_NEAR(out.Volume(), 7, 1e-9);
  EXPECT_NEAR(out.SurfaceArea(), 28, 1e-9);
}

// One of these triangles is so thin that doubles see no area.
TEST(Overlap, TooThinForDoubles) {
  const std::vector<ivec3> tris = {{0, 2, 1}, {0, 1, 3}, {1, 2, 3}, {2, 0, 3}};
  const double e = 0x1p-28, tiny = 0x1.f4p-40;
  const Manifold large = Soup({{-e, -e, -e},
                               {1 - 2 * e, 0, 1 - e},
                               {-1 - e, -2 * e, -1 - 2 * e},
                               {-0.25, -0.25, 0.5}},
                              tris)
                             .Get();
  const Manifold small = Soup({{0.5, -0.25, 0.5},
                               {-2 * e, e, -2 * e},
                               {2 * e, e, 2 * e},
                               {0, -2 * tiny, -tiny}},
                              tris)
                             .Get();
  const Manifold out = Soup().Add(large).Add(small).Get().RemoveOverlaps();
  EXPECT_NEAR(out.SurfaceArea(), large.SurfaceArea() + small.SurfaceArea(),
              1e-9);
}

// Also from that fuzzer.
TEST(Overlap, PropertiesOfNeedles) {
  const Manifold in =
      Soup({{1.9999999999781721, 2.9999999999781721, -2.1827872842550278e-11},
            {2.9999999999781721, 2.0000000000145519, 1.9999999999708962},
            {1.0000000000218279, 3.9999999999781721, 3.9999999999854481},
            {3.9999999999636202, 2, 2},
            {4, 3, 3},
            {1, 3, 3},
            {4, 4, 2},
            {4, 4, 3}},
           {{0, 1, 2},
            {0, 3, 1},
            {1, 3, 2},
            {2, 3, 0},
            {4, 5, 6},
            {7, 6, 5},
            {7, 5, 4},
            {7, 4, 6}})
          .Get();
  const Manifold out =
      Check(in.SetProperties(3, [](double* prop, vec3 pos, const double*) {
        for (const int i : {0, 1, 2}) prop[i] = pos[i];
      }));
  const MeshGL64 mesh = out.GetMeshGL64();
  for (size_t v = 0; v < mesh.NumVert(); ++v)
    for (const int i : {0, 1, 2})
      EXPECT_NEAR(mesh.vertProperties[6 * v + i],
                  mesh.vertProperties[6 * v + 3 + i], 1e-9);
}

// Where faces cross, each of them keeps its own property.
TEST(Overlap, PropertiesOfFaces) {
  const Manifold bars = Soup()
                            .Add(Box3({-1.5, -2, -2}, {1, 2, 2}))
                            .Add(Box3({-2, -1.5, -2}, {2, 1, 2}))
                            .Add(Box3({-2, -2, -1.5}, {2, 2, 1}))
                            .Get();
  const MeshGL64 in = bars.GetMeshGL64();
  MeshGL64 faces;
  faces.numProp = 4;
  for (size_t i = 0; i < in.triVerts.size(); ++i) {
    const vec3 v = in.GetVertPos(in.triVerts[i]);
    faces.triVerts.push_back(i);
    for (const double x : {v.x, v.y, v.z, i / 3 + 1.0})
      faces.vertProperties.push_back(x);
  }
  const Manifold out = Check(Manifold(faces.Merge()));
  const MeshGL64 mesh = out.GetMeshGL64();
  for (size_t tri = 0; tri < mesh.NumTri(); ++tri)
    for (const int i : {0, 1, 2})
      EXPECT_EQ(mesh.vertProperties[4 * mesh.triVerts[3 * tri + i] + 3],
                mesh.vertProperties[4 * mesh.triVerts[3 * tri] + 3]);
}

TEST(Overlap, KeepsNormals) {
  const Manifold ball = Manifold::Sphere(1, {32}).CalculateNormals(0);
  const vec3 center(1, 0, 0);
  for (const bool isInsideOut : {false, true}) {
    Soup soup(6);
    soup.Add(ball).Add(ball.Translate(center), isInsideOut);
    const MeshGL64 mesh = soup.Get().RemoveOverlaps().GetMeshGL64();
    ASSERT_EQ(mesh.numProp, 6);
    for (size_t v = 0; v < mesh.NumVert(); ++v) {
      const vec3 pos = mesh.GetVertPos(v);
      const double* n = &mesh.vertProperties[6 * v + 3];
      const vec3 normal(n[0], n[1], n[2]);
      // At the cut, a vert of each ball is in the same place.
      EXPECT_GT(std::max(la::dot(pos, normal), la::dot(pos - center, normal)),
                0.97);
    }
  }
}

// The cases below are after zmerlynn's tests for overlap removal, at
// github.com/zmerlynn/manifold (explore/regularize3d-act3). There, parts that
// are not connected stay as they are, so some of the results differ.

// One corner of a cube is dragged through the opposite one.
TEST(Overlap, PokedCube) {
  const Manifold poked = Manifold::Cube(vec3(1.0), true).Warp([](vec3& v) {
    if (v.x > 0 && v.y > 0 && v.z > 0) v = vec3(-1.0);
  });
  EXPECT_NEAR(Check(poked).Volume(), 0.25, 1e-12);
}

// The cap of a ball is pushed down through it.
TEST(Overlap, PushedCap) {
  const Manifold ball = Manifold::Sphere(1, {16});
  const auto push = [](vec3& v) {
    if (v.z > 0.5) v.z -= 3;
  };
  Check(ball.Warp(push));
  Check(ball.Warp(push).Warp([](vec3& v) {
    v += 0.02 * vec3(std::sin(3.1 * v.y + 1.2 * v.z),
                     std::sin(2.7 * v.z + 0.9 * v.x),
                     std::sin(3.3 * v.x + 1.7 * v.y));
  }));
}

// Up to three faces are in one plane, or almost.
TEST(Overlap, CoplanarFolds) {
  const Manifold box = SlantedBox({0, 0}, {3, 2});
  for (const double tilt : {0.0, 1e-13, -1e-12, 1e-9}) {
    const Manifold plug = SlantedBox({0.5, 0.5}, {1.5, 1.5}, tilt);
    EXPECT_NEAR(Check(Soup().Add(box).Add(plug).Get()).Volume(), 12, 1e-8);
    EXPECT_NEAR(Check(Soup().Add(box).Add(plug, true).Get()).Volume(), 10.25,
                1e-8);
  }
  // T-junctions
  EXPECT_NEAR(Check(Soup()
                        .Add(box)
                        .Add(SlantedBox({0.5, 0.5}, {2.5, 1}))
                        .Add(SlantedBox({1, 1}, {1.5, 1.5}))
                        .Get())
                  .Volume(),
              12, 1e-9);
  EXPECT_NEAR(Check(Soup()
                        .Add(SlantedBox({0, 0}, {4, 4}))
                        .Add(SlantedBox({1, 1}, {3, 3}))
                        .Add(SlantedBox({1.5, 1.5}, {2.5, 2.5}))
                        .Get())
                  .Volume(),
              40, 1e-9);
}

// Bars that cross, with faces in one plane, and a box that goes through a face
// that two others share.
TEST(Overlap, EntangledBars) {
  const Manifold bar = Box3({0, 2, 2}, {6, 4, 4});
  const Manifold other = Box3({2, 0, 2}, {4, 6, 4});
  EXPECT_NEAR(Check(Soup().Add(bar).Add(other).Get()).Volume(), 40, 1e-9);
  const Manifold turned = other.Rotate(0, 0, 30).Translate({2, 0, 0});
  EXPECT_NEAR(Check(Soup().Add(bar).Add(turned).Get()).Volume(),
              (bar + turned).Volume(), 1e-9);
  const Manifold out = Check(Soup()
                                 .Add(Box3(vec3(0.0), {6, 6, 2}))
                                 .Add(Box3({1, 1, 0}, {5, 5, 2}))
                                 .Add(Box3({2, 2, 1}, {4, 4, 3}))
                                 .Get());
  EXPECT_NEAR(out.Volume(), 76, 1e-9);
  EXPECT_EQ(out.Decompose().size(), 1);
}

#ifndef MANIFOLD_NO_FILESYSTEM
TEST(Overlap, Models) {
  // One part each that overlaps itself.
  for (const char* name : {"self_intersectA.obj", "self_intersectB.obj"}) {
    const Manifold in = ReadTestOBJ(name);
    const Manifold out = Check(in, 100);
    EXPECT_NEAR(out.Volume(), 0.1427, 1e-4);
    EXPECT_EQ(out.Decompose().size(), 1);
  }
  // Many faces in one plane, T-junctions, and parts that are inside out. The
  // volume of the parts was derived independently by zmerlynn.
  const Manifold in = ReadTestOBJ("openscad-nonmanifold-crash.obj");
  Check(in);
  double volume = 0;
  for (const Manifold& part : in.Decompose())
    volume += part.RemoveOverlaps().Volume();
  EXPECT_NEAR(volume, 389.196654619781, 1e-6);
  // Two solids, one of which overlaps itself in a plane.
  const Manifold left = ReadTestOBJ("Generic_Twin_7863.1.t0_left.obj");
  const Manifold right = ReadTestOBJ("Generic_Twin_7863.1.t0_right.obj");
  Check(Soup().Add(left).Add(right).Get());
}

// Hundreds of its triangles are thinner than the precision, so their planes can
// point anywhere. No vert must be pulled onto them. These points are more than
// 20 times the precision away from the surface.
TEST(Overlap, Needles) {
  const Manifold in =
      ReadTestOBJ("Generic_Twin_7081.1.t0_left.obj").WithPrecision(0);
  const Manifold out = in.RemoveOverlaps();
  EXPECT_TRUE(out.MatchesTriNormals());
  const MeshGL64 before = in.GetMeshGL64(), after = out.GetMeshGL64();
  for (const vec3 p : {vec3(-22745.538704, 14453.639021, 6016.287100),
                       vec3(-22152.902348, 13330.145409, 5902.347518),
                       vec3(-21492.870903, 12077.851620, 5775.512297),
                       vec3(-22457.962091, 13908.334526, 5961.023600),
                       vec3(-22554.856857, 14092.033802, 5979.659569),
                       vec3(-21595.059055, 12272.573707, 5795.098119)}) {
    EXPECT_NEAR(Winding(after, p), Winding(before, p) > 0.5 ? 1 : 0, 1e-3);
  }
}
#endif

TEST(Overlap, ErrorsAndCancel) {
  const Manifold cube = Manifold::Cube();
  EXPECT_EQ(Manifold::Cube(vec3(-1.0)).RemoveOverlaps().Status(),
            Manifold::Error::InvalidConstruction);
  ExecutionContext ctx;
  ctx.Cancel();
  EXPECT_EQ(cube.WithContext(ctx).RemoveOverlaps().Status(),
            Manifold::Error::Cancelled);
}
