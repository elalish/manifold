// Copyright 2023 The Manifold Authors.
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

#pragma once
#include <stddef.h>
#include <stdint.h>

// opaque pointers

typedef struct ManifoldManifold ManifoldManifold;
typedef struct ManifoldManifoldVec ManifoldManifoldVec;
typedef struct ManifoldCrossSection ManifoldCrossSection;
typedef struct ManifoldCrossSectionVec ManifoldCrossSectionVec;
typedef struct ManifoldRayHitVec ManifoldRayHitVec;
typedef struct ManifoldSimplePolygon ManifoldSimplePolygon;
typedef struct ManifoldPolygons ManifoldPolygons;
typedef struct ManifoldMeshGL ManifoldMeshGL;
typedef struct ManifoldMeshGL64 ManifoldMeshGL64;
typedef struct ManifoldBox ManifoldBox;
typedef struct ManifoldRect ManifoldRect;
typedef struct ManifoldTriangulation ManifoldTriangulation;
typedef struct ManifoldExecutionContext ManifoldExecutionContext;

// structs

typedef struct ManifoldManifoldPair {
  ManifoldManifold* first;
  ManifoldManifold* second;
} ManifoldManifoldPair;

typedef struct ManifoldVec2 {
  double x;
  double y;
} ManifoldVec2;

typedef struct ManifoldVec3 {
  double x;
  double y;
  double z;
} ManifoldVec3;

typedef struct ManifoldMeshGLOptions {
  // Set struct_size to sizeof(ManifoldMeshGLOptions), for example with the
  // initializer. A struct_size smaller than the v4.0 struct aborts. Fields
  // added later default to empty when struct_size does not cover them.
  // NULL options mean no options. Bindings that cannot call static inline
  // functions must set struct_size themselves.
  size_t struct_size;
  const uint32_t* run_indices;
  size_t run_indices_length;
  const uint32_t* run_original_ids;
  size_t run_original_ids_length;
  const uint32_t* merge_from_vert;
  const uint32_t* merge_to_vert;
  size_t merge_verts_length;
  const float* halfedge_tangents;
  const float* run_transform;
  size_t run_transform_length;
  const uint8_t* run_flags;
  size_t run_flags_length;
  const uint32_t* face_id;
} ManifoldMeshGLOptions;

typedef struct ManifoldMeshGL64Options {
  // Set struct_size to sizeof(ManifoldMeshGL64Options), for example with the
  // initializer. A struct_size smaller than the v4.0 struct aborts. Fields
  // added later default to empty when struct_size does not cover them.
  // NULL options mean no options. Bindings that cannot call static inline
  // functions must set struct_size themselves.
  size_t struct_size;
  const uint64_t* run_indices;
  size_t run_indices_length;
  const uint32_t* run_original_ids;
  size_t run_original_ids_length;
  const uint64_t* merge_from_vert;
  const uint64_t* merge_to_vert;
  size_t merge_verts_length;
  const double* halfedge_tangents;
  const double* run_transform;
  size_t run_transform_length;
  const uint8_t* run_flags;
  size_t run_flags_length;
  const uint64_t* face_id;
} ManifoldMeshGL64Options;

static inline ManifoldMeshGLOptions manifold_meshgl_options_init(void) {
#ifdef __cplusplus
  ManifoldMeshGLOptions options = {};
#else
  ManifoldMeshGLOptions options = {0};
#endif
  options.struct_size = sizeof(options);
  return options;
}

static inline ManifoldMeshGL64Options manifold_meshgl64_options_init(void) {
#ifdef __cplusplus
  ManifoldMeshGL64Options options = {};
#else
  ManifoldMeshGL64Options options = {0};
#endif
  options.struct_size = sizeof(options);
  return options;
}

// There are no options for the loft yet, but there will be. Set struct_size to
// sizeof(ManifoldLoftOptions), for example with the initializer. Fields added
// later default to empty when struct_size does not cover them.
typedef struct ManifoldLoftOptions {
  size_t struct_size;
} ManifoldLoftOptions;

static inline ManifoldLoftOptions manifold_loft_options_init(void) {
  ManifoldLoftOptions options;
  options.struct_size = sizeof(options);
  return options;
}

// Circular tessellation settings, see CircularQuality in common.h.
typedef struct ManifoldCircularQuality {
  int segments;
  double min_angle;
  double min_edge_length;
} ManifoldCircularQuality;

typedef struct ManifoldRayHit {
  uint32_t original_id;
  uint32_t face_id;
  double distance;
  ManifoldVec3 position;
  ManifoldVec3 normal;
  int crossing;
} ManifoldRayHit;

// enums

typedef enum ManifoldOpType {
  MANIFOLD_ADD,
  MANIFOLD_SUBTRACT,
  MANIFOLD_INTERSECT
} ManifoldOpType;

typedef enum ManifoldError {
  MANIFOLD_NO_ERROR,
  MANIFOLD_NON_FINITE_VERTEX,
  MANIFOLD_NOT_MANIFOLD,
  MANIFOLD_VERTEX_OUT_OF_BOUNDS,
  MANIFOLD_PROPERTIES_WRONG_LENGTH,
  MANIFOLD_MISSING_POSITION_PROPERTIES,
  MANIFOLD_MERGE_VECTORS_DIFFERENT_LENGTHS,
  MANIFOLD_MERGE_INDEX_OUT_OF_BOUNDS,
  MANIFOLD_TRANSFORM_WRONG_LENGTH,
  MANIFOLD_RUN_INDEX_WRONG_LENGTH,
  MANIFOLD_FACE_ID_WRONG_LENGTH,
  MANIFOLD_INVALID_CONSTRUCTION,
  MANIFOLD_RESULT_TOO_LARGE,
  MANIFOLD_INVALID_TANGENTS,
  MANIFOLD_CANCELLED,
} ManifoldError;

typedef enum ManifoldJoinType {
  MANIFOLD_JOIN_TYPE_SQUARE,
  MANIFOLD_JOIN_TYPE_ROUND,
  MANIFOLD_JOIN_TYPE_MITER,
  MANIFOLD_JOIN_TYPE_BEVEL,
} ManifoldJoinType;

// function pointer
typedef double (*ManifoldSdf)(double, double, double, void*);
// Return nonzero only if the SDF is strictly above or strictly below the
// requested level throughout the box. The box is borrowed for this call only.
typedef int (*ManifoldLevelSetRangeQuery)(const ManifoldBox* box, void* ctx);
// Writes the signed distance of each of the n points, stored as x, y, z
// triples, to values[0..n).
typedef void (*ManifoldBatchSdf)(const double* points, double* values, size_t n,
                                 void* ctx);
