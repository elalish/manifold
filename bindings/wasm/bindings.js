// Copyright 2022 The Manifold Authors.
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

var _ManifoldInitialized = false;
Module.setup = function() {
  if (_ManifoldInitialized) return;
  _ManifoldInitialized = true;

  // warmup tbb for emscripten, according to
  // https://github.com/oneapi-src/oneTBB/blob/master/WASM_Support.md#limitations
  Module.initTBB();
  // conversion utilities

  function toVec(vec, list, f = x => x) {
    if (list) {
      for (let x of list) {
        vec.push_back(f(x));
      }
    }
    return vec;
  }

  // A number sets the segments, an object any of the CircularQuality fields.
  function toQuality(quality = 0) {
    if (typeof quality != 'object') quality = {segments: quality};
    return {...Module._DefaultCircularQuality(), ...quality};
  }

  Module.segmentsFor = function(radius, quality) {
    return Module._SegmentsFor(toQuality(quality), radius);
  };

  Module.forDivisions = function(divisions, degrees) {
    return Module._ForDivisions(divisions, degrees);
  };

  function fromVec(vec, f = x => x) {
    const result = [];
    const size = vec.size();
    for (let i = 0; i < size; i++) result.push(f(vec.get(i)));
    return result;
  }

  function withFunction(callback, signature, operation) {
    const pointer = addFunction(callback, signature);
    try {
      return operation(pointer);
    } finally {
      removeFunction(pointer);
    }
  }

  function withCallback(makeCallback, signature, operation) {
    const state = {failed: false, failure: undefined};
    const result = withFunction(
        makeCallback(state), signature, pointer => operation(pointer, state));
    if (state.failed) {
      result.delete();
      throw state.failure;
    }
    return result;
  }

  // Every error leaves an empty Manifold, so the status is only read when the
  // Manifold is empty. This evaluates the Manifold without its context, so it
  // is only called where the call evaluates the Manifold anyway.
  function errorStatus(manifold) {
    return manifold._IsEmpty() ? manifold.status() : 'NoError';
  }

  // Throws a ManifoldError if this evaluated Manifold has an error.
  function checkInput(manifold) {
    const status = errorStatus(manifold);
    if (status !== 'NoError') throw new Module.ManifoldError(status);
  }

  // Returns the results, or deletes all of them and throws a ManifoldError if
  // any has an error.
  function checkedManifolds(manifolds) {
    for (const manifold of manifolds) {
      const status = errorStatus(manifold);
      if (status !== 'NoError') {
        for (const m of manifolds) m.delete();
        throw new Module.ManifoldError(status);
      }
    }
    return manifolds;
  }

  function checkedManifold(manifold) {
    return checkedManifolds([manifold])[0];
  }

  // A point is [x, y] or {x, y}.
  function isPoint(p) {
    return typeof p?.[0] == 'number' || typeof p?.x == 'number';
  }

  // Polygons is either one contour, whose first element is a point, or a list
  // of contours.
  function packPolygons(polygons) {
    let contours = Array.isArray(polygons) ? polygons : [...polygons];
    if (contours.length === 0) {
      return {points: new Float64Array(0), offsets: new Uint32Array([0])};
    }
    if (isPoint(contours[0])) contours = [contours];
    const nContours = contours.length;
    let totalVerts = 0;
    let owned = contours !== polygons;
    for (let i = 0; i < nContours; i++) {
      let poly = contours[i];
      if (!Array.isArray(poly)) {
        if (!owned) {
          contours = contours.slice();
          owned = true;
        }
        poly = [...poly];
        contours[i] = poly;
      }
      totalVerts += poly.length;
    }
    const points = new Float64Array(totalVerts * 2);
    const offsets = new Uint32Array(nContours + 1);
    let k = 0;
    let vertOffset = 0;
    for (let i = 0; i < nContours; i++) {
      const poly = contours[i];
      const nPts = poly.length;
      for (let j = 0; j < nPts; j++) {
        const p = poly[j];
        if (Array.isArray(p)) {
          points[k++] = p[0];
          points[k++] = p[1];
        } else {
          points[k++] = p.x;
          points[k++] = p.y;
        }
      }
      vertOffset += nPts;
      offsets[i + 1] = vertOffset;
    }
    return {points, offsets};
  }

  function vararg2vec2(vec) {
    if (vec[0] instanceof Array) return {x: vec[0][0], y: vec[0][1]};
    if (typeof (vec[0]) == 'number')
      // missing components default to 0
      return {x: vec[0], y: vec[1] ?? 0};
    return vec[0];
  }

  function vararg2vec3(vec) {
    if (vec[0] instanceof Array)
      return {x: vec[0][0], y: vec[0][1], z: vec[0][2]};
    if (typeof (vec[0]) == 'number')
      // missing components default to 0
      return {x: vec[0], y: vec[1] ?? 0, z: vec[2] ?? 0};
    return vec[0];
  }

  function joinTypeToInt(joinType) {
    if (joinType === 'Square') return 0;
    if (joinType === 'Round') return 1;
    if (joinType === 'Miter') return 2;
    if (joinType === 'Bevel') return 3;
    throw new TypeError('Unknown JoinType');
  }

  function checkMatrixSize(matrix, size) {
    if (matrix.length !== size) {
      throw new TypeError(`Expected matrix with ${size} elements`);
    }
  }

  function flatPoses(path) {
    for (const pose of path) checkMatrixSize(pose, 16);
    return path.flatMap(pose => [...pose]);
  }

  // CrossSection methods

  const CrossSectionCtor = Module.CrossSection;

  function withCrossSection(polygons, f) {
    if (polygons instanceof CrossSectionCtor) return f(polygons);
    const cs = new Module.CrossSection(polygons);
    try {
      return f(cs);
    } finally {
      cs.delete();
    }
  }

  Module.CrossSection.prototype.translate = function(...vec) {
    return this._Translate(vararg2vec2(vec));
  };

  Module.CrossSection.prototype.scale = function(vec) {
    // if only one factor provided, scale both x and y with it
    if (typeof vec == 'number') {
      return this._Scale({x: vec, y: vec});
    }
    return this._Scale(vararg2vec2([vec]));
  };

  Module.CrossSection.prototype.transform = function(matrix) {
    checkMatrixSize(matrix, 9);
    return this._Transform(matrix);
  };

  Module.CrossSection.prototype.mirror = function(vec) {
    return this._Mirror(vararg2vec2([vec]));
  };

  Module.CrossSection.prototype.warp = function(func) {
    return withCallback(state => function(vec2Ptr) {
      if (state.failed) return;
      try {
        const x = getValue(vec2Ptr, 'double');
        const y = getValue(vec2Ptr + 8, 'double');
        const vert = [x, y];
        func(vert);
        setValue(vec2Ptr, vert[0], 'double');
        setValue(vec2Ptr + 8, vert[1], 'double');
      } catch (error) {
        // Return normally so C++ can destroy its local allocations.
        state.failed = true;
        state.failure = error;
      }
    }, 'vi', pointer => this._Warp(pointer));
  };

  Module.CrossSection.prototype.warpBatch = function(func) {
    return withCallback(state => function(ptr, count) {
      if (state.failed) return;
      try {
        const heapF64 = Module.HEAPF64 ?? HEAPF64;
        if (!heapF64) {
          throw new Error('WASM heap is not initialized (HEAPF64 unavailable)');
        }
        // Commit only after success, as in scalar warp. The temporary also
        // stays valid if the callback allocates enough to grow WASM memory.
        const verts = new Float64Array(heapF64.buffer, ptr, count * 2).slice();
        func(verts, count);
        const currentHeap = Module.HEAPF64 ?? HEAPF64;
        new Float64Array(currentHeap.buffer, ptr, count * 2).set(verts);
      } catch (error) {
        // Return normally so C++ can destroy its local allocations.
        state.failed = true;
        state.failure = error;
      }
    }, 'vii', pointer => this._WarpBatch(pointer));
  };

  Module.CrossSection.prototype.decompose = function() {
    const vec = this._Decompose();
    const result = fromVec(vec);
    vec.delete();
    return result;
  };

  Module.CrossSection.prototype.bounds = function() {
    const result = this._Bounds();
    return {
      min: ['x', 'y'].map(f => result.min[f]),
      max: ['x', 'y'].map(f => result.max[f]),
    };
  };

  Module.CrossSection.prototype.centroid = function() {
    const result = this._Centroid();
    return [result.x, result.y];
  };

  Module.CrossSection.prototype.windingNumber = function(points) {
    const inVec = new Module.Vector_vec2();
    for (const p of points) inVec.push_back(vararg2vec2([p]));
    const outVec = this._WindingNumber(inVec);
    inVec.delete();
    const result = fromVec(outVec);
    outVec.delete();
    return result;
  };

  Module.CrossSection.prototype.offset = function(
      delta, joinType = 'Round', miterLimit = 2.0, quality = 0) {
    return this._Offset(
        delta, joinTypeToInt(joinType), miterLimit, toQuality(quality));
  };

  Module.CrossSection.prototype.simplify = function(tolerance = 0) {
    return this._Simplify(tolerance);
  };

  Module.CrossSection.prototype.extrude = function(
      height, nDivisions = 0, twistDegrees = 0.0, scaleTop = [1.0, 1.0],
      center = false) {
    // if only one factor provided, scale both x and y with it
    if (typeof scaleTop == 'number') {
      scaleTop = [scaleTop, scaleTop];
    }
    scaleTop = vararg2vec2([scaleTop]);
    const polygonsVec = this._ToPolygons();
    const extruded = Module._Extrude(
        polygonsVec, height, nDivisions, twistDegrees, scaleTop);
    polygonsVec.delete();
    const man = checkedManifold(extruded);
    if (!center) return man;
    const centered = man._Translate({x: 0, y: 0, z: -height / 2});
    man.delete();
    return centered;
  };

  Module.CrossSection.prototype.revolve = function(
      quality = 0, revolveDegrees = 360.0) {
    const polygonsVec = this._ToPolygons();
    const man =
        Module._Revolve(polygonsVec, toQuality(quality), revolveDegrees);
    polygonsVec.delete();
    return checkedManifold(man);
  };

  Module.CrossSection.prototype.sweep = function(path) {
    const poses = flatPoses(path);
    const polygonsVec = this._ToPolygons();
    const man = Module._SweepPolygons(polygonsVec, poses);
    polygonsVec.delete();
    return checkedManifold(man);
  };

  Module.CrossSection.prototype.add = function(other) {
    return withCrossSection(other, cs => this._add(cs));
  };

  Module.CrossSection.prototype.subtract = function(other) {
    return withCrossSection(other, cs => this._subtract(cs));
  };

  Module.CrossSection.prototype.intersect = function(other) {
    return withCrossSection(other, cs => this._intersect(cs));
  };

  Module.CrossSection.prototype.toPolygons = function() {
    const {points, offsets} = this._ToPolygonsPacked();
    const nPoly = offsets.length - 1;
    const result = new Array(nPoly);
    for (let i = 0; i < nPoly; i++) {
      const start = offsets[i];
      const end = offsets[i + 1];
      const poly = new Array(end - start);
      for (let j = start, k = 0; j < end; j++, k++) {
        poly[k] = [points[j * 2], points[j * 2 + 1]];
      }
      result[i] = poly;
    }
    return result;
  };

  // Manifold methods

  // Lets func change a point. It also gets what else C++ passes.
  const pointCallback = func => state => function(vec3Ptr, ...args) {
    if (state.failed) return;
    try {
      const x = getValue(vec3Ptr, 'double');
      const y = getValue(vec3Ptr + 8, 'double');
      const z = getValue(vec3Ptr + 16, 'double');
      const vert = [x, y, z];
      func(vert, ...args);
      setValue(vec3Ptr, vert[0], 'double');
      setValue(vec3Ptr + 8, vert[1], 'double');
      setValue(vec3Ptr + 16, vert[2], 'double');
    } catch (error) {
      // Return normally so C++ can destroy its local allocations.
      state.failed = true;
      state.failure = error;
    }
  };

  Module.Manifold.prototype.warp = function(func) {
    return checkedManifold(withCallback(
        pointCallback(func), 'vi', pointer => this._Warp(pointer)));
  };

  // The same for all points at once.
  const batchCallback = func => state => function(ptr, count, ...args) {
    if (state.failed) return;
    try {
      const heapF64 = Module.HEAPF64 ?? HEAPF64;
      if (!heapF64) {
        throw new Error('WASM heap is not initialized (HEAPF64 unavailable)');
      }
      // Commit only after success, as in scalar warp. The temporary also
      // stays valid if the callback allocates enough to grow WASM memory.
      const verts = new Float64Array(heapF64.buffer, ptr, count * 3).slice();
      func(verts, count, ...args);
      const currentHeap = Module.HEAPF64 ?? HEAPF64;
      new Float64Array(currentHeap.buffer, ptr, count * 3).set(verts);
    } catch (error) {
      // Return normally so C++ can destroy its local allocations.
      state.failed = true;
      state.failure = error;
    }
  };

  Module.Manifold.prototype.warpBatch = function(func) {
    return checkedManifold(withCallback(
        batchCallback(func), 'vii', pointer => this._WarpBatch(pointer)));
  };

  // These evaluate this Manifold and return a new one, which carries any error
  // of the input.
  for (const name
           of ['hull', 'refine', 'refineToLength', 'refineToTolerance',
               'minkowskiSum', 'minkowskiDifference', 'removeOverlaps',
               'withPrecision', 'calculateCurvature', 'removeDegenerates']) {
    const op =
        Module.Manifold.prototype['_' + name[0].toUpperCase() + name.slice(1)];
    Module.Manifold.prototype[name] = function(...args) {
      return checkedManifold(op.apply(this, args));
    };
  }

  Module.Manifold.prototype.sweep = function(path, func) {
    if (func) {
      return checkedManifold(withCallback(
          pointCallback(func), 'vid',
          pointer => this._SweepWarp(path, pointer)));
    }
    return checkedManifold(this._Sweep(flatPoses(path)));
  };

  Module.Manifold.prototype.sweepBatch = function(numSteps, func) {
    return checkedManifold(withCallback(
        batchCallback(func), 'viid',
        pointer => this._SweepBatch(numSteps, pointer)));
  };

  Module.Manifold.prototype.asOriginal = function(id = -1) {
    return checkedManifold(this._AsOriginal(id));
  };

  // These queries evaluate this Manifold anyway, so checking it first costs
  // nothing extra.
  for (const name
           of ['isEmpty', 'numVert', 'numEdge', 'numTri', 'numProp',
               'numPropVert', 'genus', 'volume', 'surfaceArea', 'originalID']) {
    const query =
        Module.Manifold.prototype['_' + name[0].toUpperCase() + name.slice(1)];
    Module.Manifold.prototype[name] = function(...args) {
      checkInput(this);
      return query.apply(this, args);
    };
  }

  // Checked after the call, which evaluates this Manifold under its attached
  // context, so a cancel is seen.
  Module.Manifold.prototype.getPrecision = function() {
    const precision = this._GetPrecision();
    checkInput(this);
    return precision;
  };

  Module.Manifold.prototype.minGap = function(other, searchLength) {
    checkInput(this);
    checkInput(other);
    return this._MinGap(other, searchLength);
  };

  Module.Manifold.prototype.calculateNormals = function(minSharpAngle = 52.5) {
    return checkedManifold(this._CalculateNormals(minSharpAngle));
  };

  Module.Manifold.prototype.smoothByNormals = function() {
    return checkedManifold(this._SmoothByNormals());
  };

  Module.Manifold.prototype.setProperties = function(numProp, func) {
    const oldNumProp = this._NumProp();
    const out = withCallback(state => function(newPtr, vec3Ptr, oldPtr) {
      if (state.failed) return;
      try {
        const newProp = [];
        for (let i = 0; i < numProp; ++i) {
          newProp[i] = getValue(newPtr + 8 * i, 'double');
        }
        const pos = [];
        for (let i = 0; i < 3; ++i) {
          pos[i] = getValue(vec3Ptr + 8 * i, 'double');
        }
        const oldProp = [];
        for (let i = 0; i < oldNumProp; ++i) {
          oldProp[i] = getValue(oldPtr + 8 * i, 'double');
        }

        func(newProp, pos, oldProp);

        for (let i = 0; i < numProp; ++i) {
          setValue(newPtr + 8 * i, newProp[i], 'double');
        }
      } catch (error) {
        // Return normally so C++ can destroy its local allocations.
        state.failed = true;
        state.failure = error;
      }
    }, 'viii', pointer => this._SetProperties(numProp, pointer));
    return checkedManifold(out);
  };

  Module.Manifold.prototype.setNormals = function(func) {
    const oldNumProp = this._NumProp();
    const readDoubles = (ptr, count) =>
        Array.from({length: count}, (_, i) => getValue(ptr + 8 * i, 'double'));
    const out = withCallback(state => function(normalPtr, vec3Ptr, oldPtr) {
      if (state.failed) return;
      try {
        const normal =
            func(readDoubles(vec3Ptr, 3), readDoubles(oldPtr, oldNumProp));
        for (let i = 0; i < 3; ++i) {
          setValue(normalPtr + 8 * i, normal[i], 'double');
        }
      } catch (error) {
        // Return normally so C++ can destroy its local allocations.
        state.failed = true;
        state.failure = error;
      }
    }, 'viii', pointer => this._SetNormals(pointer));
    return checkedManifold(out);
  };

  Module.Manifold.prototype.translate = function(...vec) {
    return this._Translate(vararg2vec3(vec));
  };

  Module.Manifold.prototype.rotate = function(xOrVec, y, z) {
    if (Array.isArray(xOrVec)) {
      return this._Rotate(...xOrVec);
    } else {
      return this._Rotate(xOrVec, y ?? 0, z ?? 0);
    }
  };

  Module.Manifold.prototype.scale = function(vec) {
    // if only one factor provided, scale all three dimensions (xyz) with it
    if (typeof vec == 'number') {
      return this._Scale({x: vec, y: vec, z: vec});
    }
    return this._Scale(vararg2vec3([vec]));
  };

  Module.Manifold.prototype.transform = function(matrix) {
    checkMatrixSize(matrix, 16);
    return this._Transform(matrix);
  };

  Module.Manifold.prototype.mirror = function(vec) {
    return this._Mirror(vararg2vec3([vec]));
  };

  Module.Manifold.prototype.trimByPlane = function(normal, offset = 0.) {
    return this._TrimByPlane(vararg2vec3([normal]), offset);
  };

  Module.Manifold.prototype.slice = function(height = 0.) {
    checkInput(this);
    const polygonsVec = this._Slice(height);
    const result = new CrossSectionCtor(polygonsVec);
    polygonsVec.delete();
    return result;
  };

  Module.Manifold.prototype.project = function() {
    checkInput(this);
    const polygonsVec = this._Project();
    const result = new CrossSectionCtor(polygonsVec);
    polygonsVec.delete();
    return result;
  };

  Module.Manifold.prototype.windingNumber = function(points) {
    checkInput(this);
    const inVec = new Module.Vector_vec3();
    for (const p of points) inVec.push_back(vararg2vec3([p]));
    const outVec = this._WindingNumber(inVec);
    inVec.delete();
    const result = fromVec(outVec);
    outVec.delete();
    return result;
  };

  function fromRayHits(vec) {
    try {
      return fromVec(vec, hit => ({
                            ...hit,
                            position: ['x', 'y', 'z'].map(f => hit.position[f]),
                            normal: ['x', 'y', 'z'].map(f => hit.normal[f]),
                          }));
    } finally {
      vec.delete();
    }
  }

  Module.Manifold.prototype.rayCast = function(origin, endpoint) {
    checkInput(this);
    return fromRayHits(
        this._RayCast(vararg2vec3([origin]), vararg2vec3([endpoint])));
  };

  Module.Manifold.prototype.nearestPoint = function(points) {
    checkInput(this);
    const vec = new Module.Vector_vec3();
    try {
      pushVec3(vec, points);
      return fromRayHits(this._NearestPoint(vec));
    } finally {
      vec.delete();
    }
  };

  Module.Manifold.prototype.split = function(manifold) {
    const vec = this._Split(manifold);
    const result = fromVec(vec);
    vec.delete();
    return checkedManifolds(result);
  };

  Module.Manifold.prototype.splitByPlane = function(normal, offset = 0.) {
    const vec = this._SplitByPlane(vararg2vec3([normal]), offset);
    const result = fromVec(vec);
    vec.delete();
    return checkedManifolds(result);
  };

  Module.Manifold.prototype.decompose = function() {
    const vec = this._Decompose();
    const result = fromVec(vec);
    vec.delete();
    return checkedManifolds(result);
  };

  Module.Manifold.prototype.convexDecomposition = function(tolerance = 0) {
    const vec = this._ConvexDecomposition(tolerance);
    const result = fromVec(vec);
    vec.delete();
    return checkedManifolds(result);
  };

  Module.Manifold.prototype.boundingBox = function() {
    checkInput(this);
    const result = this._boundingBox();
    return {
      min: ['x', 'y', 'z'].map(f => result.min[f]),
      max: ['x', 'y', 'z'].map(f => result.max[f]),
    };
  };

  Module.Manifold.prototype.centroid = function() {
    checkInput(this);
    const result = this._Centroid();
    return [result.x, result.y, result.z];
  };

  Module.Manifold.prototype.simplify = function(tolerance = 0) {
    return checkedManifold(this._Simplify(tolerance));
  };

  // Shared by Mesh and Mesh64, which differ only in float precision.
  class MeshBase {
    constructor(Float, {
      numProp = 3,
      triVerts = new Uint32Array(),
      vertProperties = new Float(),
      mergeFromVert = new Uint32Array(),
      mergeToVert = new Uint32Array(),
      runIndex = new Uint32Array(),
      runOriginalID = new Uint32Array(),
      faceID = new Uint32Array(),
      halfedgeTangent = new Float(),
      runTransform = new Float(),
      runFlags = new Uint8Array()
    } = {}) {
      this.numProp = numProp;
      this.triVerts = triVerts;
      this.vertProperties = vertProperties;
      this.mergeFromVert = mergeFromVert;
      this.mergeToVert = mergeToVert;
      this.runIndex = runIndex;
      this.runOriginalID = runOriginalID;
      this.faceID = faceID;
      this.halfedgeTangent = halfedgeTangent;
      this.runTransform = runTransform;
      this.runFlags = runFlags;
    }

    get numTri() {
      return this.triVerts.length / 3;
    }

    get numVert() {
      return this.vertProperties.length / this.numProp;
    }

    get numRun() {
      return this.runOriginalID.length;
    }

    verts(tri) {
      return this.triVerts.subarray(3 * tri, 3 * (tri + 1));
    }

    position(vert) {
      return this.vertProperties.subarray(
          this.numProp * vert, this.numProp * vert + 3);
    }

    extras(vert) {
      return this.vertProperties.subarray(
          this.numProp * vert + 3, this.numProp * (vert + 1));
    }

    tangent(halfedge) {
      return this.halfedgeTangent.subarray(4 * halfedge, 4 * (halfedge + 1));
    }

    // Identity when the run has no transform, as for an original.
    transform(run) {
      const mat4 = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
      if (!(run >= 0 && 12 * (run + 1) <= (this.runTransform?.length ?? 0))) {
        return mat4;
      }
      for (const col of [0, 1, 2, 3]) {
        for (const row of [0, 1, 2]) {
          mat4[4 * col + row] = this.runTransform[12 * run + 3 * col + row];
        }
      }
      return mat4;
    }

    backside(run) {
      return this.runFlags != null && run < this.runFlags.length &&
          (this.runFlags[run] & 1) !== 0;
    }

    hasNormals(run) {
      return this.runFlags != null && run < this.runFlags.length &&
          (this.runFlags[run] & 2) !== 0;
    }
  }

  class Mesh extends MeshBase {
    constructor(options) {
      super(Float32Array, options);
    }

    merge(tolerance = 0) {
      return new Mesh(Module._Merge(this, tolerance));
    }
  }

  class Mesh64 extends MeshBase {
    constructor(options) {
      super(Float64Array, options);
    }

    merge(tolerance = 0) {
      return new Mesh64(Module._Merge64(this, tolerance));
    }
  }

  // A registered symbol, so a Mesh64 from another instance of this module is
  // also read as double.
  const isMesh64 = Symbol.for('manifold-3d.Mesh64');
  Mesh64.prototype[isMesh64] = true;

  Module.Mesh = Mesh;
  Module.Mesh64 = Mesh64;

  Module.Manifold.prototype.getMesh = function() {
    checkInput(this);
    return new Mesh(this._GetMeshJS());
  };

  Module.Manifold.prototype.getMesh64 = function() {
    checkInput(this);
    return new Mesh64(this._GetMesh64JS());
  };

  Module.ManifoldError = function ManifoldError(code, ...args) {
    const message = Module._ErrorMessage(Module.status[code]?.value ?? -1);

    const base = Error.apply(this, [message, ...args]);
    base.name = this.name = 'ManifoldError';
    this.message = base.message;
    this.stack = base.stack;
    this.code = code;
  };

  Module.ManifoldError.prototype = Object.create(Error.prototype, {
    constructor:
        {value: Module.ManifoldError, writable: true, configurable: true}
  });

  // CrossSection Constructors

  Module.CrossSection = function(polygons) {
    const {points, offsets} = packPolygons(polygons);
    return Module._OfPolygonsPacked(points, offsets);
  };

  Module.CrossSection.evenOdd = function(polygons) {
    const {points, offsets} = packPolygons(polygons);
    return Module._EvenOdd(points, offsets);
  };

  Module.CrossSection.nonZero = function(polygons) {
    const {points, offsets} = packPolygons(polygons);
    return Module._NonZero(points, offsets);
  };

  Module.CrossSection.square = function(...args) {
    let size = undefined;
    if (args.length == 0)
      size = {x: 1, y: 1};
    else if (typeof args[0] == 'number')
      size = {x: args[0], y: args[0]};
    else
      size = vararg2vec2(args);
    const center = args[1] || false;
    return Module._Square(size, center);
  };

  Module.CrossSection.circle = function(radius, quality = 0) {
    return Module._Circle(radius, toQuality(quality));
  };

  // allows args to be either CrossSection or polygons (constructed with
  // Positive fill)
  function crossSectionBatchbool(name) {
    return function(...args) {
      if (args.length == 1) args = args[0];
      const v = new Module.Vector_crossSection();
      for (const arg of args) withCrossSection(arg, cs => v.push_back(cs));
      const result = Module['_crossSection' + name](v);
      v.delete();
      return result;
    };
  }

  Module.CrossSection.union = crossSectionBatchbool('UnionN');
  Module.CrossSection.difference = crossSectionBatchbool('DifferenceN');
  Module.CrossSection.intersection = crossSectionBatchbool('IntersectionN');

  function pushVec2(vec, ps) {
    toVec(vec, ps, p => {
      if (p instanceof Array) return {x: p[0], y: p[1]};
      return p;
    })
  }

  Module.CrossSection.hull = function(...args) {
    if (args.length == 1) args = args[0];
    let pts = new Module.Vector_vec2();
    for (const cs of args) {
      if (cs instanceof CrossSectionCtor) {
        Module._crossSectionCollectVertices(pts, cs);
      } else if (isPoint(cs)) {
        pushVec2(pts, [cs]);
      } else {
        const polys = isPoint(cs[0]) ? [cs] : cs;
        for (const poly of polys) pushVec2(pts, poly);
      }
    }
    const result = Module._crossSectionHullPoints(pts);
    pts.delete();
    return result;
  };

  Module.CrossSection.prototype = Object.create(CrossSectionCtor.prototype);

  // Because the constructor and prototype are being replaced, instanceof will
  // not work as desired unless we refer back to the original like this
  Object.defineProperty(Module.CrossSection, Symbol.hasInstance, {
    get: () => (t) => {
      return (t instanceof CrossSectionCtor);
    }
  });

  // Manifold Constructors

  const ManifoldCtor = Module.Manifold;
  Module.Manifold = function(mesh) {
    return checkedManifold(
        mesh?.[isMesh64] ? Module._FromMesh64(mesh) : Module._FromMesh(mesh));
  };

  Module.Manifold.tetrahedron = function() {
    return checkedManifold(Module._Tetrahedron());
  };

  Module.Manifold.cube = function(...args) {
    let size = undefined;
    if (args.length == 0)
      size = {x: 1, y: 1, z: 1};
    else if (typeof args[0] == 'number')
      size = {x: args[0], y: args[0], z: args[0]};
    else
      size = vararg2vec3(args);
    const center = args[1] || false;
    return checkedManifold(Module._Cube(size, center));
  };

  Module.Manifold.cylinder = function(
      height, radiusLow, radiusHigh = -1.0, quality = 0, center = false) {
    return checkedManifold(Module._Cylinder(
        height, radiusLow, radiusHigh, toQuality(quality), center));
  };

  Module.Manifold.sphere = function(radius, quality = 0) {
    return checkedManifold(Module._Sphere(radius, toQuality(quality)));
  };

  Module.Manifold.extrude = function(
      polygons, height, nDivisions = 0, twistDegrees = 0.0,
      scaleTop = [1.0, 1.0], center = false) {
    return withCrossSection(
        polygons,
        cs => cs.extrude(height, nDivisions, twistDegrees, scaleTop, center));
  };

  Module.Manifold.revolve = function(
      polygons, quality = 0, revolveDegrees = 360.0) {
    return withCrossSection(
        polygons, cs => cs.revolve(quality, revolveDegrees));
  };

  Module.Manifold.reserveIDs = function(n) {
    return Module._ReserveIDs(n);
  };

  function manifoldBatchbool(name) {
    return function(...args) {
      if (args.length == 1) args = args[0];
      const v = new Module.Vector_manifold();
      for (const m of args) v.push_back(m);
      const result = Module['_manifold' + name + 'N'](v);
      v.delete();
      return result;
    };
  }

  Module.Manifold.union = manifoldBatchbool('Union');
  Module.Manifold.difference = manifoldBatchbool('Difference');
  Module.Manifold.intersection = manifoldBatchbool('Intersection');

  function levelSet(target, sdf, bounds, edgeLength, level, tolerance, range) {
    const bounds2 = {
      min: {x: bounds.min[0], y: bounds.min[1], z: bounds.min[2]},
      max: {x: bounds.max[0], y: bounds.max[1], z: bounds.max[2]},
    };
    const point = ptr =>
        [getValue(ptr, 'double'), getValue(ptr + 8, 'double'),
         getValue(ptr + 16, 'double')];
    // Share the first failure so neither user callback runs again. Return
    // normally through WASM to release native allocations before rethrowing.
    return checkedManifold(withCallback(
        state => function(ptr) {
          if (state.failed) return level - 1;
          try {
            return sdf(point(ptr));
          } catch (error) {
            state.failed = true;
            state.failure = error;
            return level - 1;
          }
        },
        'di',
        (sdfPtr, state) => {
          const run = rangePtr => target._LevelSet(
              sdfPtr, bounds2, edgeLength, level, tolerance, rangePtr);
          if (range == null) return run(0);
          return withFunction((min, max) => {
            if (state.failed) return 1;
            try {
              return range({min: point(min), max: point(max)}) ? 1 : 0;
            } catch (error) {
              state.failed = true;
              state.failure = error;
              return 1;
            }
          }, 'iii', run);
        }));
  }

  Module.Manifold.levelSet = function(
      sdf, bounds, edgeLength, level = 0, tolerance = -1, range) {
    return levelSet(Module, sdf, bounds, edgeLength, level, tolerance, range);
  };

  function withLevelSetBatchCallback(sdf, level, operation) {
    return withCallback(state => function(pointsPtr, valuesPtr, count) {
      // Outside the surface, so later evaluations add no geometry.
      const fillOutside = () => {
        const heapF64 = Module.HEAPF64 ?? HEAPF64;
        new Float64Array(heapF64.buffer, valuesPtr, count).fill(level - 1);
      };
      if (state.failed) {
        fillOutside();
        return;
      }
      try {
        const heapF64 = Module.HEAPF64 ?? HEAPF64;
        if (!heapF64) {
          throw new Error('WASM heap is not initialized (HEAPF64 unavailable)');
        }
        // Copies, so they stay valid if the callback grows WASM memory.
        const points =
            new Float64Array(heapF64.buffer, pointsPtr, count * 3).slice();
        const values = new Float64Array(count);
        sdf(points, values, count);
        const currentHeap = Module.HEAPF64 ?? HEAPF64;
        new Float64Array(currentHeap.buffer, valuesPtr, count).set(values);
      } catch (error) {
        // Return normally so C++ can destroy its local allocations.
        state.failed = true;
        state.failure = error;
        fillOutside();
      }
    }, 'viii', operation);
  }

  Module.Manifold.levelSetBatch = function(
      sdf, bounds, edgeLength, level = 0, tolerance = -1) {
    const bounds2 = {
      min: {x: bounds.min[0], y: bounds.min[1], z: bounds.min[2]},
      max: {x: bounds.max[0], y: bounds.max[1], z: bounds.max[2]},
    };
    return checkedManifold(withLevelSetBatchCallback(
        sdf, level,
        pointer => Module._LevelSetBatch(
            pointer, bounds2, edgeLength, level, tolerance)));
  };

  // ctx-aware static factories: mirror new Manifold / levelSet but
  // run under this ExecutionContext so progress/cancellation are observed.
  Module.ExecutionContext.prototype.fromMesh = function(mesh) {
    return checkedManifold(
        mesh?.[isMesh64] ? this._FromMesh64(mesh) : this._FromMesh(mesh));
  };

  Module.ExecutionContext.prototype.levelSet = function(
      sdf, bounds, edgeLength, level = 0, tolerance = -1, range) {
    return levelSet(this, sdf, bounds, edgeLength, level, tolerance, range);
  };

  Module.ExecutionContext.prototype.levelSetBatch = function(
      sdf, bounds, edgeLength, level = 0, tolerance = -1) {
    const bounds2 = {
      min: {x: bounds.min[0], y: bounds.min[1], z: bounds.min[2]},
      max: {x: bounds.max[0], y: bounds.max[1], z: bounds.max[2]},
    };
    return checkedManifold(withLevelSetBatchCallback(
        sdf, level,
        pointer => this._LevelSetBatch(
            pointer, bounds2, edgeLength, level, tolerance)));
  };

  function pushVec3(vec, ps) {
    toVec(vec, ps, p => {
      if (p instanceof Array) return {x: p[0], y: p[1], z: p[2]};
      return p;
    })
  }

  Module.Manifold.hull = function(...args) {
    if (args.length == 1) args = args[0];
    const manifolds = [];
    const pts = new Module.Vector_vec3();
    for (const m of args) {
      if (m instanceof ManifoldCtor) {
        manifolds.push(m);
      } else if (isPoint(m)) {
        pushVec3(pts, [m]);
      } else {
        pushVec3(pts, m);
      }
    }
    if (pts.size() == 0) {
      // The hull of Manifolds alone uses their smallest precision.
      const vec = new Module.Vector_manifold();
      toVec(vec, manifolds);
      pts.delete();
      const result = Module._manifoldHull(vec);
      vec.delete();
      return checkedManifold(result);
    }
    let relPrecision = Infinity;
    for (const m of manifolds) {
      // Collecting the vertices would drop the input's error, so check it
      // here, as the hull of Manifolds alone does.
      const status = errorStatus(m);
      if (status !== 'NoError') {
        pts.delete();
        throw new Module.ManifoldError(status);
      }
      Module._manifoldCollectVertices(pts, m);
      if (!m._IsEmpty()) {
        relPrecision = Math.min(relPrecision, m._GetPrecision());
      }
    }
    const result = Module._manifoldHullPoints(pts);
    pts.delete();
    if (!isFinite(relPrecision) || relPrecision == result._GetPrecision())
      return checkedManifold(result);
    // Like the other operations on several Manifolds, the hull uses the
    // smallest precision among the non-empty input Manifolds, so it is
    // recomputed at that precision.
    const stamped = result._WithPrecision(relPrecision);
    result.delete();
    const hull = stamped._Hull();
    stamped.delete();
    return checkedManifold(hull);
  };

  Module.Manifold.prototype = Object.create(ManifoldCtor.prototype);

  // Because the constructor and prototype are being replaced, instanceof will
  // not work as desired unless we refer back to the original like this
  Object.defineProperty(Module.Manifold, Symbol.hasInstance, {
    get: () => (t) => {
      return (t instanceof ManifoldCtor);
    }
  });

  // Top-level functions

  Module.triangulate = function(polygons, epsilon = -1, allowConvex = true) {
    const {points, offsets} = packPolygons(polygons);
    const indices = Module._Triangulate(points, offsets, epsilon, allowConvex);
    const nTri = indices.length / 3;
    const result = new Array(nTri);
    for (let i = 0, k = 0; i < nTri; i++, k += 3) {
      result[i] = [indices[k], indices[k + 1], indices[k + 2]];
    }
    return result;
  };

  Module.version = function() {
    const v = Module._Version();
    return [v[0], v[1], v[2]];
  };
};
