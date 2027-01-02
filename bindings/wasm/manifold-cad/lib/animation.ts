// Copyright 2022-2025 The Manifold Authors.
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

/**
 * Allow manifoldCAD models to specify glTF animations and morphs.
 * @packageDocumentation
 * @group ManifoldCAD
 * @category Modelling
 */

import {Accessor, Animation, AnimationSampler, Document, Mesh as GLTFMesh, Node} from '@gltf-transform/core';
import type {Manifold, Mesh, Vec3} from 'manifold-3d';

import {BaseGLTFNode, type GLTFNode} from './gltf-node.ts';
import {cross, dot, euler2quat, multiplyQuat, normalize, type Quat, subtract} from './math.ts';

/**
 * @hidden
 * @inline
 */
export type AnimationMode = 'loop'|'ping-pong';

let animationMode: AnimationMode = 'loop';
let animationDuration: number = 1;
let animationFPS: number = 30;

/**
 * Set the animation repeat mode.
 *
 * @param mode 'loop' or 'ping-pong'
 */
export function setAnimationMode(mode: AnimationMode): void {
  animationMode = mode
}

/**
 * Get the current animation repeat mode.
 */
export function getAnimationMode(): AnimationMode {
  return animationMode;
}

/**
 * Set the duration of the animation, in seconds.
 *
 * @param duration in seconds, positive and finite.
 */
export function setAnimationDuration(duration: number): void {
  if (!(duration > 0 && Number.isFinite(duration))) {
    throw new Error('Animation duration must be positive and finite.');
  }
  animationDuration = duration;
};

/**
 * Get the current duruation of the animation, in seconds.
 */
export function getAnimationDuration(): number {
  return animationDuration;
}

/**
 * Set the animation frame rate.
 *
 * @param fps in frames per second.
 */
export function setAnimationFPS(fps: number): void {
  animationFPS = fps;
};

/**
 * Get the current animation frame rate.
 */
export function getAnimationFPS(): number {
  return animationFPS;
}

/**
 *
 * @internal
 */
export interface Morph {
  start?: (v: Vec3) => void;
  end?: (v: Vec3) => void;
}

const manifold2morph = new Map<Manifold, Morph>();
let animation: Animation;
let timesAccessor: Accessor;
let weightsAccessor: Accessor;
let weightsSampler: AnimationSampler;
let hasAnimation: boolean;
function validateMotion(
    value: unknown,
    type: 'translation'|'rotation'|'scale'|'translate()'|'rotate()',
    node: BaseGLTFNode): Vec3 {
  if (!Array.isArray(value) || value.length !== 3 ||
      ![0, 1, 2].every(
          i => typeof value[i] === 'number' && Number.isFinite(value[i]))) {
    const nodeName = node.name ? ` "${node.name}"` : '';
    throw new TypeError(`Invalid GLTFNode${nodeName}.${
        type}: expected a 3-element array of finite numbers.`);
  }

  return value as Vec3;
}
export function cleanup() {
  manifold2morph.clear();
  animationMode = 'loop';
  animationDuration = 1;
  animationFPS = 30;
}

/**
 *
 * @internal
 */
export function addMotion(
    doc: Document, type: 'translation'|'rotation'|'scale', node: BaseGLTFNode,
    out: Node): Vec3|null {
  const motion = node[type];
  if (motion == null) {
    return null;
  }
  if (typeof motion !== 'function') {
    return validateMotion(motion, type, node);
  }

  const nFrames = timesAccessor.getCount();
  const nEl = type == 'rotation' ? 4 : 3;
  const frames = new Float32Array(nEl * nFrames);
  for (let i = 0; i < nFrames; ++i) {
    const x = i / (nFrames - 1);
    const m = validateMotion(
        motion(
            animationMode !== 'ping-pong' ?
                x :
                (1 - Math.cos(x * 2 * Math.PI)) / 2),
        type, node);
    frames.set(nEl === 4 ? euler2quat(m) : m, nEl * i);
  }

  const framesAccessor =
      doc.createAccessor(node.name + ' ' + type + ' frames')
          .setBuffer(doc.getRoot().listBuffers()[0])
          .setArray(frames)
          .setType(nEl === 4 ? Accessor.Type.VEC4 : Accessor.Type.VEC3);
  const sampler = doc.createAnimationSampler()
                      .setInput(timesAccessor)
                      .setOutput(framesAccessor)
                      .setInterpolation('LINEAR');
  const channel = doc.createAnimationChannel()
                      .setTargetPath(type)
                      .setTargetNode(out)
                      .setSampler(sampler);
  const initialMotion = validateMotion(motion(0), type, node);

  animation.addSampler(sampler);
  animation.addChannel(channel);
  hasAnimation = true;

  return initialMotion;
}

// The animation's x in [0, 1] for frame i, eased for ping-pong.
function frameTime(i: number, nFrames: number) {
  const x = i / (nFrames - 1);
  return animationMode !== 'ping-pong' ? x :
                                         (1 - Math.cos(x * 2 * Math.PI)) / 2;
}

function addChannel(
    doc: Document, node: BaseGLTFNode, out: Node,
    path: 'translation'|'rotation', frames: Float32Array<ArrayBuffer>) {
  const framesAccessor =
      doc.createAccessor(node.name + ' ' + path + ' frames')
          .setBuffer(doc.getRoot().listBuffers()[0])
          .setArray(frames)
          .setType(
              path === 'rotation' ? Accessor.Type.VEC4 : Accessor.Type.VEC3);
  const sampler = doc.createAnimationSampler()
                      .setInput(timesAccessor)
                      .setOutput(framesAccessor)
                      .setInterpolation('LINEAR');
  const channel = doc.createAnimationChannel()
                      .setTargetPath(path)
                      .setTargetNode(out)
                      .setSampler(sampler);
  animation.addSampler(sampler);
  animation.addChannel(channel);
  hasAnimation = true;
}

// Rotate v by the unit quaternion q.
function rotateVec3(q: Quat, v: Vec3): Vec3 {
  const [x, y, z, w] = q;
  const tx = 2 * (y * v[2] - z * v[1]);
  const ty = 2 * (z * v[0] - x * v[2]);
  const tz = 2 * (x * v[1] - y * v[0]);
  return [
    v[0] + w * tx + y * tz - z * ty,
    v[1] + w * ty + z * tx - x * tz,
    v[2] + w * tz + x * ty - y * tx,
  ];
}

/**
 * Does this node move over time?
 * @internal
 */
export function isAnimated(node: BaseGLTFNode) {
  return typeof node.translation === 'function' ||
      typeof node.rotation === 'function' || typeof node.scale === 'function' ||
      node.transforms.some(op => typeof op.value === 'function');
}

// The node's translation and rotation at time t, with its translate() and
// rotate() calls applied after the translation and rotation properties.
// Composing translations and rotations always leaves a translation and a
// rotation, which is all glTF can store besides scale.
function composeAt(node: BaseGLTFNode, t: number): [Vec3, Quat] {
  const at = (motion: Vec3|((t: number) => Vec3)) =>
      typeof motion === 'function' ? motion(t) : motion;
  let translation: Vec3 = node.translation == null ?
      [0, 0, 0] :
      validateMotion(at(node.translation), 'translation', node);
  let rotation: Quat = node.rotation == null ?
      [0, 0, 0, 1] :
      euler2quat(validateMotion(at(node.rotation), 'rotation', node));
  for (const op of node.transforms) {
    if (op.type === 'translate') {
      const v = validateMotion(at(op.value), 'translate()', node);
      translation =
          [translation[0] + v[0], translation[1] + v[1], translation[2] + v[2]];
    } else {
      const q = euler2quat(validateMotion(at(op.value), 'rotate()', node));
      translation = rotateVec3(q, translation);
      rotation = multiplyQuat(q, rotation);
    }
  }
  return [translation, rotation];
}

/**
 * Write a node's translation and rotation, including its translate() and
 * rotate() calls, sampling every frame if any of them move.
 * Returns the values at the start of the animation.
 *
 * @internal
 */
export function addComposedMotion(
    doc: Document, node: BaseGLTFNode, out: Node): [Vec3, Quat] {
  const moves = (motion: unknown) => typeof motion === 'function';
  if (!moves(node.translation) && !moves(node.rotation) &&
      !node.transforms.some(op => moves(op.value))) {
    return composeAt(node, 0);
  }

  const nFrames = timesAccessor.getCount();
  const translations = new Float32Array(3 * nFrames);
  const rotations = new Float32Array(4 * nFrames);
  let previous: Quat|null = null;
  for (let i = 0; i < nFrames; ++i) {
    const [translation, rotation] = composeAt(node, frameTime(i, nFrames));
    // q and -q are the same rotation; keep neighbours in the same hemisphere
    // so interpolation takes the short way round.
    if (previous &&
        previous.reduce((sum, v, j) => sum + v * rotation[j], 0) < 0) {
      for (let j = 0; j < 4; ++j) rotation[j] = -rotation[j];
    }
    previous = rotation;
    translations.set(translation, 3 * i);
    rotations.set(rotation, 4 * i);
  }

  const changes = (frames: Float32Array<ArrayBuffer>, n: number) =>
      frames.some((v, j) => Math.abs(v - frames[j % n]) > 1e-7);
  if (changes(translations, 3)) {
    addChannel(doc, node, out, 'translation', translations);
  }
  if (changes(rotations, 4)) {
    addChannel(doc, node, out, 'rotation', rotations);
  }
  return composeAt(node, 0);
}

/**
 *
 * @internal
 */
export function setMorph(doc: Document, node: Node, morph?: Morph) {
  if (morph) {
    const channel = doc.createAnimationChannel()
                        .setTargetPath('weights')
                        .setTargetNode(node)
                        .setSampler(weightsSampler);
    animation.addChannel(channel);
    hasAnimation = true;
  }
}

/**
 * The morph of a node: its own `morphStart` and `morphEnd`, or else those set
 * on its manifold with the deprecated `setMorphStart()` and `setMorphEnd()`.
 *
 * @internal
 */
export function getMorph(nodeDef: GLTFNode): Morph|undefined {
  const old =
      nodeDef.manifold ? manifold2morph.get(nodeDef.manifold) : undefined;
  const start = nodeDef.morphStart ?? old?.start;
  const end = nodeDef.morphEnd ?? old?.end;
  return start || end ? {start, end} : undefined;
}

/**
 *
 * @internal
 */
export function morphStart(manifoldMesh: Mesh, morph?: Morph): number[] {
  const inputPositions: number[] = [];
  if (morph == null) {
    return inputPositions;
  }

  for (let i = 0; i < manifoldMesh.numVert; ++i) {
    for (let j = 0; j < 3; ++j)
      inputPositions[i * 3 + j] =
          manifoldMesh.vertProperties[i * manifoldMesh.numProp + j];
  }
  if (morph.start) {
    for (let i = 0; i < manifoldMesh.numVert; ++i) {
      const vertProp = manifoldMesh.vertProperties;
      const offset = i * manifoldMesh.numProp;
      const pos = inputPositions.slice(3 * i, 3 * (i + 1)) as Vec3;
      morph.start(pos);
      for (let j = 0; j < 3; ++j) vertProp[offset + j] = pos[j];
    }
  }
  return inputPositions;
}

function getVec3(array: ArrayLike<number>, vert: number) {
  const offset = 3 * vert;
  return [array[offset], array[offset + 1], array[offset + 2]] as Vec3;
}

/**
 * A vertex is split wherever a property changes, such as the color. Map its
 * copies with the same normal to one of them, so the surface stays smooth.
 */
function sharedNormals(mesh: Mesh, normals: ArrayLike<number>) {
  const shared = Uint32Array.from({length: mesh.numVert}, (_, i) => i);
  const normal2vert = new Map<string, number>();
  mesh.mergeFromVert.forEach((from, i) => {
    const to = mesh.mergeToVert[i];
    for (const vert of [to, from]) {
      // Transforms can change the last digits.
      const normal = getVec3(normals, vert).map(x => Math.round(1000 * x));
      const key = [to, ...normal].join();
      shared[vert] = normal2vert.get(key) ?? vert;
      normal2vert.set(key, shared[vert]);
    }
  });
  return shared;
}

/**
 * The angle-weighted normals of calculateNormals(), for any positions. Where
 * the triangles have collapsed, the fallback stays.
 */
function surfaceNormals(
    triVerts: Uint32Array, shared: Uint32Array, positions: ArrayLike<number>,
    fallback: ArrayLike<number>) {
  const sums = new Float64Array(positions.length);
  for (let tri = 0; tri < triVerts.length; tri += 3) {
    const a = getVec3(positions, triVerts[tri]);
    const b = getVec3(positions, triVerts[tri + 1]);
    const c = getVec3(positions, triVerts[tri + 2]);
    const edges = [subtract(b, a), subtract(c, b), subtract(a, c)];
    const normal = cross(edges[0], edges[1]);
    const length = Math.sqrt(dot(normal, normal));
    if (length === 0) continue;
    for (let i = 0; i < 3; ++i) {
      const angle = Math.atan2(length, -dot(edges[i], edges[(i + 2) % 3]));
      const offset = 3 * shared[triVerts[tri + i]];
      for (let j = 0; j < 3; ++j) {
        sums[offset + j] += angle * normal[j] / length;
      }
    }
  }

  const normals = new Float32Array(fallback);
  shared.forEach((from, vert) => {
    const sum = getVec3(sums, from);
    if (dot(sum, sum) > 0) normals.set(normalize(sum), 3 * vert);
  });
  return normals;
}

/**
 *
 * @internal
 */
export function morphEnd(
    doc: Document, manifoldMesh: Mesh, mesh: GLTFMesh, inputPositions: number[],
    morph?: Morph) {
  if (morph == null) {
    return;
  }

  mesh.setWeights([0]);

  const restPositions = inputPositions.slice();
  if (morph.end) {
    for (let i = 0; i < manifoldMesh.numVert; ++i) {
      const pos = inputPositions.slice(3 * i, 3 * (i + 1)) as Vec3;
      morph.end(pos);
      inputPositions.splice(3 * i, 3, ...pos);
    }
  }

  // Runs select triangle indices, not ranges of vertices. Primitives sharing
  // the full position accessor can also share their morph deltas.
  const position2morph = new Map<Accessor, Accessor>();
  mesh.listPrimitives().forEach(primitive => {
    const position = primitive.getAttribute('POSITION')!;
    let morphAccessor = position2morph.get(position);
    if (!morphAccessor) {
      const startPosition = position.getArray()!;
      const array = new Float32Array(startPosition.length);

      for (let j = 0; j < array.length; ++j) {
        array[j] = inputPositions[j] - startPosition[j];
      }

      morphAccessor = doc.createAccessor(mesh.getName() + ' morph target')
                          .setBuffer(doc.getRoot().listBuffers()[0])
                          .setArray(array)
                          .setType(Accessor.Type.VEC3);
      position2morph.set(position, morphAccessor);
    }
    const morphTarget =
        doc.createPrimitiveTarget().setAttribute('POSITION', morphAccessor);
    primitive.addTarget(morphTarget);
  });

  // The normals have to follow the surface, or the shading stays behind. All
  // primitives that have them share one accessor.
  const smooth = mesh.listPrimitives().filter(p => p.getAttribute('NORMAL'));
  if (smooth.length === 0) {
    return;
  }
  const accessor = smooth[0].getAttribute('NORMAL')!;
  const normals = accessor.getArray()!;
  const startPositions = smooth[0].getAttribute('POSITION')!.getArray()!;
  const {triVerts} = manifoldMesh;
  const shared = sharedNormals(manifoldMesh, normals);
  const rest = surfaceNormals(triVerts, shared, restPositions, normals);
  const start = morph.start ?
      surfaceNormals(triVerts, shared, startPositions, rest) :
      rest;
  const end =
      morph.end ? surfaceNormals(triVerts, shared, inputPositions, rest) : rest;

  // Only add what the surface turns, so where nothing moves nothing changes.
  const startNormals = new Float32Array(normals);
  for (let i = 0; i < manifoldMesh.numVert; ++i) {
    const turn = subtract(getVec3(rest, i), getVec3(start, i));
    startNormals.set(normalize(subtract(getVec3(normals, i), turn)), 3 * i);
  }
  accessor.setArray(startNormals);
  const morphNormals = doc.createAccessor(mesh.getName() + ' morph normals')
                           .setBuffer(doc.getRoot().listBuffers()[0])
                           .setArray(end.map((x, i) => x - start[i]))
                           .setType(Accessor.Type.VEC3);
  for (const primitive of smooth) {
    primitive.listTargets()[0].setAttribute('NORMAL', morphNormals);
  }
}

/**
 * Apply a morphing animation to the input manifold. Specify the start
 * function which will be applied to the vertex positions of the first frame and
 * linearly interpolated across the length of the overall animation. This
 * animation will only be shown if this manifold is used directly on a GLTFNode.
 *
 * @deprecated Set `morphStart` on the GLTFNode instead, which also works
 * after `setMaterial()` or a transform, and can differ between nodes.
 *
 * @param manifold The object to add morphing animation to.
 * @param func A warping function to apply to the first animation frame.
 */
export function setMorphStart(
    manifold: Manifold, func: (v: Vec3) => void): void {
  const morph = manifold2morph.get(manifold);
  if (morph != null) {
    morph.start = func;
  } else {
    manifold2morph.set(manifold, {start: func});
  }
}

/**
 * Apply a morphing animation to the input manifold. Specify the end
 * function which will be applied to the vertex positions of the last frame and
 * linearly interpolated across the length of the overall animation. This
 * animation will only be shown if this manifold is used directly on a GLTFNode.
 *
 * @deprecated Set `morphEnd` on the GLTFNode instead, which also works
 * after `setMaterial()` or a transform, and can differ between nodes.
 *
 * @param manifold The object to add morphing animation to.
 * @param func A warping function to apply to the last animation frame.
 */
export function setMorphEnd(manifold: Manifold, func: (v: Vec3) => void): void {
  const morph = manifold2morph.get(manifold);
  if (morph != null) {
    morph.end = func;
  } else {
    manifold2morph.set(manifold, {end: func});
  }
}

/**
 *
 * @internal
 */
export function addAnimationToDoc(doc: Document) {
  const buffer = doc.getRoot().listBuffers()[0];
  animation = doc.createAnimation('');
  hasAnimation = false;
  const nFrames = Math.max(2, Math.round(animationDuration * animationFPS) + 1);
  const times = new Float32Array(nFrames);
  const weights = new Float32Array(nFrames);
  for (let i = 0; i < nFrames; ++i) {
    const x = i / (nFrames - 1);
    times[i] = x * animationDuration;
    weights[i] =
        animationMode !== 'ping-pong' ? x : (1 - Math.cos(x * 2 * Math.PI)) / 2;
  }
  timesAccessor = doc.createAccessor('animation times')
                      .setBuffer(buffer)
                      .setArray(times)
                      .setType(Accessor.Type.SCALAR);
  weightsAccessor = doc.createAccessor('animation weights')
                        .setBuffer(buffer)
                        .setArray(weights)
                        .setType(Accessor.Type.SCALAR);
  weightsSampler = doc.createAnimationSampler()
                       .setInput(timesAccessor)
                       .setOutput(weightsAccessor)
                       .setInterpolation('LINEAR');
  animation.addSampler(weightsSampler);
}

/**
 *
 * @internal
 */
export function cleanupAnimationInDoc() {
  if (!hasAnimation) {
    timesAccessor.dispose();
    weightsAccessor.dispose();
    weightsSampler.dispose();
    animation.dispose();
  }
}
