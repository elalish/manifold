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

import {BaseGLTFNode} from './gltf-node.ts';
import {euler2quat} from './math.ts';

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
    value: unknown, type: 'translation'|'rotation'|'scale',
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

/**
 *
 * @internal
 */
export function setMorph(doc: Document, node: Node, manifold: Manifold) {
  if (manifold2morph.has(manifold)) {
    const channel = doc.createAnimationChannel()
                        .setTargetPath('weights')
                        .setTargetNode(node)
                        .setSampler(weightsSampler);
    animation.addChannel(channel);
    hasAnimation = true;
  }
}

/**
 *
 * @internal
 */
export const getMorph = (manifold: Manifold) => manifold2morph.get(manifold)

/**
 *
 * @internal
 */
export function morphStart(manifoldMesh: Mesh, morph?: Morph):
    number[] {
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
}

/**
 * Apply a morphing animation to the input manifold. Specify the start
 * function which will be applied to the vertex positions of the first frame and
 * linearly interpolated across the length of the overall animation. This
 * animation will only be shown if this manifold is used directly on a GLTFNode.
 *
 * @param manifold The object to add morphing animation to.
 * @param func A warping function to apply to the first animation frame.
 */
export function setMorphStart(manifold: Manifold, func: (v: Vec3) => void):
    void {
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
 * @param manifold The object to add morphing animation to.
 * @param func A warping function to apply to the last animation frame.
 */
export function setMorphEnd(manifold: Manifold, func: (v: Vec3) => void):
    void {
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
