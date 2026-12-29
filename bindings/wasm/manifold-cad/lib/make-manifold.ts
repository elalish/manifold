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

import type {Document, Mesh as GLTFMesh, Node} from '@gltf-transform/core';
import type Module from 'manifold-3d';

import {disposeMesh, type Properties, readMesh, writeMesh} from './gltf-io.ts';

/**
 * Convert referenced meshes to manifold meshes, preserving shared instances.
 * Meshes that cannot be made manifold are removed from their nodes.
 */
export function makeManifoldMeshes(
    doc: Document, wasm: Awaited<ReturnType<typeof Module>>):
    {allManifold: boolean, anyManifold: boolean} {
  const {Manifold, Mesh} = wasm;
  let allManifold = true;
  let anyManifold = false;
  // Capture all references before disposing any mesh, since disposeMesh()
  // detaches the mesh from every node that references it.
  const meshNodes = new Map<GLTFMesh, Node[]>();
  for (const node of doc.getRoot().listNodes()) {
    const mesh = node.getMesh();
    if (!mesh) continue;
    const nodes = meshNodes.get(mesh);
    if (nodes) {
      nodes.push(node);
    } else {
      meshNodes.set(mesh, [node]);
    }
  }

  for (const [mesh, nodes] of meshNodes) {
    const tmp = readMesh(mesh);
    if (!tmp) continue;

    const id2properties = new Map<number, Properties>();
    const numID = tmp.runProperties.length;
    const firstID = Manifold.reserveIDs(numID);
    tmp.mesh.runOriginalID = new Uint32Array(numID);
    for (let i = 0; i < numID; ++i) {
      tmp.mesh.runOriginalID[i] = firstID + i;
      id2properties.set(firstID + i, tmp.runProperties[i]);
    }
    disposeMesh(mesh);
    // Make the mesh manifold if it's close.
    const manifoldMesh = new Mesh(tmp.mesh).merge();

    try {
      const manifold = new Manifold(manifoldMesh);
      try {
        const replacement = writeMesh(doc, manifold.getMesh(), id2properties);
        for (const node of nodes) node.setMesh(replacement);
        anyManifold = true;
      } finally {
        manifold.delete();
      }
    } catch (e) {
      console.log(mesh.getName(), e);
      allManifold = false;
    }
  }
  return {allManifold, anyManifold};
}
