// Copyright 2023-2025 The Manifold Authors.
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
 * Serialize in memory glTF-transform documents to 3MF.
 * @packageDocumentation
 * @group ManifoldCAD
 * @category Input/Output
 * @groupDescription Export
 * These properties implement the {@link lib/export-model!Exporter | Exporter}
 * interface. Through this interface, manifoldCAD can determine when to use this
 * module to export a model.
 */

import * as GLTFTransform from '@gltf-transform/core';
import {fileForContentTypes, FileForRelThumbnail, to3dmodel} from '@jscadui/3mf-export';
import type {Zippable} from 'fflate';
import {strToU8, zipSync} from 'fflate';
import type {Mat4} from 'manifold-3d/manifold-global-types.d.ts';

import type {ExportOptions} from './export-model.ts';
import {debugMeshes} from './gltf-io.ts';
import {ManifoldPrimitive} from './manifold-gltf.ts';

const supportedFormat = {
  extension: '3mf',
  mimetype: 'model/3mf'
};

/**
 * @group Export
 */
export const exportFormats = [supportedFormat];

interface Mesh3MF {
  id: string;
  vertices: Float32Array;
  indices: Uint32Array;
  name?: string;
}

/**
 * @hidden
 * Exported for unit tests.
 */
export interface Child3MF {
  objectID: string;
  transform?: Mat4|Array<string>;
}

/**
 * @hidden
 * Exported for unit tests.
 */
export interface Component3MF {
  id: string;
  children: Array<Child3MF>;
  name?: string;
  transform?: Mat4|Array<string>;
}

export interface Header {
  unit?: 'micron'|'millimeter'|'centimeter'|'inch'|'foot'|'meter';
  title?: string;
  author?: string;
  description?: string;
  application?: string;
  creationDate?: string;
  license?: string;
  modificationDate?: string;
}

interface To3MF {
  meshes: Array<Mesh3MF>;
  components: Array<Component3MF>;
  items: Array<Child3MF>;
  precision: number;
  header: Header;
}

const defaultHeader: Header = {
  unit: 'millimeter',
  title: 'ManifoldCAD.org model',
  description: 'ManifoldCAD.org model',
  application: 'ManifoldCAD.org',
}

export interface Export3MFOptions extends ExportOptions {
  mimetype?: string;
  header?: Header;
}

/**
 * Sort 3MF components topologically.
 *
 * Some 3MF parsers (like PrusaSlicer and descendants) expect child nodes to be
 * defined before their parents.  This function sorts the component list
 * accordingly.
 *
 * This is a version of Kahn's algorithm -- a stripped down breadth first
 * search.  It finds root nodes, adds them to the result, then removes them from
 * the graph.  It moves on to their children, which are now root nodes
 * themselves.
 *
 * Rinse, lather, repeat, and the final result is a list of nodes ordered by
 * generation.  Order within a generation is not guaranteed, and is not required
 * in this particular case.
 *
 * @hidden
 * Exported for unit tests.
 */
export const toposort = (unsorted: Component3MF[]): Component3MF[] => {
  const byID = new Map(unsorted.map(component => [component.id, component]));
  const children = new Map<Component3MF, Set<Component3MF>>();
  const incoming = new Map(unsorted.map(component => [component, 0]));
  for (const parent of unsorted) {
    const dependencies = new Set<Component3MF>();
    for (const {objectID} of parent.children) {
      const child = byID.get(objectID);
      if (child) dependencies.add(child);
    }
    children.set(parent, dependencies);
    for (const child of dependencies)
      incoming.set(child, incoming.get(child)! + 1);
  }

  const roots = unsorted.filter(component => incoming.get(component) === 0);
  const sorted: Component3MF[] = [];
  for (let next = 0; next < roots.length; ++next) {
    const parent = roots[next];
    sorted.push(parent);
    for (const child of children.get(parent)!) {
      const count = incoming.get(child)! - 1;
      incoming.set(child, count);
      if (count === 0) roots.push(child);
    }
  }
  if (sorted.length !== unsorted.length)
    throw new Error('3MF component graph contains a cycle');
  sorted.reverse();
  return sorted;
};

/**
 * Merge the triangle primitives of a plain glTF mesh (one without the
 * EXT_mesh_manifold extension, such as an imported model) into a single list
 * of vertices and triangles.  Points, lines and flat meshes are left out.
 */
const plainMeshTriangles = (mesh: GLTFTransform.Mesh) => {
  const {TRIANGLES, TRIANGLE_STRIP, TRIANGLE_FAN} =
      GLTFTransform.Primitive.Mode;
  const vertices: number[] = [];
  const indices: number[] = [];
  // glTF splits vertices at hard edges, UV seams and between primitives.
  // Vertices at the same position are merged so the 3MF mesh is closed.
  const vertexByPosition = new Map<string, number>();
  for (const primitive of mesh.listPrimitives()) {
    const mode = primitive.getMode();
    const position = primitive.getAttribute('POSITION');
    if (!position) continue;
    const count = position.getCount();
    const tris = primitive.getIndices()?.getArray() ??
        Array.from({length: count}, (_, i) => i);
    const welded = new Map<number, number>();
    const element: number[] = [];
    const weld = (i: number) => {
      let vert = welded.get(i);
      if (vert === undefined) {
        const [x, y, z] = position.getElement(i, element);
        const key = `${x},${y},${z}`;
        vert = vertexByPosition.get(key);
        if (vert === undefined) {
          vert = vertices.length / 3;
          vertexByPosition.set(key, vert);
          vertices.push(x, y, z);
        }
        welded.set(i, vert);
      }
      return vert;
    };
    const add = (a: number, b: number, c: number) => {
      const [i, j, k] = [weld(a), weld(b), weld(c)];
      if (i !== j && j !== k && k !== i) indices.push(i, j, k);
    };
    if (mode === TRIANGLES) {
      for (let i = 0; i + 2 < tris.length; i += 3)
        add(tris[i], tris[i + 1], tris[i + 2]);
    } else if (mode === TRIANGLE_STRIP) {
      for (let i = 0; i + 2 < tris.length; ++i)
        i % 2 ? add(tris[i + 1], tris[i], tris[i + 2]) :
                add(tris[i], tris[i + 1], tris[i + 2]);
    } else if (mode === TRIANGLE_FAN) {
      for (let i = 1; i + 1 < tris.length; ++i)
        add(tris[0], tris[i], tris[i + 1]);
    }
  }
  if (!indices.length) return null;
  // A flat mesh, like a CrossSection, has nothing to print.
  for (let axis = 0; axis < 3; ++axis) {
    let min = Infinity, max = -Infinity;
    for (let i = axis; i < vertices.length; i += 3) {
      min = Math.min(min, vertices[i]);
      max = Math.max(max, vertices[i]);
    }
    if (min === max) return null;
  }
  return {
    vertices: new Float32Array(vertices),
    indices: new Uint32Array(indices)
  };
};

/**
 * Remove objects that would end up with neither a mesh nor components, such
 * as nodes whose mesh has no triangles.  3MF doesn't allow empty objects, and
 * some readers reject the whole file because of one.
 */
const removeEmptyComponents = (to3mf: To3MF, components: Component3MF[]) => {
  const meshIDs = new Set(to3mf.meshes.map(mesh => mesh.id));
  let kept = components;
  while (true) {
    const keptIDs = new Set(kept.map(comp => comp.id));
    const valid = (child: Child3MF) =>
        meshIDs.has(child.objectID) || keptIDs.has(child.objectID);
    for (const comp of kept) comp.children = comp.children.filter(valid);
    to3mf.items = to3mf.items.filter(valid);
    const next = kept.filter(comp => comp.children.length);
    if (next.length === kept.length) return kept;
    kept = next;
  }
};

/**
 * Convert a GLTF-Transform document to a 3MF model.
 *
 * 3MF files are more sophisticated than STL files; they can encode meshes,
 * components and build items.
 *
 * 3MF components are like a scene graph.  Each component can have multiple
 * children, and does have its own transformation matrix.
 * This is flexible enough to allow putting several parts in the same file
 * (multiple components, each with a mesh) as well as multi-material files (a
 * tree containing multiple meshes, each for a particular material).
 *
 * Finally, build items define what the slicer software actually sees.
 * ManifoldCAD doesn't have an equivalent comprehension.  We assume that top
 * level objects -- nodes with no parents -- are build objects.
 *
 * @param doc The GLTF document to convert.
 * @returns A blob containing the converted model.
 * @group Export
 */
export async function toArrayBuffer(
    doc: GLTFTransform.Document,
    options?: Export3MFOptions): Promise<ArrayBuffer> {
  const to3mf = {
    meshes: [],
    components: [],
    items: [],
    precision: 7,
    header: {...defaultHeader, ...(options?.header ?? {})}
  } as To3MF;

  // GLTF references by array index.
  // 3MF references by ID.
  let nextGlobalID = 1;
  const object2globalID =
      new Map<GLTFTransform.Node|GLTFTransform.Mesh, string>();
  const getObjectID = (obj: GLTFTransform.Node|GLTFTransform.Mesh) =>
      `${object2globalID.get(obj)}`;
  const getMeshID = (mesh: GLTFTransform.Mesh) => {
    // If a mesh has been cloned with a different material, find
    // the original mesh.  This isn't a general GLTF feature; this is set
    // by the ManifoldCAD GLTF exporter.
    const {clonedFrom} = mesh.getExtras();
    if (clonedFrom) {
      return object2globalID.get(clonedFrom as GLTFTransform.Mesh)
    }
    return object2globalID.get(mesh);
  };
  const setObjectID =
      (obj: GLTFTransform.Node|GLTFTransform.Mesh) => {
        const objectID = `${nextGlobalID++}`;
        object2globalID.set(obj, objectID);
        return objectID
      }

  // Get meshes in place first.
  for (const mesh of doc.getRoot().listMeshes()) {
    if (debugMeshes.has(mesh)) continue;

    const manifoldPrimitive =
        mesh.getExtension('EXT_mesh_manifold') as ManifoldPrimitive;
    if (manifoldPrimitive) {
      // This mesh has a list of triangle vertices already.
      const indices = manifoldPrimitive.getIndices();
      const positionAccessor =
          mesh.listPrimitives()[0].getAttribute('POSITION')!;

      const objectID = setObjectID(mesh)
      to3mf.meshes.push({
        vertices: positionAccessor.getArray()! as Float32Array,
        indices: indices.getArray()! as Uint32Array,
        id: objectID
      });
    }

    const {clonedFrom} = mesh.getExtras();
    if (!manifoldPrimitive && clonedFrom) {
      // GLTF Mesh, instance of another mesh.
      // getMeshID will find this when adding it to components.
      continue;
    }
    if (!manifoldPrimitive && !clonedFrom) {
      // GLTF Mesh without a manifold primitive, such as an imported model.
      const triangles = plainMeshTriangles(mesh);
      if (triangles) {
        to3mf.meshes.push({...triangles, id: setObjectID(mesh)});
      }
    }
  }

  // Create our components...
  const components: Component3MF[] = [];
  for (const node of doc.getRoot().listNodes()) {
    const meshID = node.getMesh() && getMeshID(node.getMesh()!);
    components.push({
      id: setObjectID(node),
      name: node.getName(),
      children: meshID ? [{objectID: meshID}] : [],
      transform: node.getMatrix().map(n => n.toFixed(to3mf.precision))
    });
  }

  // ...work out our component hierarchy...
  for (const node of doc.getRoot().listNodes()) {
    const objectID = getObjectID(node)
    if (!objectID) {
      console.log(`Could not find object ID for ${node.getName()}`)
      continue;
    }
    const child = {
      objectID,
      // Most 3MF parsers will not accept a number in scientific notation.
      // Transforms are serialized to a string, containing 12 numbers
      // separated by spaces.  If we force a number to a string here,
      // 3mf-export passes it through.
      transform: node.getMatrix().map(n => n.toFixed(to3mf?.precision ?? 7))
    };
    const parent = node.getParentNode();

    if (parent) {
      // This is a child node, add it to its parent.
      const parentID = getObjectID(parent);
      const parent3mf = components.find((comp) => comp.id == parentID)!;
      parent3mf.children.push(child);
    } else {
      // This is a root node.
      // Add it to the build list.
      to3mf.items.push({objectID})
    }
  }

  // ...drop anything left empty...
  const nonEmpty = removeEmptyComponents(to3mf, components);

  // ...and sort it so that parents always follow children.
  to3mf.components = toposort(nonEmpty);

  const fileForRelThumbnail = new FileForRelThumbnail();
  fileForRelThumbnail.add3dModel('3D/3dmodel.model')

  const model = to3dmodel(to3mf as any);
  const files: Zippable = {};
  files['3D/3dmodel.model'] = strToU8(model);
  files[fileForContentTypes.name] = strToU8(fileForContentTypes.content);
  files[fileForRelThumbnail.name] = strToU8(fileForRelThumbnail.content);
  const zipFile = zipSync(files);
  return zipFile.buffer as ArrayBuffer;
};