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

/**
 * Import 3MF models into manifoldCAD.
 *
 * @packageDocumentation
 * @group ManifoldCAD
 * @category Input/Output
 */

import * as GLTFTransform from '@gltf-transform/core';
import {transformMesh} from '@gltf-transform/functions';
import {XMLParser} from 'fast-xml-parser';
import {unzipSync} from 'fflate';

import {euler2quat} from './math.ts';

const modelRelationship =
    'http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel';
const productionNS =
    'http://schemas.microsoft.com/3dmanufacturing/production/2015/06';

interface Relationship {
  Type?: string;
  Target?: string;
  TargetMode?: string;
}

function modelRelationships(data?: Uint8Array): Relationship[] {
  if (!data) return [];
  const parser = new XMLParser(
      {ignoreAttributes: false, attributeNamePrefix: '', removeNSPrefix: true});
  return asArray<Relationship>(parser.parse(new TextDecoder().decode(data))
                                   .Relationships?.Relationship)
      .filter(rel => rel.Type === modelRelationship);
}

export const importFormats = [{extension: '3mf', mimetype: 'model/3mf'}];

/**
 * Parse a 3MF ArrayBuffer into a gltf-transform Document.
 *
 * Note: 3MF files store geometry in millimetres with +Z up, while glTF uses
 * metres with +Y up. This importer normalizes geometry to glTF conventions so
 * the shared import pipeline can apply `importTransform()` consistently across
 * all formats.
 */
export async function fromArrayBuffer(buffer: ArrayBuffer):
    Promise<GLTFTransform.Document> {
  const files = unzipSync(new Uint8Array(buffer));
  let modelPath = '3D/3dmodel.model';
  // Package references name ZIP members, never files or network resources.
  const base = new URL('https://3mf.invalid/');
  const member = (name: string, relativeTo = base) => {
    const target = new URL(name, relativeTo);
    if (target.origin !== base.origin)
      throw new Error('External 3MF model relationships are not supported');
    const key = target.pathname.slice(1);
    return files[key] ? key : decodeURIComponent(key);
  };
  const start = modelRelationships(files['_rels/.rels'])[0];
  if (start) {
    if (!start.Target)
      throw new Error('Invalid 3MF file: StartPart has no target');
    if (start.TargetMode === 'External')
      throw new Error('External 3MF model relationships are not supported');
    modelPath = member(start.Target);
  }
  const readModelPart = (path: string) => {
    if (!files[path]) throw new Error(`Invalid 3MF file: missing ${path}`);
    return parseModelXML(new TextDecoder().decode(files[path]));
  };
  let linked: Set<string>|undefined;
  const resolvePart = (path: string) => {
    if (!path.startsWith('/') || path.startsWith('//'))
      throw new Error('Expected an absolute 3MF package part name');
    if (!linked) {
      const slash = modelPath.lastIndexOf('/') + 1;
      const rels = modelPath.slice(0, slash) + '_rels/' +
          modelPath.slice(slash) + '.rels';
      linked = new Set(
          modelRelationships(files[rels])
              .filter(rel => rel.Target && rel.TargetMode !== 'External')
              .map(rel => member(rel.Target!, new URL(modelPath, base))));
    }
    const target = member(path);
    if (!linked.has(target))
      throw new Error(`No 3MF model relationship for ${path}`);
    return target;
  };
  return makeDocument(modelPath, readModelPart, resolvePart);
}

interface ObjectRef3MF {
  part: string;
  objectID: string;
  transform: number[];
}

interface Vertex3MF {
  x?: number|string;
  y?: number|string;
  z?: number|string;
}

interface Triangle3MF {
  v1?: number|string;
  v2?: number|string;
  v3?: number|string;
  pid?: number|string;
  p1?: number|string;
}

interface Color3MF {
  displaycolor?: string;
  color?: string;
  name?: string;
}

interface ColorGroup3MF {
  id?: number|string;
  base?: Color3MF|Array<Color3MF>;
  color?: Color3MF|Array<Color3MF>;
}

interface Mesh3MF {
  vertices?: {vertex?: Vertex3MF|Array<Vertex3MF>;};
  triangles?: {triangle?: Triangle3MF|Array<Triangle3MF>;};
}

interface ComponentRef3MF {
  objectid?: number|string;
  transform?: string;
}

interface ObjectNode3MF {
  id?: number|string;
  name?: string;
  pid?: number|string;
  pindex?: number|string;
  mesh?: Mesh3MF;
  components?: {component?: ComponentRef3MF|Array<ComponentRef3MF>;};
}

interface Model3MF {
  unit?: string;
  resources?: {
    object?: ObjectNode3MF|Array<ObjectNode3MF>;
    basematerials?: ColorGroup3MF | Array<ColorGroup3MF>;
    colorgroup?: ColorGroup3MF | Array<ColorGroup3MF>;
  };
  build?: {item?: ComponentRef3MF|Array<ComponentRef3MF>;};
}

interface Object3MF {
  mesh: GLTFTransform.Mesh|null;
  children: Array<ObjectRef3MF>;
  name?: string;
}

const identityMatrix = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];

function asArray<T>(value?: T|Array<T>): Array<T> {
  if (value == null) return [];
  return Array.isArray(value) ? value : [value];
}

function toFiniteNumber(value: unknown): number|null {
  if (value == null || (typeof value === 'string' && value.trim() === '')) {
    return null;
  }
  const n = Number(value);
  return Number.isFinite(n) ? n : null;
}

function isVertexIndex(
    index: number|null, vertexCount: number): index is number {
  return index != null && Number.isInteger(index) && index >= 0 &&
      index < vertexCount;
}

function parseUnitMeters(unit?: string): number {
  switch ((unit ?? 'millimeter').toLowerCase()) {
    case 'micron':
      return 1e-6;
    case 'millimeter':
      return 1e-3;
    case 'centimeter':
      return 1e-2;
    case 'inch':
      return 0.0254;
    case 'foot':
      return 0.3048;
    case 'meter':
      return 1.0;
    default:
      return 1e-3;
  }
}

function parseTransform(value?: string): number[] {
  if (!value) return [...identityMatrix];
  const nums = value.trim().split(/\s+/).map(Number);
  if (nums.length !== 12 || nums.some((n) => !Number.isFinite(n))) {
    return [...identityMatrix];
  }

  // 3MF transform attribute stores affine matrix values as:
  // m00 m01 m02 m10 m11 m12 m20 m21 m22 m30 m31 m32.
  const m = [...identityMatrix];
  m[0] = nums[0];
  m[1] = nums[1];
  m[2] = nums[2];
  m[4] = nums[3];
  m[5] = nums[4];
  m[6] = nums[5];
  m[8] = nums[6];
  m[9] = nums[7];
  m[10] = nums[8];
  m[12] = nums[9];
  m[13] = nums[10];
  m[14] = nums[11];
  return m;
}

const toLinear = (srgb: number) =>
    srgb <= 0.04045 ? srgb / 12.92 : Math.pow((srgb + 0.055) / 1.055, 2.4);

/**
 * Parse a 3MF color, `#RRGGBB` or `#RRGGBBAA` in sRGB, into a linear glTF
 * base color factor.
 */
function parseColor(value?: string): [number, number, number, number]|null {
  const match = /^#([0-9a-f]{6})([0-9a-f]{2})?$/i.exec(value?.trim() ?? '');
  if (!match) return null;
  const channel = (i: number) =>
      parseInt(match[1].slice(2 * i, 2 * i + 2), 16) / 255;
  const alpha = match[2] ? parseInt(match[2], 16) / 255 : 1;
  return [
    toLinear(channel(0)), toLinear(channel(1)), toLinear(channel(2)), alpha
  ];
}

/**
 * Colors by property group ID, from core `<basematerials>` and the
 * materials extension's `<colorgroup>`.
 */
function parseColorGroups(model: Model3MF) {
  const groups = new Map<string, Array<Color3MF>>();
  for (const group of asArray(model.resources?.basematerials)) {
    if (group.id != null) groups.set(group.id.toString(), asArray(group.base));
  }
  for (const group of asArray(model.resources?.colorgroup)) {
    if (group.id != null) groups.set(group.id.toString(), asArray(group.color));
  }
  return groups;
}

/**
 * Find or make the glTF material for a triangle's color.  Triangles with no
 * color, or one that can't be read, use the default material.
 */
type MaterialFor = (pid?: number|string, index?: number|string) =>
    GLTFTransform.Material;

function makeMaterialFor(
    doc: GLTFTransform.Document, groups: Map<string, Array<Color3MF>>,
    defaultMaterial: GLTFTransform.Material): MaterialFor {
  const materials = new Map<string, GLTFTransform.Material>();
  return (pid, index) => {
    const entry = pid != null && index != null ?
        groups.get(pid.toString())?.[Number(index)] :
        undefined;
    const value = entry?.displaycolor ?? entry?.color;
    const color = parseColor(value);
    if (!color) return defaultMaterial;
    const key = `${value!.toUpperCase()} ${entry!.name ?? ''}`;
    if (!materials.has(key)) {
      const material =
          doc.createMaterial(entry!.name ?? '').setBaseColorFactor(color);
      if (color[3] < 1) material.setAlphaMode('BLEND');
      materials.set(key, material);
    }
    return materials.get(key)!;
  };
}

function parseMesh(
    object: ObjectNode3MF, doc: GLTFTransform.Document,
    buf: GLTFTransform.Buffer, materialFor: MaterialFor): GLTFTransform.Mesh|
    null {
  const {mesh} = object;
  if (!mesh) return null;

  // --- vertices ---
  const positions: number[] = [];
  for (const [index, vertex] of asArray(mesh.vertices?.vertex).entries()) {
    const x = toFiniteNumber(vertex.x);
    const y = toFiniteNumber(vertex.y);
    const z = toFiniteNumber(vertex.z);
    if (x == null || y == null || z == null) {
      throw new Error(
          `Invalid 3MF mesh: vertex ${index} has invalid coordinates`);
    }

    positions.push(x, y, z);
  }
  if (!positions.length) return null;

  // --- triangles, grouped by material ---
  const byMaterial = new Map<GLTFTransform.Material, number[]>();
  const vertexCount = positions.length / 3;
  for (const [triangleIndex, tri] of asArray(mesh.triangles?.triangle)
           .entries()) {
    const v1 = toFiniteNumber(tri.v1);
    const v2 = toFiniteNumber(tri.v2);
    const v3 = toFiniteNumber(tri.v3);
    if (!isVertexIndex(v1, vertexCount) || !isVertexIndex(v2, vertexCount) ||
        !isVertexIndex(v3, vertexCount)) {
      throw new Error(`Invalid 3MF mesh: triangle ${
          triangleIndex} has an invalid vertex index`);
    }
    // A triangle's own color, or its object's.
    const material = tri.p1 != null ?
        materialFor(tri.pid ?? object.pid, tri.p1) :
        materialFor(object.pid, object.pindex);
    if (!byMaterial.has(material)) byMaterial.set(material, []);
    byMaterial.get(material)!.push(v1, v2, v3);
  }
  if (!byMaterial.size) return null;

  const posAcc = doc.createAccessor()
                     .setBuffer(buf)
                     .setType(GLTFTransform.Accessor.Type.VEC3)
                     .setArray(new Float32Array(positions));
  const gltfMesh = doc.createMesh();
  for (const [material, indices] of byMaterial) {
    const indAcc = doc.createAccessor()
                       .setBuffer(buf)
                       .setType(GLTFTransform.Accessor.Type.SCALAR)
                       .setArray(new Uint32Array(indices));
    gltfMesh.addPrimitive(doc.createPrimitive()
                              .setAttribute('POSITION', posAcc)
                              .setIndices(indAcc)
                              .setMaterial(material));
  }
  return gltfMesh;
}

// A production-extension attribute is identified by its namespace, not by
// spelling its prefix "p". An unrelated extension's path must not redirect a
// core reference. Only the short ancestor chain for each reference is visited.
function productionPath(ref: ComponentRef3MF, ancestors: object[]): string|
    undefined {
  for (const [name, value] of Object.entries(ref)) {
    if (!name.endsWith(':path')) continue;
    const decl = 'xmlns:' + name.slice(0, -5);
    const scope = [ref, ...ancestors].find(el => Object.hasOwn(el, decl));
    if (scope && Reflect.get(scope, decl) === productionNS) return value;
  }
  return undefined;
}

function parseRefs(
    refs: ComponentRef3MF|ComponentRef3MF[]|undefined, ancestors: object[],
    part: string, root: string,
    resolvePart: (path: string) => string): ObjectRef3MF[] {
  const result: ObjectRef3MF[] = [];
  for (const ref of asArray(refs)) {
    const objectID = ref.objectid?.toString();
    if (!objectID) continue;
    const path = productionPath(ref, ancestors);
    if (path !== undefined && part !== root)
      throw new Error('Only the root 3MF model can reference other parts');
    result.push({
      objectID,
      part: path === undefined ? part : resolvePart(path),
      transform: parseTransform(ref.transform)
    });
  }
  return result;
}

function matchesTransform(node: GLTFTransform.Node, matrix: number[]): boolean {
  const restored = node.getMatrix();
  for (let column = 0; column < 4; column++) {
    const start = column * 4;
    // Six-decimal 3MF rotations are not exactly orthogonal. Allow their print
    // and decomposition error relative to each basis column, without an
    // absolute floor that could hide shear on very small affine scales.
    const tolerance = 2e-6 *
        Math.max(
            Math.abs(matrix[start]), Math.abs(matrix[start + 1]),
            Math.abs(matrix[start + 2]));
    for (let row = 0; row < 4; row++) {
      if (!(Math.abs(restored[start + row] - matrix[start + row]) <=
            tolerance)) {
        return false;
      }
    }
  }
  return true;
}

function multiplyTransforms(parent: number[], child: number[]): number[] {
  const result = [...identityMatrix];
  for (let column = 0; column < 4; column++) {
    for (let row = 0; row < 3; row++) {
      result[column * 4 + row] = parent[row] * child[column * 4] +
          parent[row + 4] * child[column * 4 + 1] +
          parent[row + 8] * child[column * 4 + 2] +
          (column === 3 ? parent[row + 12] : 0);
    }
  }
  return result;
}

function instantiateObjectNode(
    doc: GLTFTransform.Document,
    resolve: (ref: ObjectRef3MF) => Object3MF | undefined, ref: ObjectRef3MF,
    visiting: Set<Object3MF>): GLTFTransform.Node|null {
  const object = resolve(ref);
  if (!object) return null;
  if (visiting.has(object)) return null;

  visiting.add(object);
  const node = doc.createNode(object.name);
  node.setMatrix(ref.transform as GLTFTransform.mat4);
  // glTF nodes store TRS, which cannot represent every 3MF affine matrix.
  // Allow print/decomposition roundoff, but bake shear into this instance's
  // mesh.
  const bake = !matchesTransform(node, ref.transform);
  if (bake) node.setMatrix(identityMatrix as GLTFTransform.mat4);
  if (object.mesh) {
    const mesh = bake ? object.mesh.clone() : object.mesh;
    if (bake) transformMesh(mesh, ref.transform as GLTFTransform.mat4);
    node.setMesh(mesh);
  }
  for (const childRef of object.children) {
    // An identity parent leaves its full affine transform to each child.
    const transformedRef = bake ? {
      ...childRef,
      transform: multiplyTransforms(ref.transform, childRef.transform)
    } :
                                  childRef;
    const childNode =
        instantiateObjectNode(doc, resolve, transformedRef, visiting);
    if (childNode) node.addChild(childNode);
  }
  visiting.delete(object);
  return node;
}

function parseModelXML(xml: string): Model3MF {
  const parser = new XMLParser({
    ignoreAttributes: false,
    attributeNamePrefix: '',
    // Keep namespace declarations and qualified extension attributes; core
    // element names may themselves use a prefix.
    transformTagName: name => name.slice(name.indexOf(':') + 1),
    trimValues: true,
    parseTagValue: false,
    parseAttributeValue: false
  });
  const parsed = parser.parse(xml) as {model?: Model3MF};
  const model = parsed.model;
  if (!model) {
    throw new Error('Invalid 3MF file: missing <model> root');
  }

  return model;
}

function makeDocument(
    root: string, readPart: (path: string) => Model3MF,
    resolvePart: (path: string) => string): GLTFTransform.Document {
  const model = readPart(root);
  const doc = new GLTFTransform.Document();
  const buf = doc.createBuffer();
  // A default material is required so that gltfDocToManifold can process
  // the primitives (it calls getMaterial() on each primitive).
  const defaultMaterial = doc.createMaterial();
  const scene = doc.createScene();
  const unitToMeters = parseUnitMeters(model.unit);
  const partObjects = new Map<string, Map<string, Object3MF>>();

  // Keep vertex data untouched and normalize once at the root:
  // 3MF (unit/+Z-up) -> glTF (m/+Y-up).
  const rootTransform = doc.createNode('3mf-import-root');
  rootTransform.setRotation(euler2quat([-90, 0, 0]));
  rootTransform.setScale([unitToMeters, unitToMeters, unitToMeters]);
  scene.addChild(rootTransform);

  // Resource IDs are local to one part. Parse a referenced part at most once,
  // and use only the root's build list, never the build lists of child parts.
  const objectsFor = (part: string) => {
    const cached = partObjects.get(part);
    if (cached) return cached;
    const data = part === root ? model : readPart(part);
    // Do not silently change physical size when parts declare unlike units.
    if (parseUnitMeters(data.unit) !== unitToMeters)
      throw new Error('3MF model parts with different units are not supported');
    const objects = new Map<string, Object3MF>();
    const materialFor =
        makeMaterialFor(doc, parseColorGroups(data), defaultMaterial);
    for (const object of asArray(data.resources?.object)) {
      const id = object.id?.toString();
      if (!id) continue;
      const components = object.components;
      objects.set(id, {
        name: object.name,
        mesh: parseMesh(object, doc, buf, materialFor),
        children: components ? parseRefs(
                                   components.component,
                                   [components, object, data.resources!, data],
                                   part, root, resolvePart) :
                               []
      });
    }
    partObjects.set(part, objects);
    return objects;
  };
  objectsFor(root);
  const resolve = (ref: ObjectRef3MF) => objectsFor(ref.part).get(ref.objectID);
  const buildRefs = model.build ?
      parseRefs(
          model.build.item, [model.build, model], root, root, resolvePart) :
      [];
  for (const ref of buildRefs) {
    const node = instantiateObjectNode(doc, resolve, ref, new Set());
    if (node) rootTransform.addChild(node);
  }

  // Fallback for malformed 3MF files missing <build>: show all mesh objects.
  if (!buildRefs.length) {
    for (const object of objectsFor(root).values()) {
      if (!object.mesh) continue;
      rootTransform.addChild(doc.createNode(object.name).setMesh(object.mesh));
    }
  }

  return doc;
}
