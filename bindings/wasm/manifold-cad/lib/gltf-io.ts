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
 * Convert between in-memory glTF-transform documents and their serialized
 * formats. This module also includes some utilities for conversion between glTF
 * meshes and manifold meshes.
 *
 * @packageDocumentation
 * @group ManifoldCAD
 * @category Input/Output
 * @groupDescription Import
 * These properties implement the {@link lib/import-model!Importer | Importer}
 * interface. Through this interface, manifoldCAD can determine when to use this
 * module to import a model.
 * @groupDescription Export
 * These properties implement the {@link lib/export-model!Exporter | Exporter}
 * interface. Through this interface, manifoldCAD can determine when to use this
 * module to export a model.
 */

import * as GLTFTransform from '@gltf-transform/core';
import {KHRONOS_EXTENSIONS} from '@gltf-transform/extensions';
import type {Mesh as ManifoldMesh, MeshOptions} from 'manifold-3d';

import {EXTManifold, ManifoldPrimitive} from './manifold-gltf.ts';
import {fetchWithRetry} from './util.ts';

const binaryFormat = {
  extension: 'glb',
  mimetype: 'model/gltf-binary'
};

/**
 * @group Import
 * @readonly
 */
export const importFormats = [binaryFormat];

/**
 * @group Export
 * @readonly
 */
export const exportFormats = [binaryFormat];


export const attributeDefs = {
  'POSITION': {type: GLTFTransform.Accessor.Type.VEC3, components: 3},
  'NORMAL': {type: GLTFTransform.Accessor.Type.VEC3, components: 3},
  'TANGENT': {type: GLTFTransform.Accessor.Type.VEC4, components: 4},
  'TEXCOORD_0': {type: GLTFTransform.Accessor.Type.VEC2, components: 2},
  'TEXCOORD_1': {type: GLTFTransform.Accessor.Type.VEC2, components: 2},
  'COLOR_0': {type: GLTFTransform.Accessor.Type.VEC3, components: 3},
  'JOINTS_0': {type: GLTFTransform.Accessor.Type.VEC4, components: 4},
  'WEIGHTS_0': {type: GLTFTransform.Accessor.Type.VEC4, components: 4},
  'SKIP_1': {type: null, components: 1},
  'SKIP_2': {type: null, components: 2},
  'SKIP_3': {type: null, components: 3},
  'SKIP_4': {type: null, components: 4},
};

type BuiltinAttribute = keyof(typeof attributeDefs);

/**
 * Vertex attributes that attributeDefs does not list, kept under their own
 * names: application-specific semantics, which glTF requires to start with an
 * underscore, and further standard TEXCOORD_n and COLOR_n sets. Their number of
 * channels is not fixed, so it is recorded alongside them.
 */
export type CustomAttribute =
    `_${string}`|`TEXCOORD_${number}`|`COLOR_${number}`;

export type Attribute = BuiltinAttribute|CustomAttribute;

/**
 * The number of channels of each custom attribute in a layout.
 */
export type AttributeWidths = Record<string, number>;

export interface Properties {
  material: GLTFTransform.Material|null;
  attributes: Attribute[];
  /**
   * The number of channels of each custom attribute in `attributes`.
   */
  attributeWidths?: AttributeWidths;
}

const customAttributePattern = /^(_.+|TEXCOORD_\d+|COLOR_\d+)$/;

/**
 * Whether `attribute` is one of the attributes listed in attributeDefs.
 */
export function isBuiltinAttribute(attribute: string):
    attribute is BuiltinAttribute {
  return Object.hasOwn(attributeDefs, attribute);
}

/**
 * Whether `attribute` is kept by name although attributeDefs does not list it.
 */
export function isCustomAttribute(attribute: string):
    attribute is CustomAttribute {
  return !isBuiltinAttribute(attribute) &&
      customAttributePattern.test(attribute);
}

/**
 * Whether `attribute` reserves channels without naming them.
 */
export function isSkipAttribute(attribute: string): boolean {
  return isBuiltinAttribute(attribute) && attributeDefs[attribute].type == null;
}

/**
 * The number of channels `attribute` takes in a vertex.
 *
 * @param widths The number of channels of each custom attribute.
 */
export function attributeWidth(
    attribute: string, widths?: AttributeWidths): number {
  if (isBuiltinAttribute(attribute)) return attributeDefs[attribute].components;
  const width = isCustomAttribute(attribute) ? widths?.[attribute] : undefined;
  if (width === undefined) {
    throw new Error(attribute + ' is not a recognized attribute.');
  }
  return width;
}

const elementWidths: Record<string, number> = {
  [GLTFTransform.Accessor.Type.SCALAR]: 1,
  [GLTFTransform.Accessor.Type.VEC2]: 2,
  [GLTFTransform.Accessor.Type.VEC3]: 3,
  [GLTFTransform.Accessor.Type.VEC4]: 4,
};

/**
 * The number of channels a custom attribute read from `accessor` takes, or
 * null if it cannot be kept: matrices, and integers that are not normalized.
 */
function customAccessorWidth(accessor: GLTFTransform.Accessor): number|null {
  const width = elementWidths[accessor.getType()];
  if (width === undefined) return null;
  if (accessor.getComponentType() !==
          GLTFTransform.Accessor.ComponentType.FLOAT &&
      !accessor.getNormalized()) {
    return null;
  }
  return width;
}

/**
 * The attributes of a primitive that readMesh can read.
 */
function readableSemantics(primitive: GLTFTransform.Primitive): Attribute[] {
  return primitive.listSemantics().filter(
             semantic => isBuiltinAttribute(semantic) ||
                 (isCustomAttribute(semantic) &&
                  customAccessorWidth(primitive.getAttribute(semantic)!) !=
                      null)) as Attribute[];
}

/**
 * Normal properties occupy the fixed channels immediately after POSITION in a
 * Manifold mesh. Keep every glTF property layout in that order as well.
 */
export function normalFirstAttributes(attributes: Attribute[]): Attribute[] {
  if (attributes.length === 0 || attributes[0] !== 'POSITION') {
    return attributes;
  }
  const ordered: Attribute[] = ['POSITION'];
  if (attributes.includes('NORMAL')) ordered.push('NORMAL');
  ordered.push(...attributes.filter(
      (attribute) => attribute !== 'POSITION' && attribute !== 'NORMAL'));
  return ordered;
}

function runAttributes(
    attributes: Attribute[], attributesIn: Attribute[],
    widths: AttributeWidths): Attribute[] {
  return attributes.map((attribute) => {
    if (attributesIn.includes(attribute)) return attribute;
    return `SKIP_${attributeWidth(attribute, widths)}` as Attribute;
  });
}

function primitiveProperties(
    primitive: GLTFTransform.Primitive, attributes: Attribute[],
    widths: AttributeWidths): Properties {
  const properties: Properties = {
    material: primitive.getMaterial(),
    attributes: runAttributes(attributes, readableSemantics(primitive), widths)
  };
  if (attributes.some(isCustomAttribute)) {
    properties.attributeWidths = {...widths};
  }
  return properties;
}

/**
 * Call this first to register the manifold extension so that readMesh and
 * writeMesh will work.
 */
export function setupIO(io: GLTFTransform.WebIO) {
  return io.registerExtensions([EXTManifold]);
}

function triangleIndices(primitive: GLTFTransform.Primitive):
    GLTFTransform.TypedArray|number[]|null {
  const mode = primitive.getMode();
  const {TRIANGLES, TRIANGLE_STRIP, TRIANGLE_FAN} =
      GLTFTransform.Primitive.Mode;
  if (mode === TRIANGLE_STRIP || mode === TRIANGLE_FAN) {
    throw new Error(`Unsupported glTF primitive mode ${
        mode}: convert strips and fans to TRIANGLES`);
  }
  const positions = primitive.getAttribute('POSITION');
  if (!positions || mode !== TRIANGLES) return null;
  return primitive.getIndices()?.getArray() ??
      Array.from({length: positions.getCount()}, (_, i) => i);
}

/**
 * Read an input mesh into Manifold-compatible data structures, whether it
 * contains the EXT_mesh_manifold extension or not.
 *
 * @param mesh The Mesh to read.
 * @param attributes An array of attributes representing the order of desired
 *     properties returned in the vertProperties array of the output mesh. If
 *     omitted, this will be populated with the union of all attributes defined
 *     in the primitives of the input mesh: first those in attributeDefs, in
 *     that order, then custom attributes (application-specific `_*` ones and
 *     further `TEXCOORD_n` and `COLOR_n` sets) in the order they appear. A
 *     custom attribute takes as many channels as its accessor's elements
 *     (SCALAR to VEC4), which must be the same in every primitive that has
 *     it, else this function throws, and must be floating point or
 *     normalized; other attributes, such as matrices, integers that are not
 *     normalized and names glTF does not define, are ignored. This function
 *     never modifies the supplied array. In the effective returned layout,
 *     the first entry must be 'POSITION', and 'NORMAL', when present on any
 *     primitive, is directly after it. Attributes in the primitives but not
 *     in this list are ignored; attributes in the list but absent from a
 *     primitive are populated with zeros. With EXT_mesh_manifold, the
 *     primitives share their vertices: a vertex that a primitive with the
 *     attribute also uses keeps that primitive's values, and attributes in
 *     attributeDefs, such as COLOR_0, keep the values of their shared accessor
 *     at every vertex, as before.
 * @returns The returned mesh is suitable for initializing a Manifold or Mesh of
 *     the Manifold library if desired. See Manifold documentation if you prefer
 *     to use these GL arrays in a different library. The runProperties array
 *     gives the Material and attributes list associated with each triangle run,
 *     which in turn corresponds to a primitive of the input mesh. These
 *     attributes use the returned property layout, with `SKIP_*` entries for
 *     requested properties absent from that primitive. `NORMAL`, when present
 *     on any primitive, is placed directly after `POSITION` in every layout.
 *     When the layout has custom attributes, `attributeWidths` gives their
 *     number of channels.
 */
export function readMesh(
    mesh: GLTFTransform.Mesh, attributes: Attribute[] = []):
    {mesh: MeshOptions, runProperties: Properties[]}|null {
  const primitives = mesh.listPrimitives();
  if (primitives.length === 0) {
    return null;
  }
  attributes = [...attributes];

  const hasNormals = primitives.some(
      (primitive) => primitive.listSemantics().includes('NORMAL'));
  // Each custom attribute takes as many channels as its accessors have. One
  // whose accessors differ in width is remembered, and rejected if it is read.
  const widths: AttributeWidths = {};
  const otherWidths = new Map<string, number>();
  for (const primitive of primitives) {
    for (const semantic of readableSemantics(primitive)) {
      if (!isCustomAttribute(semantic)) continue;
      const width = customAccessorWidth(primitive.getAttribute(semantic)!)!;
      if (widths[semantic] === undefined) {
        widths[semantic] = width;
      } else if (width !== widths[semantic] && !otherWidths.has(semantic)) {
        otherWidths.set(semantic, width);
      }
    }
  }
  if (attributes.length === 0) {
    const attributeSet = new Set<Attribute>();
    for (const primitive of primitives) {
      for (const semantic of readableSemantics(primitive)) {
        attributeSet.add(semantic);
      }
    }
    let semantic: BuiltinAttribute;
    for (semantic in attributeDefs) {
      if (attributeSet.has(semantic)) {
        attributes.push(semantic);
        attributeSet.delete(semantic);
      }
    }
    for (const semantic of attributeSet.keys()) {
      attributes.push(semantic);
    }
  }

  if (attributes.length < 1 || attributes[0] !== 'POSITION')
    throw new Error('First attribute must be "POSITION".');
  if (hasNormals && !attributes.includes('NORMAL')) attributes.push('NORMAL');
  attributes = normalFirstAttributes(attributes);
  for (const attribute of attributes) {
    const other = otherWidths.get(attribute);
    if (other === undefined) continue;
    const width = widths[attribute];
    throw new Error(`Attribute ${attribute} has ${width} channel${
        width === 1 ? '' : 's'} in one primitive and ${
        other} in another. Only one width per attribute can be read.`);
  }

  let numProp = 0;
  const attributeOffsets = attributes.map((numProp = 0, def => {
    const last = numProp;
    numProp += attributeWidth(def, widths);
    return last;
  }));

  const manifoldPrimitive =
      mesh.getExtension('EXT_mesh_manifold') as ManifoldPrimitive;

  // Each array is allocated once at its final size: growing them per primitive
  // copied everything read so far, which was quadratic in the primitive count.
  let vertProperties: Float32Array;
  let triVerts: Uint32Array;
  const runIndexArray = [0];
  const mergeFromVertArray = Array<number>();
  const mergeToVertArray = Array<number>();
  const runFlagsArray = Array<number>();
  const runProperties = Array<Properties>();
  if (manifoldPrimitive != null) {
    const foundAttribute = attributes.map(isSkipAttribute);
    const indexed = primitives.filter((primitive) => {
      if (primitive.getIndices()) return true;
      console.log('Skipping non-indexed primitive ', primitive.getName());
      return false;
    });
    // The primitives share their vertices. Skipped ones may have others.
    const numVert =
        (indexed[0] ?? primitives[0]).getAttribute('POSITION')!.getCount();
    vertProperties = new Float32Array(numProp * numVert);
    triVerts = new Uint32Array(indexed.reduce(
        (sum, p) => sum + p.getIndices()!.getArray()!.length, 0));
    let numTriVert = 0;

    for (const primitive of indexed) {
      const indices = primitive.getIndices()!.getArray()!;
      const attributesIn = readableSemantics(primitive);

      attributes.forEach((attributeOut, idx) => {
        if (foundAttribute[idx]) {
          return;
        }
        for (const attributeIn of attributesIn) {
          if (attributeIn === attributeOut) {
            foundAttribute[idx] = true;
            const accessor = primitive.getAttribute(attributeIn)!;
            writeProperties(
                vertProperties, accessor, numProp, attributeOffsets[idx],
                attributeWidth(attributeOut, widths));
          }
        }
      });

      triVerts.set(indices, numTriVert);
      numTriVert += indices.length;
      runIndexArray.push(numTriVert);
      runFlagsArray.push(attributesIn.includes('NORMAL') ? 0x02 : 0x00);
      runProperties.push(primitiveProperties(primitive, attributes, widths));
    }
    zeroAbsentCustomAttributes(
        vertProperties, numProp, indexed, attributes, attributeOffsets, widths);
    const mergeTriVert = manifoldPrimitive.getMergeIndices()?.getArray() ?? [];
    const mergeTo = manifoldPrimitive.getMergeValues()?.getArray() ?? [];
    const vert2merge = new Map<number, number>();
    for (const [i, idx] of mergeTriVert.entries()) {
      vert2merge.set(triVerts[idx], mergeTo[i]);
    }
    for (const [from, to] of vert2merge.entries()) {
      mergeFromVertArray.push(from);
      mergeToVertArray.push(to);
    }
  } else {
    const triangles = [];
    for (const primitive of primitives) {
      const indices = triangleIndices(primitive);
      if (!indices) {
        console.log('Skipping non-triangular primitive ', primitive.getName());
        continue;
      }
      triangles.push({primitive, indices});
    }
    // Primitives that use the same vertex accessors, like one mesh split by
    // material, share their vertices: write them once, so the triangles stay
    // connected instead of leaving seams to be merged by position.
    const vertexBlocks = new Map<
        GLTFTransform.Accessor,
        Array<
            {accessors: Array<GLTFTransform.Accessor|null>, start: number}>>();
    let totalVert = 0;
    const blockStart = triangles.map(({primitive}) => {
      const accessors =
          attributes.map(attribute => primitive.getAttribute(attribute));
      const position = accessors[0]!;
      const blocks = vertexBlocks.get(position) ?? [];
      const shared = blocks.find(
          block => block.accessors.every((a, i) => a === accessors[i]));
      if (shared) return {start: shared.start, write: false};
      const start = totalVert;
      totalVert += position.getCount();
      blocks.push({accessors, start});
      vertexBlocks.set(position, blocks);
      return {start, write: true};
    });
    vertProperties = new Float32Array(numProp * totalVert);
    triVerts = new Uint32Array(
        triangles.reduce((sum, {indices}) => sum + indices.length, 0));
    let numTriVert = 0;

    for (const [index, {primitive, indices}] of triangles.entries()) {
      const {start, write} = blockStart[index];
      if (write) {
        const end = start + primitive.getAttribute('POSITION')!.getCount();
        writePrimitive(
            vertProperties.subarray(numProp * start, numProp * end), primitive,
            numProp, attributes, widths);
      }
      // Offset in number space, not in the source Uint8/Uint16Array: the
      // combined mesh may need wider indices than any individual primitive.
      for (const i of indices) triVerts[numTriVert++] = i + start;
      runIndexArray.push(numTriVert);

      const attributesIn = primitive.listSemantics();
      runFlagsArray.push(attributesIn.includes('NORMAL') ? 0x02 : 0x00);
      runProperties.push(primitiveProperties(primitive, attributes, widths));
    }
  }
  const runIndex = new Uint32Array(runIndexArray);
  const mergeFromVert = new Uint32Array(mergeFromVertArray);
  const mergeToVert = new Uint32Array(mergeToVertArray);

  const runFlags = new Uint8Array(runFlagsArray);
  const meshOut = {
    numProp,
    triVerts,
    vertProperties,
    runIndex,
    mergeFromVert,
    mergeToVert,
    runFlags
  };

  return {mesh: meshOut, runProperties};
}

/**
 * Cloned nodes share the meshes added by show() and only(). Track those
 * meshes without adding metadata to the GLB or reserving a node name.
 * @internal
 */
export const debugMeshes = new WeakSet<GLTFTransform.Mesh>();

/**
 * Write a Manifold Mesh into a glTF Mesh object, using the EXT_mesh_manifold
 * extension to allow for lossless roundtrip of the manifold mesh through the
 * glTF file.
 *
 * @param doc The glTF Document to which this Mesh will be added.
 * @param manifoldMesh The Manifold Mesh to convert to glTF.
 * @param id2properties A map from originalID to Properties that include the
 *     glTF Material and the set of attributes to output. All triangle runs with
 *     the same originalID will be combined into a single output primitive. Any
 *     originalIDs not found in the map will have the glTF default material and
 *     no attributes beyond 'POSITION'. Each attributes array must correspond to
 *     the manifoldMesh vertProperties, thus the first attribute must always be
 *     'POSITION'. Any properties that should not be output for a given
 *     primitive must use the 'SKIP_*' attributes. This function normalizes
 *     each nonzero emitted NORMAL vector and canonicalizes NORMAL directly
 *     after POSITION. Custom attributes take the number of channels given in
 *     `attributeWidths`, and are not written.
 * @param EXT_mesh_manifold If false, emit a plain glTF mesh.  In this case,
 *     the mesh is not required to be fully manifold when written.  Use this
 *     to write explicitly non-manifold meshes, e.g.: CrossSections.
 * @returns The glTF Mesh to add to the Document.
 */
export function writeMesh(
    doc: GLTFTransform.Document, manifoldMesh: ManifoldMesh,
    id2properties: Map<number, Properties>,
    EXT_mesh_manifold: boolean = true): GLTFTransform.Mesh {
  if (doc.getRoot().listBuffers().length === 0) {
    doc.createBuffer();
  }

  const mesh = doc.createMesh();
  writePrimitiveAttributes(doc, mesh, manifoldMesh, id2properties);
  if (EXT_mesh_manifold) {
    writeExtMeshManifoldIndices(doc, mesh, manifoldMesh);
  } else {
    writePlainIndices(doc, mesh, manifoldMesh);
  }

  return mesh;
}

/**
 * Create the necessary primitives and their attributes needed to represent a
 * ManifoldMesh object as a glTF mesh, and add those to an existing glTF
 * transform mesh node.
 *
 * This does not create or populate indices.  After this call these primitives
 * will exist and have positions, but will not have visible geometry.
 */
function writePrimitiveAttributes(
    doc: GLTFTransform.Document, mesh: GLTFTransform.Mesh,
    manifoldMesh: ManifoldMesh, id2properties: Map<number, Properties>) {
  const attributeUnion = Array<Attribute>();
  const primitive2attributes = new Map<GLTFTransform.Primitive, Attribute[]>();

  // For each run, create a primitive, set material and collate attributes.
  const buffer = doc.getRoot().listBuffers()[0];
  for (let run = 0; run < (manifoldMesh.runIndex.length - 1); run++) {
    const id = manifoldMesh.runOriginalID[run];
    const primitive = doc.createPrimitive();

    const properties = id2properties.get(id);
    if (properties) {
      const {material} = properties;
      // Custom attributes are not written: their channels are skipped.
      const attributes =
          normalFirstAttributes(properties.attributes)
              .map(
                  attribute => isCustomAttribute(attribute) ?
                      `SKIP_${
                          attributeWidth(
                              attribute, properties.attributeWidths)}` as
                          Attribute :
                      attribute);
      if (attributes.length < 1 || attributes[0] !== 'POSITION')
        throw new Error('First attribute must be "POSITION".');

      primitive.setMaterial(material);
      primitive2attributes.set(primitive, attributes);

      attributes.forEach((attribute, i) => {
        if (i >= attributeUnion.length) {
          attributeUnion.push(attribute);
        } else {
          const size = attributeWidth(attribute);
          const unionSize = attributeWidth(attributeUnion[i]);
          if (size != unionSize) {
            throw new Error(
                'Attribute sizes do not correspond: ' + attribute + ' and ' +
                attributeUnion[i]);
          }
          if (isSkipAttribute(attributeUnion[i])) {
            attributeUnion[i] = attribute;
          }
        }
      });
    } else {
      primitive2attributes.set(primitive, ['POSITION']);
      if (attributeUnion.length === 0) attributeUnion.push('POSITION');
    }

    mesh.addPrimitive(primitive);
  }

  // For each primitive, create accessors for each attribute and populate those
  // attributes.
  const numVert = manifoldMesh.numVert;
  const numProp = manifoldMesh.numProp;
  let offset = 0;
  attributeUnion.forEach((attribute, aIdx) => {
    const def = attributeDefs[attribute as BuiltinAttribute];
    if (def == null)
      throw new Error(attribute + ' is not a recognized attribute.');

    if (def.type == null) {
      offset += def.components;
      return;
    }

    const n = def.components;
    if (offset + n > numProp) throw new Error('Too many attribute channels.');

    const array = new Float32Array(n * numVert);
    for (let v = 0; v < numVert; ++v) {
      const normalLength = attribute === 'NORMAL' ?
          Math.hypot(...manifoldMesh.vertProperties.slice(
              numProp * v + offset, numProp * v + offset + n)) :
          1;
      for (let i = 0; i < n; ++i) {
        let x = manifoldMesh.vertProperties[numProp * v + offset + i];
        if (attribute === 'NORMAL' && normalLength > 0) {
          x /= normalLength;
        }
        if (attribute == 'COLOR_0') {
          x = Math.max(0, Math.min(1, x));
        }
        array[n * v + i] = x;
      }
    }

    const accessor = doc.createAccessor(attribute)
                         .setBuffer(buffer)
                         .setType(def.type)
                         .setArray(array);

    for (const primitive of mesh.listPrimitives()) {
      const attributes = primitive2attributes.get(primitive)!;
      if (attributes.length > aIdx && !isSkipAttribute(attributes[aIdx])) {
        primitive.setAttribute(attribute, accessor);
      }
    }
    offset += n;
  });
}

function writeExtMeshManifoldIndices(
    doc: GLTFTransform.Document, mesh: GLTFTransform.Mesh,
    manifoldMesh: ManifoldMesh) {
  const manifoldExtension = doc.createExtension(EXTManifold);
  const manifoldPrimitive = manifoldExtension.createManifoldPrimitive();
  mesh.setExtension('EXT_mesh_manifold', manifoldPrimitive);

  const buffer = doc.getRoot().listBuffers()[0];
  const {runIndex} = manifoldMesh;

  mesh.listPrimitives().forEach((primitive, n) => {
    // These indices will be populated by `manifold-gtlf` when the
    // document is written out by glTF transform.
    const indices = doc.createAccessor('primitive indices of ID ' + runIndex[n])
                        .setBuffer(buffer)
                        .setType(GLTFTransform.Accessor.Type.SCALAR)
                        .setArray(new Uint32Array(1));
    primitive.setIndices(indices);
  });

  const indices =
      doc.createAccessor('manifold indices')
          .setBuffer(buffer)
          .setType(GLTFTransform.Accessor.Type.SCALAR)
          .setArray(manifoldMesh.triVerts as Uint32Array<ArrayBuffer>);
  manifoldPrimitive.setIndices(indices);
  manifoldPrimitive.setRunIndex(runIndex);

  const vert2merge = [...Array(manifoldMesh.numVert).keys()];
  const ind = Array<number>();
  const val = Array<number>();
  if (manifoldMesh.mergeFromVert && manifoldMesh.mergeToVert) {
    for (const [i, from] of manifoldMesh.mergeFromVert.entries()) {
      vert2merge[from] = manifoldMesh.mergeToVert[i];
    }

    for (const [i, vert] of manifoldMesh.triVerts.entries()) {
      const newVert = vert2merge[vert];
      if (vert !== newVert) {
        ind.push(i);
        val.push(newVert);
      }
    }
  }
  if (ind.length > 0) {
    const indicesAccessor = doc.createAccessor('merge from')
                                .setBuffer(buffer)
                                .setType(GLTFTransform.Accessor.Type.SCALAR)
                                .setArray(new Uint32Array(ind));
    const valuesAccessor = doc.createAccessor('merge to')
                               .setBuffer(buffer)
                               .setType(GLTFTransform.Accessor.Type.SCALAR)
                               .setArray(new Uint32Array(val));
    manifoldPrimitive.setMerge(indicesAccessor, valuesAccessor);
  }
}

function writePlainIndices(
    doc: GLTFTransform.Document, mesh: GLTFTransform.Mesh,
    manifoldMesh: ManifoldMesh) {
  const buffer = doc.getRoot().listBuffers()[0];
  const {runIndex} = manifoldMesh;

  mesh.listPrimitives().forEach((primitive, n) => {
    const indices = doc.createAccessor('primitive indices of ID ' + runIndex[n])
                        .setBuffer(buffer)
                        .setType(GLTFTransform.Accessor.Type.SCALAR)
                        .setArray(manifoldMesh.triVerts.slice(
                            runIndex[n], runIndex[n + 1]));
    primitive.setIndices(indices);
  });
}

/**
 * Helper function to dispose of a Mesh, useful when replacing an existing Mesh
 * with one from writeMesh.
 */
export function disposeMesh(mesh: GLTFTransform.Mesh) {
  if (!mesh) return;
  const primitives = mesh.listPrimitives();
  const accessors = new Set<GLTFTransform.Accessor>();
  for (const primitive of primitives) {
    const indices = primitive.getIndices();
    if (indices) accessors.add(indices);
    for (const accessor of primitive.listAttributes()) accessors.add(accessor);
  }

  const manifoldPrimitive =
      mesh.getExtension('EXT_mesh_manifold') as ManifoldPrimitive;
  if (manifoldPrimitive) {
    for (const accessor
             of [manifoldPrimitive.getIndices(),
                 manifoldPrimitive.getMergeIndices(),
                 manifoldPrimitive.getMergeValues()]) {
      if (accessor) accessors.add(accessor);
    }
  }

  mesh.dispose();
  // Detach only objects owned by this mesh. Shared primitives and accessors
  // may still carry geometry for another mesh in the same document.
  for (const primitive of primitives) {
    if (primitive.listParents().length === 0) primitive.dispose();
  }
  if (manifoldPrimitive && manifoldPrimitive.listParents().length === 0)
    manifoldPrimitive.dispose();
  for (const accessor of accessors) {
    if (accessor.listParents().every(
            parent => parent.propertyType === GLTFTransform.PropertyType.ROOT))
      accessor.dispose();
  }
}

/**
 * Helper function to download an image and apply it to the given texture.
 *
 * @param texture The texture to update
 * @param uri The location of the image to download
 */
export async function loadTexture(texture: GLTFTransform.Texture, uri: string) {
  const response = await fetchWithRetry(uri);
  const blob = await response.blob();
  texture.setMimeType(blob.type);
  texture.setImage(new Uint8Array(await blob.arrayBuffer()));
}

function writeProperties(
    vertProperties: Float32Array, accessor: GLTFTransform.Accessor,
    numProp: number, offset: number, components: number) {
  const array = accessor.getArray()!;
  const size = accessor.getElementSize();
  // An accessor can be wider than its channels here: glTF allows RGBA for
  // COLOR_0, which is RGB in attributeDefs. Stay inside those channels.
  const numComponents = Math.min(size, components);
  const numVert = accessor.getCount();
  if (numVert > vertProperties.length / numProp) {
    throw new Error('Attribute has more entries than POSITION.');
  }
  const normalized = accessor.getNormalized();
  const componentType = accessor.getComponentType();
  for (let i = 0; i < numVert; ++i) {
    for (let j = 0; j < numComponents; ++j) {
      const value = array[i * size + j];
      vertProperties[numProp * i + offset + j] = normalized ?
          GLTFTransform.MathUtils.decodeNormalizedInt(value, componentType) :
          value;
    }
  }
}

/**
 * With EXT_mesh_manifold, the primitives share one vertex array and an
 * attribute has one accessor over all of it, so the vertices of a primitive
 * without the attribute still hold values there. For a custom attribute, set
 * them to zero, as a plain mesh reads them, except at vertices that a
 * primitive with the attribute also uses, which keep its values. Attributes in
 * attributeDefs keep the accessor's values, as they always have.
 */
function zeroAbsentCustomAttributes(
    vertProperties: Float32Array, numProp: number,
    primitives: GLTFTransform.Primitive[], attributes: Attribute[],
    offsets: number[], widths: AttributeWidths) {
  const numVert = vertProperties.length / numProp;
  const usedBy = (list: GLTFTransform.Primitive[]) => {
    const used = new Uint8Array(numVert);
    for (const primitive of list) {
      for (const vert of primitive.getIndices()!.getArray()!) used[vert] = 1;
    }
    return used;
  };
  attributes.forEach((attribute, idx) => {
    if (!isCustomAttribute(attribute)) return;
    const has = primitives.map(
        primitive => readableSemantics(primitive).includes(attribute));
    if (has.every(Boolean)) return;
    const withIt = usedBy(primitives.filter((_, i) => has[i]));
    const without = usedBy(primitives.filter((_, i) => !has[i]));
    const start = offsets[idx];
    const end = start + attributeWidth(attribute, widths);
    for (let vert = 0; vert < numVert; ++vert) {
      if (without[vert] && !withIt[vert]) {
        vertProperties.fill(0, numProp * vert + start, numProp * vert + end);
      }
    }
  });
}

// Write a primitive's vertices into vertProperties, which holds only them.
function writePrimitive(
    vertProperties: Float32Array, primitive: GLTFTransform.Primitive,
    numProp: number, attributes: Attribute[], widths: AttributeWidths) {
  const readable = readableSemantics(primitive);
  let offset = 0;
  for (const attribute of attributes) {
    const size = attributeWidth(attribute, widths);
    if (isSkipAttribute(attribute)) {
      offset += size;
      continue;
    }
    const accessor = primitive.getAttribute(attribute);
    if (accessor && readable.includes(attribute)) {
      writeProperties(vertProperties, accessor, numProp, offset, size);
    }
    offset += size;
  }
}

let _io: GLTFTransform.PlatformIO|null = null;

/**
 * Return an appropriate PlatformIO object.
 */
const getIO = (): GLTFTransform.PlatformIO => {
  if (!_io) {
    _io = new GLTFTransform.WebIO();
    _io.registerExtensions([EXTManifold, ...KHRONOS_EXTENSIONS]);
  }

  return _io;
};

/**
 * @group Export
 */
export async function toArrayBuffer(doc: GLTFTransform.Document):
    Promise<ArrayBuffer> {
  return (await getIO().writeBinary(doc)).buffer as ArrayBuffer;
}

/**
 * @group Import
 */
export async function fromArrayBuffer(buffer: ArrayBuffer) {
  return await getIO().readBinary(new Uint8Array(buffer));
}
