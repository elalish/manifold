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
 * The scene builder provides modelling outside of the native
 * capabilities of Manifold WASM.  This includes scene graphs, materials,
 * and animation functions.  In general, the scene builder
 * follows GLTF semantics.
 *
 * @packageDocumentation
 * @group ManifoldCAD
 * @category Core
 */

import {Document, Extension, Material, Node, type Primitive, type Property, PropertyType} from '@gltf-transform/core';
import {copyToDocument, dedup, unpartition} from '@gltf-transform/functions';
import type {CrossSection, Manifold, Mesh, Vec2, Vec3} from 'manifold-3d';

import {addAnimationToDoc, addComposedMotion, addMotion, cleanup as cleanupAnimation, cleanupAnimationInDoc, getMorph, isAnimated, type Morph, morphEnd, morphStart, setMorph} from './animation.ts';
import {cleanup as cleanupDebug, getDebugGLTFMesh, getMaterialByID, highlightNode, isHighlighting, realMaterials, recordRealMaterials} from './debug.ts'
import {cleanup as cleanupExport, getPropertyResolver} from './export-model.ts';
import type {Properties} from './gltf-io.ts';
import {attributeWidth, debugMeshes, exportTransformNodes, normalFirstAttributes, writeMesh} from './gltf-io.ts';
import type {GLTFMaterial} from './gltf-node.ts';
import {BaseGLTFNode, CrossSectionGLTFNode, GLTFNode, VisualizationGLTFNode} from './gltf-node.ts';
import {cleanup as cleanupImport} from './import-model.ts';
import {cleanup as cleanupMaterial, getBackupMaterial, getCachedMaterial, getMaterialByID as getOwnMaterialByID} from './material.ts';
import {euler2quat} from './math.ts';
import {formatArea, formatLength, formatVolume} from './util.ts';
import {getManifoldModuleSync} from './wasm.ts';

export {getAnimationDuration, getAnimationFPS, getAnimationMode, setAnimationDuration, setAnimationFPS, setAnimationMode, setMorphEnd, setMorphStart} from './animation.ts';
export {only, show} from './debug.ts';
export type {GLTFAttribute, GLTFMaterial} from './gltf-node.ts';
export {GLTFNode} from './gltf-node.ts';
export {setMaterial} from './material.ts';

type Cacheable = Manifold|CrossSection|object;

/**
 * The primitives that take their material from the node, because their run has
 * none of its own.
 */
const nodeMaterialPrimitives = new WeakSet<Primitive>();

/**
 * Reset and garbage collect the scene builder and any
 * encapsulated modules.
 *
 * @group Management Functions
 */
export function cleanup() {
  cleanupAnimation();
  cleanupDebug();
  cleanupMaterial();
  cleanupImport();
  cleanupExport();
  morphKeys.clear();
}

// Swallow informational logs in testing framework
function log(...args: any[]) {
  if (typeof self !== 'undefined' && self.console) {
    self.console.log(...args);
  }
}

function applyTransformation(
    doc: Document, sourceNode: BaseGLTFNode, targetNode: Node) {
  if (sourceNode.transforms.length) {
    // translate() and rotate() calls fold into one translation and rotation.
    const [pos, rot] = addComposedMotion(doc, sourceNode, targetNode);
    targetNode.setTranslation(pos).setRotation(rot);
    const scale = addMotion(doc, 'scale', sourceNode, targetNode);
    if (scale != null) {
      targetNode.setScale(scale);
    }
    return;
  }

  // Animation Motion
  const pos = addMotion(doc, 'translation', sourceNode, targetNode);
  if (pos != null) {
    targetNode.setTranslation(pos);
  }

  const rot = addMotion(doc, 'rotation', sourceNode, targetNode);
  if (rot != null) {
    targetNode.setRotation(euler2quat(rot));
  }

  const scale = addMotion(doc, 'scale', sourceNode, targetNode);
  if (scale != null) {
    targetNode.setScale(scale);
  }
}

const hasAnimatedTransform = isAnimated;

/**
 * Fold a detached static transform chain into its leaf when its local
 * matrix can be decomposed without losing information.
 */
function bakeParentTransforms(node: Node) {
  const matrix = node.getWorldMatrix();
  const translation = node.getTranslation();
  const rotation = node.getRotation();
  const scale = node.getScale();

  node.setMatrix(matrix);
  const unitRotation = Math.abs(Math.hypot(...node.getRotation()) - 1) < 1e-10;
  if (unitRotation &&
      node.getMatrix().every(
          (value, i) => Math.abs(value - matrix[i]) <=
              1e-10 * Math.max(1, Math.abs(matrix[i])))) {
    return true;
  }

  node.setTranslation(translation).setRotation(rotation).setScale(scale);
  return false;
}

/**
 * Attach an exported node without exporting any omitted ancestor's contents.
 */
function attachExportedNode(
    doc: Document, source: BaseGLTFNode, node: Node, sceneRoot: Node,
    nodes: Map<BaseGLTFNode, Node>) {
  const omitted: BaseGLTFNode[] = [];
  let parent = source.parent;
  while (parent && !nodes.has(parent)) {
    omitted.push(parent);
    parent = parent.parent;
  }
  const target = parent ? nodes.get(parent)! : sceneRoot;
  if (!omitted.length) {
    target.addChild(node);
    return;
  }

  // Build an isolated transform chain so getWorldMatrix() does not include
  // the export wrapper's units or any already exported ancestors.
  const pivots: Node[] = [];
  for (const ancestor of omitted.reverse()) {
    const pivot = doc.createNode();
    applyTransformation(doc, ancestor, pivot);
    pivots.at(-1)?.addChild(pivot);
    pivots.push(pivot);
  }
  pivots.at(-1)!.addChild(node);

  if (!hasAnimatedTransform(source) && !omitted.some(hasAnimatedTransform) &&
      bakeParentTransforms(node)) {
    target.addChild(node);
    for (const pivot of pivots) pivot.dispose();
  } else {
    // A rotated non-uniform scale can produce shear, which glTF does not
    // allow in a local matrix. Anonymous pivots also keep animation channels
    // in their original coordinate frames without exposing ancestor meshes.
    target.addChild(pivots[0]);
  }
}

// A component of decompose() or split() keeps every run of its input, most of
// them empty. Each would be written as a primitive of its own, so n parts of
// n meshes would give n * n primitives.
function withoutEmptyRuns(mesh: Mesh): Mesh {
  const {runIndex, runOriginalID, runTransform, runFlags} = mesh;
  const kept = Array.from(runOriginalID.keys())
                   .filter(run => runIndex[run] < runIndex[run + 1]);
  if (!kept.length || kept.length === runOriginalID.length) return mesh;
  return Object.assign(Object.create(Object.getPrototypeOf(mesh)), mesh, {
    runIndex: new Uint32Array(
        [...kept.map(run => runIndex[run]), runIndex[runIndex.length - 1]]),
    runOriginalID: new Uint32Array(kept.map(run => runOriginalID[run])),
    runTransform: runTransform.length ?
        new (runTransform.constructor as Float32ArrayConstructor)(kept.flatMap(
            run => [...runTransform.subarray(12 * run, 12 * (run + 1))])) :
        runTransform,
    runFlags: runFlags.length ?
        new Uint8Array(kept.map(run => runFlags[run] ?? 0)) :
        runFlags
  });
}

/**
 * A part without a material of its own takes the node's. If that one reads
 * COLOR_0 but the part has no vertex colors, as when a plain part is joined to
 * a colored one, they are all zero and it renders black. The mesh can't tell
 * that from colors that are black on purpose, so the warning says both.
 */
function warnUncoloredParts(mesh: Mesh, backupMaterial: GLTFMaterial) {
  const attributes =
      normalFirstAttributes(['POSITION', ...backupMaterial.attributes ?? []]);
  const index = attributes.indexOf('COLOR_0');
  if (index < 0) return;
  const offset = attributes.slice(0, index).reduce(
      (sum, attribute) =>
          sum + attributeWidth(attribute, backupMaterial.attributeWidths),
      0);
  const {numProp, vertProperties, triVerts, runIndex, runOriginalID} = mesh;
  if (offset + 3 > numProp) return;  // writeMesh() reports this.

  // Parts can share a run, so count the triangles whose corners are all zero.
  const isZero = (vert: number) => {
    const start = numProp * vert + offset;
    return vertProperties[start] === 0 && vertProperties[start + 1] === 0 &&
        vertProperties[start + 2] === 0;
  };
  let uncolored = 0;
  for (let run = 0; run < runIndex.length - 1; ++run) {
    if (getMaterialByID(runOriginalID[run])) continue;
    for (let i = runIndex[run]; i < runIndex[run + 1]; i += 3) {
      if (isZero(triVerts[i]) && isZero(triVerts[i + 1]) &&
          isZero(triVerts[i + 2])) {
        ++uncolored;
      }
    }
  }
  if (uncolored === 0) return;
  log(`  Warning: ${uncolored.toLocaleString()} triangles render black, as ` +
      `their COLOR_0 is zero. If that's a part with no vertex colors, use ` +
      `setMaterial() on the colored part instead.`);
}

function writeManifold(
    doc: Document, node: Node, nodeDef: GLTFNode,
    backupMaterial: GLTFMaterial = {}) {
  if (nodeDef.name) node.setName(nodeDef.name);
  const manifold = nodeDef.manifold!;

  const manifoldMesh = manifold.getMesh();

  // Log this conversion
  const name = nodeDef.name ? `"${nodeDef.name}"` : 'object';
  log(`Exporting Manifold ${name} as mesh:`);
  log(`  Triangles: ${manifold.numTri().toLocaleString()}`);
  const box = manifold.boundingBox();
  const size = [0, 0, 0];
  for (let i = 0; i < 3; i++) {
    size[i] = box.max[i] - box.min[i];
  }
  log(`  Bounding Box: X = ${formatLength(size[0])}, Y = ${
      formatLength(size[1])}, Z = ${formatLength(size[2])}`);
  log(`  Genus: ${manifold.genus().toLocaleString()}`);
  log(`  Volume: ${formatVolume(manifold.volume())}`);

  // Material
  const id2properties = new Map<number, Properties>();
  for (const id of manifoldMesh.runOriginalID!) {
    const material = getMaterialByID(id) || backupMaterial;
    id2properties.set(id, {
      material: getCachedMaterial(doc, material),
      attributes: ['POSITION', ...material.attributes ?? []],
      attributeWidths: material.attributeWidths
    });
  }

  warnUncoloredParts(manifoldMesh, backupMaterial);

  // Animation Morph
  const morph = getMorph(nodeDef);
  const inputPositions = morphStart(manifoldMesh, morph);

  // Core
  const outputMesh = withoutEmptyRuns(manifoldMesh);
  const mesh = writeMesh(doc, outputMesh, id2properties);
  node.setMesh(mesh);
  recordRealMaterials(mesh, outputMesh, backupMaterial);
  mesh.listPrimitives().forEach((primitive, run) => {
    if (!getOwnMaterialByID(outputMesh.runOriginalID[run])) {
      nodeMaterialPrimitives.add(primitive);
    }
  });

  // Animation Morph
  morphEnd(doc, outputMesh, mesh, inputPositions, morph);

  // If we're using a debug mode (`show` or `only`), check
  // to see if this mesh requires special handling.
  const debugNodes =
      getDebugGLTFMesh(doc, manifoldMesh, id2properties, backupMaterial)
  for (const debugNode of debugNodes) {
    for (const primitive of debugNode.getMesh()!.listPrimitives()) {
      if (primitive.getMaterial() === getCachedMaterial(doc, backupMaterial)) {
        nodeMaterialPrimitives.add(primitive);
      }
    }
    node.addChild(debugNode)
  }
}

/**
 * A CrossSection is magenta by default, and visible from both sides.
 */
function getCrossSectionMaterial(
    doc: Document, material: GLTFMaterial): Material {
  return getCachedMaterial(
      doc, {baseColorFactor: [1, 0, 1], ...material, doubleSided: true});
}

function writeCrossSection(
    doc: Document, node: Node, nodeDef: CrossSectionGLTFNode,
    backupMaterial: GLTFMaterial = {}) {
  node.setName(nodeDef.name || `CrossSection_${nodeDef.runID}`);
  const cs = nodeDef.crossSection!;

  const {Mesh, triangulate} = getManifoldModuleSync()!;  // Lazy instantiation.
  const polygons = cs.toPolygons();
  const triangles = triangulate(polygons);

  // Log this conversion.
  log(`Exporting CrossSection ${
      nodeDef.name ? `"${nodeDef.name}"` : 'object'} as mesh:`);
  log(`  Triangles: ${triangles.length.toLocaleString()}`);
  const box = cs.bounds();
  const size = [0, 0];
  for (let i = 0; i < 2; i++) {
    size[i] = box.max[i] - box.min[i];
  }
  log(`  Bounding Box: X = ${formatLength(size[0])}, Y = ${
      formatLength(size[1])}`);
  log(`  Area: ${formatArea(cs.area())}`);

  // Material.
  const id2properties = new Map<number, Properties>();
  id2properties.set(nodeDef.runID, {
    material: getCrossSectionMaterial(doc, backupMaterial),
    // CrossSection does not have vertex attributes beyond position.
    attributes: ['POSITION']
  });

  // Convert geometry to a Mesh.
  const manifoldMesh = new Mesh({
    numProp: 3,  // Position only.
    vertProperties: new Float32Array(
        polygons.flat().map((v: Vec2): Vec3 => ([...v, 0])).flat()),
    triVerts: new Uint32Array(triangles.flat()),
    runIndex: new Uint32Array([0, 3 * (triangles.length)]),
    runOriginalID: new Uint32Array(triangles.length).fill(nodeDef.runID)
  });

  // And finally export the mesh.
  const mesh = writeMesh(doc, manifoldMesh, id2properties, false);
  node.setMesh(mesh);
  for (const primitive of mesh.listPrimitives()) {
    nodeMaterialPrimitives.add(primitive);
  }
}

/**
 * Clone a given node in `doc`, retaining materials.
 */
function cloneNode(doc: Document, toNode: Node, fromNode: Node) {
  toNode.setMesh(fromNode.getMesh());
  // The only children at this point are debug nodes. glTF-Transform can't clone
  // a Node, so make new ones that share their meshes.
  fromNode.listChildren().forEach((child) => {
    const clone = doc.createNode(child.getName())
                      .setMesh(child.getMesh())
                      .setMatrix(child.getMatrix());
    toNode.addChild(clone);
  });
}

/**
 * Clone a given node in `doc`, replacing the material that came from the node.
 */
function cloneNodeNewMaterial(
    doc: Document, toNode: Node, fromNode: Node, newMaterial: Material,
    newDef: GLTFMaterial) {
  cloneNode(doc, toNode, fromNode);
  const oldMesh = fromNode.getMesh()!;
  const newMesh = doc.createMesh();
  toNode.setMesh(newMesh);
  oldMesh.listPrimitives().forEach((primitive) => {
    const newPrimitive = primitive.clone();
    const fromNodeMaterial = nodeMaterialPrimitives.has(primitive);
    if (fromNodeMaterial) nodeMaterialPrimitives.add(newPrimitive);
    // Under only(), the clone stays ghosted, but its real material changes
    // the same way.
    const real = realMaterials.get(primitive);
    if (real) {
      realMaterials.set(newPrimitive, fromNodeMaterial ? newDef : real);
    } else if (fromNodeMaterial) {
      newPrimitive.setMaterial(newMaterial);
    }
    newMesh.addPrimitive(newPrimitive);
  });
  // Track cloned meshes for easier export, later.
  newMesh.setExtras({clonedFrom: oldMesh});
  // Debug children share their meshes too, so give them the new material.
  for (const child of toNode.listChildren()) {
    const primitives = child.getMesh()!.listPrimitives();
    if (!primitives.some(p => nodeMaterialPrimitives.has(p))) continue;
    const mesh = doc.createMesh();
    for (const primitive of primitives) {
      const copy = primitive.clone();
      if (nodeMaterialPrimitives.has(primitive)) {
        copy.setMaterial(newMaterial);
        nodeMaterialPrimitives.add(copy);
      }
      mesh.addPrimitive(copy);
    }
    debugMeshes.add(mesh);
    child.setMesh(mesh);
  }
}

const attributeLayout = ({attributes = [], attributeWidths}: GLTFMaterial) =>
    attributes.map(attribute => `${attribute}:${attributeWidths?.[attribute]}`)
        .join();
const sameAttributes = (a: GLTFMaterial, b: GLTFMaterial) =>
    attributeLayout(a) === attributeLayout(b);

/**
 * Morph targets are part of the mesh, so nodes can only share a mesh if they
 * share the morph functions too. This gives one key per manifold and morph.
 */
const morphKeys = new Map<Manifold, Map<unknown, Map<unknown, object>>>();
function morphKey(manifold: Manifold, morph?: Morph): Cacheable {
  if (!morph) return manifold;
  let byStart = morphKeys.get(manifold);
  if (!byStart) morphKeys.set(manifold, byStart = new Map());
  let byEnd = byStart.get(morph.start);
  if (!byEnd) byStart.set(morph.start, byEnd = new Map());
  let key = byEnd.get(morph.end);
  if (!key) byEnd.set(morph.end, key = {});
  return key;
}

/**
 * Write a Manifold or CrossSection object, reusing previous conversions if
 * possible.
 */
function createNodeFromCache(
    doc: Document, nodeDef: BaseGLTFNode,
    source2node: Map<Cacheable, Map<GLTFMaterial, Node>>): Node {
  const node = doc.createNode(nodeDef.name);
  applyTransformation(doc, nodeDef, node);

  const morph = nodeDef instanceof GLTFNode ? getMorph(nodeDef) : undefined;
  setMorph(doc, node, morph);

  const cacheKey = () => {
    if (nodeDef instanceof CrossSectionGLTFNode) {
      return nodeDef.crossSection!
    }
    return morphKey((nodeDef as GLTFNode).manifold!, morph);
  };

  const cachedNodes = source2node.get(cacheKey()!);
  const material = getBackupMaterial(nodeDef);

  if (cachedNodes == null) {
    // Cache miss.
    if (nodeDef instanceof CrossSectionGLTFNode) {
      writeCrossSection(doc, node, nodeDef, material);
    } else {
      writeManifold(doc, node, nodeDef as GLTFNode, material);
    }

    const cachedNodes = new Map<GLTFMaterial, Node>();
    cachedNodes.set(material, node);
    source2node.set(cacheKey()!, cachedNodes);

  } else {
    // Cache hit...
    const cachedNode = cachedNodes.get(material);
    if (cachedNode == null) {
      // ...but not for this material.
      if (nodeDef instanceof CrossSectionGLTFNode) {
        const oldNode: Node = cachedNodes.values().next().value!;
        cloneNodeNewMaterial(
            doc, node, oldNode, getCrossSectionMaterial(doc, material),
            material);
      } else {
        // Attributes are part of the mesh, so it can only be reused by
        // materials with the same ones.
        const match = [...cachedNodes].find(
            ([oldMaterial]) => sameAttributes(oldMaterial, material));
        if (match) {
          const [, oldNode] = match;
          cloneNodeNewMaterial(
              doc, node, oldNode, getCachedMaterial(doc, material), material);
        } else {
          writeManifold(doc, node, nodeDef as GLTFNode, material);
        }
      }
      cachedNodes.set(material, node);
    } else {
      // ...for this exact material.
      cloneNode(doc, node, cachedNode);
    }
  }

  return node;
}

/**
 * Copy a glTF document (on nodeDef) into doc, under a new node.
 *
 * At the time of writing, `copyToDocument()` is flagged as experimental in
 * glTF-Transform. It has a few limitations.   These are not show-stoppers, but
 * do require some cleanup.
 *
 *    * It creates multiple buffers.  Under the hood, it just copies the
 *      original buffer into the new document.  It is unclear whether it copies
 *      the entire buffer, or only the sections of the buffer that are relevant.
 *      ManifoldCAD users will likely import all geometry within a file anyhow,
 *      so buffer duplication is an issue for future investigation.
 *      This can be remediated through `unpartition()`.
 *    * It will try to use a PropertyResolver to deduplicate. However certain
 *      properties like textures) are not deduplicated yet.
 *      This can be fixed with `dedup()`.
 */
function copyNodeToDocument(
    doc: Document, nodeDef: VisualizationGLTFNode): Node {
  const sourceDoc = nodeDef.document!;

  // Get a property resolver, to deduplicate what we can.  Clones of an imported
  // model share its document, so each needs its own nodes, and skins as they
  // refer to nodes.  Everything else is shared.
  const resolveShared = getPropertyResolver(doc, sourceDoc);
  const copies = new Map<Property, Property>();
  const resolve = (property: Property): Property => {
    const isNode = property.propertyType === PropertyType.NODE;
    if (!isNode && property.propertyType !== PropertyType.SKIN) {
      return resolveShared(property);
    }
    if (!copies.has(property)) {
      copies.set(property, isNode ? doc.createNode() : doc.createSkin());
    }
    return copies.get(property)!;
  };

  // Ensure that any extensions applied to the
  // source document are carried through.
  for (const sourceExtension of sourceDoc.getRoot().listExtensionsUsed()) {
    type ExtConstructor = (new (doc: Document) => Extension);
    const ctor = sourceExtension.constructor as ExtConstructor;
    const targetExtension = doc.createExtension(ctor);
    if (sourceExtension.isRequired()) targetExtension.setRequired(true);
  }

  const targetNode = doc.createNode();
  for (const sourceNode of sourceDoc.getRoot().listNodes()) {
    copyToDocument(doc, sourceDoc, [sourceNode], resolve);
    if (sourceNode.getParentNode()) continue;
    targetNode.addChild(resolve(sourceNode) as Node);
  }
  if (nodeDef.name) targetNode.setName(nodeDef.name);
  applyTransformation(doc, nodeDef, targetNode);
  return targetNode;
}

/**
 * Scale and transform exported geometry, by wrapping it a top level node with a
 * transformation.
 *
 * glTF has a defined scale of 1:1 metre.
 * ManifoldCAD has a defined scale of 1:1 mm.
 *
 * glTF defines up as '+Y'.
 * ManifoldCAD defines up as '+Z'.
 *
 * See also `importTransform()` in `import-model.ts`.
 */
function exportTransform(doc: Document) {
  // GLTF has a defined scale of 1:1 metre.
  const mm2m = 1 / 1000;

  const wrapper = doc.createNode('wrapper');
  exportTransformNodes.add(wrapper);
  wrapper.setRotation(euler2quat([-90, 0, 0]));
  wrapper.setScale([mm2m, mm2m, mm2m]);
  doc.createScene().addChild(wrapper);
  return wrapper
}

/**
 * Convert a Manifold object into a GLTF-Transform Document.
 *
 * @group Management Functions
 * @param manifold The Manifold object
 * @returns An in-memory GLTF-Transform Document
 */
export async function manifoldToGLTFDoc(manifold: Manifold) {
  const node = new GLTFNode();
  node.manifold = manifold;
  return await GLTFNodesToGLTFDoc([node])
}

/**
 * Convert a list of GLTF Nodes into a GLTF-Transform Document.
 *
 * @group Management Functions
 * @param nodes A list of GLTF Nodes
 * @returns An in-memory GLTF-Transform Document
 */
export async function GLTFNodesToGLTFDoc(nodes: Array<BaseGLTFNode>) {
  const doc = new Document();
  doc.createBuffer();
  addAnimationToDoc(doc);

  const node2gltf = new Map<BaseGLTFNode, Node>();
  const source2node = new Map<Cacheable, Map<GLTFMaterial, Node>>();
  let manifoldNodes = 0;
  let visualizationNodes = 0;
  let crossSectionNodes = 0;
  let noGeometryNodes = 0;

  // First, create a node in the GLTF document for each ManifoldCAD node.
  for (const nodeDef of nodes) {
    let node: Node|null = null;
    if (nodeDef.isEmpty()) {
      // No geometry here.  Create the node anyhow as it may contain
      // transformations.
      node = doc.createNode(nodeDef.name);
      applyTransformation(doc, nodeDef, node);
      ++noGeometryNodes;

    } else if (nodeDef instanceof VisualizationGLTFNode) {
      // Copy from another glTF document in memory.
      node = copyNodeToDocument(doc, nodeDef);
      ++visualizationNodes;

    } else {
      // Manifold or CrossSection Object.
      // Previous meshes and materials are cached in `source2node`.
      node = createNodeFromCache(doc, nodeDef, source2node);
      if (nodeDef instanceof GLTFNode) ++manifoldNodes;
      if (nodeDef instanceof CrossSectionGLTFNode) ++crossSectionNodes;
    }

    node2gltf.set(nodeDef, node!);
  }

  // Highlight nodes flagged with show() or only(), once every node that shares
  // their meshes has been written.
  for (const [nodeDef, node] of node2gltf) highlightNode(doc, node, nodeDef);

  // Keep the original transforms even when a selection omits an ancestor.
  const root = exportTransform(doc);
  for (const nodeDef of nodes) {
    attachExportedNode(doc, nodeDef, node2gltf.get(nodeDef)!, root, node2gltf);
  }

  log(`Total glTF nodes: ${nodes.length}`);
  if (manifoldNodes) {
    log(`  Manifold meshes: ${manifoldNodes}`);
  }
  if (crossSectionNodes) {
    log(`  CrossSection meshes: ${crossSectionNodes}`);
  }
  if (visualizationNodes) {
    log(`  Visualization-only (imported) nodes: ${visualizationNodes}`);
  }
  if (noGeometryNodes) {
    log(`  Nodes without geometry: ${noGeometryNodes}`);
  }

  cleanupAnimationInDoc();

  // `copyToDocument()` creates multiple buffers.  Under the hood, it just
  // copies the original buffer into the new document.
  // `unpartition()` merges those buffers together.
  await doc.transform(unpartition());

  // `copyToDocument()` will try to use a PropertyResolver to deduplicate.
  // However, it's an experimental feature in general, and certain properties
  // (like textures) are not deduplicated yet.
  // Under only(), copies of a part in other materials are all ghosted, so they
  // look identical, and parts flagged with show() all turn red; keep their
  // meshes apart so exports can use each copy's real material.
  await doc.transform(dedup({
    keepUniqueNames: true,
    propertyTypes: isHighlighting() ?
        [PropertyType.TEXTURE, PropertyType.MATERIAL] :
        [PropertyType.TEXTURE, PropertyType.MATERIAL, PropertyType.MESH]
  }));

  return doc;
}
