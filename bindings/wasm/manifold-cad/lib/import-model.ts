// Copyright 2024-25 The Manifold Authors.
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
 * Import models into manifoldCAD.
 *
 * ManifoldCAD uses [gltf-transform](https://gltf-transform.dev/) internally to
 * represent scenes. Importers must convert their models to in-memory
 * gltf-transform Documents.
 *
 * The high level functions `importModel()` and `importManifold()` will import
 * models as display-only and full manifold objects respectively.  These
 * functions are available in manifoldCAD.
 *
 * @packageDocumentation
 * @group ManifoldCAD
 * @category Input/Output
 * @groupDescription Low Level Functions
 * These functions are not available within manifoldCAD, but can be used when
 * including manifold in another project.
 */

import * as GLTFTransform from '@gltf-transform/core';
import type {Manifold, Mesh, Vec3} from 'manifold-3d';

import {ImportError, UnsupportedFormatError} from './error.ts';
import * as gltfIO from './gltf-io.ts';
import {VisualizationGLTFNode} from './gltf-node.ts';
import * as import3MF from './import-3mf.ts';
import {setMaterialByID} from './material.ts';
import {euler2quat, multiplyQuat} from './math.ts';
import {fetchWithRetry, findExtension, findMimeType, isNode} from './util.ts';
import {getManifoldModuleSync} from './wasm.ts';

/**
 * @group Management
 * @inline
 * @hidden
 */
export interface ImportFormat {
  extension: string;
  mimetype: string;
}

/**
 * Through this interface, manifoldCAD can infer what formats each importer may
 * support.
 * @group Management
 */
export interface Importer {
  /**
   * Some importers may support multiple variations of a format.  List each of
   * them by extension and MIME type.
   * @readonly
   */
  importFormats: Array<ImportFormat>;
  /**
   * Given a buffer, return a glTF-transform document.
   * @function
   */
  fromArrayBuffer:
      (buffer: ArrayBuffer,
       options?: ImportOptions) => Promise<GLTFTransform.Document>;
}

/**
 * @group Management
 * @inline
 * @internal
 */
export interface ImportOptions {
  /**
   * Use `mimetype` to determine the format of the imported model, rather than
   * inferring it.
   */
  mimetype?: string;
  /**
   * When an imported model is not manifold, try closing gaps smaller than
   * tolerance, in millimeters, in an effort to make it manifold.
   */
  tolerance?: number;
}

const importers: Array<Importer> = [];
register(gltfIO);
register(import3MF);

const id2mesh = new Map<number, GLTFTransform.Mesh>();
const mesh2doc = new Map<GLTFTransform.Mesh, GLTFTransform.Document>();
const mesh2sourceNode = new Map<Mesh, GLTFTransform.Node>();
const singleSharedRootNames = new WeakMap<GLTFTransform.Document, string>();

export const cleanup = () => {
  id2mesh.clear();
  mesh2doc.clear();
  mesh2sourceNode.clear();
};

/**
 * @internal
 */
export const getDocumentByID = (runID: number): GLTFTransform.Document|null => {
  const mesh = id2mesh.get(runID);
  if (!mesh) return null;
  return mesh2doc.get(mesh) ?? null;
};

function getFormat(identifier: string): ImportFormat {
  const formats = importers.flatMap(im => im.importFormats);
  const format = (findMimeType(identifier, formats) ??
                  findExtension(identifier, formats)) as ImportFormat;
  if (!format) throw new UnsupportedFormatError(identifier, formats);
  return format;
}

function getImporter(identifier: ImportFormat|string) {
  const format =
      typeof identifier === 'string' ? getFormat(identifier) : identifier;
  return importers.find(im => im.importFormats.includes(format))!;
}

function getSourceFilename(source: string|Blob|URL|ArrayBuffer): string|
    undefined {
  let path: string|undefined;
  if (source instanceof URL) {
    if (source.protocol === 'blob:' || source.protocol === 'data:') return;
    path = source.pathname;
  } else if (typeof source === 'string') {
    if (source.startsWith('blob:') || source.startsWith('data:')) return;
    try {
      const url = new URL(source);
      if (url.protocol === 'blob:' || url.protocol === 'data:') return;
      path = url.pathname;
    } catch {
      path = source;
    }
  }
  if (!path) return;

  const filename = path.split(/[\/\\]/).pop();
  if (!filename) return;
  try {
    return decodeURIComponent(filename);
  } catch {
    return filename;
  }
}

/**
 * Returns true if a given extension or mimetype can be imported.
 *
 * @param filetype
 * @param throwOnFailure If true, throw an `UnsupportedFormatError` rather
 *     than return false.
 * @group Management
 */
export function supports(
    filetype: string, throwOnFailure: boolean = false): boolean {
  if (throwOnFailure) return !!getFormat(filetype);

  try {
    return !!getFormat(filetype);
  } catch (e) {
    return false;
  }
}

/**
 * Register an importer.
 *
 * Supported formats will be inferred.
 * @group Management
 */
export function register(importer: Importer) {
  importers.push(importer);
}

/**
 * Import a model, for display only.
 */
export async function importModel(
    source: string|Blob|URL|ArrayBuffer,
    options: ImportOptions = {}): Promise<VisualizationGLTFNode> {
  const sourceDoc = await readModel(source, options);
  const sourceNodes = sourceDoc.getRoot().listNodes();
  if (!sourceNodes.length) {
    throw new ImportError(
        `Model imported from \`${source}\` contains no nodes.`);
  }

  const targetNode = new VisualizationGLTFNode();
  targetNode.document = sourceDoc
  if (sourceNodes.length == 1) {
    // Only take the name: the file's own node holds the conversion to mm and +Z
    // up, which a transform set on the model must not replace.
    const [sourceNode] = sourceNodes;
    targetNode.name = sourceNode.getName() || getSourceFilename(source);
  }
  else {
    targetNode.name =
        singleSharedRootNames.get(sourceDoc) || getSourceFilename(source);
  }
  if (typeof source === 'string') targetNode.uri = source;

  return targetNode;
}

/**
 * Import a model, and convert it to a Manifold object for manipulation.
 *
 * The original imported model may consist of an entire tree of nodes, each of
 * which may or may not be manifold.  This method will convert each child node,
 * and then union the results together.  If a child node has no mesh, the mesh
 * has no geometry, or the mesh is not manifold, that child node will be
 * silently excluded. Application-specific glTF vertex attributes (names
 * starting with an underscore) are not transferred to the solid.
 *
 * The result has float relative precision, since the file does not store a
 * precision. Use `withPrecision()` to change it.
 */
export async function importManifold(
    source: string|Blob|URL|ArrayBuffer,
    options: ImportOptions = {}): Promise<Manifold> {
  const {document, node} = await importModel(source, options);
  try {
    return gltfDocToManifold(document!, node, options.tolerance);
  } catch (e) {
    if (e instanceof ImportError) {
      const newError = new Error(
          `Model imported from \`${source}\` contains no manifold geometry.`);
      newError.cause = e;
      throw newError;
    }
    throw e;
  }
}

/**
 * Resolve and read a model, be it a file, a URL or a Blob.
 *
 * @group Low Level Functions
 */
export async function readModel(
    source: string|Blob|URL|ArrayBuffer,
    options: ImportOptions = {}): Promise<GLTFTransform.Document> {
  if (source instanceof Blob) {
    return await fromBlob(source, options);
  }
  if (source instanceof ArrayBuffer) {
    return await fromArrayBuffer(source, options);
  }

  let path: string|null = null;
  if (source instanceof URL) {
    path = source.href;
  } else if ('string' === typeof source) {
    path = source;
  }

  if (path) {
    if (path.startsWith('data:') || path.startsWith('blob:')) {
      // Fetch can probably handle this.
      return await fetchModel(path, options);

    } else if (/^https?:\/\//.test(path)) {
      // Absolute URL.
      return await fetchModel(path, options);

    } else if (path.startsWith('file:')) {
      // File URL.
      return readFile(path, options);

    } else {
      // Relative URL.
      if (isNode()) {
        // In node, assume it's relative to the current working directory.
        // That may not be the same as relative to the source file.
        return await readFile(path, options);

      } else {
        // In the browser, it's relative to the current URL.
        return await fetchModel(path, options);
      }
    }
  }

  throw new ImportError(`Could not import model \`${source}\`.`);
}

/**
 * Fetch a model over HTTP/HTTPS.
 *
 * @group Low Level Functions
 */
export async function fetchModel(
    uri: string, options: ImportOptions = {}): Promise<GLTFTransform.Document> {
  // An explicit format or a known suffix takes precedence. Object URLs and
  // download endpoints can carry their format in the response instead.
  const identifier = options.mimetype ?? (supports(uri) ? uri : undefined);
  const importer = identifier === undefined ? null : getImporter(identifier);
  const response = await fetchWithRetry(uri);
  const mimetype = (response.headers.get('Content-Type') ?? '')
                       .split(';', 1)[0]
                       .trim()
                       .toLowerCase();
  if (!importer && !supports(mimetype)) {
    // Unsupported either way, so don't download the body. The error below is
    // the one to report, whatever happens to the cancellation.
    response.body?.cancel().catch(() => {});
  }
  const resolved = importer ?? getImporter(supports(mimetype) ? mimetype : uri);
  return importTransform(
      await resolved.fromArrayBuffer(await response.arrayBuffer(), options));
}

/**
 * Read a model from a Blob.
 *
 * @group Low Level Functions
 */
export async function fromBlob(
    blob: Blob, options: ImportOptions = {}): Promise<GLTFTransform.Document> {
  const mimetype = blob.type.split(';', 1)[0].trim();
  const filename =
      typeof File !== 'undefined' && blob instanceof File ? blob.name : '';
  const identifier = options.mimetype ??
      (supports(mimetype) ? mimetype : filename || mimetype);
  if (!identifier) {
    throw new ImportError('Could not infer format of Blob');
  }
  const importer = getImporter(identifier);
  return importTransform(
      await importer.fromArrayBuffer(await blob.arrayBuffer(), options));
}

/**
 * Read a model from an ArrayBuffer.
 *
 * @group Low Level Functions
 */
export async function fromArrayBuffer(
    buffer: ArrayBuffer,
    options: ImportOptions|string = {}): Promise<GLTFTransform.Document> {
  const importOptions =
      typeof options === 'string' ? {mimetype: options} : options;

  if (!importOptions.mimetype) {
    throw new ImportError(
        'Must specify a mime type when reading an ArrayBuffer');
  }

  const importer = getImporter(importOptions.mimetype);
  return importTransform(await importer.fromArrayBuffer(buffer, importOptions));
}

/**
 * Read a model from disk.
 * @group Low Level Functions
 */
export async function readFile(filename: string, options: ImportOptions = {}) {
  if (!isNode()) {
    throw new ImportError('Must have a filesystem to read files.');
  }
  const importer = getImporter(options.mimetype ?? filename);
  const fs = await import('node:fs/promises');
  const {fileURLToPath} = await import('node:url');

  const path =
      filename.startsWith('file:') ? fileURLToPath(filename) : filename;
  const buffer = (await fs.readFile(path)).buffer as ArrayBuffer;
  return importTransform(await importer.fromArrayBuffer(buffer, options));
}

/**
 * Scale and transform imported geometry.
 *
 * glTF has a defined scale of 1:1 metre.
 * ManifoldCAD has a defined scale of 1:1 mm.
 *
 * glTF defines up as '+Y'.
 * ManifoldCAD defines up as '+Z'.
 */
function importTransform(doc: GLTFTransform.Document): GLTFTransform.Document {
  const rotate = euler2quat([90, 0, 0]);
  const scale = 1000;
  const makeParent = () =>
      doc.createNode().setScale([scale, scale, scale]).setRotation(rotate);
  // A root may be shared by multiple glTF scenes. Give each shared root
  // one conversion parent, also shared by those scenes, rather than scaling
  // it repeatedly or reparenting it out of the other scenes.
  const converted = new Set<GLTFTransform.Node>();
  const sourceNodes = doc.getRoot().listNodes();
  for (const node of sourceNodes) {
    const scenes = node.listParents().filter(
        parent => parent instanceof GLTFTransform.Scene);
    if (scenes.length < 2) continue;
    // Preserve the display name of the single authored node, before its
    // conversion parent makes the document appear to have multiple nodes.
    if (sourceNodes.length === 1)
      singleSharedRootNames.set(doc, node.getName());
    const parent = makeParent().addChild(node);
    for (const scene of scenes) scene.addChild(parent);
    converted.add(parent);
  }

  for (const scene of doc.getRoot().listScenes()) {
    const roots =
        scene.listChildren().filter(c => c instanceof GLTFTransform.Node);
    const nodes = roots.filter(node => !converted.has(node));
    if (roots.length && !nodes.length) continue;

    if (roots.length === 1) {
      // If there's just one node, transform it in place.
      const [node] = nodes;
      const [x, y, z] = node.getTranslation();
      node.setTranslation([x * scale, -z * scale, y * scale]);
      node.setScale(node.getScale().map(n => n * scale) as GLTFTransform.vec3);
      node.setRotation(multiplyQuat(rotate, node.getRotation()));

    } else {
      // For the remaining roots, keep the scene's usual conversion parent.
      const parent = makeParent();
      for (const node of nodes) parent.addChild(node);
      scene.addChild(parent);
    }
  }
  return doc;
}

/**
 * Convert a gltf-transform Node and its descendants into a Manifold object.
 *
 * The original imported model may consist of an entire tree of nodes, each of
 * which may or may not be manifold.  This method will convert each child node,
 * and then union the results together.  If a child node has no mesh, the mesh
 * has no geometry, or the mesh is not manifold, that child node will be
 * silently excluded.
 *
 * Other errors will be re-thrown for the caller to handle.
 *
 * @group Low Level Functions
 */
export function gltfDocToManifold(
    document: GLTFTransform.Document, node?: GLTFTransform.Node,
    tolerance?: number): Manifold {
  const meshes = gltfNodeToMeshes(document, node);
  if (!meshes.length) {
    throw new ImportError(`Model contains no meshes!`);
  }
  return meshesToManifold(meshes, tolerance);
};

/**
 * Extract meshes from a gltf-transform node (and its descendants), or from all
 * nodes in a document, and convert them to Mesh objects.  Meshless nodes will
 * be silently skipped.
 *
 */
function gltfNodeToMeshes(
    document: GLTFTransform.Document, node?: GLTFTransform.Node): Array<Mesh> {
  const descendants: Array<GLTFTransform.Node> = [];
  const getDescendants = (root: GLTFTransform.Node) =>
      root.traverse(node => descendants.push(node));

  if (node) {
    getDescendants(node);
  } else {
    for (const node of document.getRoot().listNodes()) {
      if (node.getParentNode()) continue;
      getDescendants(node);
    }
  }

  return descendants
      .map(descendant => {
        const gltfmesh = descendant.getMesh();
        if (!gltfmesh) return null;

        mesh2doc.set(gltfmesh, document);
        const mesh = gltfMeshToMesh(gltfmesh);
        mesh2sourceNode.set(mesh, descendant);
        return mesh;
      })
      .filter(mesh => !!mesh);
}

/**
 * Convert a Mesh into a Manifold.  Returns null if the result is not manifold
 * or is empty.  All other exceptions will be re-thrown.
 */
const tryToMakeManifold = (mesh: Mesh): Manifold|null => {
  const {Manifold, ManifoldError} = getManifoldModuleSync()!;
  try {
    const manifold = new Manifold(mesh);
    if (manifold && !manifold.isEmpty()) {
      return manifold;
    }
  } catch (e) {
    if (!(e instanceof ManifoldError && e.code === 'NotManifold')) throw e;
  }
  return null;
};

/**
 * Given a list of Mesh objects, attempt to convert them individually into
 * Manifold objects, and return the union.  Non-manifold Meshes will be silently
 * skipped.
 *
 */
function meshesToManifold(meshes: Array<Mesh>, tolerance?: number): Manifold {
  const {Manifold} = getManifoldModuleSync()!;
  const manifolds = [];
  for (const mesh of meshes) {
    // The mesh is in the local coordinate system of the original
    // glTF-transform node.  Find that node, so the result can be transformed
    // back if possible.
    const matrix = mesh2sourceNode.get(mesh)?.getWorldMatrix();
    let manifold = tryToMakeManifold(mesh);
    let merged = mesh;
    if (!manifold) {
      // That didn't work.  Do we need to merge primitives?
      merged = merged.merge();
      manifold = tryToMakeManifold(merged);
    }
    if (!manifold && tolerance) {
      // That didn't work either.
      // Can we adjust the model within tolerance?  The tolerance is in world
      // units, so divide it by the largest scale of the node.
      const scale = matrix ?
          Math.max(...[0, 4, 8].map(
              i => Math.hypot(matrix[i], matrix[i + 1], matrix[i + 2]))) :
          1;
      merged = merged.merge(tolerance / scale);
      manifold = tryToMakeManifold(merged);
    }
    if (!manifold) continue;

    manifolds.push(matrix ? manifold.transform(matrix) : manifold);
  }

  if (!manifolds?.length) {
    throw new ImportError(`Model contains no manifold geometry.`);
  }

  return Manifold.union(manifolds);
}

/**
 * Convert a single gltf-transform Mesh to a Mesh object.
 *
 * Each primitive in a gltf-transform mesh may have its own material and
 * attributes.  Those primitives become runs once translated into Manifold.
 * Each run may have a different material attached.  ManifoldCAD can manage this
 * case, although there is not a user-facing way to quickly assign materials to
 * parts of a model.  This function will index the original materials
 * (properties) to be copied into an exported GLTF document.  It will also set
 * ManifoldCAD materials (a subset of GLTF materials) as a fallback.
 *
 */
function gltfMeshToMesh(gltfmesh: GLTFTransform.Mesh): Mesh {
  const {Manifold, Mesh} = getManifoldModuleSync()!;

  const {mesh, runProperties} = gltfIO.readMesh(gltfmesh)!;

  // Get a a reserved ID from manifold for each run.
  const numID = runProperties.length;
  const firstID = Manifold.reserveIDs(numID);
  mesh.runOriginalID = new Uint32Array(numID);

  // Iterate through each primitive.
  for (let primitiveID = 0; primitiveID < numID; ++primitiveID) {
    // Set the manifold runID.  This will be parsed by `new Mesh()`.
    const runID = firstID + primitiveID;
    mesh.runOriginalID[primitiveID] = runID;
    const {attributes, material} = runProperties[primitiveID]

    // Save these for later lookup.
    id2mesh.set(runID, gltfmesh)

    // Import what we can as a manifoldCAD material.
    // We'll leave the original material attached for export.
    setMaterialByID(runID, {
      // 'POSITION' is always present; we don't need to specify it.
      attributes: attributes.filter(x => x !== 'POSITION'),
      alpha: material?.getAlpha() ?? 1,
      baseColorFactor:
          (material?.getBaseColorFactor().slice(0, 3) ?? [1, 1, 1]) as Vec3,
      metallic: material?.getMetallicFactor() ?? 1,
      roughness: material?.getRoughnessFactor() ?? 1,
      name: material?.getName(),

      // Make sure we can find this source material later.
      sourceMaterial: material ?? undefined,
      sourceRunID: runID,
    });
  }

  const manifoldMesh = new Mesh(mesh);
  return manifoldMesh;
}
