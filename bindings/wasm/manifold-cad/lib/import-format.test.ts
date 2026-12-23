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

// How a model's format is chosen when the source is a File, a Blob, an object
// URL, a data URL or an HTTP URL.

import {readFile} from 'node:fs/promises';
import {createServer, type Server} from 'node:http';
import type {AddressInfo} from 'node:net';
import {afterAll, beforeAll, expect, test} from 'vitest';

import {readModel} from './import-model.ts';

const box =
    await readFile(new URL('../test/fixtures/models/box.glb', import.meta.url));
const meshes = (doc: Awaited<ReturnType<typeof readModel>>) =>
    doc.getRoot().listMeshes().length;

// Serves box.glb at any path, with the Content-Type named by ?type=. At
// /endless it sends one chunk and never finishes, and calls onHangUp when the
// client closes the connection.
let server: Server;
let origin: string;
let onHangUp = () => {};
beforeAll(async () => {
  server = createServer((request, response) => {
    const url = new URL(request.url!, 'http://localhost');
    const type = url.searchParams.get('type');
    response.writeHead(200, type ? {'Content-Type': type} : {});
    if (url.pathname === '/endless') {
      response.on('close', () => onHangUp());
      response.write(box);
      return;
    }
    response.end(box);
  });
  await new Promise<void>(done => server.listen(0, '127.0.0.1', done));
  origin = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
});
afterAll(async () => {
  server.closeAllConnections();
  await new Promise<void>(done => server.close(() => done()));
});

test.each(['', 'application/octet-stream'])(
    'uses the name of a File whose MIME type is "%s"', async type => {
      const file = new File([box], 'part.GLB', {type});
      expect(meshes(await readModel(file))).toBe(1);
    });

test('a Blob without a usable MIME type still needs one', async () => {
  await expect(readModel(new Blob([box])))
      .rejects.toThrow('Could not infer format of Blob');
  await expect(readModel(new Blob([box], {type: 'application/octet-stream'})))
      .rejects.toThrow('Unsupported format `application/octet-stream`');
});

test('uses the MIME type of an object URL', async () => {
  const url = URL.createObjectURL(new Blob([box], {type: 'model/gltf-binary'}));
  try {
    expect(meshes(await readModel(url))).toBe(1);
    expect(meshes(await readModel(new URL(url)))).toBe(1);
  } finally {
    URL.revokeObjectURL(url);
  }
});

test('reads a data URL whose MIME type has parameters', async () => {
  const url =
      'data:model/gltf-binary;charset=utf-8;base64,' + box.toString('base64');
  expect(meshes(await readModel(url))).toBe(1);
});

test(
    'uses the response MIME type of a URL without a known suffix', async () => {
      const url = `${origin}/download?id=7&type=model/gltf-binary`;
      expect(meshes(await readModel(url))).toBe(1);
    });

test(
    'a known suffix or an explicit format comes before the response',
    async () => {
      // A wrong Content-Type does not override the .glb suffix.
      expect(meshes(await readModel(`${origin}/part.glb?type=model/3mf`)))
          .toBe(1);
      // An explicit format is used without looking at the URL or the response.
      expect(meshes(await readModel(`${origin}/part.3mf?type=model/3mf`, {
        mimetype: 'model/gltf-binary'
      }))).toBe(1);
      await expect(readModel(`${origin}/part.glb`, {
        mimetype: 'model/unknown'
      })).rejects.toThrow('Unsupported format `model/unknown`');
    });

test(
    'names the URL when neither it nor the response gives a format',
    async () => {
      const url = `${origin}/download?id=7&type=application/octet-stream`;
      await expect(readModel(url))
          .rejects.toThrow(`Unsupported format \`${url}\``);
      // No Content-Type at all.
      const bare = `${origin}/download?id=8`;
      await expect(readModel(bare))
          .rejects.toThrow(`Unsupported format \`${bare}\``);
    });

test(
    'rejects an unsupported response without waiting for its body',
    async () => {
      const hungUp = new Promise<void>(done => onHangUp = done);
      const url = `${origin}/endless?type=text/html`;
      await expect(readModel(url))
          .rejects.toThrow(`Unsupported format \`${url}\``);
      await hungUp;
    },
    5000);
