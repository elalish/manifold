// The v4 runtime's examples, as the editor listed them in v4.0.0. The files
// in examples/ are copied from bindings/wasm/manifold-cad/test/examples/ at
// the v4.0.0 tag.
import auger from './examples/auger.mjs?raw';
import gearBearing from './examples/gear-bearing.ts?raw';
import godelEscherBach from './examples/godel-escher-bach.ts?raw';
import gyroidModule from './examples/gyroid-module.ts?raw';
import heart from './examples/heart.mjs?raw';
import importManifold from './examples/import-manifold.ts?raw';
import importModel from './examples/import-model.ts?raw';
import intro from './examples/intro.mjs?raw';
import involuteGearLibrary from './examples/involute-gear-library.ts?raw';
import mengerSponge from './examples/menger-sponge.mjs?raw';
import roundedFrame from './examples/rounded-frame.mjs?raw';
import scallop from './examples/scallop.mjs?raw';
import stretchyBracelet from './examples/stretchy-bracelet.mjs?raw';
import tetrahedronPuzzle from './examples/tetrahedron-puzzle.mjs?raw';
import torusKnot from './examples/torus-knot.mjs?raw';
import voronoi from './examples/voronoi.mjs?raw';

const examples = new Map();
examples.set('Intro', intro);
examples.set('Auger', auger);
examples.set('Tetrahedron Puzzle', tetrahedronPuzzle);
examples.set('Rounded Frame', roundedFrame);
examples.set('Heart', heart);
examples.set('Scallop', scallop);
examples.set('Torus Knot', torusKnot);
examples.set('Menger Sponge', mengerSponge);
examples.set('Stretchy Bracelet', stretchyBracelet);
examples.set('Gyroid Module', gyroidModule);
examples.set('Gear Bearing', gearBearing);
examples.set('involute-gear-library', involuteGearLibrary);
examples.set('Voronoi', voronoi);
examples.set('Import Model', importModel);
examples.set('Import Manifold', importManifold);
examples.set('Gödel, Escher, Bach', godelEscherBach);

export default examples;
