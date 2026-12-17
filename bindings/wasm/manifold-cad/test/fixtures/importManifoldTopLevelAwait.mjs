import {importManifold} from 'manifold-cad/manifoldCAD';

export default await importManifold(
    new URL('./models/box.glb', import.meta.url));
