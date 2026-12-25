import {Manifold} from 'manifold-cad/manifoldCAD';

// A timer left running must not keep the CLI from exiting.
setInterval(() => {}, 1000);
throw new Error('failed with a timer running');
