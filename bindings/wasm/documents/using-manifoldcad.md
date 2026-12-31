---
title: Using ManifoldCAD
---
## Running ManifoldCAD

### With a Browser

Just go to [ManifoldCAD.org](https://manifoldcad.org), and check out the examples!

### On the Command Line

ManifoldCAD has a [command line interface](https://github.com/elalish/manifold/blob/master/bindings/wasm/manifold-cad/bin/manifold-cad), published in the [manifold-cad](https://www.npmjs.com/package/manifold-cad) npm package.  Run it with `npx manifold-cad`, or install it with `npm install manifold-cad`.  In a checkout of this repository, it can be run directly as `./bindings/wasm/manifold-cad/bin/manifold-cad`.

```
Usage: manifold-cad [options] <infile.[js|ts]> <outfile>
```

The output file can be in either `.glb` or `.3mf` format, determined by extension.

## Parameters

A script can offer settings that change its model, without anyone editing its code.  [ManifoldCAD.org](https://manifoldcad.org) shows them as a form in place of the code, and runs the script again when one changes.

To declare parameters, export a function with a `params` property by default.  The function gets one object, with a value for each parameter, and returns the model.  `defineParams()` from the [@cadit-app/script-params](https://www.npmjs.com/package/@cadit-app/script-params) npm package makes such a function:

```js
import {defineParams} from '@cadit-app/script-params';
import {Manifold} from 'manifold-cad/manifoldCAD';

export default defineParams({
  params: {
    width: {type: 'number', label: 'Width (mm)', default: 40, min: 10, max: 90, step: 5},
    holes: {type: 'int', default: 3, min: 0, max: 8, description: 'Along the width'},
    shape: {type: 'choice', default: 'round', options: ['round', {value: 'hex', label: 'Hexagonal'}]},
  },
  main: ({width, holes, shape}) => {
    const hole = Manifold.cylinder(5, 1.5, 1.5, shape === 'hex' ? 6 : 64);
    let plate = Manifold.cube([width, 10, 5]);
    for (let i = 1; i <= holes; i++) {
      plate = plate.subtract(hole.translate([i * width / (holes + 1), 5, 0]));
    }
    return plate;
  },
});
```

Without the package, set `params` on the function itself:

```js
import {Manifold} from 'manifold-cad/manifoldCAD';

const main = ({width = 20} = {}) => Manifold.cube([width, 10, 5]);
main.params = {width: {type: 'number', default: 20, min: 5, max: 90}};
export default main;
```

| `type` | Control | Also takes |
|---|---|---|
| `number`, `float`, `slider` | A number, with a slider if it has both `min` and `max` | `min`, `max`, `step` |
| `int` | The same, for whole numbers | `min`, `max`, `step` |
| `boolean`, `switch`, `checkbox` | A checkbox | |
| `choice`, `radio` | A dropdown | `options`: text or numbers, or `{value, label}` |

Each parameter has a `default`, and can have a `label` and a `description`.  A slider moves in steps, but a number between two of them is fine.  A parameter of any other type, or with a mistake in it, such as a default outside its limits, has no control.  The script then runs with its default, and the console says why.

The values are not part of the script.  They are not saved or shared with it, and are gone when the page closes.  The command line tool uses the defaults.

ManifoldCAD v3 and v4 do not know parameters and show no form.  They call the function without an argument, so a script runs on them with its defaults if it uses `defineParams()`, or if its function has defaults of its own, as above.  On v3, scripts must also import `manifold-3d/manifoldCAD` instead of `manifold-cad/manifoldCAD`.

## Errors

When a call such as `Manifold.cube()` gets an invalid parameter, or evaluates a Manifold with an error, it throws a `ManifoldError`, which stops the model at that line.
Booleans and transforms are lazy, so an error from one, such as a `NaN` translation, throws when the model is exported instead.
The command line tool exits with an error in both cases.
To handle an error in a model, import `ManifoldError` from `manifold-cad/manifoldCAD` and check its `code`.

## Coordinate Systems

ManifoldCAD uses a right-handed coordinate system where '+Z' is up.  Length units are assumed to be millimetres.  This is slightly at odds with glTF, which also uses a right handed coordinate system, but specifies '+Y' as up, and length units are in metres.

ManifoldCAD will scale and rotate automatically when importing or exporting glTF models.  This means that an arrow pointing in the '+Z' direction in will point in the '+Y' direction after export.  However, that arrow will still point up, and will still be the same size.