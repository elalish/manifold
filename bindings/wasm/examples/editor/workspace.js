// A shared workspace is a script and the local scripts it imports, as
// `{entry, files}`: files maps each script's name to its source, and entry
// names the one to run. Names are the ones in the file list, such as `gears`
// for './gears'.

// Starts a link's text that is a workspace, in JSON.
export const WORKSPACE_START = '<workspace>';

export function encodeWorkspace({entry, files}) {
  return WORKSPACE_START + JSON.stringify({entry, files});
}

// Throws if the text is not a whole workspace.
export function decodeWorkspace(text) {
  const {entry, files} = JSON.parse(text.slice(WORKSPACE_START.length));
  if (!Object.hasOwn(files, entry) ||
      !Object.entries(files).every(
          ([name, source]) => name && typeof source === 'string')) {
    throw new Error('not a workspace');
  }
  return {entry, files};
}

// Where a script imports others, and whether that is all of them: false if it
// may import one in a way that can't be read here, such as './a' + '-b'.
// `lines` are the tokens of monaco.editor.tokenize(), which tell an import from
// a comment or a string.
function findImports(source, lines) {
  const tokens = [];
  let lineStart = 0;
  source.split(/\r\n|\r|\n/).forEach((line, i) => {
    const found = lines[i] ?? [];
    found.forEach(({offset, type}, j) => {
      const text = line.slice(offset, found[j + 1]?.offset).trim();
      if (!text || type.startsWith('comment')) return;
      tokens.push({text, start: lineStart + line.indexOf(text, offset)});
    });
    lineStart += line.length;
    lineStart += source.startsWith('\r\n', lineStart) ? 2 : 1;
  });

  const textAt = i => tokens[i]?.text ?? '';
  // Whether token i is called, and is not a method as in `o.require()`.
  // Brackets side by side are one token.
  const isCalled = i =>
      textAt(i + 1).startsWith('(') && !/(^|[^.])\.$/.test(textAt(i - 1));
  // With a `require` of its own, a script doesn't import by it. Any other use
  // of the name counts as one.
  const ownRequire = tokens.some(
      ({text}, i) =>
          text === 'require' && (!isCalled(i) || textAt(i - 1) === 'function'));

  const imports = [];
  let complete = !ownRequire;
  tokens.forEach(({text}, i) => {
    const isCall =
        (text === 'import' || text === 'require' && !ownRequire) && isCalled(i);
    if (!isCall &&
        !(/^(from|import)$/.test(text) && /^['"]/.test(textAt(i + 1)))) {
      return;
    }
    const {text: quoted, start} = tokens[i + (isCall ? 2 : 1)] ?? {text: ''};
    const path = /^(['"`])(.*)\1$/.exec(quoted)?.[2];
    // The string has to be the whole argument.
    if (path == null ||
        isCall && !(textAt(i + 1) === '(' && /^[),]/.test(textAt(i + 3)))) {
      complete = false;
    } else if (/^\.\.?\//.test(path)) {
      imports.push({path, start: start + 1, end: start + 1 + path.length});
    }
  });
  return {imports, complete};
}

// Where a script imports others by a relative path: each path, and where it
// starts and ends in the source.
export function localImports(source, lines) {
  return findImports(source, lines).imports;
}

// Whether a script imports no others, so it runs the same next to any scripts.
export function standsAlone(source, lines) {
  const {imports, complete} = findImports(source, lines);
  return complete && !imports.length;
}

// The name of the script a relative path means, or null, as the bundler of
// that runtime version finds it: beside the script that imports it, else from
// the top. v3 only looks from the top. So does the script being run, whose
// importer is null. `has` tells whether a script has a name.
export function resolveLocal(path, importer, version, has) {
  return localNames(path, importer, version).find(has) ?? null;
}

function localNames(path, importer, version) {
  const names = [];
  if (importer != null && version !== '3') {
    const parts = importer.split('/').slice(0, -1);
    for (const part of path.split('/')) {
      if (part === '..' && parts.length && parts.at(-1) !== '..') {
        parts.pop();
      } else if (part !== '.' && part !== '') {
        parts.push(part);
      }
    }
    names.push(parts.join('/'));
  }
  if (path.startsWith('./')) names.push(path.slice(2));
  return names;
}

// The script being run and those of `scripts` it reaches, by name.
// `importsOf` returns a source's local imports.
export function collectFiles(entry, source, version, scripts, importsOf) {
  const files = {[entry]: source};
  const seen = new Set();
  const visit = (name, importer) => {
    for (const {path} of importsOf(files[name])) {
      const found = resolveLocal(
          path, importer, version, name => Object.hasOwn(scripts, name));
      if (found == null || seen.has(found)) continue;
      // This can be the entry too. Imported, it finds its own imports in
      // another way than when run.
      seen.add(found);
      files[found] ??= scripts[found];
      visit(found, found);
    }
  };
  visit(entry, null);
  return files;
}

// Use the same numbering as New and Rename, including for a group of files.
export function freeSuffix(taken) {
  let suffix = '';
  for (let i = 1; taken(suffix); ++i) suffix = ' ' + i;
  return suffix;
}

// Prepare all the copies before saving any of them.
export function planImport({entry, version, files}, scripts, tokenize, taken) {
  // Adding lib/size would change an existing lib/part that gets './size'
  // from the top level. Protect both lookups, whatever runtime it uses.
  const reserved = new Set();
  for (const [name, code] of Object.entries(scripts)) {
    if (!code.includes('./')) continue;
    for (const {path} of localImports(code, tokenize(code))) {
      for (const candidate of localNames(path, name)) reserved.add(candidate);
    }
  }

  const groups =
      new Map(Object.keys(files).map(name => [name, new Set([name])]));
  const edits = new Map();
  for (const [file, code] of Object.entries(files)) {
    const {imports, complete} = findImports(code, tokenize(code));
    if (!complete)
      throw new Error(`Could not identify all imports in ${file}.`);
    edits.set(file, imports);
    for (const site of imports) {
      const importer = file === entry ? null : file;
      const target = resolveLocal(
          site.path, importer, version, n => Object.hasOwn(files, n));
      if (target == null) throw new Error(`Missing ${site.path} in ${file}.`);
      site.target = target;

      // If './size' uses the top-level size, its new name must also be
      // free beside the importer. An entry can itself be imported in a
      // cycle, so both names may refer to files that need the same suffix.
      const [beside] = localNames(site.path, file, version);
      if (beside === target) continue;
      const group = groups.get(target);
      for (const name of groups.get(beside) ?? [beside]) {
        group.add(name);
        groups.set(name, group);
      }
    }
  }

  const suffixes = new Map();
  for (const group of new Set(groups.values())) {
    const suffix = freeSuffix(
        s => [...group].some(
            name => taken(name + s) || reserved.has(name + s) ||
                (s && groups.has(name + s))));
    for (const name of group) {
      suffixes.set(name, suffix);
      reserved.add(name + suffix);
    }
  }

  const copies = new Map();
  for (const [file, imports] of edits) {
    let code = files[file];
    // Insert from the end so earlier positions stay valid.
    for (const {target, end} of imports.reverse()) {
      const suffix = suffixes.get(target);
      if (suffix) code = code.slice(0, end) + suffix + code.slice(end);
    }
    copies.set(file + suffixes.get(file), code);
  }
  return {entry: entry + suffixes.get(entry), copies};
}
