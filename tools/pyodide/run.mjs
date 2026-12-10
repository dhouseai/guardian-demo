// D-5a (R-72): run a Python file under the hash-checked Pyodide that prepare.py unpacked.
// Usage: node tools/pyodide/run.mjs <prepared> <repo-root> <python-file> <out-json>
//   <prepared>: the folder tools/pyodide/prepare.py wrote (pyodide/, wheels/, packages.json).
// The repository's guardian/, specification/, tests/, examples/ and playground/ and its
// top-level files are COPIED into Pyodide's in-memory file system under /repo (never
// mounted, so nothing is written back). Every http(s) fetch is refused. Exit 1 on: a wheel
// in wheels/ that requirements-acs.txt doesn't pin (by hash), a package load error, a
// Python error, a result that isn't a JSON string, a network attempt or a new pyodide/ file.
// tools/pyodide/check.py then reads <out-json> for the test outcome.
import fs from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { createHash } from "node:crypto";

const args = process.argv.slice(2);
if (args.length !== 4) {
  console.error("usage: node run.mjs <prepared> <repo-root> <python-file> <out-json>");
  process.exit(2);
}
const [prepared, copyRoot, pyFile, outFile] = args;
const DIST = path.resolve(prepared, "pyodide") + path.sep;
const WHEELS = path.resolve(prepared, "wheels");
const PACKAGES = JSON.parse(fs.readFileSync(path.resolve(prepared, "packages.json"), "utf8"));

const fetchLog = [];
const realFetch = globalThis.fetch;
globalThis.fetch = async (input, init) => {
  const url = String(input?.url ?? input);
  fetchLog.push(url);
  if (/^https?:/i.test(url)) throw new Error(`NETWORK BLOCKED: ${url}`);
  return realFetch(input, init);
};

// Windows Node has no process.getuid/getgid; Pyodide's getuid syscall calls them
// under Node and dies (pyodide_fatal_error, found 2026-11-18). Shim to 0, which is
// what Emscripten reports outside Node (recalled, not checked). Harness only: Linux
// Node has the functions, so nothing is shimmed there (the result's `shimmed` says).
const shimmed = [];
for (const f of ["getuid", "getgid", "geteuid", "getegid"]) {
  if (typeof process[f] !== "function") { process[f] = () => 0; shimmed.push(f); }
}

// DL-6 at run time: every file in wheels/ must be a wheel the repository's
// requirements-acs.txt pins, by name, version and sha256. An unpinned, stale or edited
// wheel stops the run before Pyodide starts.
const norm = (s) => s.toLowerCase().replace(/[-_.]+/g, "-");
const pins = new Map(); // "name==version" -> Set(sha256)
let block = null;
for (const line of fs.readFileSync(path.join(copyRoot, "requirements-acs.txt"), "utf8").split(/\r?\n/)) {
  if (line && !/^\s/.test(line) && !line.startsWith("#")) {
    const [name, version] = line.split(/\s/)[0].split("==");
    block = version ? `${norm(name)}==${version}` : null;
    if (block && !pins.has(block)) pins.set(block, new Set());
  }
  const m = block && line.match(/--hash=sha256:([0-9a-f]{64})/);
  if (m) pins.get(block).add(m[1]);
}
const wheelErrors = [];
const wheelFiles = fs.readdirSync(WHEELS).sort();
for (const w of wheelFiles) {
  const [name, version] = w.split("-");
  const digest = createHash("sha256").update(fs.readFileSync(path.join(WHEELS, w))).digest("hex");
  const want = pins.get(`${norm(name)}==${version}`);
  if (!w.endsWith(".whl") || !want) wheelErrors.push(`${w}: not pinned in requirements-acs.txt`);
  else if (!want.has(digest)) wheelErrors.push(`${w}: sha256 ${digest} is not a pinned hash`);
}
if (wheelErrors.length) {
  fs.writeFileSync(outFile, JSON.stringify({ node: process.version, wheelErrors }, null, 2));
  console.error(JSON.stringify({ wheelErrors }));
  process.exit(1);
}

const before = fs.readdirSync(DIST).sort();
const { loadPyodide } = await import(pathToFileURL(path.join(DIST, "pyodide.mjs")).href);
const t0 = performance.now();
const pyodide = await loadPyodide({ indexURL: DIST, packageCacheDir: DIST });
const loadMs = performance.now() - t0;
const messages = [];
const loadErrors = [];
await pyodide.loadPackage(
  PACKAGES,
  { messageCallback: (m) => messages.push(m), errorCallback: (m) => loadErrors.push(String(m)) },
);
// loadPackage can resolve after a failed load (it reports through errorCallback), so
// stop here: a run on a partial package set would report harness faults as test results.
if (loadErrors.length) {
  fs.writeFileSync(outFile, JSON.stringify({ node: process.version, loadErrors, messages, fetchLog }, null, 2));
  console.error(JSON.stringify({ loadErrors, fetchLog }));
  process.exit(1);
}

function copyTree(hostDir, fsDir) {
  pyodide.FS.mkdirTree(fsDir);
  let n = 0;
  for (const ent of fs.readdirSync(hostDir, { withFileTypes: true })) {
    if (ent.name === "__pycache__" || ent.name.endsWith(".pyc")) continue;
    const h = path.join(hostDir, ent.name);
    const f = fsDir + "/" + ent.name;
    if (ent.isDirectory()) n += copyTree(h, f);
    else if (ent.isFile()) { pyodide.FS.writeFile(f, fs.readFileSync(h)); n += 1; }
  }
  return n;
}
const copied = {};
for (const d of ["guardian", "specification", "tests", "examples", "playground"]) copied[d] = copyTree(path.join(copyRoot, d), "/repo/" + d);
// The repository's top-level files too (pyproject.toml is pytest's rootdir and config,
// and tests read it), so a missing file is never mistaken for a browser incompatibility.
copied["<root files>"] = [];
for (const ent of fs.readdirSync(copyRoot, { withFileTypes: true })) {
  if (!ent.isFile()) continue;
  pyodide.FS.writeFile("/repo/" + ent.name, fs.readFileSync(path.join(copyRoot, ent.name)));
  copied["<root files>"].push(ent.name);
}
pyodide.FS.mkdirTree("/wheels");
for (const w of wheelFiles) pyodide.FS.writeFile("/wheels/" + w, fs.readFileSync(path.join(WHEELS, w)));

const src = fs.readFileSync(pyFile, "utf8");
let result, error = null;
try {
  result = await pyodide.runPythonAsync(src);
} catch (e) {
  error = String(e);
}
// The Python file's last expression should be a JSON string. Anything else is
// recorded as text, so the run's record (fetchLog, newDistFiles, ...) is still written.
let parsed = null, resultError = null;
if (result !== undefined && result !== null) {
  try {
    if (typeof result !== "string") throw new Error(`result is ${typeof result}, not a JSON string`);
    parsed = JSON.parse(result);
  } catch (e) {
    resultError = String(e);
    parsed = String(result).slice(0, 2000);
  }
  if (typeof result?.destroy === "function") result.destroy();
}
const after = fs.readdirSync(DIST).sort();
const out = {
  node: process.version, pyodide: pyodide.version, loadMs, shimmed, copied, messages,
  fetchLog, newDistFiles: after.filter((x) => !before.includes(x)),
  error, resultError, result: parsed,
};
fs.writeFileSync(outFile, JSON.stringify(out, null, 2));
console.log(JSON.stringify({ node: out.node, pyodide: out.pyodide, error, resultError, fetchLog, newDistFiles: out.newDistFiles }));
// A Python error, a result that isn't JSON, or any network attempt or new pyodide/ file
// fails the run, so a gate that reads only the exit code can't record a pass.
process.exitCode = error || resultError || fetchLog.some((u) => /^https?:/i.test(u)) || out.newDistFiles.length ? 1 : 0;
