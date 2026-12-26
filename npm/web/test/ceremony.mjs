// `@snarkrs/web/ceremony` in Node, on both curves, against snarkjs 0.8.1 and the Node package.
//
//   npm/web/scripts/build.sh
//   node npm/web/test/ceremony.mjs --snarkjs node_modules/snarkjs [--native ../snarkrs]
//     [--package <an unpacked tarball, this tree's npm/web by default>]
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { parseArgs } from 'node:util';
import { exercise, noRandomness, outcome } from './ceremony-cases.mjs';
import { check, checkNoRandomness, CURVES, end, inputs, OPTIONS, peers } from './ceremony-peers.mjs';

const { values } = parseArgs({ options: { ...OPTIONS, package: { type: 'string' } } });
const both = peers(values);
const pkg = resolve(values.package ?? fileURLToPath(new URL('..', import.meta.url)));
const wasm = readFileSync(join(pkg, 'dist/ceremony/snarkrs_web_ceremony_bg.wasm'));
const src = (file) => pathToFileURL(join(pkg, 'src', file)).href;

/// The module with its memory held to `pages` past what it starts with, so that allocations
/// fail. Its one memory has no maximum, which is flag 0 and the minimum.
function capped(wasm, pages) {
  let at = 8;
  const leb = () => {
    let [n, shift, b] = [0, 0, 0];
    do {
      b = wasm[at++];
      n += (b & 127) * 2 ** shift;
      shift += 7;
    } while (b & 128);
    return n;
  };
  const enc = (n) => (n < 128 ? [n] : [(n & 127) | 128, ...enc(n >>> 7)]);
  while (at < wasm.length) {
    const start = at;
    const id = wasm[at++];
    const size = leb();
    const end = at + size;
    if (id === 5) {
      assert.deepEqual([wasm[at++], wasm[at++]], [1, 0], 'one memory without a maximum');
      const min = leb();
      const body = [1, 1, ...enc(min), ...enc(min + pages)];
      return Buffer.concat([wasm.subarray(0, start), Buffer.from([5, ...enc(body.length), ...body]), wasm.subarray(end)]);
    }
    at = end;
  }
  throw new Error('no memory section');
}

// The memory of each of the module's instances, to see what a call leaves in it.
const memories = [];
const { instantiate } = WebAssembly;
WebAssembly.instantiate = async (...given) => {
  const instance = await instantiate(...given);
  if (instance.exports?.zkey_contribute) memories.push(instance.exports.memory);
  return instance;
};
const clean = () => {
  assert.ok(memories.length > 0);
  for (const { buffer } of memories.splice(0)) {
    assert.ok(new Uint8Array(buffer).every((b) => b === 0), 'a call left something in its memory');
  }
};

const api = await import(src('ceremony.js'));
// Where fetch cannot read it: an error that says so, and the next call tries again.
await assert.rejects(api.load({ wasm: 'http://127.0.0.1:1/' }), Error);
await assert.rejects(api.load({ wasm: new Uint8Array(4) }), WebAssembly.CompileError);
await api.load({ wasm });
let last;
for (const which of CURVES) {
  const f = await inputs(both, which);
  await check(both, f, await exercise(api, f));
  checkNoRandomness(await noRandomness(api, f));
  clean();
  console.log(`${which.curve}: ok`);
  last = f;
}

// Out of memory: an allocation that fails traps, which is an error of that call alone.
const small = await import(`${src('ceremony-run.js')}?small`);
await small.load({ wasm: capped(wasm, 1) });
const key = await outcome(small.run('zkey_contribute', [last.zkey], ['n', 'e']));
assert.match(key.error, /does not fit|the ceremony's wasm stopped \(unreachable.*most likely out of memory/);
console.log(`no memory left: ${key.error}`);
const args = [JSON.stringify(last.proof), JSON.stringify(last.publicSignals)];
for (const _ of [1, 2]) {
  assert.match((await small.run('solidity_calldata', [], args)).value, /^\[/);
}
clean();

if (!both.native) console.log('no --native: not held against the Node package');
await end(both);
console.log('\nthe ceremony module agrees with its peers');
