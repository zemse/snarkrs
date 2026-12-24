// Checks `calculateWitness` against `snarkjs wtns calculate`, byte for byte, in Node.
//
// For each artifact directory (input.json and circom's `<name>_js/<name>.wasm`): the input as
// it is, the same input spelled as bigints, hex, negatives and flat arrays, and one value
// changed, which has to give snarkjs' bytes or fail where snarkjs fails. Then the refusals.
//
//   node test/witness.mjs ../../bench/artifacts/{tiny_mul,js_2x2_d16,sha256} \
//     ../../bench/artifacts-bls12381/{tiny_mul,js_2x2_d16,sha256} [--circom1 ../../bench/artifacts/tornado]
//
// SNARKJS overrides the snarkjs binary.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { existsSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { homedir, tmpdir } from 'node:os';
import { join } from 'node:path';
import { parseArgs } from 'node:util';
import { calculateWitness } from '../src/witness.js';

const { values, positionals: dirs } = parseArgs({
  allowPositionals: true,
  options: { circom1: { type: 'string' } }
});
assert.ok(dirs.length, 'give artifact directories');
const snarkjs =
  process.env.SNARKJS ?? join(homedir(), '.npm/_npx/ee57ba8622dd4899/node_modules/.bin/snarkjs');
const scratch = mkdtempSync(join(tmpdir(), 'snarkrs-witness-test-'));

function wasmOf(dir) {
  const js = readdirSync(dir).find((f) => f.endsWith('_js'));
  const path = js ? join(dir, js, `${js.slice(0, -3)}.wasm`) : join(dir, 'circuit.wasm');
  assert.ok(existsSync(path), `${path} is missing`);
  return path;
}

/// snarkjs' `.wtns` bytes, or null when it fails.
function reference(wasmPath, input) {
  const [json, wtns] = [join(scratch, 'input.json'), join(scratch, 'witness.wtns')];
  writeFileSync(json, JSON.stringify(input));
  rmSync(wtns, { force: true });
  try {
    execFileSync(snarkjs, ['wtns', 'calculate', wasmPath, json, wtns], { stdio: 'pipe' });
    return readFileSync(wtns);
  } catch {
    return null;
  }
}

const map = (v, f) => (Array.isArray(v) ? v.map((x) => map(x, f)) : f(v));
const each = (input, f) => Object.fromEntries(Object.entries(input).map(([k, v]) => [k, f(v)]));
const same = (got, want, label) => assert.equal(Buffer.compare(got, want), 0, `${label}: bytes differ`);

try {
  for (const dir of dirs) {
    const path = wasmOf(dir);
    const wasm = readFileSync(path);
    const input = JSON.parse(readFileSync(join(dir, 'input.json'), 'utf8'));
    const want = reference(path, input);
    assert.ok(want, `${dir}: snarkjs refused input.json`);
    // The prime is in the witness header, after `n8`.
    const prime = BigInt(`0x${Buffer.from(want.subarray(28, 60)).reverse().toString('hex')}`);
    const curve = prime >> 254n ? 'bls12381' : 'bn128';

    const module = await WebAssembly.compile(wasm);
    same(await calculateWitness({ input, wasm }, curve), want, `${dir} as given`);
    const spellings = {
      bigint: (x) => BigInt(x),
      hex: (x) => `0x${BigInt(x).toString(16)}`,
      negative: (x) => BigInt(x) - prime,
      'negative string': (x) => String(BigInt(x) - prime)
    };
    for (const [name, f] of Object.entries(spellings)) {
      const spelled = each(input, (v) => map(v, f));
      same(await calculateWitness({ input: spelled, wasm: module }), want, `${dir} as ${name}`);
    }
    const flat = each(input, (v) => (Array.isArray(v) ? v.flat(Infinity) : [v]));
    same(await calculateWitness({ input: flat, wasm: module }), want, `${dir} flat`);

    let bumped = false;
    const changed = each(input, (v) =>
      map(v, (x) => (bumped ? x : ((bumped = true), String(BigInt(x) + 1n))))
    );
    const changedWant = reference(path, changed);
    if (changedWant) {
      same(await calculateWitness({ input: changed, wasm: module }), changedWant, `${dir} changed`);
    } else {
      await assert.rejects(calculateWitness({ input: changed, wasm: module }), /witness: an assert failed: /);
      // A failed witness leaves nothing behind.
      same(await calculateWitness({ input, wasm: module }), want, `${dir} after a failure`);
    }

    const [first, ...rest] = Object.keys(input);
    const without = Object.fromEntries(rest.map((k) => [k, input[k]]));
    const refuse = (input, error, c) => assert.rejects(calculateWitness({ input, wasm: module }, c), error);
    await refuse(without, /the input sets \d+ of the circuit's \d+ input values; a signal is missing/);
    await refuse({ ...input, nope: 1 }, /the circuit has no input signal "nope"/);
    await refuse({ ...input, [first]: [input[first], 1].flat(Infinity) }, /takes \d+ values?, got \d+/);
    await refuse({ ...input, [first]: [] }, /takes \d+ values?, got 0/);
    for (const [bad, error] of [
      ['', /not a decimal or 0x number/], ['1.5', /not a decimal/], [1.5, /not an integer/],
      [2 ** 60, /past 2\^53/], [null, /is null, not a number/], [undefined, /of type undefined/]
    ]) {
      let done = false;
      const swap = (x) => (done ? x : ((done = true), bad));
      await refuse({ ...input, [first]: map(input[first], swap) }, error);
    }
    const other = curve === 'bn128' ? 'bls12381' : 'bn128';
    await refuse(input, new RegExp(`compiled for ${curve} and the key is ${other}`), other);
    console.log(`${dir} (${curve}): ${want.length} bytes equal, ${changedWant ? 'changed input equal' : 'failed assert matches'}, refusals ok`);
  }

  // `(module)`, a wasm file that is no circuit.
  const empty = new Uint8Array([0, 0x61, 0x73, 0x6d, 1, 0, 0, 0]);
  await assert.rejects(calculateWitness({ input: {}, wasm: empty }), /not a circom 2 witness calculator/);
  await assert.rejects(calculateWitness({ input: {}, wasm: new Uint8Array(4) }), /does not compile/);
  await assert.rejects(calculateWitness({ input: {}, wasm: 'circuit.wasm' }), /wasm must be/);
  await assert.rejects(calculateWitness({ wasm: empty }), /input must be an object/);
  if (values.circom1) {
    const wasm = readFileSync(wasmOf(values.circom1));
    await assert.rejects(calculateWitness({ input: {}, wasm }), /circom 1 output/);
    console.log(`${values.circom1}: refused as circom 1`);
  }
} finally {
  rmSync(scratch, { recursive: true, force: true });
}
console.log('\nall witnesses match snarkjs');
