// `@snarkrs/web/ceremony` and its worker, packed, in Chrome: what ceremony.mjs does in Node, in
// the page and through `CeremonyWorker`, the results held against snarkjs 0.8.1 and the Node
// package here. Then what only a page can show: that it stays responsive, that a worker ends when
// told, and that no wasm is fetched before it is used.
//
//   cd npm/web && scripts/build.sh && npm pack
//   node test/ceremony-browser.mjs --tarball snarkrs-web-0.3.0.tgz \
//     --snarkjs node_modules/snarkjs [--native ../snarkrs] [--key circuit.zkey ...]
//
// Each `--key` is contributed to in the worker, timed, with the page's longest pause.
import assert from 'node:assert/strict';
import { statSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { check, checkNoRandomness, CURVES, end, inputs, OPTIONS as PEERS, peers } from './ceremony-peers.mjs';
import { inPage, OPTIONS } from './page.mjs';

const { values } = parseArgs({
  options: { ...OPTIONS, ...PEERS, key: { type: 'string', multiple: true, default: [] } }
});
const both = peers(values);

const script = `
import '@snarkrs/web';
import * as page from '@snarkrs/web/ceremony';
import { CeremonyWorker } from '@snarkrs/web/ceremony-worker';
import { exercise, noRandomness, outcome, ENTROPY } from '/t/ceremony-cases.mjs';

const wasm = () => performance.getEntriesByType('resource').map((e) => e.name).filter((n) => n.endsWith('.wasm'));
const base64 = (bytes) => {
  let s = '';
  for (let i = 0; i < bytes.length; i += 32768) s += String.fromCharCode(...bytes.subarray(i, i + 32768));
  return btoa(s);
};
const packed = (x) => JSON.stringify(x, (_, v) => (v instanceof Uint8Array ? { bytes: base64(v) } : v));
const get = async (path) => new Uint8Array(await (await fetch(path)).arrayBuffer());
const files = async (curve) =>
  JSON.parse(await (await fetch('/f/' + curve)).text(), (_, v) =>
    typeof v?.bytes === 'string' ? Uint8Array.from(atob(v.bytes), (c) => c.charCodeAt(0)) : v);

/// The longest the page went without a turn of its event loop while \`work\` ran.
async function longestPause(work) {
  let [last, longest, running] = [performance.now(), 0, true];
  const turn = () => {
    const now = performance.now();
    longest = Math.max(longest, now - last);
    last = now;
    if (running) setTimeout(turn, 5);
  };
  turn();
  try { await work(); } finally { running = false; }
  turn();
  return longest;
}

window.exercise = async (curve) => {
  const before = wasm();
  const f = await files(curve);
  const direct = await exercise(page, f);
  const fetched = wasm();
  const none = await noRandomness(page, f);
  const w = new CeremonyWorker();
  const worker = await exercise(w, f);

  // Bytes changed once the call has returned, bytes moved, and bytes in a wider buffer.
  const bytes = f.zkey.slice();
  const [a, b, c] = [{ type: 'mem' }, { type: 'mem' }, { type: 'mem' }];
  const running = w.zKey.contribute(bytes, a, 'n');
  bytes.fill(0);
  await running;
  const moved = f.zkey.slice();
  await w.zKey.contribute(moved, b, 'n', ENTROPY, null, { transfer: true });
  const wide = new Uint8Array(f.zkey.length + 200);
  wide.set(f.zkey, 100);
  await w.zKey.contribute(wide.subarray(100, 100 + f.zkey.length), c, 'n');
  const init = (to) => page.zKey.verifyFromInit(f.init, f.ptau, to);
  const workerOnly = {
    changed: await init(a), moved: await init(b), movedLength: moved.length, wide: await init(c),
    wideLength: wide.length
  };

  // Closed with one call running and one behind it.
  const cut = [w.zKey.contribute(f.zkey, a, 'n'), w.zKey.verifyFromInit(f.init, f.ptau, f.zkey)].map(outcome);
  w.close();
  workerOnly.cut = await Promise.all([...cut, outcome(w.r1cs.info(f.r1cs))]);

  // A worker of the caller's, which has no crypto.
  const bare = new CeremonyWorker({ worker: new Worker('/t/no-crypto-worker.mjs', { type: 'module' }) });
  workerOnly.noCrypto = await outcome(bare.zKey.contribute(f.zkey, { type: 'mem' }, 'n', ENTROPY));
  workerOnly.stillThere = await outcome(bare.zKey.exportVerificationKey(f.zkey));
  bare.close();
  // One whose wasm is not there, and one whose script is not.
  const lost = new CeremonyWorker({ wasm: '/nowhere.wasm' });
  workerOnly.lost = await outcome(lost.r1cs.info(f.r1cs));
  lost.close();
  const dead = new CeremonyWorker({ worker: new Worker('/nowhere.js', { type: 'module' }) });
  workerOnly.dead = await outcome(dead.r1cs.info(f.r1cs));
  return packed({ before, fetched, direct, none, worker, workerOnly });
};

window.timed = async (i) => {
  const key = await get('/k/' + i);
  const w = new CeremonyWorker();
  await w.groth16.exportSolidityCallData(${JSON.stringify({ pi_a: ['1', '2'], pi_b: [['1', '2'], ['3', '4']], pi_c: ['1', '2'] })}, []);
  const [out, phases] = [{ type: 'mem' }, []];
  const t = performance.now();
  let ms;
  const pause = await longestPause(async () => {
    await w.zKey.contribute(key, out, 'timed', ENTROPY, null, {
      onProgress: ({ phase }) => { if (phases.at(-1)?.phase !== phase) phases.push({ phase, at: performance.now() - t }); }
    });
    ms = performance.now() - t;
  });
  w.close();
  return { ms, pause, phases, bytes: key.length, grew: out.data.length - key.length };
};
window.ready = true;`;

const mine = new Map();
const here = (file) => fileURLToPath(new URL(file, import.meta.url));
const route = (path) => {
  if (path === '/t/ceremony-cases.mjs') return here('ceremony-cases.mjs');
  if (path === '/t/no-crypto-worker.mjs') {
    return Buffer.from(
      "import './no-crypto.mjs';\nimport '/node_modules/@snarkrs/web/src/ceremony-worker.js';\n"
    );
  }
  if (path === '/t/no-crypto.mjs') {
    return Buffer.from("Object.defineProperty(self, 'crypto', { value: undefined });\n");
  }
  if (path.startsWith('/k/')) return values.key[Number(path.slice(3))];
  return mine.get(path);
};
const pack = (x) =>
  JSON.stringify(x, (_, v) => (v instanceof Uint8Array ? { bytes: Buffer.from(v).toString('base64') } : v));
const unpack = (text) =>
  JSON.parse(text, (_, v) => (typeof v?.bytes === 'string' ? new Uint8Array(Buffer.from(v.bytes, 'base64')) : v));

await inPage(values, script, route, async ({ evaluate }) => {
  for (const which of CURVES) {
    const { curve } = which;
    const f = await inputs(both, which);
    mine.set(`/f/${curve}`, Buffer.from(pack(f)));
    const { before, fetched, direct, none, worker, workerOnly } = unpack(
      await evaluate(`exercise(${JSON.stringify(curve)})`)
    );
    if (which === CURVES[0]) assert.deepEqual(before, [], 'wasm was fetched before a call');
    assert.ok(fetched.length === 1 && /ceremony/.test(fetched[0]), `fetched ${fetched}`);
    await check(both, f, direct);
    checkNoRandomness(none);
    await check(both, f, worker);
    const { cut, noCrypto, stillThere, lost, dead, ...rest } = workerOnly;
    assert.deepEqual(rest, {
      changed: true, moved: true, movedLength: 0, wide: true, wideLength: f.zkey.length + 200
    });
    for (const { error } of cut) assert.match(error ?? '(settled)', /this CeremonyWorker is closed/);
    assert.match(noCrypto.error ?? '(accepted)', /no system entropy/);
    assert.equal(stillThere.value?.curve, curve);
    assert.match(lost.error ?? '(loaded)', /fetching .*nowhere\.wasm: HTTP 404/);
    assert.match(dead.error ?? '(started)', /ceremony worker failed/);
    console.log(`${curve}: ok in the page and in the worker`);
  }
  for (const [i, key] of values.key.entries()) {
    const { ms, pause, phases, bytes, grew } = await evaluate(`timed(${i})`);
    assert.equal(bytes, statSync(key).size);
    assert.ok(grew > 0 && grew < 4096, `the key grew by ${grew} bytes`);
    console.log(`${key}: ${(bytes / 1e6).toFixed(1)} MB contributed to in ${(ms / 1000).toFixed(1)} s, ` +
      `the page's longest pause ${pause.toFixed(0)} ms`);
    for (const { phase, at } of phases) console.log(`  ${(at / 1000).toFixed(1)} s  ${phase}`);
  }
});
if (!both.native) console.log('no --native: not held against the Node package');
await end(both);
console.log('\nthe packed ceremony module agrees with its peers');
