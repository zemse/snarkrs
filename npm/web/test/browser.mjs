// Proves with the packed `@snarkrs/web` in Chrome and checks every proof with snarkjs.
//
// In a page of page.mjs', proves each artifact `--reps` times through `Prover`, then through
// `ProverWorker`. Every proof goes through `Prover.verify` in the page and `snarkjs groth16
// verify` here. Both also prove from input.json and circuit.wasm, and report their stages to
// `onProgress`.
//
//   cd npm/web && scripts/build.sh && npm pack
//   node test/browser.mjs --tarball snarkrs-web-0.3.0.tgz \
//     --bn254 ../../bench/artifacts/sha256 --bls12381 ../../bench/artifacts-bls12381/sha256
//
// An artifact directory holds circuit.zkey, circuit.wtns, vkey.json, input.json and circom's
// `<name>_js/<name>.wasm`. SNARKJS overrides
// the snarkjs binary; --headed shows the window when headless Chrome has no adapter.
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdirSync, readFileSync, readdirSync, writeFileSync, existsSync } from 'node:fs';
import { homedir } from 'node:os';
import { join, resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { inPage, OPTIONS } from './page.mjs';

const { values } = parseArgs({
  options: {
    ...OPTIONS,
    bn254: { type: 'string' },
    bls12381: { type: 'string' },
    reps: { type: 'string', default: '5' }
  }
});
assert.ok(values.bn254 || values.bls12381, 'give --bn254 and/or --bls12381 artifact directories');
const reps = Number(values.reps);
const snarkjs =
  process.env.SNARKJS ?? join(homedir(), '.npm/_npx/ee57ba8622dd4899/node_modules/.bin/snarkjs');

const artifacts = {};
for (const curve of ['bn254', 'bls12381']) {
  if (!values[curve]) continue;
  const dir = resolve(values[curve]);
  for (const f of ['circuit.zkey', 'circuit.wtns', 'vkey.json', 'input.json']) {
    assert.ok(existsSync(join(dir, f)), `${dir}/${f} is missing`);
  }
  const js = readdirSync(dir).find((f) => f.endsWith('_js'));
  assert.ok(js, `${dir} has no circom output directory`);
  artifacts[curve] = { dir, wasm: join(dir, js, `${js.slice(0, -3)}.wasm`) };
}

const script = `
import { Prover } from '@snarkrs/web';
import { ProverWorker } from '@snarkrs/web/worker';
window.run = async (curves, reps) => {
  const out = { supported: Prover.supported(), runs: {} };
  for (const curve of curves) {
    const get = async (f) => new Uint8Array(await (await fetch('/a/' + curve + '/' + f)).arrayBuffer());
    const zkey = await get('circuit.zkey');
    const wtns = await get('circuit.wtns');
    const vkey = await (await fetch('/a/' + curve + '/vkey.json')).json();
    const input = await (await fetch('/a/' + curve + '/input.json')).json();
    const wasm = await get('circuit.wasm');
    const failure = (p) => p.then(() => null, (e) => String(e.message));
    const listen = (events) => (e) => events.push(e);
    const progress = { load: [], wtns: [], input: [], workerLoad: [], workerWtns: [], workerInput: [] };
    let t = performance.now();
    const prover = await Prover.load(zkey, { onProgress: listen(progress.load) });
    const loadMs = performance.now() - t;
    let second = null;
    try { await Prover.load(zkey); } catch (e) { second = String(e.message); }
    const proves = [];
    for (let i = 0; i < reps; i++) {
      t = performance.now();
      const r = await prover.prove(wtns);
      const ms = performance.now() - t;
      proves.push({ ms, ...r, verified: await Prover.verify(vkey, r.publicSignals, r.proof) });
    }
    const last = proves[proves.length - 1];
    const bumped = [String(BigInt(last.publicSignals[0]) + 1n), ...last.publicSignals.slice(1)];
    const tampered = await Prover.verify(vkey, bumped, last.proof);
    const extra = {};
    const check = async (label, r) =>
      (extra[label] = { ...r, verified: await Prover.verify(vkey, r.publicSignals, r.proof) });
    const thrower = () => { throw new Error('from the listener'); };
    await check('listening', await prover.prove(wtns, { onProgress: listen(progress.wtns) }));
    await check('throwing listener', await prover.prove(wtns, { onProgress: thrower }));
    await check('from input', await prover.prove({ input, wasm }, { onProgress: listen(progress.input) }));
    await check('from input, compiled', await prover.prove({ input, wasm: await WebAssembly.compile(wasm) }));
    const refused = {
      signal: await failure(prover.prove({ input: { ...input, nope: 1 }, wasm })),
      wasm: await failure(prover.prove({ input }))
    };
    for (const other of curves.filter((c) => c !== curve)) {
      const theirs = {
        input: await (await fetch('/a/' + other + '/input.json')).json(),
        wasm: new Uint8Array(await (await fetch('/a/' + other + '/circuit.wasm')).arrayBuffer())
      };
      refused.curve = await failure(prover.prove(theirs));
    }
    await check('after refusals', await prover.prove(wtns));
    await check('closed while proving', await prover.prove(wtns, {
      onProgress: ({ stage }) => { if (stage === 'msm') prover.close(); }
    }));
    refused.closed = await failure(prover.prove(wtns));
    const reloaded = await Prover.load(zkey);
    await check('loaded again', await reloaded.prove(wtns));
    reloaded.close();
    t = performance.now();
    const pw = await ProverWorker.load(zkey, { onProgress: listen(progress.workerLoad) });
    const workerLoadMs = performance.now() - t;
    t = performance.now();
    const wr = await pw.prove(wtns);
    const workerProveMs = performance.now() - t;
    const workerVerified = await pw.verify(vkey, wr.publicSignals, wr.proof);
    await check('worker listening', await pw.prove(wtns, { onProgress: listen(progress.workerWtns) }));
    await check('worker throwing listener', await pw.prove(wtns, { onProgress: thrower }));
    await check('worker from input', await pw.prove({ input, wasm }, { onProgress: listen(progress.workerInput) }));
    refused.workerSignal = await failure(pw.prove({ input: { ...input, nope: 1 }, wasm }));
    refused.workerListener = await failure(pw.prove(wtns, { onProgress: 1 }));
    await pw.close();
    out.runs[curve] = { curve: prover.curve, info: prover.info, loadMs, second, tampered, proves,
      extra, refused, progress,
      worker: { loadMs: workerLoadMs, proveMs: workerProveMs, verified: workerVerified, ...wr } };
  }
  return out;
};
window.ready = true;`;

const route = (path) => {
  const m = path.match(/^\/a\/(bn254|bls12381)\/(circuit\.zkey|circuit\.wtns|circuit\.wasm|vkey\.json|input\.json)$/);
  if (!m || !artifacts[m[1]]) return undefined;
  const { dir, wasm } = artifacts[m[1]];
  return m[2] === 'circuit.wasm' ? wasm : join(dir, m[2]);
};

let failed = false;
await inPage(values, script, route, async ({ evaluate, site }) => {
  const result = await evaluate(`run(${JSON.stringify(Object.keys(artifacts))}, ${reps})`);
  assert.ok(result.supported, 'Prover.supported() is false');

  const scratch = join(site, 'verify');
  mkdirSync(scratch);
  const check = (curve, vkeyPath, r, label) => {
    writeFileSync(join(scratch, 'proof.json'), JSON.stringify(r.proof));
    writeFileSync(join(scratch, 'public.json'), JSON.stringify(r.publicSignals));
    let ok = true;
    try {
      const out = execFileSync(snarkjs, ['groth16', 'verify', vkeyPath, join(scratch, 'public.json'), join(scratch, 'proof.json')], { encoding: 'utf8' });
      ok = /OK!/.test(out);
    } catch {
      ok = false;
    }
    if (!ok || !r.verified) failed = true;
    return `${label}: Prover.verify ${r.verified ? 'ok' : 'FAILED'}, snarkjs ${ok ? 'ok' : 'FAILED'}`;
  };
  for (const [curve, run] of Object.entries(result.runs)) {
    const vkeyPath = join(artifacts[curve].dir, 'vkey.json');
    const expected = JSON.parse(readFileSync(vkeyPath, 'utf8')).curve;
    console.log(`\n${curve} (${run.curve}, vkey ${expected}): load ${run.loadMs.toFixed(0)} ms`);
    if (run.curve !== expected) failed = true;
    if (!/already loaded/.test(run.second ?? '')) {
      failed = true;
      console.log(`  a second load of the same curve did not throw: ${run.second}`);
    }
    if (run.tampered !== false) {
      failed = true;
      console.log(`  Prover.verify accepted a tampered public signal: ${run.tampered}`);
    }
    run.proves.forEach((p, i) => {
      console.log(`  prove ${i + 1}: ${p.ms.toFixed(0)} ms  ${check(curve, vkeyPath, p, 'verify')}`);
    });
    for (const [label, r] of Object.entries(run.extra)) {
      assert.deepEqual(r.publicSignals, run.proves[0].publicSignals, `${label}: public signals`);
      console.log(`  ${check(curve, vkeyPath, r, label)}`);
    }
    const load = ['wasm', 'device', 'parse', 'upload', 'done'];
    const prove = ['parse', 'quotient', 'msm', 'assemble', 'done'];
    const stages = {
      load, wtns: prove, input: ['witness', ...prove],
      workerLoad: load, workerWtns: prove, workerInput: ['witness', ...prove]
    };
    for (const [call, events] of Object.entries(run.progress)) {
      assert.deepEqual(events.map((e) => e.stage), stages[call], `${call}: stages`);
      assert.ok(events.every((e) => e.phase === (/load/i.test(call) ? 'load' : 'prove')));
      assert.ok(events.every((e, i) => e.elapsedMs >= (events[i - 1]?.elapsedMs ?? 0)), `${call}: clock`);
      console.log(`  ${call}: ${events.map((e) => `${e.stage} ${e.elapsedMs.toFixed(0)}`).join(', ')} ms`);
    }
    assert.match(run.refused.signal, /no input signal "nope"/);
    assert.match(run.refused.workerSignal, /no input signal "nope"/);
    assert.match(run.refused.wasm, /wasm must be/);
    assert.match(run.refused.workerListener, /onProgress must be a function/);
    assert.match(run.refused.closed, /this Prover is closed/);
    if ('curve' in run.refused) assert.match(run.refused.curve, /compiled for \w+ and the key is/);
    const warm = run.proves.slice(1).map((p) => p.ms);
    if (warm.length) {
      const med = warm.sort((a, b) => a - b)[Math.floor(warm.length / 2)];
      console.log(`  first ${run.proves[0].ms.toFixed(0)} ms, warm median ${med.toFixed(0)} ms`);
    }
    console.log(`  worker: load ${run.worker.loadMs.toFixed(0)} ms, prove ${run.worker.proveMs.toFixed(0)} ms  ${check(curve, vkeyPath, run.worker, 'verify')}`);
  }
});
if (failed) {
  console.error('\nFAILED');
  process.exit(1);
}
console.log('\nall proofs verified');
