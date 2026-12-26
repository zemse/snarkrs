// The files the ceremony tests start from, made by snarkjs, and what `exercise`
// (ceremony-cases.mjs) brought back held against snarkjs and the Node package.

import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { ENTROPY } from './ceremony-cases.mjs';

const require = createRequire(import.meta.url);
const fuzz = fileURLToPath(new URL('../../../fuzz/', import.meta.url));

export const CURVES = [
  { curve: 'bn128', file: 'bn254' },
  { curve: 'bls12381', file: 'bls12_381' }
];
export const OPTIONS = { snarkjs: { type: 'string' }, native: { type: 'string' } };

const mem = () => ({ type: 'mem' });
const quiet = { debug() {}, info() {}, warn() {}, error() {} };
const bytes = (path) => new Uint8Array(readFileSync(path));

/// `--snarkjs` is the directory of the snarkjs 0.8.1 package. `--native` is npm/snarkrs with its
/// addon built, and without it those checks are skipped.
export function peers({ snarkjs, native }) {
  assert.ok(snarkjs, '--snarkjs is the directory of the snarkjs 0.8.1 package');
  const dir = resolve(snarkjs);
  assert.equal(JSON.parse(readFileSync(join(dir, 'package.json'), 'utf8')).version, '0.8.1');
  const found = native ? resolve(native) : undefined;
  if (found) assert.ok(existsSync(join(found, 'index.js')), `${found} is not npm/snarkrs`);
  return { snarkjs: require(join(dir, 'build/main.cjs')), native: found && require(join(found, 'index.js')) };
}

/// Where section `id` of a binfile starts.
function sectionAt(file, id) {
  const view = new DataView(file.buffer, file.byteOffset, file.length);
  for (let at = 12; at < file.length; at += 12 + Number(view.getBigUint64(at + 4, true))) {
    if (view.getUint32(at, true) === id) return at + 12;
  }
  throw new Error(`no section ${id}`);
}

/// tiny_mul's files on one curve, its key contributed to by snarkjs.
export async function inputs({ snarkjs }, { curve, file }) {
  const seed = (kind, name = `tiny_mul_${file}`) => join(fuzz, 'seeds', kind, name);
  const json = (kind, name) => JSON.parse(readFileSync(seed(kind, name), 'utf8'));
  const { powersOfTau, zKey } = snarkjs;
  const c = await snarkjs.curves.getCurveFromName(curve);
  const [p0, rawPtau, ptau, challenge, init, zkey] = [mem(), mem(), mem(), mem(), mem(), mem()];
  const r1cs = bytes(seed('r1cs'));
  await powersOfTau.newAccumulator(c, 4, p0);
  await powersOfTau.contribute(p0, rawPtau, 'theirs', 'x');
  await powersOfTau.exportChallenge(rawPtau, challenge);
  await powersOfTau.preparePhase2(rawPtau, ptau);
  await zKey.newZKey(r1cs, ptau, init);
  await zKey.contribute(init, zkey, 'theirs', 'y');
  const badPoint = zkey.data.slice();
  badPoint[sectionAt(badPoint, 8)] ^= 1;
  return {
    curve,
    r1cs,
    rawPtau: rawPtau.data,
    ptau: ptau.data,
    challenge: challenge.data,
    init: init.data,
    zkey: zkey.data,
    badPoint,
    wtns: bytes(seed('wtns')),
    proof: json('json_proof'),
    publicSignals: json('json_public', 'tiny_mul')
  };
}

const TRUE = [/^init /, /^r1cs /, /^ptau /, /^theirs$/, /^array buffer$/, /^witness$/];
const REFUSED = {
  'key short of a byte': /contributing to the zkey: /,
  'key cut in half': /contributing to the zkey: /,
  'key of 40 bytes': /contributing to the zkey: /,
  'empty key': /too short/,
  'key of 2^32 sections': /contributing to the zkey: /,
  'key with a bad point': /not in the prime-order subgroup|not on the curve/,
  'ptau for a key': /not a zkey file/,
  'r1cs for a key': /verifying the zkey: not a zkey file/,
  'r1cs for a ptau': /verifying the ptau: not a ptau file/,
  'cut circuit': /opening the r1cs: /,
  'cut key exported': /exporting from the zkey: /,
  'challenge of another curve': /contributing to the challenge: /,
  'no such curve': /Curve not supported: secp256k1/,
  'unblinded key': /gamma/,
  'beacon of odd length': /invalid beacon hash/,
  'beacon of 2^9 rounds': /between 10 and 63/,
  'proof that is no JSON': /reading the proof/,
  path: /the old zkey must be a Uint8Array/,
  'output path': /the new zkey must be \{type: 'mem'\}/,
  'entropy of another type': /entropy must be a string/,
  'gpu backend': /runs on the CPU/,
  logger: /logger must have/,
  'curve of nothing': /curve must be/
};

export async function check({ snarkjs, native }, f, out) {
  // Every contribution made, by both verifiers: snarkjs' and, natively, ours.
  const { r1cs: r, ptau, init } = f;
  const keys = Object.entries(out.files).filter(([name]) => name !== 'ptau' && name !== 'response');
  assert.equal(keys.length, 7);
  for (const [name, key] of keys) {
    assert.equal(await snarkjs.zKey.verifyFromInit(init, ptau, key, quiet), true, `snarkjs: ${name}`);
    assert.equal(await snarkjs.zKey.verifyFromR1cs(r, ptau, key, quiet), true, `snarkjs: ${name}`);
    if (native) assert.equal(await native.zKey.verifyFromR1cs(r, ptau, key), true, `native: ${name}`);
  }
  assert.notDeepEqual(out.files.one, out.files.again, 'one string gave one key twice');
  assert.notDeepEqual(out.files.a, out.files.b);
  for (const [name, hash] of Object.entries(out.hashes)) {
    if (name === 'response') assert.equal(hash ?? undefined, undefined);
    else assert.equal(hash.length, 64, `${name}: hash`);
  }
  // Phase 1, the response taken back into the file its challenge came from.
  const [imported, beaconed] = [mem(), mem()];
  assert.equal(await snarkjs.powersOfTau.verify(out.files.ptau, quiet), true);
  await snarkjs.powersOfTau.importResponse(f.rawPtau, out.files.response, imported, 'ours', true);
  assert.equal(await snarkjs.powersOfTau.verify(imported, quiet), true);
  if (native) assert.equal(await native.powersOfTau.verify(imported), true);

  // The steps without randomness are snarkjs' bytes.
  await snarkjs.zKey.beacon(out.files.one, beaconed, 'end', '0102030405060708090a0b0c0d0e0f10', 10);
  assert.deepEqual(out.files.beacon, beaconed.data);
  assert.deepEqual(out.vkey, await snarkjs.zKey.exportVerificationKey(out.files.beacon));
  assert.equal(
    out.calldata,
    await snarkjs.groth16.exportSolidityCallData(f.proof, f.publicSignals)
  );
  assert.equal(out.unblinded.vk_gamma_2.join(), out.unblinded.vk_delta_2.join());
  assert.match(out.solidity, /function verifyProof\(/);
  assert.equal(out.info.curve.name, f.curve);
  assert.equal(out.info.prime, out.info.curve.r);
  if (native) {
    assert.deepEqual(out.vkey, await native.zKey.exportVerificationKey(out.files.beacon));
    assert.equal(out.solidity, await native.zKey.exportSolidityVerifier(f.zkey));
    assert.equal(out.calldata, await native.groth16.exportSolidityCallData(f.proof, f.publicSignals));
    const info = await native.r1cs.info(f.r1cs);
    const { name, q, r } = info.curve;
    assert.deepEqual(out.info, {
      ...info, prime: String(info.prime), curve: { name, q: String(q), r: String(r) }
    });
  }

  for (const [label, verdict] of Object.entries(out.verdicts)) {
    assert.ok(TRUE.some((t) => t.test(label)));
    assert.equal(verdict, true, label);
  }
  for (const [label, verdict] of Object.entries(out.no)) assert.equal(verdict, false, label);
  assert.deepEqual(Object.keys(out.refused), Object.keys(REFUSED));
  for (const [label, { error, isError, wrote }] of Object.entries(out.refused)) {
    assert.match(error ?? '(accepted)', REFUSED[label], label);
    assert.ok(isError && !wrote, label);
    assert.ok(!error.includes(ENTROPY), `${label}: the entropy is in the message`);
  }

  const said = out.lines.join('\n');
  assert.ok(!said.includes(ENTROPY), 'the entropy was logged');
  for (const line of [/info: Contribution Hash: \n\t\t[0-9a-f]{8} /, /info: ZKey Ok!/, /info: Powers of Tau Ok!/,
    /info: WITNESS CHECKING STARTED/, /error: /, /debug: vars /]) {
    assert.match(said, line);
  }
  assert.ok(out.progress.length > 4);
  for (const { phase, done, total } of out.progress) {
    assert.ok(phase.length > 0 && !phase.includes(ENTROPY));
    assert.ok(done >= 0 && (total === undefined || done <= total), `${phase}: ${done} of ${total}`);
  }
}

/// `noRandomness`' outcomes: an error each time, and nothing weaker in its place.
export function checkNoRandomness(out) {
  const { wrote, after, ...calls } = out;
  assert.equal(Object.keys(calls).length, 8);
  for (const [label, { error, isError }] of Object.entries(calls)) {
    assert.match(error ?? '(accepted)', /no system entropy/, label);
    assert.ok(isError && !error.includes(ENTROPY), label);
  }
  assert.equal(wrote, false);
  assert.deepEqual(after, { value: true });
}

/// snarkjs' curves keep worker threads until they are ended.
export async function end({ snarkjs }) {
  for (const { curve } of CURVES) await (await snarkjs.curves.getCurveFromName(curve)).terminate();
}
