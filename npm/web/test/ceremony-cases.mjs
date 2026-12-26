// What the ceremony tests do with `@snarkrs/web/ceremony`, in Node and in a page alike: every
// call once, then what each refuses. It only collects; ceremony-peers.mjs says what is right.

export const BEACON = '0102030405060708090a0b0c0d0e0f10';
export const ENTROPY = 'not to be seen anywhere';

const mem = () => ({ type: 'mem' });
const flip = (bytes, at) => {
  const out = bytes.slice();
  out[at < 0 ? out.length + at : at] ^= 1;
  return out;
};

/// The value of a call or the message it rejected with, and whether that was an Error.
export const outcome = (call) =>
  call.then((value) => ({ value }), (e) => ({ error: String(e.message), isError: e instanceof Error }));

/// `api` over `f`, one circuit's files on one curve (ceremony-peers.mjs' `inputs`).
export async function exercise(api, f) {
  const { groth16, zKey, powersOfTau, r1cs, wtns } = api;
  const lines = [];
  const at = (level) => (line) => void lines.push(`${level}: ${line}`);
  const logger = { debug: at('debug'), info: at('info'), warn: at('warn'), error: at('error') };
  const progress = [];
  const listening = { onProgress: (p) => progress.push(p) };
  const out = { lines, progress, files: {}, hashes: {}, verdicts: {}, refused: {} };
  const write = async (name, call) => {
    const to = mem();
    out.hashes[name] = await call(to);
    out.files[name] = to.data;
    return to;
  };

  // Phase 2, a step from bytes and one from `{type: 'mem'}`, and one onto its own input.
  const one = await write('one', (to) => zKey.contribute(f.zkey, to, 'one', ENTROPY, logger, listening));
  const again = await write('again', (to) => zKey.contribute(f.zkey, to, 'one', ENTROPY));
  await write('silent', (to) => zKey.contribute(one, to));
  const beacon = await write('beacon', (to) => zKey.beacon(one, to, 'end', BEACON, 10, logger));
  await zKey.contribute(again, again, 'two', ENTROPY, null, { onProgress: () => { throw new Error('mine'); } });
  out.files.twice = again.data;

  for (const [name, file] of Object.entries(out.files)) {
    out.verdicts[`init ${name}`] = await zKey.verifyFromInit(f.init, f.ptau, file, logger);
    out.verdicts[`r1cs ${name}`] = await zKey.verifyFromR1cs(f.r1cs, f.ptau, file, null, { check: 'random' });
  }
  out.verdicts['theirs'] = await zKey.verifyFromR1cs(f.r1cs, f.ptau, f.zkey, logger, listening);
  out.verdicts['array buffer'] = await zKey.verifyFromInit(f.init.slice().buffer, f.ptau, f.zkey);

  // Phase 1.
  await write('ptau', (to) => powersOfTau.contribute(f.rawPtau, to, 'one', ENTROPY, logger, listening));
  await write('response', (to) => powersOfTau.challengeContribute(f.curve, f.challenge, to, ENTROPY, logger));
  out.verdicts['ptau ours'] = await powersOfTau.verify(out.files.ptau, logger, listening);
  out.verdicts['ptau theirs'] = await powersOfTau.verify(f.ptau);

  // What only reads.
  out.vkey = await zKey.exportVerificationKey(beacon);
  out.solidity = await zKey.exportSolidityVerifier(f.zkey, {}, logger);
  out.calldata = await groth16.exportSolidityCallData(f.proof, f.publicSignals);
  const info = await r1cs.info(f.r1cs, logger);
  const { name, q, r } = info.curve;
  await info.curve.terminate();
  out.info = { ...info, prime: String(info.prime), curve: { name, q: String(q), r: String(r) } };
  out.verdicts['witness'] = await wtns.check(f.r1cs, f.wtns, logger);

  // Not what they should be: false where that is the verdict.
  out.no = {
    'tampered key': await zKey.verifyFromInit(f.init, f.ptau, flip(f.zkey, -200), logger),
    'another initial key': await zKey.verifyFromR1cs(f.r1cs, f.ptau, flip(f.zkey, f.zkey.length >> 1)),
    'cut key': await zKey.verifyFromInit(f.init, f.ptau, f.zkey.slice(0, 300), logger),
    'cut ptau': await powersOfTau.verify(f.ptau.slice(0, 40), logger),
    'tampered ptau': await powersOfTau.verify(flip(f.ptau, f.ptau.length >> 1), logger),
    'wrong witness': await wtns.check(f.r1cs, flip(f.wtns, -32), logger)
  };
  // And an error where there is none, the file asked for left alone.
  const old = new Uint8Array([1, 2, 3]);
  const kept = { type: 'mem', data: old };
  const none = new Uint8Array(0);
  for (const [label, call] of Object.entries({
    'key short of a byte': () => zKey.contribute(f.zkey.slice(0, -1), kept, 'n', ENTROPY),
    'key cut in half': () => zKey.contribute(f.zkey.slice(0, f.zkey.length >> 1), kept, 'n', ENTROPY),
    'key of 40 bytes': () => zKey.contribute(f.zkey.slice(0, 40), kept, 'n', ENTROPY),
    'empty key': () => zKey.contribute(none, kept, 'n', ENTROPY),
    'key of 2^32 sections': () => zKey.contribute(f.zkey.map((b, i) => (i >= 8 && i < 12 ? 255 : b)), kept),
    // Section 8 starts with a point of L: off the curve, so the key's secret never meets it.
    'key with a bad point': () => zKey.contribute(f.badPoint, kept, 'n', ENTROPY),
    'ptau for a key': () => zKey.contribute(f.ptau, kept, 'n', ENTROPY),
    'r1cs for a key': () => zKey.verifyFromInit(f.init, f.ptau, f.r1cs),
    'r1cs for a ptau': () => powersOfTau.verify(f.r1cs),
    'cut circuit': () => r1cs.info(f.r1cs.slice(0, 30)),
    'cut key exported': () => zKey.exportVerificationKey(f.zkey.slice(0, 300)),
    'challenge of another curve': () =>
      powersOfTau.challengeContribute(f.curve === 'bn128' ? 'bls12381' : 'bn128', f.challenge, kept),
    'no such curve': () => powersOfTau.challengeContribute('secp256k1', f.challenge, kept),
    'unblinded key': () => zKey.exportVerificationKey(f.init),
    'beacon of odd length': () => zKey.beacon(f.zkey, kept, 'n', '012', 10),
    'beacon of 2^9 rounds': () => zKey.beacon(f.zkey, kept, 'n', BEACON, 9),
    'proof that is no JSON': () => groth16.exportSolidityCallData('{', '[]'),
    path: () => zKey.contribute('a.zkey', kept),
    'output path': () => zKey.contribute(f.zkey, 'b.zkey'),
    'entropy of another type': () => zKey.contribute(f.zkey, kept, 'n', { [ENTROPY]: 1 }),
    'gpu backend': () => zKey.contribute(f.zkey, kept, 'n', ENTROPY, null, { backend: 'wgpu' }),
    logger: () => zKey.contribute(f.zkey, kept, 'n', ENTROPY, { onProgress() {} }),
    'curve of nothing': () => powersOfTau.challengeContribute(undefined, f.challenge, kept)
  })) {
    out.refused[label] = await outcome(call());
    if (kept.data !== old || old.join() !== '1,2,3') out.refused[label].wrote = true;
  }
  out.unblinded = await zKey.exportVerificationKey(f.init, null, { allowUnblinded: true });

  // Still at work after all that, one call behind another.
  const [a, b] = [mem(), mem()];
  await Promise.all([zKey.contribute(f.zkey, a, 'a'), zKey.contribute(f.zkey, b, 'b')]);
  out.files.a = a.data;
  out.files.b = b.data;
  return out;
}

/// Without `crypto.getRandomValues`, in this realm: every call that needs it, then one after it
/// is back.
export async function noRandomness({ zKey, powersOfTau }, f) {
  const own = Object.getOwnPropertyDescriptor(globalThis, 'crypto');
  const out = {};
  const file = mem();
  for (const [label, value] of Object.entries({ 'no crypto': undefined, 'no getRandomValues': {} })) {
    Object.defineProperty(globalThis, 'crypto', { value, configurable: true });
    try {
      out[`${label}, contribute`] = await outcome(zKey.contribute(f.zkey, file, 'n', ENTROPY));
      out[`${label}, ptau`] = await outcome(powersOfTau.contribute(f.rawPtau, file, 'n', ENTROPY));
      out[`${label}, challenge`] = await outcome(
        powersOfTau.challengeContribute(f.curve, f.challenge, file, ENTROPY)
      );
      out[`${label}, verify`] = await outcome(zKey.verifyFromInit(f.init, f.ptau, f.zkey));
    } finally {
      if (own) Object.defineProperty(globalThis, 'crypto', own);
      else delete globalThis.crypto;
    }
  }
  out.wrote = 'data' in file;
  out.after = await outcome(zKey.verifyFromInit(f.init, f.ptau, f.zkey));
  return out;
}
