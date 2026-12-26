// snarkjs' namespaces over one function, `run(op, files, args, tell, transfer)`, which makes
// the call here (ceremony-run.js) or in a worker (ceremony-worker-client.js). Arguments are
// read as npm/snarkrs/index.js reads them.

/// Bytes, a view of the caller's.
function bytesOf(x) {
  if (x instanceof Uint8Array) return x;
  if (ArrayBuffer.isView(x)) return new Uint8Array(x.buffer, x.byteOffset, x.byteLength);
  if (x instanceof ArrayBuffer) return new Uint8Array(x);
}

function source(x, what) {
  const bytes = bytesOf(x && x.type === 'mem' ? x.data : x);
  if (!bytes) throw new TypeError(`${what} must be a Uint8Array, an ArrayBuffer or {type: 'mem', data}`);
  return bytes;
}

function target(x, what) {
  if (x && x.type === 'mem') return x;
  throw new TypeError(`${what} must be {type: 'mem'}`);
}

function text(x) {
  if (typeof x === 'string') return x;
  return JSON.stringify(x, (_, v) => (typeof v === 'bigint' ? v.toString() : v));
}

function curveName(x) {
  const name = typeof x === 'string' ? x : x && x.name;
  if (typeof name === 'string') return name;
  throw new TypeError('curve must be a curve object or its name');
}

function contributor(name) {
  return name === undefined || name === null ? undefined : String(name);
}

/// The value stays out of the message.
function secret(entropy) {
  if (entropy === undefined || entropy === null) return undefined;
  if (typeof entropy === 'string') return entropy;
  throw new TypeError('entropy must be a string, or left out for the system randomness alone');
}

function beaconHash(x) {
  if (typeof x === 'string') return x;
  throw new TypeError('the beacon hash must be a string of hexadecimal digits');
}

function maxBeaconExp(x) {
  if (x === undefined || x === null) return undefined;
  if (Number.isInteger(x) && x >= 0 && x < 2 ** 32) return x;
  throw new TypeError('maxBeaconExp must be a whole number');
}

function randomCheck(x) {
  if (x === undefined || x === 'exact') return false;
  if (x === 'random') return true;
  throw new TypeError(`unknown check \`${x}\`: exact or random`);
}

const LEVELS = ['debug', 'info', 'warn', 'error'];

/// A callback of the caller's: one that throws or rejects loses its line and nothing else.
function guarded(f) {
  try {
    const done = f();
    if (done && typeof done.then === 'function') done.then(undefined, () => {});
  } catch {}
}

/// The one function a call reports to, or none when nobody listens.
function listener(logger, options) {
  const to = logger ?? options.logger;
  const { onProgress } = options;
  if (to !== undefined && to !== null && !LEVELS.some((level) => typeof to[level] === 'function')) {
    throw new TypeError('logger must have debug, info, warn and error functions; options come after it');
  }
  if (onProgress !== undefined && typeof onProgress !== 'function') {
    throw new TypeError('onProgress must be a function');
  }
  if (!to && !onProgress) return undefined;
  return (kind, line, done, total) => {
    if (kind === 'progress') {
      if (onProgress) guarded(() => onProgress({ phase: line, done, total }));
    } else if (to && typeof to[kind] === 'function') {
      guarded(() => to[kind](line));
    }
  };
}

function curveOf(name) {
  const [q, r] =
    name === 'bls12381'
      ? [
          0x1a0111ea397fe69a4b1ba7b6434bacd764774b84f38512bf6730d2a0f6b0f6241eabfffeb153ffffb9feffffffffaaabn,
          0x73eda753299d7d483339d80809a1d80553bda402fffe5bfeffffffff00000001n
        ]
      : [
          21888242871839275222246405745257275088696311157297823662689037894645226208583n,
          21888242871839275222246405745257275088548364400416034343698204186575808495617n
        ];
  return Object.freeze({ name, q, r, async terminate() {} });
}

export function namespaces(run) {
  /// `options` checked, then the call. A file it writes goes into `out.data`, if it succeeds.
  async function call(op, files, args, out, logger, options) {
    const { value, data } = await run(op, files, args, listener(logger, options), !!options.transfer);
    if (out) out.data = data;
    return value;
  }

  function settings(options) {
    const o = options ?? {};
    if (typeof o !== 'object') throw new TypeError('options must be an object');
    if (o.backend !== undefined && o.backend !== 'auto' && o.backend !== 'cpu') {
      throw new TypeError(`backend \`${o.backend}\` is not in the browser's ceremony, which runs on the CPU`);
    }
    return o;
  }

  async function verifyZkey(r1cs, files, logger, options) {
    const o = settings(options);
    const args = [r1cs, !!o.strict, maxBeaconExp(o.maxBeaconExp), randomCheck(o.check), !!o.trustPtau];
    return call('zkey_verify', files, args, undefined, logger, o);
  }

  const exported = (o) => [!!o.strict, !!o.allowUnblinded];

  const groth16 = {
    async exportSolidityCallData(proof, publicSignals) {
      return call('solidity_calldata', [], [text(proof), text(publicSignals)], undefined, undefined, {});
    }
  };

  const zKey = {
    async contribute(oldZkey, newZkey, name, entropy, logger, options) {
      const files = [source(oldZkey, 'the old zkey')];
      const out = target(newZkey, 'the new zkey');
      const args = [contributor(name), secret(entropy)];
      return call('zkey_contribute', files, args, out, logger, settings(options));
    },
    async beacon(oldZkey, newZkey, name, hash, numIterationsExp, logger, options) {
      const files = [source(oldZkey, 'the old zkey')];
      const out = target(newZkey, 'the new zkey');
      const args = [contributor(name), beaconHash(hash), String(numIterationsExp)];
      return call('zkey_beacon', files, args, out, logger, settings(options));
    },
    async verifyFromInit(initZkey, ptau, zkey, logger, options) {
      const first = source(initZkey, 'the initial zkey');
      return verifyZkey(false, [first, source(ptau, 'ptau'), source(zkey, 'zkey')], logger, options);
    },
    async verifyFromR1cs(r1cs, ptau, zkey, logger, options) {
      const first = source(r1cs, 'r1cs');
      return verifyZkey(true, [first, source(ptau, 'ptau'), source(zkey, 'zkey')], logger, options);
    },
    async exportVerificationKey(zkey, logger, options) {
      const o = settings(options);
      const files = [source(zkey, 'zkey')];
      return JSON.parse(await call('zkey_export_vkey', files, exported(o), undefined, logger, o));
    },
    // snarkjs' templates are not read: the contract is snarkrs' own.
    async exportSolidityVerifier(zkey, _templates, logger, options) {
      const o = settings(options);
      return call('zkey_export_solidity', [source(zkey, 'zkey')], exported(o), undefined, logger, o);
    }
  };

  const powersOfTau = {
    async contribute(oldPtau, newPtau, name, entropy, logger, options) {
      const files = [source(oldPtau, 'the old ptau')];
      const out = target(newPtau, 'the new ptau');
      const args = [contributor(name), secret(entropy)];
      return call('ptau_contribute', files, args, out, logger, settings(options));
    },
    async challengeContribute(curve, challenge, response, entropy, logger, options) {
      const files = [source(challenge, 'challenge')];
      const out = target(response, 'response');
      const args = [curveName(curve), secret(entropy)];
      return call('ptau_challenge_contribute', files, args, out, logger, settings(options));
    },
    async verify(ptau, logger, options) {
      const o = settings(options);
      const args = [!!o.strict, maxBeaconExp(o.maxBeaconExp)];
      return call('ptau_verify', [source(ptau, 'ptau')], args, undefined, logger, o);
    }
  };

  const r1cs = {
    async info(circuit, logger, options) {
      const files = [source(circuit, 'r1cs')];
      const info = JSON.parse(await call('r1cs_info', files, [], undefined, logger, settings(options)));
      return { ...info, prime: BigInt(info.prime), curve: curveOf(info.curve) };
    }
  };

  const wtns = {
    async check(circuit, witness, logger, options) {
      const files = [source(circuit, 'r1cs'), source(witness, 'wtns')];
      return call('wtns_check', files, [], undefined, logger, settings(options));
    }
  };

  return { groth16, zKey, powersOfTau, r1cs, wtns };
}
