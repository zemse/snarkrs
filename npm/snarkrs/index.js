'use strict'

const { constants } = require('node:buffer')
const { fileURLToPath } = require('node:url')
const native = require('./binding.js')

// Arguments. A path stays a path, so the addon can map the file; bytes are passed as a Buffer.

function bytesOf(x) {
  if (Buffer.isBuffer(x)) return x
  if (ArrayBuffer.isView(x)) return Buffer.from(x.buffer, x.byteOffset, x.byteLength)
  if (x instanceof ArrayBuffer) return Buffer.from(x)
}

function pathOf(x) {
  if (typeof x === 'string') return x
  if (x instanceof URL) return fileURLToPath(x)
  // What snarkjs' own file layer takes for a path.
  if (x && x.type === 'file' && typeof x.fileName === 'string') return x.fileName
}

/** A file the addon reads from a path or from memory: bytes, or snarkjs' `{type: 'mem', data}`. */
function source(x, what) {
  const found = pathOf(x) ?? bytesOf(x && x.type === 'mem' ? x.data : x)
  if (found !== undefined) return found
  throw new TypeError(`${what} must be a path, a file: URL or the file's bytes`)
}

/** Something on disk and nowhere else, for the reason `why`. */
function file(x, what, why) {
  const path = pathOf(x)
  if (path !== undefined) return path
  if (why && (bytesOf(x) || (x && (x.type === 'mem' || x.type === 'bigMem')))) {
    throw new TypeError(`${what} must be a path or a file: URL: ${why}`)
  }
  throw new TypeError(`${what} must be a path or a file: URL`)
}

/** Where a call writes a file: its path, or undefined for snarkjs' `{type: 'mem'}`. */
function target(x, what) {
  if (x && x.type === 'mem') return undefined
  const path = pathOf(x)
  if (path !== undefined) return path
  throw new TypeError(`${what} must be a path, a file: URL or {type: 'mem'}`)
}

/** What a call that writes `out` returns, once a file in memory is in `out.data`. */
async function written(out, call) {
  const { hash, ok, data } = await call
  if (data) out.data = data
  return ok ?? hash ?? undefined
}

function text(x) {
  if (typeof x === 'string') return x
  return JSON.stringify(x, (_, v) => (typeof v === 'bigint' ? v.toString() : v))
}

/** A circuit's input signals: the object itself, or the path of an input.json. */
function signals(x) {
  const path = pathOf(x)
  if (path !== undefined) return [undefined, path]
  if (typeof x !== 'object' || x === null || bytesOf(x)) {
    throw new TypeError('input must be an object of signals, or the path of an input.json')
  }
  return [text(x), undefined]
}

function curveName(x) {
  const name = typeof x === 'string' ? x : x && x.name
  if (typeof name === 'string') return name
  throw new TypeError('curve must be a curve object or its name')
}

function contributor(name) {
  return name === undefined || name === null ? undefined : String(name)
}

// The value stays out of the message.
function secret(entropy) {
  if (entropy === undefined || entropy === null) return undefined
  if (typeof entropy === 'string') return entropy
  throw new TypeError('entropy must be a string, or left out for the system randomness alone')
}

function beaconHash(x) {
  if (typeof x === 'string') return x
  throw new TypeError('the beacon hash must be a string of hexadecimal digits')
}

/** A hash as its 64 bytes or as the hex anyone publishes it in, spaces and all. */
function hashText(x, what) {
  if (x === undefined || x === null) return undefined
  if (typeof x === 'string') return x
  const bytes = bytesOf(x)
  if (bytes) return bytes.toString('hex')
  throw new TypeError(`${what} must be a hash: its bytes, or its hexadecimal digits`)
}

function count(x, what) {
  if (x === undefined || x === null) return undefined
  if (Number.isInteger(x) && x >= 0 && x < 2 ** 32) return x
  throw new TypeError(`${what} must be a whole number`)
}

function memoryLimit(x) {
  if (x === undefined || x === null) return undefined
  if (x === 'auto' || x === 'off') return x
  if (Number.isInteger(x) && x > 0) return String(x)
  throw new TypeError("memoryLimit must be 'auto', 'off' or a whole number of MiB")
}

/** The addon's options, from any call's. */
function settings(options) {
  const o = options ?? {}
  if (typeof o !== 'object') throw new TypeError('options must be an object')
  return {
    backend: o.backend,
    strict: o.strict,
    maxBeaconExp: count(o.maxBeaconExp, 'maxBeaconExp'),
    check: o.check,
    trustPtau: o.trustPtau,
    allowUnblinded: o.allowUnblinded,
    powers: o.powers && Array.from(o.powers, (p) => count(p, 'a power') ?? 0),
    memoryLimit: memoryLimit(o.memoryLimit),
    spillDir: o.spillDir === undefined ? undefined : file(o.spillDir, 'spillDir'),
    nativeWitness: o.nativeWitness,
    witnessTimeout: o.witnessTimeout,
    sanityCheck: o.sanityCheck,
    selfVerify: o.selfVerify,
    vkey: o.vkey === undefined || o.vkey === null ? undefined : text(o.vkey),
    fallback: o.fallback,
    constantWork: o.constantWork,
    threads: count(o.threads, 'threads') ?? (o.singleThread ? 1 : undefined),
    subgroupCheck: o.subgroupCheck,
    expect: hashText(o.expect, 'expect'),
    secretMemory: o.secretMemory,
  }
}

const LEVELS = ['debug', 'info', 'warn', 'error']

function isLogger(x) {
  return x !== undefined && x !== null && LEVELS.some((level) => typeof x[level] === 'function')
}

// A callback of the caller's: one that throws or rejects loses its line and nothing else.
function guarded(f) {
  try {
    const done = f()
    if (done && typeof done.then === 'function') done.then(undefined, () => {})
  } catch {}
}

/** The one function the addon reports to, or none when nobody listens. */
function listener(logger, options) {
  const to = logger ?? options?.logger
  const onProgress = options?.onProgress
  if (to !== undefined && to !== null && !isLogger(to)) {
    throw new TypeError('logger must have debug, info, warn and error functions; options come after it')
  }
  if (onProgress !== undefined && typeof onProgress !== 'function') {
    throw new TypeError('onProgress must be a function')
  }
  if (!to && !onProgress) return undefined
  return (kind, line, done, total) => {
    if (kind === 'progress') {
      if (onProgress) guarded(() => onProgress({ phase: line, done, total: total ?? undefined }))
    } else if (to && typeof to[kind] === 'function') {
      guarded(() => to[kind](line))
    }
  }
}

/**
 * Where a JSON export goes: the path `out`, or back here. A string is at most 512 MB in V8, and
 * the addon stops at the first byte past that.
 */
function jsonOut(options) {
  const { out } = options ?? {}
  if (typeof (options ?? {}) !== 'object') throw new TypeError('options must be an object')
  return {
    out: out === undefined || out === null ? undefined : file(out, 'out'),
    limit: Math.min(constants.MAX_STRING_LENGTH, 2 ** 32 - 1),
  }
}

/** An export's JSON, undefined where it went to a file. */
function parse(json) {
  return json ? JSON.parse(json.toString()) : undefined
}

// The curves, as far as the calls below need one.

function makeCurve(name, q, r) {
  // snarkjs' curves hold worker threads, which its callers end; these hold none.
  return Object.freeze({ name, q, r, async terminate() {} })
}

const CURVES = [
  makeCurve(
    'bn128',
    21888242871839275222246405745257275088696311157297823662689037894645226208583n,
    21888242871839275222246405745257275088548364400416034343698204186575808495617n,
  ),
  makeCurve(
    'bls12381',
    0x1a0111ea397fe69a4b1ba7b6434bacd764774b84f38512bf6730d2a0f6b0f6241eabfffeb153ffffb9feffffffffaaabn,
    0x73eda753299d7d483339d80809a1d80553bda402fffe5bfeffffffff00000001n,
  ),
]

function supported(curve, asked) {
  if (curve) return curve
  throw new Error(`Curve not supported: ${asked}`)
}

const curves = {
  async getCurveFromName(name) {
    const folded = String(name).toUpperCase().replace(/[^A-Z0-9]/g, '')
    const bn = ['BN128', 'BN254', 'ALTBN128'].includes(folded)
    return supported(bn ? CURVES[0] : folded === 'BLS12381' ? CURVES[1] : undefined, name)
  },
  async getCurveFromQ(q) {
    return supported(CURVES.find((c) => c.q === BigInt(q)), q)
  },
  async getCurveFromR(r) {
    return supported(CURVES.find((c) => c.r === BigInt(r)), r)
  },
}

const powersOfTau = {
  async newAccumulator(curve, power, ptau, logger, options) {
    const p = Number(power)
    if (!Number.isInteger(p) || p < 1 || p > 28) throw new RangeError('Power must be between 1 and 28')
    return written(
      ptau,
      native.ptauNew(curveName(curve), p, target(ptau, 'ptau'), listener(logger, options)),
    )
  },
  async contribute(oldPtau, newPtau, name, entropy, logger, options) {
    return written(
      newPtau,
      native.ptauContribute(
        source(oldPtau, 'the old ptau'),
        target(newPtau, 'the new ptau'),
        contributor(name),
        secret(entropy),
        settings(options),
        listener(logger, options),
      ),
    )
  },
  async contributionState(ptau) {
    return native.ptauContributionState(source(ptau, 'ptau'))
  },
  async challengeHash(challenge, logger, options) {
    const from = source(challenge, 'challenge')
    return (await native.ptauChallengeHash(from, listener(logger, options))).hash
  },
  async beacon(oldPtau, newPtau, name, hash, numIterationsExp, logger, options) {
    return written(
      newPtau,
      native.ptauBeacon(
        source(oldPtau, 'the old ptau'),
        target(newPtau, 'the new ptau'),
        contributor(name),
        beaconHash(hash),
        String(numIterationsExp),
        settings(options),
        listener(logger, options),
      ),
    )
  },
  async exportChallenge(ptau, challenge, logger, options) {
    return written(
      challenge,
      native.ptauExportChallenge(
        source(ptau, 'ptau'),
        target(challenge, 'challenge'),
        listener(logger, options),
      ),
    )
  },
  async challengeContribute(curve, challenge, response, entropy, logger, options) {
    return written(
      response,
      native.ptauChallengeContribute(
        curveName(curve),
        source(challenge, 'challenge'),
        target(response, 'response'),
        secret(entropy),
        settings(options),
        listener(logger, options),
      ),
    )
  },
  async importResponse(oldPtau, response, newPtau, name, importPoints, logger, options) {
    return written(
      newPtau,
      native.ptauImportResponse(
        source(oldPtau, 'the old ptau'),
        source(response, 'response'),
        target(newPtau, 'the new ptau'),
        contributor(name),
        Boolean(importPoints),
        listener(logger, options),
      ),
    )
  },
  async preparePhase2(oldPtau, newPtau, logger, options) {
    return written(
      newPtau,
      native.ptauPrepare(
        source(oldPtau, 'the old ptau'),
        target(newPtau, 'the new ptau'),
        settings(options),
        listener(logger, options),
      ),
    )
  },
  async convert(oldPtau, newPtau, logger, options) {
    return written(
      newPtau,
      native.ptauConvert(
        source(oldPtau, 'the old ptau'),
        target(newPtau, 'the new ptau'),
        settings(options),
        listener(logger, options),
      ),
    )
  },
  async truncate(ptau, template, logger, options) {
    return native.ptauTruncate(
      source(ptau, 'ptau'),
      file(template, 'template', 'truncate writes a file for each power'),
      settings(options),
      listener(logger, options),
    )
  },
  async verify(ptau, logger, options) {
    return native.ptauVerify(source(ptau, 'ptau'), settings(options), listener(logger, options))
  },
  // The options may take the place of snarkjs' `verbose`, which is for its printing.
  async exportJson(ptau, verbose, options) {
    if (options === undefined && typeof verbose === 'object') options = verbose
    return parse(await native.ptauExportJson(source(ptau, 'ptau'), jsonOut(options)))
  },
}

const zKey = {
  async newZKey(r1cs, ptau, zkey, logger, options) {
    return written(
      zkey,
      native.zkeyNew(
        source(r1cs, 'r1cs'),
        source(ptau, 'ptau'),
        target(zkey, 'zkey'),
        settings(options),
        listener(logger, options),
      ),
    )
  },
  async contribute(oldZkey, newZkey, name, entropy, logger, options) {
    return written(
      newZkey,
      native.zkeyContribute(
        source(oldZkey, 'the old zkey'),
        target(newZkey, 'the new zkey'),
        contributor(name),
        secret(entropy),
        settings(options),
        listener(logger, options),
      ),
    )
  },
  async contributionState(zkey) {
    return native.zkeyContributionState(source(zkey, 'zkey'))
  },
  async beacon(oldZkey, newZkey, name, hash, numIterationsExp, logger, options) {
    return written(
      newZkey,
      native.zkeyBeacon(
        source(oldZkey, 'the old zkey'),
        target(newZkey, 'the new zkey'),
        contributor(name),
        beaconHash(hash),
        String(numIterationsExp),
        settings(options),
        listener(logger, options),
      ),
    )
  },
  async exportBellman(zkey, mpcparams, logger, options) {
    return written(
      mpcparams,
      native.zkeyExportBellman(
        source(zkey, 'zkey'),
        target(mpcparams, 'mpcparams'),
        listener(logger, options),
      ),
    )
  },
  async bellmanContributionState(curve, mpcparams) {
    return native.zkeyContributionState(source(mpcparams, 'mpcparams'), curveName(curve))
  },
  async bellmanContribute(curve, challenge, response, entropy, logger, options) {
    return written(
      response,
      native.zkeyBellmanContribute(
        curveName(curve),
        source(challenge, 'challenge'),
        target(response, 'response'),
        secret(entropy),
        settings(options),
        listener(logger, options),
      ),
    )
  },
  async importBellman(oldZkey, mpcparams, newZkey, name, logger, options) {
    return written(
      newZkey,
      native.zkeyImportBellman(
        source(oldZkey, 'the old zkey'),
        source(mpcparams, 'mpcparams'),
        target(newZkey, 'the new zkey'),
        contributor(name),
        listener(logger, options),
      ),
    )
  },
  async verifyFromInit(initZkey, ptau, zkey, logger, options) {
    return native.zkeyVerifyFromInit(
      source(initZkey, 'the initial zkey'),
      source(ptau, 'ptau'),
      source(zkey, 'zkey'),
      settings(options),
      listener(logger, options),
    )
  },
  async verifyFromR1cs(r1cs, ptau, zkey, logger, options) {
    return native.zkeyVerifyFromR1Cs(
      source(r1cs, 'r1cs'),
      source(ptau, 'ptau'),
      source(zkey, 'zkey'),
      settings(options),
      listener(logger, options),
    )
  },
  async exportVerificationKey(zkey, logger, options) {
    return parse(
      await native.zkeyExportVkey(source(zkey, 'zkey'), settings(options), listener(logger, options)),
    )
  },
  // snarkjs' templates are not read: the contract is the addon's own.
  async exportSolidityVerifier(zkey, _templates, logger, options) {
    return native.zkeyExportSolidity(
      source(zkey, 'zkey'),
      settings(options),
      listener(logger, options),
    )
  },
  async exportJson(zkey, options) {
    const key = parse(await native.zkeyExportJson(source(zkey, 'zkey'), jsonOut(options)))
    if (key === undefined) return undefined
    // The public wires have no point in C: holes in snarkjs' array, and null in its JSON.
    for (let i = 0; i <= key.nPublic; i++) delete key.C[i]
    return key
  },
}

const r1cs = {
  async info(circuit, logger, options) {
    const info = JSON.parse(
      await native.r1CsInfo(source(circuit, 'r1cs'), listener(logger, options)),
    )
    const curve = await curves.getCurveFromName(info.curve)
    return { ...info, prime: curve.r, curve }
  },
  async print(circuit, sym, logger, options) {
    return native.r1CsPrint(
      source(circuit, 'r1cs'),
      source(sym, 'sym'),
      listener(logger, options),
    )
  },
  async exportJson(circuit, logger, options) {
    return parse(
      await native.r1CsExportJson(
        source(circuit, 'r1cs'),
        jsonOut(options),
        listener(logger, options),
      ),
    )
  },
}

async function calculate(input, wasm, out, sym, logger, options) {
  const bytes = await native.wtnsCalculate(
    ...signals(input),
    source(wasm, 'wasm'),
    target(out, 'wtns'),
    sym,
    settings(options),
    listener(logger, options),
  )
  if (bytes) out.data = bytes
}

const wtns = {
  async calculate(input, wasm, out, options) {
    return calculate(input, wasm, out, undefined, undefined, options)
  },
  async debug(input, wasm, out, sym, options, logger) {
    return calculate(input, wasm, out, source(sym, 'sym'), logger, { ...options, sanityCheck: true })
  },
  async check(circuit, witness, logger, options) {
    return native.wtnsCheck(
      source(circuit, 'r1cs'),
      source(witness, 'wtns'),
      listener(logger, options),
    )
  },
  async exportJson(witness, options) {
    return parse(await native.wtnsExportJson(source(witness, 'wtns'), jsonOut(options)))?.map(BigInt)
  },
}

/** What a file says it is: its curve, sections and header, even of a truncated one. */
async function fileInfo(from) {
  return JSON.parse(await native.fileInfo(source(from, 'file')))
}

/**
 * Whether `proof` verifies for `publicSignals` under `vkey`, each the parsed JSON snarkjs
 * writes (or its text). The curve is the vkey's.
 */
function verify(vkey, publicSignals, proof, options) {
  return native.verify(text(vkey), text(publicSignals), text(proof), settings(options))
}

function proved(result, options) {
  const out = {
    proof: JSON.parse(result.proof),
    publicSignals: JSON.parse(result.publicSignals),
  }
  if (options?.stageTimings) {
    out.backend = result.backend
    out.timings = result.timings
  }
  if (result.fallbacks.length > 0) out.fallbacks = result.fallbacks
  return out
}

/** A proving key held ready for many proofs: parsed, and on a GPU uploaded, once. */
class Prover {
  #native
  #logger

  constructor(handle, logger) {
    if (!handle) throw new TypeError('use Prover.load(zkey)')
    this.#native = handle
    this.#logger = logger
  }

  static async load(zkey, options = {}) {
    const handle = await native.load(
      source(zkey, 'zkey'),
      settings(options),
      listener(undefined, options),
    )
    return new Prover(handle, options?.logger)
  }

  get curve() {
    return this.#native.curve
  }

  get backend() {
    return this.#native.backend
  }

  get nPublic() {
    return this.#native.nPublic
  }

  get nVars() {
    return this.#native.nVars
  }

  get domainSize() {
    return this.#native.domainSize
  }

  async prove(wtns, options = {}) {
    const result = await this.#native.prove(
      source(wtns, 'wtns'),
      settings(options),
      listener(options?.logger ?? this.#logger, options),
    )
    return proved(result, options)
  }

  verify(vkey, publicSignals, proof, options) {
    return verify(vkey, publicSignals, proof, options)
  }

  close() {
    this.#native.close()
  }
}

/** snarkjs' `groth16` namespace: one cold proof, and a verdict. */
const groth16 = {
  setup: zKey.newZKey,
  // The options may take the logger's place, where they were before there was one.
  async prove(zkey, wtns, logger, options) {
    if (options === undefined && !isLogger(logger)) [logger, options] = [undefined, logger]
    const result = await native.groth16Prove(
      source(zkey, 'zkey'),
      source(wtns, 'wtns'),
      settings(options),
      listener(logger, options),
    )
    return proved(result, options)
  },
  async fullProve(input, wasm, zkey, logger, wtnsCalcOptions, proverOptions) {
    const options = { ...wtnsCalcOptions, ...proverOptions }
    const result = await native.groth16FullProve(
      ...signals(input),
      source(wasm, 'wasm'),
      source(zkey, 'zkey'),
      settings(options),
      listener(logger, options),
    )
    return proved(result, options)
  },
  async verify(vkey, publicSignals, proof, logger, options) {
    return native.groth16Verify(
      text(vkey),
      text(publicSignals),
      text(proof),
      settings(options),
      listener(logger, options),
    )
  },
  async exportSolidityCallData(proof, publicSignals) {
    return native.solidityCalldata(text(proof), text(publicSignals))
  },
}

function runCli(argv) {
  return native.runCli(argv)
}

module.exports = {
  Prover,
  groth16,
  zKey,
  powersOfTau,
  r1cs,
  wtns,
  curves,
  fileInfo,
  verify,
  runCli,
}
