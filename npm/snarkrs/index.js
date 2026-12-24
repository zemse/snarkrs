'use strict'

const { fileURLToPath } = require('node:url')
const native = require('./binding.js')

// A path stays a path, so the addon can read the file in one pass; bytes are passed as a Buffer.
function source(x, what) {
  if (typeof x === 'string') return x
  if (x instanceof URL) return fileURLToPath(x)
  if (Buffer.isBuffer(x)) return x
  if (ArrayBuffer.isView(x)) return Buffer.from(x.buffer, x.byteOffset, x.byteLength)
  if (x instanceof ArrayBuffer) return Buffer.from(x)
  throw new TypeError(`${what} must be a path, a URL or the file's bytes`)
}

function text(x) {
  return typeof x === 'string' ? x : JSON.stringify(x)
}

/**
 * Whether `proof` verifies for `publicSignals` under `vkey`, each the parsed JSON snarkjs
 * writes (or its text). The curve is the vkey's.
 */
function verify(vkey, publicSignals, proof) {
  return native.verify(text(vkey), text(publicSignals), text(proof))
}

/** A proving key held ready for many proofs: parsed, and on a GPU uploaded, once. */
class Prover {
  #native

  constructor(handle) {
    if (!handle) throw new TypeError('use Prover.load(zkey)')
    this.#native = handle
  }

  static async load(zkey, options = {}) {
    return new Prover(await native.load(source(zkey, 'zkey'), options.backend))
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
    const [proof, publicSignals] = await this.#native.prove(
      source(wtns, 'wtns'),
      options.selfVerify,
    )
    return { proof: JSON.parse(proof), publicSignals: JSON.parse(publicSignals) }
  }

  verify(vkey, publicSignals, proof) {
    return verify(vkey, publicSignals, proof)
  }

  close() {
    this.#native.close()
  }
}

/** snarkjs' `groth16.prove` and `groth16.verify`: one cold proof, and a verdict. */
const groth16 = {
  async prove(zkey, wtns, options = {}) {
    const prover = await Prover.load(zkey, options)
    try {
      return await prover.prove(wtns, options)
    } finally {
      prover.close()
    }
  },
  async verify(vkey, publicSignals, proof) {
    return verify(vkey, publicSignals, proof)
  },
}

function runCli(argv) {
  return native.runCli(argv)
}

module.exports = { Prover, groth16, verify, runCli }
