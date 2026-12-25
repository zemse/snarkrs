// The addon on tiny_mul, both curves, from fuzz/fixtures: witness and vkey through runCli,
// then warm proofs through Prover, each checked by verify. `npm test` after
// `make npm-native TARGET=<this machine>`, or with the package installed.

import { test } from 'node:test'
import assert from 'node:assert/strict'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { createRequire } from 'node:module'

const require = createRequire(import.meta.url)
const { Prover, groth16, verify, runCli } = require('../index.js')

const fixtures = fileURLToPath(new URL('../../../fuzz/fixtures/', import.meta.url))
const input = fileURLToPath(new URL('../../../fuzz/seeds/input_json/tiny_mul', import.meta.url))
const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'snarkrs-node-'))
test.after(() => fs.rmSync(dir, { recursive: true, force: true }))

// circuit.zkey, circuit.wtns and vkey.json for `curve` in a directory of their own.
function artifacts(curve) {
  const at = (f) => path.join(dir, `${curve}-${f}`)
  fs.copyFileSync(path.join(fixtures, `tiny_mul_${curve}.zkey.bin`), at('circuit.zkey'))
  const wasm = path.join(fixtures, `tiny_mul_${curve}.wasm`)
  assert.equal(runCli(['wtns', 'calculate', wasm, input, at('circuit.wtns')]), 0)
  assert.equal(
    runCli(['zkey', 'export', 'verificationkey', at('circuit.zkey'), at('vkey.json'), '--allow-unblinded']),
    0,
  )
  return {
    zkey: at('circuit.zkey'),
    wtns: at('circuit.wtns'),
    vkey: JSON.parse(fs.readFileSync(at('vkey.json'), 'utf8')),
  }
}

for (const [curve, name] of [
  ['bn254', 'bn128'],
  ['bls12_381', 'bls12381'],
]) {
  test(`${curve}: warm proofs verify, and a changed signal does not`, async () => {
    const a = artifacts(curve)
    const prover = await Prover.load(a.zkey, { backend: 'cpu' })
    assert.equal(prover.curve, name)
    assert.equal(prover.backend, 'cpu')
    for (let i = 0; i < 3; i++) {
      const { proof, publicSignals } = await prover.prove(a.wtns)
      assert.equal(proof.curve, name)
      assert.ok(prover.verify(a.vkey, publicSignals, proof))
      const changed = [String(BigInt(publicSignals[0]) + 1n), ...publicSignals.slice(1)]
      assert.equal(verify(a.vkey, changed, proof), false)
    }
    prover.close()
    await assert.rejects(prover.prove(a.wtns), /closed/)
  })

  test(`${curve}: a key and a witness as bytes, through groth16.prove`, async () => {
    const a = artifacts(curve)
    const { proof, publicSignals } = await groth16.prove(
      fs.readFileSync(a.zkey),
      fs.readFileSync(a.wtns),
    )
    assert.equal(await groth16.verify(a.vkey, publicSignals, proof), true)
  })
}

test('runCli exits as snarkjs does', () => {
  assert.equal(runCli(['--version']), 0)
  assert.equal(runCli(['groth16', 'bogus']), 99)
  assert.equal(runCli(['groth16', 'verify', path.join(dir, 'missing.json')]), 1)
})

test('runCli takes another --threads each time, in one process', () => {
  const { zkey, wtns, vkey } = artifacts('bn254')
  const [proof, signals] = ['proof', 'public'].map((f) => path.join(dir, `threads-${f}.json`))
  for (const threads of ['4', '2', '1', '4']) {
    fs.rmSync(proof, { force: true })
    assert.equal(runCli(['groth16', 'prove', zkey, wtns, proof, signals, '--threads', threads]), 0, threads)
    const [p, s] = [proof, signals].map((f) => JSON.parse(fs.readFileSync(f, 'utf8')))
    assert.equal(verify(vkey, s, p), true, threads)
  }
  assert.equal(runCli(['groth16', 'prove', zkey, wtns, proof, signals, '--threads', '0']), 1)
})

test('an unknown backend is refused before anything is read', async () => {
  await assert.rejects(Prover.load('missing.zkey', { backend: 'tpu' }), /unknown backend/)
})
