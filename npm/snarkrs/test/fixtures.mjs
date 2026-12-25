// What the tests share: tiny_mul (out = a*b*c, a and b public) on both curves from fuzz/, and a
// directory that goes with the test file.

import test from 'node:test'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { createRequire } from 'node:module'
import { fileURLToPath } from 'node:url'

const { powersOfTau } = createRequire(import.meta.url)('../index.js')

const fuzz = fileURLToPath(new URL('../../../fuzz/', import.meta.url))

export const CURVES = [
  { curve: 'bn254', name: 'bn128' },
  { curve: 'bls12_381', name: 'bls12381' },
].map(({ curve, name }) => ({
  curve,
  name,
  r1cs: path.join(fuzz, 'seeds/r1cs', `tiny_mul_${curve}`),
  wasm: path.join(fuzz, 'fixtures', `tiny_mul_${curve}.wasm`),
  zkey: path.join(fuzz, 'fixtures', `tiny_mul_${curve}.zkey.bin`),
}))

export const INPUT = { a: 3n, b: '5', c: 7 }
export const INPUT_FILE = path.join(fuzz, 'seeds/input_json/tiny_mul')

// circom's own .sym for it.
export const SYM = '1,1,0,main.out\n2,2,0,main.a\n3,3,0,main.b\n4,4,0,main.c\n5,5,0,main.t\n'

export const BEACON = '0102030405060708090a0b0c0d0e0f10'

/** A directory of its own, and paths in it. */
export function scratch() {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'snarkrs-node-'))
  test.after(() => fs.rmSync(dir, { recursive: true, force: true }))
  return { dir, at: (file) => path.join(dir, file) }
}

/** A logger that keeps its lines. */
export function recorder() {
  const lines = []
  const at = (level) => (line) => void lines.push([level, line])
  const log = { debug: at('debug'), info: at('info'), warn: at('warn'), error: at('error') }
  return { ...log, lines, has: (level, text) => lines.some(([l, t]) => l === level && text.test(t)) }
}

/** Whether the addon opens Metal here: a hosted runner is a Mac without a GPU. */
export async function hasMetal(at) {
  if (process.platform !== 'darwin') return false
  await powersOfTau.newAccumulator('bn128', 1, at('probe.ptau'))
  const args = [at('probe.ptau'), at('opened.ptau'), '', BEACON, 10, null, { backend: 'metal' }]
  return powersOfTau.beacon(...args).then(() => true, () => false)
}
