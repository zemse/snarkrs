// Warm proving in Node: load the key once, then prove several times.
//
//   node main.mjs          # backend auto
//   node main.mjs metal    # or cpu, cuda; SNARKRS_BACKEND works too
import fs from 'node:fs'
import { Prover } from '@snarkrs/native'

const FIXTURE = new URL('../fixtures/multiplier/', import.meta.url)
const backend = process.argv[2] ?? process.env.SNARKRS_BACKEND ?? 'auto'

// The witness comes from circom's circuit.wasm (`npx snarkrs wtns calculate`, or the
// witness_calculator.js circom emits). A prepared one keeps this example short.
const wtns = fs.readFileSync(new URL('witness.wtns', FIXTURE))
const vkey = JSON.parse(fs.readFileSync(new URL('verification_key.json', FIXTURE), 'utf8'))

let t = performance.now()
const prover = await Prover.load(new URL('circuit.zkey', FIXTURE), { backend }) // parsed and uploaded once
console.log(`load on ${prover.backend}: ${(performance.now() - t).toFixed(1)} ms`)

let result
for (let i = 1; i <= 5; i++) {
  t = performance.now()
  result = await prover.prove(wtns) // warm: reuses the key
  const ms = performance.now() - t
  console.log(`prove ${i}: ${ms.toFixed(1)} ms, verified: ${prover.verify(vkey, result.publicSignals, result.proof)}`)
}
prover.close()

// snarkjs' proof.json and public.json, for snarkjs groth16 verify.
fs.writeFileSync('proof.json', JSON.stringify(result.proof, null, 1))
fs.writeFileSync('public.json', JSON.stringify(result.publicSignals, null, 1))
console.log('wrote proof.json and public.json')
