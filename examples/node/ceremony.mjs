// A small trusted setup through snarkjs' API, then a proof with the key it makes.
//
//   node ceremony.mjs          # backend auto
//   node ceremony.mjs metal    # or cpu
import fs from 'node:fs'
import { groth16, powersOfTau, zKey } from '@snarkrs/native'

const at = (file) => new URL(`../fixtures/multiplier/${file}`, import.meta.url)
const backend = process.argv[2] ?? process.env.SNARKRS_BACKEND ?? 'auto'
const options = { backend }

// Phase 1: any circuit of fewer than 2^8 constraints.
await powersOfTau.newAccumulator('bn128', 8, 'pot_0.ptau')
await powersOfTau.contribute('pot_0.ptau', 'pot_1.ptau', 'first', 'any text', null, options)
await powersOfTau.beacon('pot_1.ptau', 'pot_2.ptau', 'beacon', '0102030405060708', 10, null, options)
await powersOfTau.preparePhase2('pot_2.ptau', 'pot.ptau', null, {
  backend,
  onProgress: ({ phase, done, total }) => console.log(`  ${phase}: ${done} of ${total ?? '?'}`),
})
console.log('ptau verifies:', await powersOfTau.verify('pot.ptau'))

// Phase 2: this circuit. At least one contributor has to keep their randomness secret.
await zKey.newZKey(at('circuit.r1cs'), 'pot.ptau', 'circuit_0.zkey', null, options)
await zKey.contribute('circuit_0.zkey', 'circuit.zkey', 'second', 'other text', null, options)
console.log('zkey verifies:', await zKey.verifyFromR1cs(at('circuit.r1cs'), 'pot.ptau', 'circuit.zkey'))

const vkey = await zKey.exportVerificationKey('circuit.zkey')
const input = JSON.parse(fs.readFileSync(at('input.json'), 'utf8'))
const { proof, publicSignals } = await groth16.fullProve(input, at('circuit.wasm'), 'circuit.zkey')
console.log('proof verifies:', await groth16.verify(vkey, publicSignals, proof))

// For snarkjs groth16 verify.
fs.writeFileSync('ceremony_vkey.json', JSON.stringify(vkey, null, 1))
fs.writeFileSync('ceremony_proof.json', JSON.stringify(proof, null, 1))
fs.writeFileSync('ceremony_public.json', JSON.stringify(publicSignals, null, 1))
