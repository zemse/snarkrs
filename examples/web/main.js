// Warm proving in the browser: load the key once, then prove several times on the GPU.
import { Prover } from '@snarkrs/web';

const FIXTURE = '/fixtures/multiplier';
const log = (line) => (document.getElementById('log').textContent += line + '\n');
const bytes = async (f) => new Uint8Array(await (await fetch(`${FIXTURE}/${f}`)).arrayBuffer());

try {
  if (!Prover.supported()) throw new Error('this browser has no WebGPU');

  // The witness comes from circom's circuit.wasm (snarkjs wtns calculate, or the
  // witness_calculator.js circom emits). A prepared one keeps this example short.
  const [zkey, wtns] = await Promise.all([bytes('circuit.zkey'), bytes('witness.wtns')]);
  const vkey = await (await fetch(`${FIXTURE}/verification_key.json`)).json();

  let t = performance.now();
  const prover = await Prover.load(zkey); // parsed and uploaded once
  log(`load: ${(performance.now() - t).toFixed(0)} ms`);

  for (let i = 1; i <= 5; i++) {
    t = performance.now();
    const { proof, publicSignals } = await prover.prove(wtns); // warm: reuses the key
    const ms = performance.now() - t;
    const ok = await Prover.verify(vkey, publicSignals, proof);
    log(`prove ${i}: ${ms.toFixed(1)} ms, verified: ${ok}`);
  }
  prover.close();
  document.title = 'done';
} catch (e) {
  log(`error: ${e.message}`);
  document.title = 'error';
}
