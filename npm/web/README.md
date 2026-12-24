# @snarkrs/web

[snarkrs](https://github.com/zemse/snarkrs)'s Groth16 prover in the browser, on WebGPU. It takes
snarkjs' `.zkey` and `.wtns` files and returns snarkjs' `proof.json` and `public.json` shapes,
for BN254 (`bn128`) and BLS12-381 keys.

## Install

```sh
npm install @snarkrs/web
```

## Usage

```js
import { Prover } from '@snarkrs/web';

if (!Prover.supported()) throw new Error('no WebGPU here');

const prover = await Prover.load(zkeyBytes); // Uint8Array; parsed and uploaded once
const { proof, publicSignals } = await prover.prove(wtnsBytes); // warm, reuses the key
const ok = await Prover.verify(vkeyJson, publicSignals, proof);
prover.close();
```

- The curve is read from the zkey header, and only that curve's wasm is fetched (1.5 MB for
  BN254, 3.1 MB for BLS12-381).
- `Prover.load(zkey, { constantWork: true })` makes MSM cost follow the key, not the witness.
- `wasmUrl: { bn254, bls12381 }` overrides where the `.wasm` files are fetched from.
- The wasm state is module global: one live `Prover` per curve per JS realm. A second `load` of
  the same curve throws until the first is closed.

### From the circuit's input

`prove` also takes the circuit's input and circom's `circuit.wasm`, and calculates the witness
itself:

```js
const wasm = await WebAssembly.compileStreaming(fetch('circuit.wasm')); // or its bytes
const { proof, publicSignals } = await prover.prove({ input: { a: 3, b: '0x10', c: [1n, -2n] }, wasm });
```

- Values are bigints, integers, decimal or `0x` strings, arrays nested as the signal is, and
  objects for buses. Negative values wrap in the field.
- A missing, unknown or wrongly sized signal, a failed assert, and a circuit compiled for another
  curve are errors that say which.
- `calculateWitness({ input, wasm })` returns the `.wtns` bytes alone, the same bytes
  `snarkjs wtns calculate` writes.
- circom 2 output only. The witness is calculated by the circuit's wasm on the CPU.

### Progress

`load` and `prove` take `onProgress`, called as each stage starts and once at the end:

```js
const onProgress = ({ phase, stage, elapsedMs }) => console.log(phase, stage, elapsedMs);
const prover = await Prover.load(zkeyBytes, { onProgress }); // wasm, device, parse, upload, done
await prover.prove(wtnsBytes, { onProgress }); // parse, quotient, msm, assemble, done
```

- `wasm` and `device` come only from the first `load` of a curve, `witness` only from a `prove`
  with an `input`.
- There are no percentages: the stages are the points where the prover already waits for the
  GPU, so listening adds no GPU work.
- What the callback throws is logged and ignored. A failed call rejects and sends no event.

### In a Web Worker

A proof keeps the thread busy, so run it off the main thread. `@snarkrs/web/worker` has the
same API with the prover in its own module worker, one worker per instance:

```js
import { ProverWorker } from '@snarkrs/web/worker';

const prover = await ProverWorker.load(zkeyBytes);
const { proof, publicSignals } = await prover.prove(wtnsBytes);
await prover.close(); // also terminates the worker
```

`onProgress` and `{ input, wasm }` work here too. The witness is calculated in the worker, and
the events are posted back to the page.

### Bundlers

The glue finds its `.wasm` with `new URL('snarkrs_web_bg.wasm', import.meta.url)`, which Vite,
webpack 5 and Rollup rewrite to an emitted asset. With Vite, keep the package out of dependency
pre-bundling so that URL stays next to the glue:

```js
// vite.config.js
export default { optimizeDeps: { exclude: ['@snarkrs/web'] } };
```

## Browser support

WebGPU is required, in a secure context (https or localhost): Chrome and Edge 113+, Safari 26+.
Firefox only where WebGPU is enabled. There is no CPU fallback.

## License

MIT OR Apache-2.0
