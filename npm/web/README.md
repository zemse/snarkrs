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
  BN254, 4.3 MB for BLS12-381).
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

## Trusted setup

`@snarkrs/web/ceremony` adds a contribution to a key in the browser, and has the other calls that
need no GPU. The names, arguments and return values are snarkjs' and `@snarkrs/native`'s. It runs on
the CPU, on both curves, and needs no WebGPU. For a contribution use it through
`@snarkrs/web/ceremony-worker`, the same in a module worker, so that the page stays responsive:

```js
import { CeremonyWorker } from '@snarkrs/web/ceremony-worker';

const ceremony = new CeremonyWorker();
const out = { type: 'mem' };
const hash = await ceremony.zKey.contribute(zkeyBytes, out, 'Alice', 'some random text', console, {
  onProgress: ({ phase, done, total }) => {}
});
await fetch('/contributions', { method: 'POST', body: out.data }); // the new zkey, a Uint8Array
ceremony.close(); // ends the worker, and whatever it is still doing
```

- `zKey`: `contribute`, `beacon`, `verifyFromInit`, `verifyFromR1cs`, `exportVerificationKey`,
  `exportSolidityVerifier`.
- `powersOfTau`: `contribute`, `challengeContribute`, `verify`.
- `groth16.exportSolidityCallData`, `r1cs.info`, `wtns.check`.
- A file is a `Uint8Array`, an `ArrayBuffer` or `{ type: 'mem', data }`, and one that is written is
  `{ type: 'mem' }`, whose `data` is set when the promise resolves. There are no paths or URLs.
- A verify resolves to `false` for a file that does not verify, with the reason to the logger.
  Everything else that goes wrong rejects, and the next call works.

The entropy is mixed with 64 bytes of `crypto.getRandomValues`, which are all there is when it is
left out. Without `getRandomValues` a contribution rejects. The key is applied by the
constant-time CPU code and never on a GPU. Each call has its own wasm instance, whose memory is
zeroed when it ends. JavaScript cannot erase the entropy string itself, and a browser cannot lock
memory in RAM: while a contribution runs, the system may write its key to swap. For a ceremony that
matters, contribute with the command line.

The wasm is a module of its own, 6.8 MB (1.7 MB gzipped), fetched by the first call: a page
that only proves does not download it. `load()`, or `new CeremonyWorker({ wasm: url })`, says where
it is served.

**Limits.** It runs on one thread. Rough times on a busy M2 Max, on BN254:

| zkey | `contribute` | wasm memory |
| --- | --- | --- |
| 7 MB, 10k wires, 2^14 domain | 4 to 13 s | 17 MB |
| 34 MB, 59k wires, 2^16 domain | 18 to 47 s | 74 MB |

BLS12-381 takes a bit over twice as long. A contribution holds the old key and the new one, so
about 2.2 times the key, of the 4 GB a wasm module can have, with the page's own copies on top.
No file can be over 2 GB. In practice time runs out first: contribute to keys past a few hundred
MB with the command line or `@snarkrs/native`. A verify needs the whole prepared ptau in memory
too, and `verifyFromR1cs` costs a setup.

### Bundlers

The glue finds its `.wasm` with `new URL('snarkrs_web_bg.wasm', import.meta.url)`, which Vite,
webpack 5 and Rollup rewrite to an emitted asset. With Vite, keep the package out of dependency
pre-bundling so that URL stays next to the glue:

```js
// vite.config.js
export default { optimizeDeps: { exclude: ['@snarkrs/web'] } };
```

## Browser support

WebGPU is required to prove, in a secure context (https or localhost): Chrome and Edge 113+, Safari 26+.
Firefox only where WebGPU is enabled. There is no CPU fallback.

## License

MIT OR Apache-2.0
