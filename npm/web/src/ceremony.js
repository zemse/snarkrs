// `@snarkrs/web/ceremony`: the trusted setup and the calls that need no GPU, on the CPU, for
// BN254 and BLS12-381. A wasm module of its own, fetched by the first call that needs it.
//
// It runs on the calling thread. `@snarkrs/web/ceremony-worker` is the same in a Web Worker.

import { namespaces } from './ceremony-api.js';
import { load, run } from './ceremony-run.js';

export { load };
export const { groth16, zKey, powersOfTau, r1cs, wtns } = namespaces(run);
