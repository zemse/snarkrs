import type { Groth16, PowersOfTau, R1cs, WasmOptions, Wtns, ZKey } from './ceremony.js';

export interface CeremonyWorkerOptions extends WasmOptions {
  /** A worker running `@snarkrs/web/ceremony-worker-script`, instead of the one this starts. */
  worker?: Worker;
}

/**
 * The API of `@snarkrs/web/ceremony` with the work in a module Web Worker. Files are copied to it
 * before the call returns, or moved with the option `transfer`; `logger` and `onProgress` are
 * called on this side.
 */
export class CeremonyWorker {
  constructor(options?: CeremonyWorkerOptions);
  readonly groth16: Groth16;
  readonly zKey: ZKey;
  readonly powersOfTau: PowersOfTau;
  readonly r1cs: R1cs;
  readonly wtns: Wtns;
  /** Ends the worker, and with it the call it is on: every promise not yet settled rejects. */
  close(): void;
}
