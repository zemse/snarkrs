import type {
  Curve,
  Groth16Proof,
  LoadOptions,
  ProveOptions,
  ProveResult,
  PublicSignals,
  VerificationKey,
  VerifyOptions,
  WitnessSource
} from './index.js';

export interface WorkerLoadOptions extends LoadOptions {
  /** A worker running `@snarkrs/web/worker-script`, instead of the one this starts. */
  worker?: Worker;
  /** Transfer the zkey's buffer to the worker instead of copying it. */
  transfer?: boolean;
}

/** The `Prover` API, with the prover in its own module Web Worker. */
export class ProverWorker {
  private constructor();
  readonly curve: Curve;
  readonly info: Record<string, unknown>;
  static load(zkey: Uint8Array, options?: WorkerLoadOptions): Promise<ProverWorker>;
  /** As `Prover.prove`; from `{ input, wasm }` the witness is calculated in the worker too. */
  prove(
    witness: Uint8Array | ArrayBuffer | WitnessSource,
    options?: ProveOptions
  ): Promise<ProveResult>;
  verify(
    vkey: VerificationKey,
    publicSignals: PublicSignals | string,
    proof: Groth16Proof | string,
    options?: VerifyOptions
  ): Promise<boolean>;
  /** Unloads the key and terminates the worker. */
  close(): Promise<void>;
}
