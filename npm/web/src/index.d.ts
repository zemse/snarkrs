/** The curves a key can be for, named as snarkjs names them. */
export type Curve = 'bn128' | 'bls12381';

/** A Groth16 proof in snarkjs' `proof.json` shape. */
export interface Groth16Proof {
  pi_a: string[];
  pi_b: string[][];
  pi_c: string[];
  protocol: 'groth16';
  curve: Curve;
}

/** Public signals in snarkjs' `public.json` shape: decimal strings. */
export type PublicSignals = string[];

export interface ProveResult {
  proof: Groth16Proof;
  publicSignals: PublicSignals;
}

export interface LoadOptions {
  /** Where each curve's `snarkrs_web_bg.wasm` is served, when the default URL next to the
   *  package's glue is not reachable. */
  wasmUrl?: { bn254?: string | URL; bls12381?: string | URL };
  /** MSMs whose cost follows the key and not the witness. Default false. */
  constantWork?: boolean;
  /** WebGPU limits to request: `auto` (default), `floor` (spec defaults) or `raised`.
   *  Applies the first time a curve's device opens. */
  profile?: 'auto' | 'floor' | 'raised';
}

export interface VerifyOptions {
  wasmUrl?: { bn254?: string | URL; bls12381?: string | URL };
}

/** A snarkjs `verification_key.json`, parsed or as text. */
export type VerificationKey = { curve: Curve; [k: string]: unknown } | string;

/** The curve of a zkey from its header, as snarkjs tells them apart. */
export function zkeyCurve(zkey: Uint8Array | ArrayBuffer): Curve;

export class Prover {
  private constructor();
  /** The key's curve. */
  readonly curve: Curve;
  /** What `prepare` reported: sizes and the upload's cost. */
  readonly info: Record<string, unknown>;

  /** Whether this context exposes WebGPU (`navigator.gpu`). */
  static supported(): boolean;

  /**
   * Parses the zkey and uploads it to the GPU once; every `prove` reuses it. The curve is
   * read from the zkey header and only that curve's wasm is fetched.
   *
   * The wasm state is global, so one live Prover per curve per JS realm: a second `load`
   * of the same curve throws until the first is closed. Use a Web Worker (or
   * `@snarkrs/web/worker`) per extra key.
   */
  static load(zkey: Uint8Array | ArrayBuffer, options?: LoadOptions): Promise<Prover>;

  /** Proves from a witness (`.wtns` bytes). Calls queue; they never overlap. */
  prove(wtns: Uint8Array | ArrayBuffer): Promise<ProveResult>;

  /** Drops the key, the witness and the GPU buffers. */
  close(): void;

  /** Checks a proof against a verification key. The curve comes from `vkey.curve`. */
  static verify(
    vkey: VerificationKey,
    publicSignals: PublicSignals | string,
    proof: Groth16Proof | string,
    options?: VerifyOptions
  ): Promise<boolean>;
}
