/// <reference types="node" />

/** A file: its path, a `file:` URL, or its bytes. */
export type FileSource = string | URL | Buffer | Uint8Array | ArrayBuffer

/** `auto` is the CLI's `--backend auto`, a `snarkrs speed` profile included, decided from the
 * key alone. */
export type Backend = 'auto' | 'cpu' | 'wgpu' | 'metal' | 'cuda'

export interface LoadOptions {
  /** Default `auto`. A backend this platform's addon lacks is an error, never a fallback. */
  backend?: Backend
}

export interface ProveOptions {
  /**
   * Check the proof against the key before returning it. Default true; false is
   * `groth16 prove --self-verify false`, which from an untrusted key can leak the witness.
   */
  selfVerify?: boolean
}

/** snarkjs' proof.json. */
export interface Proof {
  pi_a: string[]
  pi_b: string[][]
  pi_c: string[]
  protocol: 'groth16'
  curve: 'bn128' | 'bls12381'
}

export interface ProveResult {
  proof: Proof
  /** snarkjs' public.json: decimal strings. */
  publicSignals: string[]
}

/** A proving key held ready for many proofs: parsed, and on a GPU uploaded, once. */
export class Prover {
  private constructor(handle: unknown)
  /** Reads and prepares the key off the JS thread. The curve is the zkey header's. */
  static load(zkey: FileSource, options?: LoadOptions): Promise<Prover>
  readonly curve: 'bn128' | 'bls12381'
  /** The backend the key was prepared on, `auto` resolved. */
  readonly backend: Exclude<Backend, 'auto'>
  readonly nPublic: number
  readonly nVars: number
  readonly domainSize: number
  /** Proves a .wtns off the JS thread. Proofs on one prover run one at a time. */
  prove(wtns: FileSource, options?: ProveOptions): Promise<ProveResult>
  verify(vkey: object | string, publicSignals: string[] | string, proof: Proof | string): boolean
  /** Frees the key and its device buffers once any proof in flight is done. */
  close(): void
}

/** Whether the proof verifies; the curve is the vkey's. */
export function verify(
  vkey: object | string,
  publicSignals: string[] | string,
  proof: Proof | string,
): boolean

/** snarkjs' `groth16` namespace, for a one-off proof (cold: the key is loaded each call). */
export const groth16: {
  prove(zkey: FileSource, wtns: FileSource, options?: LoadOptions & ProveOptions): Promise<ProveResult>
  verify(vkey: object | string, publicSignals: string[] | string, proof: Proof | string): Promise<boolean>
}

/**
 * The snarkrs command line in this process: `argv` without the program name. Output goes to
 * the process's stdout and stderr; returns the exit code (0, 1, or 99 for bad usage).
 * Blocks the event loop for as long as the command runs.
 */
export function runCli(argv: string[]): number
