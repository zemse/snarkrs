import type { Curve as CurveName, Groth16Proof, PublicSignals, VerificationKey } from './index.js';

// The namespaces are snarkjs 0.8.1's, as `@snarkrs/native` has them: its function names, argument
// order and return values, for the calls here. A call snarkjs answers with `false` for
// arguments it cannot use rejects instead, so `false` is only ever a verdict.
//
// Everything runs on the CPU, on the calling thread, one call at a time and each on a fresh
// wasm instance, whose memory is zeroed after it. A call that rejects leaves nothing behind.

/** snarkjs' file in memory: read from `data`, or `data` set by the call that writes it. */
export interface MemFile {
  type: 'mem';
  data?: Uint8Array;
}

/** A file to read. Leave its bytes alone until the call has settled. */
export type FileSource = Uint8Array | ArrayBuffer | MemFile;

/** A file to write, its `data` set as the promise resolves and left as it was when it rejects. */
export type FileTarget = MemFile;

/** What a call needs of a curve. */
export interface Curve {
  readonly name: CurveName;
  /** The base field's prime. */
  readonly q: bigint;
  /** The scalar field's prime. */
  readonly r: bigint;
  /** Does nothing: snarkjs' curves hold threads to end, these hold none. */
  terminate(): Promise<void>;
}

/** A curve object, snarkjs' or ours, or a name snarkjs knows: `bn128`, `bn254`, `bls12-381`. */
export type CurveLike = string | { name: string };

/** What snarkjs takes as its logger, `console` for one. Any of the four may be missing. */
export interface Logger {
  debug?(message: string): unknown;
  info?(message: string): unknown;
  warn?(message: string): unknown;
  error?(message: string): unknown;
}

/** How far a call is. */
export interface Progress {
  /** What it is doing, as a person reads it. */
  phase: string;
  /** Work of this phase done so far, in units that mean only their share of `total`. */
  done: number;
  /** All the work of this phase, where that is known. */
  total?: number;
}

export interface CallOptions {
  /** The logger, for a call given none in its place. */
  logger?: Logger | null;
  /**
   * Told as each phase starts and at most ten times a second within one. One that throws
   * stops nothing.
   */
  onProgress?: (progress: Progress) => void;
  /** There is only the CPU here. */
  backend?: 'auto' | 'cpu';
  /**
   * `CeremonyWorker` alone: move the files' buffers to the worker instead of copying them,
   * which leaves the caller's arrays empty, whatever becomes of the call.
   */
  transfer?: boolean;
}

export interface PtauVerifyOptions extends CallOptions {
  /** Refuse a file whose every contribution is a beacon, which is a warning otherwise. */
  strict?: boolean;
  /**
   * The largest beacon exponent recomputed, 36 by default and at most 63. A beacon that
   * claims more is refused before any of its 2^n rounds run.
   */
  maxBeaconExp?: number;
}

export interface ZkeyVerifyOptions extends PtauVerifyOptions {
  /**
   * `exact`, the default, compares every A, B1 and B2 point. `random` checks one random
   * linear combination of each section, wrong with probability under 2^-126. On the one thread
   * there is here it is the slower of the two.
   */
  check?: 'exact' | 'random';
}

export interface VerifierExportOptions extends CallOptions {
  /** Refuse a key without a contribution, or with beacons alone: a warning otherwise. */
  strict?: boolean;
  /**
   * Export a key whose gamma and delta are equal, one that never had a contribution. Refused
   * otherwise, as in snarkjs: anyone can forge a proof its verifier accepts.
   */
  allowUnblinded?: boolean;
}

/** What `r1cs.info` resolves to: snarkjs' object without its `F`. */
export interface R1csInfo {
  n8: number;
  prime: bigint;
  curve: Curve;
  nVars: number;
  nOutputs: number;
  nPubInputs: number;
  nPrvInputs: number;
  nLabels: number;
  nConstraints: number;
  useCustomGates: boolean;
}

export interface Groth16 {
  /** The arguments of the verifier contract's `verifyProof`, as text. */
  exportSolidityCallData(
    proof: Groth16Proof | string,
    publicSignals: PublicSignals | string
  ): Promise<string>;
}

/**
 * snarkjs' `zKey` namespace. `entropy` is mixed with 64 bytes of `crypto.getRandomValues`. Left
 * out or empty it is those alone, where snarkjs prompts for some, and without them there is no
 * contribution. It is never logged. The key and the entropy are zeroed in wasm's memory when the
 * call ends, but a browser cannot lock that memory in RAM, nor erase the string given here.
 */
export interface ZKey {
  /** Resolves to the contribution hash, 64 bytes. */
  contribute(
    oldZkey: FileSource,
    newZkey: FileTarget,
    name?: string | null,
    entropy?: string | null,
    logger?: Logger | null,
    options?: CallOptions
  ): Promise<Uint8Array>;
  /**
   * The contribution of a public beacon: SHA-256 iterated 2^n times, n from 10 to 63, over
   * `beaconHash` in hexadecimal. Resolves to the contribution hash.
   */
  beacon(
    oldZkey: FileSource,
    newZkey: FileTarget,
    name: string | null | undefined,
    beaconHash: string,
    numIterationsExp: number | string,
    logger?: Logger | null,
    options?: CallOptions
  ): Promise<Uint8Array>;
  /**
   * Whether the key follows from the initial one, which nothing here ties to a circuit. False
   * for a key that does not verify, the reason to the logger.
   */
  verifyFromInit(
    initZkey: FileSource,
    ptau: FileSource,
    zkey: FileSource,
    logger?: Logger | null,
    options?: ZkeyVerifyOptions
  ): Promise<boolean>;
  /** Whether the key is the circuit's, which costs a setup. */
  verifyFromR1cs(
    r1cs: FileSource,
    ptau: FileSource,
    zkey: FileSource,
    logger?: Logger | null,
    options?: ZkeyVerifyOptions & {
      /**
       * Skip checking the ptau's points. Only for a file a run without this has accepted: a bad
       * one can pass a bad key.
       */
      trustPtau?: boolean;
    }
  ): Promise<boolean>;
  /** snarkjs' verification_key.json, parsed. */
  exportVerificationKey(
    zkey: FileSource,
    logger?: Logger | null,
    options?: VerifierExportOptions
  ): Promise<Exclude<VerificationKey, string>>;
  /**
   * The source of a verifier contract with snarkjs' interface: snarkrs' own MIT one, on
   * either curve. `templates` is in snarkjs' place for them and ignored.
   */
  exportSolidityVerifier(
    zkey: FileSource,
    templates?: unknown,
    logger?: Logger | null,
    options?: VerifierExportOptions
  ): Promise<string>;
}

/** snarkjs' `powersOfTau` namespace, the contributor's half of it. `entropy` is as in `zKey`. */
export interface PowersOfTau {
  /** Resolves to the response hash, 64 bytes. */
  contribute(
    oldPtau: FileSource,
    newPtau: FileTarget,
    name?: string | null,
    entropy?: string | null,
    logger?: Logger | null,
    options?: CallOptions
  ): Promise<Uint8Array>;
  challengeContribute(
    curve: CurveLike,
    challenge: FileSource,
    response: FileTarget,
    entropy?: string | null,
    logger?: Logger | null,
    options?: CallOptions
  ): Promise<void>;
  /** False for a file that does not verify, the reason to the logger. */
  verify(ptau: FileSource, logger?: Logger | null, options?: PtauVerifyOptions): Promise<boolean>;
}

export interface R1cs {
  /** No Plonk counts: snarkjs' `checkAdditions` is ignored. */
  info(r1cs: FileSource, logger?: Logger | null, options?: CallOptions): Promise<R1csInfo>;
}

export interface Wtns {
  /** Whether the witness satisfies every constraint; the first it fails goes to the logger. */
  check(
    r1cs: FileSource,
    wtns: FileSource,
    logger?: Logger | null,
    options?: CallOptions
  ): Promise<boolean>;
}

export interface WasmOptions {
  /**
   * Where the ceremony's `.wasm` is served, when the default URL in the package's dist/ceremony
   * is not reachable, or its bytes, or the compiled module.
   */
  wasm?: string | URL | Uint8Array | ArrayBuffer | WebAssembly.Module;
}

/**
 * Fetches and compiles the wasm ahead of the first call, which does it otherwise. Does nothing
 * once it is loaded.
 */
export function load(options?: WasmOptions): Promise<void>;

export const groth16: Groth16;
export const zKey: ZKey;
export const powersOfTau: PowersOfTau;
export const r1cs: R1cs;
export const wtns: Wtns;
