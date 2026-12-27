/// <reference types="node" />

// The namespaces are snarkjs 0.8.1's: its function names, argument order and return values.
// Every function there returns a promise and works off the JS thread, on threads of its own
// and not libuv's (four calls at a time, the rest queued), except that a large JSON result is
// parsed on it. None prints or prompts: what snarkjs logs goes to `logger`, or nowhere.
//
// Different from snarkjs in every namespace: a call snarkjs answers with `false` or `-1` for
// arguments it cannot use (`beacon`, `newZKey`) rejects with an Error instead, so `false` is
// only ever a verdict; an output is written beside its path and renamed over it, so a call
// that fails leaves the old file; and an error may name the `snarkrs` command line's flag for
// an option, `--allow-unblinded` for `allowUnblinded`.
//
// Files are paths or memory, in any mix, as in snarkjs. An object with snarkjs' `type: 'file'`
// and `fileName` is a path too.

/** Something on disk: its path or a `file:` URL. */
export type FilePath = string | URL

/** snarkjs' file in memory: read from `data`, or `data` set by the call that writes it. */
export interface MemFile {
  type: 'mem'
  data?: Uint8Array
}

/**
 * A file to read: its path, a `file:` URL, or its bytes. A path is the fast way, since the
 * addon maps the file; bytes are copied before the call returns, so changing them after it
 * changes nothing. snarkjs' `bigMem` is not taken.
 */
export type FileSource = FilePath | Buffer | Uint8Array | ArrayBuffer | MemFile

/**
 * A file to write: its path, a `file:` URL, or `{type: 'mem'}`, whose `data` is set as the
 * promise resolves and left as it was when it rejects, or resolves to `false`. A step in
 * memory writes nothing to disk, scratch files included, unless `spillDir` is given.
 */
export type FileTarget = FilePath | MemFile

export type CurveName = 'bn128' | 'bls12381'

/** What a call needs of a curve. snarkjs' own curve objects serve too, and so do names. */
export interface Curve {
  readonly name: CurveName
  /** The base field's prime. */
  readonly q: bigint
  /** The scalar field's prime. */
  readonly r: bigint
  /** Does nothing: snarkjs' curves hold threads to end, these hold none. */
  terminate(): Promise<void>
}

/** A curve object, snarkjs' or ours, or a name snarkjs knows: `bn128`, `bn254`, `bls12-381`. */
export type CurveLike = string | { name: string }

/** `auto` takes the backend `snarkrs speed` measured as the faster on this machine at this
 * size, or goes by fixed rules. */
export type Backend = 'auto' | 'cpu' | 'wgpu' | 'metal' | 'cuda'

/** What snarkjs takes as its logger, `console` for one. Any of the four may be missing. */
export interface Logger {
  debug?(message: string): unknown
  info?(message: string): unknown
  warn?(message: string): unknown
  error?(message: string): unknown
}

/** How far a call is. */
export interface Progress {
  /** What it is doing, as a person reads it. */
  phase: string
  /** Work of this phase done so far, in units that mean only their share of `total`. */
  done: number
  /** All the work of this phase, where that is known. */
  total?: number
}

/** Taken by every `exportJson`. */
export interface JsonOptions {
  /**
   * Write the JSON here, as snarkjs' command line lays it out, and resolve to undefined. What a
   * file over some hundred MB needs: a JavaScript string holds at most 512 MB, past which the
   * call rejects without this. A new file with a witness in it is readable by its owner alone.
   */
  out: FilePath
}

/** Taken by every call with a logger. */
export interface ReportOptions {
  /** The logger, for a call that has no argument for it. */
  logger?: Logger | null
  /**
   * Told as each phase starts and at most ten times a second within one. One that throws
   * stops nothing.
   */
  onProgress?: (progress: Progress) => void
}

export interface BackendOptions extends ReportOptions {
  /**
   * Default `auto`. Every backend writes the same bytes. A named one this platform's addon
   * lacks is an error, never a fallback. A contributor's secret key is only ever applied by a
   * constant-time ladder, so a contribution on a backend without one is refused too.
   */
  backend?: Backend
}

export interface ContributeOptions extends BackendOptions {
  /**
   * The hash of the state to build on: `contributionState`'s, or for a challenge file
   * `challengeHash`'s. A file at another is refused before any key is drawn. Hexadecimal digits
   * may have spaces and line breaks among them, as in the four rows snarkjs prints.
   */
  expect?: string | Uint8Array
  /**
   * The contributor's key is kept in memory that is locked in RAM and zeroed after use. What
   * to do when the system will not lock it: `best-effort`, the default, goes on and warns the
   * logger; `locked` rejects; `locked-or-no-swap` rejects where the machine has swap, which the
   * key could be written to. No option of a beacon's, whose key is public.
   */
  secretMemory?: 'best-effort' | 'locked-or-no-swap' | 'locked'
}

/** What a contribution to a file builds on. */
export interface ContributionState {
  contributions: number
  /** The last contribution's name, if it has one. */
  lastName?: string
  /**
   * The hash the last contributor published: in phase 1 the next challenge hash, in phase 2 the
   * contribution hash. With no contribution, the first challenge's or the circuit's.
   */
  hash: Uint8Array
}

export interface MemoryOptions {
  /**
   * RAM a step may hold before it works through a scratch file, with the same result: a
   * number of MiB, `off` for no limit, or `auto`, the default, for what the machine has free.
   * Unset, the environment's `G16_CEREMONY_MEM`. No limit holds for a step whose output, or a
   * verify whose file, is in memory, unless there is a directory for its scratch files.
   */
  memoryLimit?: number | 'auto' | 'off'
  /**
   * Where scratch files go, here or in `G16_CEREMONY_SPILL_DIR`: beside the output unless set,
   * and nowhere for one in memory.
   */
  spillDir?: FilePath
}

export interface PtauVerifyOptions extends ReportOptions, MemoryOptions {
  /** Refuse a file whose every contribution is a beacon, which is a warning otherwise. */
  strict?: boolean
  /**
   * The largest beacon exponent recomputed, 36 by default and at most 63. A beacon that
   * claims more is refused before any of its 2^n rounds run.
   */
  maxBeaconExp?: number
}

export interface SetupOptions extends BackendOptions, MemoryOptions {
  /** Refuse a circuit with custom gates, which a Groth16 key cannot hold: a warning otherwise. */
  strict?: boolean
  /**
   * Skip checking the ptau's points. Only for a file a run without this has accepted: a bad
   * one gives a bad key and no error.
   */
  trustPtau?: boolean
}

export interface ZkeyVerifyOptions extends PtauVerifyOptions {
  /**
   * `exact`, the default, compares every A, B1 and B2 point. `random` checks one random
   * linear combination of each section, usually faster and wrong with probability under 2^-126.
   */
  check?: 'exact' | 'random'
}

export interface VerifierExportOptions extends ReportOptions {
  /** Refuse a key without a contribution, or with beacons alone: a warning otherwise. */
  strict?: boolean
  /**
   * Export a key whose gamma and delta are equal, one that never had a contribution. Refused
   * otherwise, as in snarkjs: anyone can forge a proof its verifier accepts.
   */
  allowUnblinded?: boolean
}

export interface WitnessOptions extends ReportOptions {
  /** Seconds the wasm may run. None by default: the clock costs 15 to 20% of the time. */
  witnessTimeout?: number
  /** Run the module's own checks, as snarkjs' `sanityCheck`. */
  sanityCheck?: boolean
  /**
   * Allow a generator that is circom's `--c` binary. It runs as this user, outside the wasm
   * sandbox, and reads `input` from a file, so pass input.json's path.
   */
  nativeWitness?: boolean
}

export interface LoadOptions extends BackendOptions {
  /**
   * When a GPU proof fails its self-verify or the device faults, prove once more on it and
   * then on the CPU; when the device is out of memory, on the CPU at once. Default true, and
   * reported to the logger and in the result's `fallbacks`. The CPU reads the key again, so
   * keep the file: a key given as bytes is held in memory for it unless this is false.
   */
  fallback?: boolean
  /**
   * The circuit's verification key, from a source independent of the zkey. Its public input
   * count is checked before proving and the proof against it after.
   */
  vkey?: object | string
  /** Fixed MSM scheduling, whatever the witness. Slower, and no constant-time guarantee. */
  constantWork?: boolean
  /**
   * The size of the thread pool for this call, one of its own; the process's otherwise. A
   * GPU backend's share of the work on the CPU stays on the process's.
   */
  threads?: number
  /** Check every point of the key in the prime-order subgroup, not only on the curve. */
  subgroupCheck?: boolean
}

export interface ProveOptions extends ReportOptions {
  /**
   * Check the proof against the key before returning it. Default true; false is
   * `groth16 prove --self-verify false`, which from an untrusted key can leak the witness.
   */
  selfVerify?: boolean
  /** Put `backend` and `timings` in the result. */
  stageTimings?: boolean
  /** As at load, whose value it is by default. False turns off a prover's fallback. */
  fallback?: boolean
  /** As at load, whose value it is by default. */
  vkey?: object | string
  /** As at load, whose value it is by default. */
  threads?: number
}

/** snarkjs' proof.json. */
export interface Proof {
  pi_a: string[]
  pi_b: string[][]
  pi_c: string[]
  protocol: 'groth16'
  curve: CurveName
}

/** Microseconds of each stage, of the attempt that made the proof but for the total. */
export interface StageTimings {
  gatherUs: number
  nttUs: number
  pointwiseUs: number
  msmUs: number
  assembleUs: number
  verifyUs: number
  totalUs: number
}

export interface Fallback {
  /** The backend that failed. */
  backend: string
  /** `retry` on it, on to the `cpu`, or `suspect`: it failed a proof twice that the CPU made. */
  action: 'retry' | 'cpu' | 'suspect'
  cause?: string
}

export interface ProveResult {
  proof: Proof
  /** snarkjs' public.json: decimal strings. */
  publicSignals: string[]
  /** The backend that made the proof. With `stageTimings`. */
  backend?: Exclude<Backend, 'auto'>
  /** With `stageTimings`. */
  timings?: StageTimings
  /** What a failing device led to. Absent when nothing failed. */
  fallbacks?: Fallback[]
}

export interface VerifyOptions {
  /** Refuse a number with leading zeros, which snarkjs reads but never writes. */
  strict?: boolean
}

/** A proving key held ready for many proofs: parsed, and on a GPU uploaded, once. */
export class Prover {
  private constructor(handle: unknown)
  /** Reads and prepares the key off the JS thread. The curve is the zkey header's. */
  static load(
    zkey: FileSource,
    options?: LoadOptions & Pick<ProveOptions, 'selfVerify'>,
  ): Promise<Prover>
  readonly curve: CurveName
  /** The backend the key was prepared on, `auto` resolved. */
  readonly backend: Exclude<Backend, 'auto'>
  readonly nPublic: number
  readonly nVars: number
  readonly domainSize: number
  /** Proves a .wtns off the JS thread. Proofs on one prover run one at a time. */
  prove(wtns: FileSource, options?: ProveOptions): Promise<ProveResult>
  verify(
    vkey: object | string,
    publicSignals: string[] | string,
    proof: Proof | string,
    options?: VerifyOptions,
  ): boolean
  /** Frees the key and its device buffers once any proof in flight is done. */
  close(): void
}

/**
 * Whether the proof verifies; the curve is the vkey's. On the calling thread, some
 * milliseconds. Throws for signals or a proof that do not read, where `groth16.verify`
 * answers false.
 */
export function verify(
  vkey: object | string,
  publicSignals: string[] | string,
  proof: Proof | string,
  options?: VerifyOptions,
): boolean

/** A signal's value, or an array of them, nested as the circuit's is. */
export type Signal = string | number | bigint | boolean | Signal[] | { [name: string]: Signal }
/** The circuit's input signals, or the path of an input.json, which snarkjs does not take. */
export type Signals = { [name: string]: Signal } | FilePath

/** snarkjs' `groth16` namespace, for a one-off proof (cold: the key is loaded each call). */
export const groth16: {
  /** `zKey.newZKey` by the command line's name. Not in snarkjs. */
  setup: typeof zKey.newZKey
  prove(zkey: FileSource, wtns: FileSource, options?: LoadOptions & ProveOptions): Promise<ProveResult>
  prove(
    zkey: FileSource,
    wtns: FileSource,
    logger: Logger | null | undefined,
    options?: LoadOptions & ProveOptions,
  ): Promise<ProveResult>
  /**
   * The witness and its proof. A wasm's witness never touches the disk. `wtnsCalcOptions` and
   * `proverOptions` are read as one object, so either takes any option.
   */
  fullProve(
    input: Signals,
    wasm: FileSource,
    zkey: FileSource,
    logger?: Logger | null,
    wtnsCalcOptions?: WitnessOptions & LoadOptions & ProveOptions,
    proverOptions?: WitnessOptions & LoadOptions & ProveOptions,
  ): Promise<ProveResult>
  /**
   * False for a proof that does not verify and for one, or signals, that do not read; the
   * reason goes to the logger. Rejects for a vkey that does not read, and unlike snarkjs,
   * which warns, for one whose gamma and delta are equal: anyone can forge a proof for it.
   */
  verify(
    vkey: object | string,
    publicSignals: string[] | string,
    proof: Proof | string,
    logger?: Logger | null,
    options?: VerifyOptions & ReportOptions,
  ): Promise<boolean>
  /** The arguments of the verifier contract's `verifyProof`, as text. */
  exportSolidityCallData(proof: Proof | string, publicSignals: string[] | string): Promise<string>
}

/** One JSON object per snarkjs export; its fields are snarkjs' own. */
export type Json = any

/**
 * snarkjs' `powersOfTau` namespace: phase 1. Hashes are 64 bytes.
 *
 * `entropy` is mixed with 64 bytes of the system's randomness. Left out or empty it is that
 * randomness alone, where snarkjs prompts for some. It is never logged. The addon's copy of it is
 * zeroed, but JavaScript's own string cannot be, by anyone: leave it out, or treat it as public.
 */
export const powersOfTau: {
  /** A fresh file at 2^power, 1 to 28. Resolves to the first challenge hash. */
  newAccumulator(
    curve: CurveLike,
    power: number,
    ptau: FileTarget,
    logger?: Logger | null,
    options?: ReportOptions,
  ): Promise<Uint8Array>
  /** What a contribution to `ptau` builds on. */
  contributionState(ptau: FileSource): Promise<ContributionState>
  /** The hash of a challenge file, which names its state as `contributionState` does the ptau's. */
  challengeHash(
    challenge: FileSource,
    logger?: Logger | null,
    options?: ReportOptions,
  ): Promise<Uint8Array>
  /** Resolves to the response hash. */
  contribute(
    oldPtau: FileSource,
    newPtau: FileTarget,
    name?: string | null,
    entropy?: string | null,
    logger?: Logger | null,
    options?: ContributeOptions,
  ): Promise<Uint8Array>
  /**
   * The contribution of a public beacon: SHA-256 iterated 2^n times, n from 10 to 63, over
   * `beaconHash` in hexadecimal. Resolves to the response hash.
   */
  beacon(
    oldPtau: FileSource,
    newPtau: FileTarget,
    name: string | null | undefined,
    beaconHash: string,
    numIterationsExp: number | string,
    logger?: Logger | null,
    options?: BackendOptions,
  ): Promise<Uint8Array>
  /** Resolves to the challenge hash. */
  exportChallenge(
    ptau: FileSource,
    challenge: FileTarget,
    logger?: Logger | null,
    options?: ReportOptions,
  ): Promise<Uint8Array>
  challengeContribute(
    curve: CurveLike,
    challenge: FileSource,
    response: FileTarget,
    entropy?: string | null,
    logger?: Logger | null,
    options?: ContributeOptions,
  ): Promise<void>
  /**
   * Resolves to the next challenge hash. As in snarkjs, unless `importPoints` is true the new
   * file has the contributions and no points, and only another import can use it.
   */
  importResponse(
    oldPtau: FileSource,
    response: FileSource,
    newPtau: FileTarget,
    name: string | null | undefined,
    importPoints: boolean,
    logger?: Logger | null,
    options?: ReportOptions,
  ): Promise<Uint8Array>
  /** Computes what phase 2 needs. The long one. */
  preparePhase2(
    oldPtau: FileSource,
    newPtau: FileTarget,
    logger?: Logger | null,
    options?: BackendOptions & MemoryOptions,
  ): Promise<void>
  /** Converts a file prepared by a snarkjs older than 0.3. */
  convert(
    oldPtau: FileSource,
    newPtau: FileTarget,
    logger?: Logger | null,
    options?: BackendOptions,
  ): Promise<void>
  /**
   * Writes `<template>01.ptau` and on, one for every power below the file's, or for `powers`
   * alone. All are written or none. The template is a path: several files do not go into one
   * `{type: 'mem'}`.
   */
  truncate(
    ptau: FileSource,
    template: FilePath,
    logger?: Logger | null,
    options?: ReportOptions & { powers?: number[] },
  ): Promise<true>
  /** False for a file that does not verify, the reason to the logger. */
  verify(ptau: FileSource, logger?: Logger | null, options?: PtauVerifyOptions): Promise<boolean>
  /** `verbose` is ignored: it is for snarkjs' printing. The options may take its place. */
  exportJson(ptau: FileSource, verbose?: boolean): Promise<Json>
  exportJson(
    ptau: FileSource,
    verbose: boolean | undefined,
    options: JsonOptions,
  ): Promise<undefined>
  exportJson(ptau: FileSource, options: JsonOptions): Promise<undefined>
}

/** snarkjs' `zKey` namespace: phase 2 and the key's exports. `entropy` is as in phase 1. */
export const zKey: {
  /**
   * The initial key of a circuit, not yet safe to prove with: `contribute` to it. Resolves to
   * the circuit hash.
   */
  newZKey(
    r1cs: FileSource,
    ptau: FileSource,
    zkey: FileTarget,
    logger?: Logger | null,
    options?: SetupOptions,
  ): Promise<Uint8Array>
  /** What a contribution to `zkey` builds on. */
  contributionState(zkey: FileSource): Promise<ContributionState>
  /** `contributionState` of a bellman MPCParameters file, which keeps no names. */
  bellmanContributionState(curve: CurveLike, mpcparams: FileSource): Promise<ContributionState>
  /** Resolves to the contribution hash. */
  contribute(
    oldZkey: FileSource,
    newZkey: FileTarget,
    name?: string | null,
    entropy?: string | null,
    logger?: Logger | null,
    options?: ContributeOptions,
  ): Promise<Uint8Array>
  /** As `powersOfTau.beacon`. Resolves to the contribution hash. */
  beacon(
    oldZkey: FileSource,
    newZkey: FileTarget,
    name: string | null | undefined,
    beaconHash: string,
    numIterationsExp: number | string,
    logger?: Logger | null,
    options?: BackendOptions,
  ): Promise<Uint8Array>
  exportBellman(
    zkey: FileSource,
    mpcparams: FileTarget,
    logger?: Logger | null,
    options?: ReportOptions,
  ): Promise<void>
  /** Resolves to the contribution hash. */
  bellmanContribute(
    curve: CurveLike,
    challenge: FileSource,
    response: FileTarget,
    entropy?: string | null,
    logger?: Logger | null,
    options?: ContributeOptions,
  ): Promise<Uint8Array>
  /** False for parameters that do not continue the zkey's contributions. */
  importBellman(
    oldZkey: FileSource,
    mpcparams: FileSource,
    newZkey: FileTarget,
    name?: string | null,
    logger?: Logger | null,
    options?: ReportOptions,
  ): Promise<boolean>
  /**
   * Whether the key follows from the initial one, which nothing here ties to a circuit. False
   * for a key that does not verify, the reason to the logger.
   */
  verifyFromInit(
    initZkey: FileSource,
    ptau: FileSource,
    zkey: FileSource,
    logger?: Logger | null,
    options?: ZkeyVerifyOptions,
  ): Promise<boolean>
  /**
   * Whether the key is the circuit's, which costs a setup. `backend` runs that setup; the
   * checks are always the CPU's.
   */
  verifyFromR1cs(
    r1cs: FileSource,
    ptau: FileSource,
    zkey: FileSource,
    logger?: Logger | null,
    options?: ZkeyVerifyOptions & Pick<SetupOptions, 'backend' | 'trustPtau'>,
  ): Promise<boolean>
  /** snarkjs' verification_key.json, parsed. */
  exportVerificationKey(
    zkey: FileSource,
    logger?: Logger | null,
    options?: VerifierExportOptions,
  ): Promise<Json>
  /**
   * The source of a verifier contract with snarkjs' interface: snarkrs' own MIT one, on
   * either curve. `templates` is in snarkjs' place for them and ignored.
   */
  exportSolidityVerifier(
    zkey: FileSource,
    templates?: unknown,
    logger?: Logger | null,
    options?: VerifierExportOptions,
  ): Promise<string>
  exportJson(zkey: FileSource): Promise<Json>
  exportJson(zkey: FileSource, options: JsonOptions): Promise<undefined>
}

/** What `r1cs.info` resolves to: snarkjs' object without its `F`. */
export interface R1csInfo {
  n8: number
  prime: bigint
  curve: Curve
  nVars: number
  nOutputs: number
  nPubInputs: number
  nPrvInputs: number
  nLabels: number
  nConstraints: number
  useCustomGates: boolean
}

/** snarkjs' `r1cs` namespace. */
export const r1cs: {
  /** No Plonk counts: snarkjs' `checkAdditions` is ignored. */
  info(r1cs: FileSource, logger?: Logger | null, options?: ReportOptions): Promise<R1csInfo>
  /**
   * Logs every constraint at `info`. Takes the two files, where snarkjs takes the objects it
   * parsed from them.
   */
  print(
    r1cs: FileSource,
    sym: FileSource,
    logger?: Logger | null,
    options?: ReportOptions,
  ): Promise<void>
  exportJson(
    r1cs: FileSource,
    logger: Logger | null | undefined,
    options: ReportOptions & JsonOptions,
  ): Promise<undefined>
  exportJson(r1cs: FileSource, logger?: Logger | null, options?: ReportOptions): Promise<Json>
}

/**
 * snarkjs' `wtns` namespace. A new witness file is readable by its owner alone. A circuit's
 * `log()` goes to the logger, where snarkjs prints it.
 */
export const wtns: {
  /** To a file, or into `{type: 'mem'}`, whose `data` it sets. circom 2 circuits only. */
  calculate(
    input: Signals,
    wasm: FileSource,
    wtns: FileTarget,
    options?: WitnessOptions,
  ): Promise<void>
  /**
   * `calculate` with the module's own checks on. `get`, `set` and `trigger` log nothing, as in
   * snarkjs for a circom 2 circuit.
   */
  debug(
    input: Signals,
    wasm: FileSource,
    wtns: FileTarget,
    sym: FileSource,
    options?: WitnessOptions & { get?: boolean; set?: boolean; trigger?: boolean },
    logger?: Logger | null,
  ): Promise<void>
  /** Whether the witness satisfies every constraint; the first it fails goes to the logger. */
  check(
    r1cs: FileSource,
    wtns: FileSource,
    logger?: Logger | null,
    options?: ReportOptions,
  ): Promise<boolean>
  exportJson(wtns: FileSource): Promise<bigint[]>
  exportJson(wtns: FileSource, options: JsonOptions): Promise<undefined>
}

/** snarkjs' `curves`, as far as the calls here need a curve: no arithmetic. */
export const curves: {
  getCurveFromName(name: string): Promise<Curve>
  getCurveFromQ(q: bigint | string): Promise<Curve>
  getCurveFromR(r: bigint | string): Promise<Curve>
}

export interface FileSection {
  id: number
  /** Where its content starts. */
  offset: number
  /** Bytes of it in the file, fewer than `declared` in the section a truncated file ends in. */
  bytes: number
  declared: number
}

export interface ContributionInfo {
  /** As the file labels it, which no hash covers. */
  type: 'contribution' | 'beacon'
  name: string | null
}

/** What `fileInfo` resolves to. The header's fields are absent where it does not read. */
export interface FileInfo {
  type: 'ptau' | 'zkey' | 'r1cs' | 'wtns'
  /** Null for a curve that is neither, or a header that does not read. */
  curve: CurveName | null
  bytes: number
  truncated: boolean
  declaredSections: number
  sections: FileSection[]
  /** ptau and zkey: oldest first. */
  contributions?: ContributionInfo[] | null
  /** ptau. */
  power?: number
  /** ptau: that of the ceremony it was truncated from. */
  ceremonyPower?: number
  /** ptau: whether it is prepared for phase 2. */
  prepared?: boolean
  /** ptau: every section there, at the size its power gives. */
  complete?: boolean
  /** zkey. */
  protocol?: 'groth16'
  /** zkey. */
  nPublic?: number
  /** zkey. */
  domainSize?: number
  /** zkey and r1cs. */
  nVars?: number
  /** r1cs. */
  nConstraints?: number
  /** r1cs. */
  nOutputs?: number
  /** r1cs. */
  nPubInputs?: number
  /** r1cs. */
  nPrvInputs?: number
  /** r1cs. */
  nLabels?: number
  /** r1cs. */
  customGates?: boolean
  /** wtns. */
  nWitness?: number
}

/**
 * What a .ptau, .zkey, .r1cs or .wtns says it is, told apart by content, even of a download
 * cut short. It checks nothing: see the verifies. Not in snarkjs.
 */
export function fileInfo(file: FileSource): Promise<FileInfo>

/**
 * The snarkrs command line in this process: `argv` without the program name. Output goes to
 * the process's stdout and stderr; returns the exit code (0, 1, or 99 for bad usage).
 * Blocks the event loop for as long as the command runs.
 */
export function runCli(argv: string[]): number
