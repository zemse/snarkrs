/// <reference lib="webworker" />
/// The prover's host. Everything expensive on our side of the comparison happens in here.
///
/// **Why a worker.** The clock is on the main thread and the run refuses any timing taken
/// while the tab is hidden. A one-second synchronous stretch of wasm on the main thread does
/// not merely block paint, it blocks the check that is supposed to notice. It also freezes
/// the progress ring, which for a page whose whole job is to look like it is working is not
/// a cosmetic problem.
///
/// **Why exactly one worker and not a pool.** wgpu's `fragile-send-sync-non-atomic-wasm` is
/// what lets `wgpu::Device` satisfy `Backend: Send + Sync`, and it is sound only in a build
/// without `+atomics`. `wasm-bindgen-rayon` requires `+atomics`. Browser threads and a Send
/// GPU backend are mutually exclusive in one module, so the prover lives in one worker and
/// the zkey never crosses a postMessage boundary.
///
/// The protocol is request/response keyed on an id, with the handler's own data nested under
/// `value` rather than spread into the envelope. It was spread once, and a handler returning
/// its own `ok` field overwrote the envelope's: `verify` reporting a good proof came out as
/// a rejected promise. Nesting makes the collision impossible rather than documented.

import { PKG_BLS_VERSION, PKG_VERSION } from '../pkg-version';

type Wasm = {
  default: (m?: unknown) => Promise<unknown>;
  start: () => void;
  create_prover: (profile?: string) => Promise<void>;
  caps: () => string;
  zkey_alloc: (n: number) => number;
  zkey_take: (p: number, n: number) => void;
  wtns_alloc: (n: number) => number;
  wtns_take: (p: number, n: number) => void;
  bytes_free: (p: number, n: number) => void;
  unload: () => void;
  prepare: () => Promise<string>;
  prove: (constantWork?: boolean) => Promise<string>;
  prove_h_only: () => Promise<string>;
  prove_msm_probe: (which: string) => Promise<string>;
  /// `debug-trace` builds only (`G16_WASM_DEBUG_TRACE=1 npm run wasm`).
  prove_trace?: () => Promise<string>;
  cpu_prepare: () => string;
  cpu_prove_trace?: () => string;
  set_reduce_tg: (tg: number) => void;
  set_msm_c: (c: number) => void;
  set_msm_stop_after: (n: number) => void;
  set_merge_body: (level: number) => void;
  set_reduce_body: (level: number) => void;
  set_mul_small_body: (level: number) => void;
  selftest: () => Promise<string>;
  shader_diagnostics: () => Promise<string>;
  verify: (vkey: string, pub: string, proof: string) => boolean;
  wasm_memory: () => WebAssembly.Memory;
  wasm_memory_bytes: () => number;
};

/// The second package, `static/pkg/bls12381`: the BN254 exports above plus the `bls_*`
/// ones. Loaded the first time a BLS12-381 key arrives, so a BN254-only run never fetches it.
type BlsWasm = {
  default: (m?: unknown) => Promise<unknown>;
  start: () => void;
  zkey_curve: (head: Uint8Array) => string;
  bls_create_prover: (profile?: string) => Promise<void>;
  bls_alloc: (n: number) => number;
  bls_free: (p: number, n: number) => void;
  bls_zkey_take: (p: number, n: number) => void;
  bls_wtns_take: (p: number, n: number) => void;
  bls_prepare: (constantWork?: boolean) => Promise<string>;
  bls_prove: (constantWork?: boolean) => Promise<string>;
  bls_prove_trace?: () => Promise<string>;
  bls_selftest: (random?: number) => Promise<string>;
  bls_verify: (vkey: string, pub: string, proof: string) => boolean;
  bls_unload: () => void;
  wasm_memory: () => WebAssembly.Memory;
  wasm_memory_bytes: () => number;
};

type Curve = 'bn128' | 'bls12381';

let wasm: Wasm | null = null;
let ready = false;
let blsWasm: BlsWasm | null = null;
/// Where `init` found the packages and the profile it opened the device at, for the BLS
/// package's own device.
let pkgBase = '';
let deviceProfile = 'auto';
/// The curve of the key loaded last. Every call after `load` goes to its package.
let curve: Curve = 'bn128';
/// The raw zkey, kept only in trace mode. See the `load` handler.
let traceZkey: Uint8Array | null = null;

/// The trace exports exist only in a `debug-trace` build, because a trace runs at public
/// blinders and reveals the witness to anyone who can guess it. Say so rather than fail on
/// "is not a function".
function noTrace(f: unknown) {
  if (typeof f !== 'function') {
    throw new Error(
      'this prover was built without the trace exports; rebuild with ' +
        'G16_WASM_DEBUG_TRACE=1 npm run wasm (never deploy that build)'
    );
  }
}

function w(): Wasm {
  if (!wasm || !ready) throw new Error('the prover worker is not initialised');
  return wasm;
}

function bls(): BlsWasm {
  if (!blsWasm) throw new Error('the BLS12-381 package is not loaded');
  return blsWasm;
}

/// The package the loaded key belongs to, for what both packages export alike.
const active = (): { wasm_memory: () => WebAssembly.Memory; wasm_memory_bytes: () => number } =>
  curve === 'bls12381' ? bls() : w();

async function ensureBls(): Promise<BlsWasm> {
  if (blsWasm) return blsWasm;
  // Versioned for the same reason as the BN254 package in `init`.
  const v = `?v=${PKG_BLS_VERSION}`;
  const mod = (await import(
    /* @vite-ignore */ `${pkgBase}/bls12381/snarkrs_web.js${v}`
  )) as BlsWasm;
  await mod.default({ module_or_path: `${pkgBase}/bls12381/snarkrs_web_bg.wasm${v}` });
  mod.start();
  await mod.bls_create_prover(deviceProfile);
  blsWasm = mod;
  return mod;
}

/// The curve of a zkey from its first bytes: `n8q` at the head of section 2, 32 for BN254
/// and 48 for BLS12-381, as snarkjs' `getCurveFromQ` tells them apart. `null` while `head`
/// is too short to say; `q` itself is checked by the package that parses the key.
export function zkeyCurve(head: Uint8Array): Curve | null {
  const dv = new DataView(head.buffer, head.byteOffset, head.byteLength);
  if (head.length < 12) return null;
  if (String.fromCharCode(...head.subarray(0, 4)) !== 'zkey') {
    throw new Error('not a zkey: the magic is not "zkey"');
  }
  const sections = dv.getUint32(8, true);
  let at = 12;
  for (let i = 0; i < sections; i++) {
    if (at + 12 > head.length) return null;
    const type = dv.getUint32(at, true);
    const size = Number(dv.getBigUint64(at + 4, true));
    at += 12;
    if (type === 2) {
      if (at + 4 > head.length) return null;
      const n8q = dv.getUint32(at, true);
      if (at + 4 + n8q > head.length) return null;
      if (n8q === 32) return 'bn128';
      if (n8q === 48) return 'bls12381';
      throw new Error(`zkey: n8q is ${n8q}, neither BN254's 32 nor BLS12-381's 48`);
    }
    at += size;
  }
  throw new Error('zkey: no section 2');
}

/// One of the two big files, wherever it comes from: a URL or a `File` the visitor picked.
/// `name` is what an error calls it.
type Source = {
  name: string;
  open: () => Promise<{ len: number; body: ReadableStream<Uint8Array> }>;
};

type Sink = { alloc: (n: number) => number; free: (p: number, n: number) => void };

const fromFile = (file: File): Source => ({
  name: file.name,
  open: async () => ({ len: file.size, body: file.stream() })
});

const fromUrl = (url: string): Source => ({
  name: url,
  async open() {
    const r = await fetch(url).catch((e) => {
      // A CORS rejection reaches JavaScript as a bare TypeError reading "Failed to fetch",
      // with the real reason left in the console where a visitor will not look. Since the one
      // way this page fails on a fresh deployment is a bucket without a CORS rule, say so
      // rather than making someone match a generic network error to a config file.
      const cross = new URL(url, self.location.href).origin !== self.location.origin;
      throw new Error(
        cross
          ? `could not fetch ${url}: ${e?.message ?? e}. The artifact host has to allow ` +
              `cross-origin reads from ${self.location.origin}; see web/s3-cors.json.`
          : `could not fetch ${url}: ${e?.message ?? e}`
      );
    });
    if (!r.ok) throw new Error(`${url}: ${r.status} ${r.statusText}`);
    const len = Number(r.headers.get('content-length') ?? 0);
    if (!len) {
      // Without a length there is nothing to reserve up front, and buffering the body to find
      // out is exactly the second copy `streamInto` exists to avoid. S3 always sends one; a
      // proxy that strips it is a misconfiguration worth failing loudly on.
      throw new Error(`${url}: no content-length, so the size cannot be reserved up front`);
    }
    return { len, body: r.body! };
  }
});

/// Streams a source straight into wasm linear memory and returns the pointer.
///
/// The two rules here are the entire reason this is not
/// `new Uint8Array(await r.arrayBuffer())` handed to a `&[u8]` parameter.
///
/// 1. **Never pass the bytes to wasm-bindgen as a slice.** `passArray8ToWasm0` allocates
///    inside wasm and copies, so the peak is the JS ArrayBuffer plus the wasm copy. For the
///    108 MB keccak key that is 216 MB before a single section has been parsed. Measured on
///    a 94.4 MB key: allocating and streaming grew linear memory by 94,437,376 bytes, one
///    copy, and the slice form would have doubled it.
/// 2. **Re-derive the view after every chunk.** Any wasm allocation can grow the memory, and
///    growing detaches the old ArrayBuffer. A `.set()` through a detached view is not an
///    error in JavaScript, it is a silent no-op, and the symptom is a zkey that fails to
///    parse somewhere in the middle with nothing pointing at the cause. Nothing in this loop
///    allocates today; the view is rebuilt anyway, because "nothing allocates today" is not
///    a property anyone will re-check.
///
/// The sink is picked from the body's first bytes (`pick` returns `null` for "more"), which
/// is how a zkey chooses its package before anything is allocated in either.
async function streamInto(
  source: Source,
  pick: (head: Uint8Array) => Promise<Sink | null>,
  onProgress: (done: number, total: number) => void
) {
  const t0 = performance.now();
  const { name } = source;
  const { len, body } = await source.open();

  // The first chunks are held in JS until `pick` has seen enough of them; a few KiB at most.
  const reader = body.getReader();
  const early: Uint8Array[] = [];
  let head = new Uint8Array(0);
  let sink: Sink | null = null;
  let ended = false;
  while (!sink) {
    const { done, value } = await reader.read();
    ended = done;
    if (value) {
      early.push(value);
      const grown = new Uint8Array(head.length + value.length);
      grown.set(head);
      grown.set(value, head.length);
      head = grown;
    }
    sink = await pick(head);
    if (!sink && (done || head.length >= 1 << 20)) {
      throw new Error(`${name}: could not tell which prover this file is for from its head`);
    }
  }

  const ptr = sink.alloc(len);
  // 0 is `zkey_alloc`/`wtns_alloc` saying it could not reserve the bytes. It is a returned
  // value and not an abort because the alternative on a phone that is out of memory is the
  // worker dying with a bare `RuntimeError: unreachable`; see `alloc` in wasm.rs.
  if (!ptr) {
    throw new Error(`${name}: could not reserve ${len} bytes of wasm memory to stream it into`);
  }
  try {
    let off = 0;
    const put = (value: Uint8Array) => {
      if (off + value.length > len) {
        throw new Error(`${name}: body is longer than the ${len} bytes it declared`);
      }
      new Uint8Array(active().wasm_memory().buffer, ptr, len).set(value, off);
      off += value.length;
      onProgress(off, len);
    };
    for (const value of early) put(value);
    while (!ended) {
      const { done, value } = await reader.read();
      if (done) break;
      put(value);
    }
    if (off !== len) throw new Error(`${name}: got ${off} bytes, content-length said ${len}`);
  } catch (e) {
    sink.free(ptr, len);
    throw e;
  }
  return { ptr, len, ms: performance.now() - t0 };
}

/// Parses a key and its witness into the package the key's head names.
///
/// The key's head picks the package: BN254 keys go to the package `init` loaded, BLS12-381
/// keys to the second one, loaded and given its own device the first time one arrives.
///
/// Returns the raw bytes as well, because snarkjs needs the same two files and downloading
/// them twice would be both slow and a different test. They leave wasm as a copy; that is
/// unavoidable, since snarkjs cannot read another module's linear memory.
async function take(
  zkey: Source,
  wtns: Source,
  keepZkey: boolean,
  emit: (p: unknown) => void
) {
  const z = await streamInto(
    zkey,
    async (head) => {
      const c = zkeyCurve(head);
      if (!c) return null;
      if (c === 'bls12381') {
        const named = (await ensureBls()).zkey_curve(head);
        if (named !== c) throw new Error(`${zkey.name}: n8q is BLS12-381's but q is ${named}'s`);
      }
      curve = c;
      return c === 'bls12381'
        ? { alloc: bls().bls_alloc, free: bls().bls_free }
        : { alloc: w().zkey_alloc, free: w().bytes_free };
    },
    (d, t) => emit({ file: 'zkey', done: d, total: t })
  );
  // Copied out before `zkey_take` consumes the allocation. snarkjs gets this array.
  const zkeyBytes = new Uint8Array(new Uint8Array(active().wasm_memory().buffer, z.ptr, z.len));
  const tz = performance.now();
  if (curve === 'bls12381') bls().bls_zkey_take(z.ptr, z.len);
  else w().zkey_take(z.ptr, z.len);
  const zkeyParseMs = performance.now() - tz;

  const wt = await streamInto(
    wtns,
    async () =>
      curve === 'bls12381'
        ? { alloc: bls().bls_alloc, free: bls().bls_free }
        : { alloc: w().wtns_alloc, free: w().bytes_free },
    (d, t) => emit({ file: 'wtns', done: d, total: t })
  );
  const wtnsBytes = new Uint8Array(new Uint8Array(active().wasm_memory().buffer, wt.ptr, wt.len));
  if (curve === 'bls12381') bls().bls_wtns_take(wt.ptr, wt.len);
  else w().wtns_take(wt.ptr, wt.len);

  // Trace mode runs no snarkjs, so nobody on the main thread wants the key. Keeping it
  // here instead of transferring it out is what lets the CPU control re-parse it later
  // without a second download or a second copy: `zkey_take` consumed the wasm-side
  // allocation and `cpu_prepare` consumes the parse.
  if (keepZkey) traceZkey = zkeyBytes;

  return {
    zkeyBytes: keepZkey ? undefined : zkeyBytes,
    wtnsBytes,
    zkeyParseMs,
    downloadMs: z.ms + wt.ms,
    downloadedBytes: z.len + wt.len,
    curve,
    memBytes: active().wasm_memory_bytes()
  };
}

type Args = Record<string, any>;

const handlers: Record<string, (a: Args, emit: (p: unknown) => void) => Promise<unknown>> = {
  /// Loads the wasm module and opens the adapter. Both are once per page rather than once
  /// per proof, and both are reported rather than swallowed, because they are the part of a
  /// cold start that this page's numbers deliberately exclude. snarkjs pays the equivalent
  /// (building its BN254 module with wasmbuilder, then compiling it again inside every
  /// worker it spawns) and it is not in snarkjs' number either.
  async init({
    pkgBase: pkgBase_,
    profile,
    reduceTg,
    msmC,
    upto,
    mergeBody,
    reduceBody,
    mulSmallBody
  }) {
    const t0 = performance.now();
    pkgBase = pkgBase_;
    deviceProfile = profile ?? 'auto';
    // A variable URL, so Vite leaves it alone. static/pkg is produced by
    // scripts/build-wasm.sh and is not part of the module graph.
    //
    // `?v=` is the wasm's own content hash, and it is load bearing rather than decorative.
    // Both files in static/pkg have names that never change, and both are served immutable
    // for a year, so a returning visitor kept whichever prover they downloaded first while
    // the page around it moved on. The wasm path is passed explicitly for the same reason:
    // the glue resolves it against its own module URL, and that resolution drops the query,
    // so leaving it implicit would version the glue and pin the wasm.
    const v = `?v=${PKG_VERSION}`;
    const mod = (await import(/* @vite-ignore */ `${pkgBase_}/snarkrs_web.js${v}`)) as Wasm;
    await mod.default({ module_or_path: `${pkgBase_}/snarkrs_web_bg.wasm${v}` });
    mod.start();
    // Before create_prover, which is where the pipelines are compiled. See `set_reduce_tg`
    // in crates/wgpu/src/wasm.rs.
    if (typeof reduceTg === 'number' && reduceTg > 0) mod.set_reduce_tg(reduceTg);
    if (typeof msmC === 'number' && msmC > 0) mod.set_msm_c(msmC);
    if (typeof upto === 'number' && upto > 0) mod.set_msm_stop_after(upto);
    if (typeof mergeBody === 'number' && mergeBody > 0) mod.set_merge_body(mergeBody);
    if (typeof reduceBody === 'number' && reduceBody > 0) mod.set_reduce_body(reduceBody);
    if (typeof mulSmallBody === 'number' && mulSmallBody > 0) mod.set_mul_small_body(mulSmallBody);
    const t1 = performance.now();
    wasm = mod;
    await mod.create_prover(profile ?? 'floor');
    ready = true;
    return {
      caps: JSON.parse(mod.caps()),
      moduleMs: t1 - t0,
      deviceMs: performance.now() - t1,
      memBytes: mod.wasm_memory_bytes()
    };
  },

  /// Fetches one circuit's proving key and witness and parses both.
  ///
  /// The fetch is not inside any timed proving region, and deliberately so: fetching is not
  /// something snarkjs does inside `groth16.prove` either. It is timed separately because
  /// the page shows it, and because the observed throughput is what the ETA runs on.
  ///
  /// Returns what `take` does, with the vkey and the public signals beside it.
  async load({ base, name, keepZkey }, emit) {
    const t0 = performance.now();
    const loaded = await take(
      fromUrl(`${base}/${name}/circuit.zkey`),
      fromUrl(`${base}/${name}/circuit.wtns`),
      !!keepZkey,
      emit
    );

    // Small enough to keep as JSON. The vkey is what both provers get verified against.
    const [vkey, publicSignals] = await Promise.all(
      ['vkey.json', 'public.json'].map(async (f) => {
        const url = `${base}/${name}/${f}`;
        const r = await fetch(url).catch((e) => {
          throw new Error(`could not fetch ${url}: ${e?.message ?? e}`);
        });
        if (!r.ok) throw new Error(`${name}/${f}: ${r.status} ${r.statusText}`);
        return r.json();
      })
    );
    return { ...loaded, vkey, publicSignals, totalMs: performance.now() - t0 };
  },

  /// The same from two files the visitor picked, read in this worker and sent nowhere.
  async load_files({ zkey, wtns, keepZkey }, emit) {
    return take(fromFile(zkey), fromFile(wtns), !!keepZkey, emit);
  },

  /// Uploads every base vector and both twiddle tables to the GPU. This is the cost snarkjs
  /// has no equivalent of, so it is reported on its own line and never folded into a proof.
  ///
  /// `constantWork` matters on BLS12-381 only, whose stage 0 tables and MSM plans are built
  /// for one mode here; BN254 takes the mode per proof.
  async prepare({ constantWork = false }) {
    if (typeof constantWork !== 'boolean') throw new Error('constantWork must be a boolean');
    const t0 = performance.now();
    const r = JSON.parse(
      curve === 'bls12381' ? await bls().bls_prepare(constantWork) : await w().prepare()
    );
    return { ...r, wallMs: performance.now() - t0 };
  },

  async prove({ constantWork = false }) {
    if (typeof constantWork !== 'boolean') throw new Error('constantWork must be a boolean');
    const t0 = performance.now();
    if (curve === 'bls12381') {
      // Into the BN254 reply's shape, so the page reads either the same way.
      const b = JSON.parse(await bls().bls_prove(constantWork));
      return {
        proof: b.proof,
        publicSignals: b.public,
        timings: {
          ntt_us: b.ntt_ms * 1e3,
          msm_us: b.msm_ms * 1e3,
          verify_us: b.verify_ms * 1e3,
          total_us: b.total_ms * 1e3
        },
        wallMs: performance.now() - t0,
        constantWork
      };
    }
    const r = JSON.parse(await w().prove(constantWork));
    return { ...r, wallMs: performance.now() - t0, constantWork };
  },

  /// Stages 0 to 4 and stop. See `prove_h_only` in crates/wgpu/src/wasm.rs: it splits a
  /// proof in half so a device lost part way through one can be blamed on a half.
  async prove_h_only() {
    if (curve === 'bls12381') throw new Error('prove_h_only is BN254 only');
    const t0 = performance.now();
    const r = JSON.parse(await w().prove_h_only());
    return { ...r, wallMs: performance.now() - t0 };
  },

  /// Stages 0 to 4 and then one named MSM. See `prove_msm_probe` in the same file: it splits
  /// the half that `prove_h_only` blamed into its five jobs, so a lost device can be pinned
  /// on one of them.
  async prove_msm_probe({ which }: Args) {
    if (curve === 'bls12381') throw new Error('prove_msm_probe is BN254 only');
    const t0 = performance.now();
    const r = JSON.parse(await w().prove_msm_probe(String(which)));
    return { ...r, wallMs: performance.now() - t0 };
  },

  /// One deterministic GPU trace. See `prove_trace` in crates/wgpu/src/wasm.rs: the
  /// blinders are fixed, so what comes back is diffable against another machine's and is not
  /// a proof anybody may publish.
  async trace() {
    noTrace(curve === 'bls12381' ? bls().bls_prove_trace : w().prove_trace);
    if (curve === 'bls12381') {
      const t0 = performance.now();
      const text = await bls().bls_prove_trace!();
      return { backend: 'wgpu', total_us: (performance.now() - t0) * 1e3, text };
    }
    return JSON.parse(await w().prove_trace!());
  },

  /// The CPU control, from the same witness in the same worker.
  ///
  /// It re-parses the key rather than sharing the GPU's, because `zkey_take` consumed the
  /// streamed allocation and `cpu_prepare` consumes the parse. Destructive on purpose and
  /// therefore last: `zkey_take` clears the GPU circuit, so the order here is GPU trace,
  /// then this, then nothing. The witness survives both.
  async cpu_trace() {
    if (curve === 'bls12381') {
      throw new Error(
        'the BLS12-381 package has no CPU control; compare against native ' +
          '`snarkrs trace --backend cpu`'
      );
    }
    noTrace(w().cpu_prove_trace);
    if (!traceZkey) throw new Error('cpu_trace needs load({ keepZkey: true }) first');
    const ptr = w().zkey_alloc(traceZkey.length);
    new Uint8Array(w().wasm_memory().buffer, ptr, traceZkey.length).set(traceZkey);
    w().zkey_take(ptr, traceZkey.length);
    JSON.parse(w().cpu_prepare());
    return JSON.parse(w().cpu_prove_trace!());
  },

  /// The GPU known-answer battery, plus whatever the browser's WGSL compiler said about the
  /// modules the prover already built. Only run when the page asks for it; see
  /// crates/wgpu/src/selftest.rs for what each check is for.
  async selftest() {
    if (curve === 'bls12381') {
      return { checks: JSON.parse(await bls().bls_selftest()), shaders: null };
    }
    return {
      checks: JSON.parse(await w().selftest()),
      shaders: JSON.parse(await w().shader_diagnostics())
    };
  },

  /// Our verifier over snarkjs' proof, so the cross-check runs both ways. `verified: false`
  /// means the pairing check failed; a malformed input throws instead.
  async verify({ vkey, publicSignals, proof }) {
    return {
      verified: (curve === 'bls12381' ? bls().bls_verify : w().verify)(
        JSON.stringify(vkey),
        JSON.stringify(publicSignals),
        JSON.stringify(proof)
      )
    };
  },

  /// Drops the key, the witness and every device buffer, between circuits. Without it the
  /// peak is two circuits rather than one, and a sweep dies at a circuit that fits on its own.
  async unload() {
    traceZkey = null;
    w().unload();
    blsWasm?.bls_unload();
    return {
      memBytes: w().wasm_memory_bytes() + (blsWasm ? blsWasm.wasm_memory_bytes() : 0)
    };
  }
};

self.onmessage = async (ev: MessageEvent) => {
  const { id, type, ...args } = ev.data;
  const emit = (progress: unknown) => self.postMessage({ id, progress });
  try {
    const h = handlers[type];
    if (!h) throw new Error(`unknown message type ${JSON.stringify(type)}`);
    const value = await h(args, emit);
    // The raw key and witness are ~108 MB for the largest circuit here and the main thread
    // needs them to feed snarkjs. Transferring the backing buffers hands them over instead
    // of structured-cloning them, which would put a second copy of the key in the process
    // at the exact moment the first one is still live.
    const transfer: ArrayBuffer[] = [];
    for (const v of Object.values(value ?? {})) {
      if (ArrayBuffer.isView(v)) transfer.push(v.buffer as ArrayBuffer);
    }
    (self as unknown as Worker).postMessage({ id, ok: true, value }, transfer);
  } catch (e: any) {
    // `e` may be a JsError from Rust, whose message carries the Rust error text.
    self.postMessage({ id, ok: false, error: String(e?.message ?? e) });
  }
};
