// `@snarkrs/web`: the snarkrs Groth16 prover on WebGPU, for BN254 and BLS12-381 keys.
//
// Each curve is its own wasm package under dist/, loaded the first time a key or a vkey of
// that curve arrives. A package holds one device and one prepared key in module-global
// state, so there is at most one live Prover per curve in a JS realm; see `Prover.load`.

import { reporter } from './progress.js';
import { calculateWitness } from './witness.js';

export { calculateWitness };

const packages = {
  bn128: () => import('../dist/bn254/snarkrs_web.js'),
  bls12381: () => import('../dist/bls12381/snarkrs_web.js')
};

/// curve -> Promise of the initialised module.
const modules = new Map();
/// curve -> Promise of `create_prover` on that module, so the device is opened once.
const devices = new Map();
/// curve -> the live Prover.
const live = new Map();
/// Curves whose module is initialised, and whose device is open.
const loaded = new Set();
const opened = new Set();

function wasmModule(curve, wasmUrl) {
  let m = modules.get(curve);
  if (!m) {
    m = (async () => {
      const mod = await packages[curve]();
      // No URL means the glue's own `new URL('snarkrs_web_bg.wasm', import.meta.url)`,
      // which bundlers rewrite to the emitted asset.
      await mod.default(wasmUrl ? { module_or_path: wasmUrl } : undefined);
      mod.start();
      return mod;
    })();
    m.then(() => loaded.add(curve), () => modules.delete(curve));
    modules.set(curve, m);
  }
  return m;
}

function device(curve, mod, profile) {
  let d = devices.get(curve);
  if (!d) {
    d = curve === 'bls12381' ? mod.bls_create_prover(profile) : mod.create_prover(profile);
    d.then(() => opened.add(curve), () => devices.delete(curve));
    devices.set(curve, d);
  }
  return d;
}

function urlFor(curve, wasmUrl) {
  if (!wasmUrl) return undefined;
  if (typeof wasmUrl === 'string' || wasmUrl instanceof URL) {
    throw new TypeError('wasmUrl is { bn254?, bls12381? }, one URL per curve');
  }
  return curve === 'bls12381' ? wasmUrl.bls12381 : wasmUrl.bn254;
}

function bytesOf(b, what) {
  if (b instanceof Uint8Array) return b;
  if (b instanceof ArrayBuffer) return new Uint8Array(b);
  if (ArrayBuffer.isView(b)) return new Uint8Array(b.buffer, b.byteOffset, b.byteLength);
  throw new TypeError(`${what} must be a Uint8Array or an ArrayBuffer`);
}

/// The curve of a zkey from its header: `n8q` at the head of section 2, 32 for BN254 and
/// 48 for BLS12-381, as snarkjs' `getCurveFromQ` tells them apart.
export function zkeyCurve(zkey) {
  const head = bytesOf(zkey, 'zkey');
  const dv = new DataView(head.buffer, head.byteOffset, head.byteLength);
  if (head.length < 12 || String.fromCharCode(...head.subarray(0, 4)) !== 'zkey') {
    throw new Error('not a zkey: the magic is not "zkey"');
  }
  const sections = dv.getUint32(8, true);
  let at = 12;
  for (let i = 0; i < sections && at + 12 <= head.length; i++) {
    const type = dv.getUint32(at, true);
    const size = Number(dv.getBigUint64(at + 4, true));
    at += 12;
    if (type === 2) {
      if (at + 4 > head.length) break;
      const n8q = dv.getUint32(at, true);
      if (n8q === 32) return 'bn128';
      if (n8q === 48) return 'bls12381';
      throw new Error(`zkey: n8q is ${n8q}, neither BN254's 32 nor BLS12-381's 48`);
    }
    at += size;
  }
  throw new Error('zkey: no header section (section 2)');
}

/// Copies `bytes` into a fresh wasm allocation. The view is built after `alloc`, because an
/// allocation can grow the memory and detach any earlier view.
function copyIn(mod, alloc, bytes, what) {
  const ptr = alloc(bytes.length);
  if (!ptr) throw new Error(`could not reserve ${bytes.length} bytes of wasm memory for the ${what}`);
  new Uint8Array(mod.wasm_memory().buffer, ptr, bytes.length).set(bytes);
  return ptr;
}

export class Prover {
  #mod;
  #constantWork;
  #queue = Promise.resolve();
  #closed = false;
  #proving = false;

  /// @internal Use `Prover.load`.
  constructor(token, curve, mod, constantWork, info) {
    if (token !== live) throw new TypeError('use Prover.load(zkeyBytes)');
    this.curve = curve;
    this.info = info;
    this.#mod = mod;
    this.#constantWork = constantWork;
  }

  /// Whether this context has WebGPU at all. A `true` here can still fail in `load` when the
  /// browser has no adapter for this machine.
  static supported() {
    return typeof navigator !== 'undefined' && !!navigator.gpu;
  }

  /// Parses the key and uploads it to the GPU, once. Every `prove` after reuses it.
  static async load(zkey, options = {}) {
    const bytes = bytesOf(zkey, 'zkey');
    const curve = zkeyCurve(bytes);
    if (live.has(curve)) {
      throw new Error(
        `a ${curve} Prover is already loaded in this realm; close() it first, ` +
          'or load the second one in its own Web Worker (the wasm state is global)'
      );
    }
    if (!Prover.supported()) throw new Error('WebGPU is not available in this context');
    const constantWork = !!options.constantWork;
    const report = reporter('load', options.onProgress);
    // Reserved before the first await, so two concurrent loads cannot both pass the check.
    live.set(curve, null);
    try {
      if (!loaded.has(curve)) report('wasm');
      const mod = await wasmModule(curve, urlFor(curve, options.wasmUrl));
      if (!opened.has(curve)) report('device');
      await device(curve, mod, options.profile ?? 'auto');
      let info;
      report('parse');
      if (curve === 'bls12381') {
        mod.bls_zkey_take(copyIn(mod, mod.bls_alloc, bytes, 'zkey'), bytes.length);
        report('upload');
        info = JSON.parse(await mod.bls_prepare(constantWork));
      } else {
        mod.zkey_take(copyIn(mod, mod.zkey_alloc, bytes, 'zkey'), bytes.length);
        report('upload');
        info = JSON.parse(await mod.prepare());
      }
      const p = new Prover(live, curve, mod, constantWork, info);
      live.set(curve, p);
      report('done');
      return p;
    } catch (e) {
      live.delete(curve);
      throw e;
    }
  }

  /// One proof, from a `.wtns` file or from `{ input, wasm }`, whose witness is calculated
  /// here first. Calls are queued, never run concurrently.
  prove(witness, options = {}) {
    const from = witness?.input !== undefined || witness?.wasm !== undefined ? witness : null;
    const bytes = from ? null : bytesOf(witness, 'wtns');
    const report = reporter('prove', options.onProgress);
    const run = this.#queue.then(() => this.#prove(bytes, from, report));
    this.#queue = run.catch(() => {});
    return run;
  }

  async #prove(bytes, from, report) {
    this.#checkOpen();
    if (from) {
      report('witness');
      bytes = await calculateWitness(from, this.curve);
      this.#checkOpen();
    }
    const mod = this.#mod;
    const bls = this.curve === 'bls12381';
    report('parse');
    if (bls) mod.bls_wtns_take(copyIn(mod, mod.bls_alloc, bytes, 'witness'), bytes.length);
    else mod.wtns_take(copyIn(mod, mod.wtns_alloc, bytes, 'witness'), bytes.length);
    // The rest of the stages are named from inside the proof; see `on_prove_stage`.
    mod.on_prove_stage(report.on ? report : undefined);
    report('quotient');
    let r;
    this.#proving = true;
    try {
      r = JSON.parse(await (bls ? mod.bls_prove : mod.prove)(this.#constantWork));
    } finally {
      mod.on_prove_stage(undefined);
      this.#proving = false;
      if (this.#closed) this.#unload();
    }
    report('done');
    return { proof: r.proof, publicSignals: bls ? r.public : r.publicSignals };
  }

  #checkOpen() {
    if (this.#closed) throw new Error('this Prover is closed');
  }

  /// Drops the key, the witness and the GPU buffers. The device stays open for the next
  /// `load` of the same curve. A proof already on the GPU finishes first, then they go.
  close() {
    if (this.#closed) return;
    this.#closed = true;
    if (!this.#proving) this.#unload();
  }

  #unload() {
    if (this.curve === 'bls12381') this.#mod.bls_unload();
    else this.#mod.unload();
    live.delete(this.curve);
  }

  /// Checks a proof in snarkjs' JSON shapes against a snarkjs `verification_key.json`.
  /// The curve comes from the key's `curve` field. Needs no GPU.
  static async verify(vkey, publicSignals, proof, options = {}) {
    const vk = typeof vkey === 'string' ? JSON.parse(vkey) : vkey;
    const curve = vk.curve;
    if (curve !== 'bn128' && curve !== 'bls12381') {
      throw new Error(`vkey.curve is ${JSON.stringify(curve)}, not "bn128" or "bls12381"`);
    }
    const mod = await wasmModule(curve, urlFor(curve, options.wasmUrl));
    const json = (v) => (typeof v === 'string' ? v : JSON.stringify(v));
    const f = curve === 'bls12381' ? mod.bls_verify : mod.verify;
    return f(JSON.stringify(vk), json(publicSignals), json(proof));
  }
}
