// `ProverWorker`: the `Prover` API with the prover in its own module Web Worker, so proving
// never blocks the page and each instance has its own wasm state.

import { emit, listener } from './progress.js';

export class ProverWorker {
  #worker;
  #next = 0;
  #pending = new Map();

  /// @internal Use `ProverWorker.load`.
  constructor(worker) {
    this.#worker = worker;
    worker.onmessage = ({ data: { id, ok, value, error, progress } }) => {
      const p = this.#pending.get(id);
      if (!p) return;
      // Not a reply: the call is still running.
      if (progress) return emit(p.onProgress, progress);
      this.#pending.delete(id);
      if (ok) p.resolve(value);
      else p.reject(new Error(error));
    };
    worker.onerror = (e) => {
      const err = new Error(`prover worker failed: ${e.message ?? e}`);
      for (const p of this.#pending.values()) p.reject(err);
      this.#pending.clear();
    };
  }

  /// `onProgress` stays on this side, since a function cannot be posted; the worker is told
  /// whether anyone listens and posts the events back.
  #call(type, args, { transfer = [], onProgress } = {}) {
    listener(onProgress);
    const id = ++this.#next;
    return new Promise((resolve, reject) => {
      this.#pending.set(id, { resolve, reject, onProgress });
      this.#worker.postMessage({ id, type, args, progress: !!onProgress }, transfer);
    });
  }

  /// Starts a worker and loads the key in it. Pass `transfer: true` to hand the zkey's
  /// buffer to the worker instead of copying it (the caller's array is then detached).
  static async load(zkey, options = {}) {
    const { worker: given, transfer, onProgress, ...proverOptions } = options;
    const worker =
      given ?? new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
    const pw = new ProverWorker(worker);
    try {
      const r = await pw.#call('load', { zkey, options: proverOptions }, {
        transfer: transfer ? [zkey.buffer] : [],
        onProgress
      });
      pw.curve = r.curve;
      pw.info = r.info;
      return pw;
    } catch (e) {
      worker.terminate();
      throw e;
    }
  }

  /// `witness` is `.wtns` bytes or `{ input, wasm }`; the witness is calculated in the worker.
  async prove(witness, { onProgress } = {}) {
    return this.#call('prove', { wtns: witness }, { onProgress });
  }

  verify(vkey, publicSignals, proof, options) {
    return this.#call('verify', { vkey, publicSignals, proof, options });
  }

  /// Unloads the key and terminates the worker.
  async close() {
    try {
      await this.#call('close', {});
    } finally {
      this.#worker.terminate();
    }
  }
}
