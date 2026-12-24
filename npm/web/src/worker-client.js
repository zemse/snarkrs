// `ProverWorker`: the `Prover` API with the prover in its own module Web Worker, so proving
// never blocks the page and each instance has its own wasm state.

export class ProverWorker {
  #worker;
  #next = 0;
  #pending = new Map();

  /// @internal Use `ProverWorker.load`.
  constructor(worker) {
    this.#worker = worker;
    worker.onmessage = ({ data: { id, ok, value, error } }) => {
      const p = this.#pending.get(id);
      if (!p) return;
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

  #call(type, args, transfer = []) {
    const id = ++this.#next;
    return new Promise((resolve, reject) => {
      this.#pending.set(id, { resolve, reject });
      this.#worker.postMessage({ id, type, args }, transfer);
    });
  }

  /// Starts a worker and loads the key in it. Pass `transfer: true` to hand the zkey's
  /// buffer to the worker instead of copying it (the caller's array is then detached).
  static async load(zkey, options = {}) {
    const { worker: given, transfer, ...proverOptions } = options;
    const worker =
      given ?? new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
    const pw = new ProverWorker(worker);
    try {
      const r = await pw.#call('load', { zkey, options: proverOptions }, transfer ? [zkey.buffer] : []);
      pw.curve = r.curve;
      pw.info = r.info;
      return pw;
    } catch (e) {
      worker.terminate();
      throw e;
    }
  }

  prove(wtns) {
    return this.#call('prove', { wtns });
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
