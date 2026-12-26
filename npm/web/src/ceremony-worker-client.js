// `CeremonyWorker`: the API of `@snarkrs/web/ceremony` with the work in a module Web Worker,
// so that the page stays responsive through a contribution that takes minutes.

import { namespaces } from './ceremony-api.js';

export class CeremonyWorker {
  #worker;
  #next = 0;
  #pending = new Map();
  /// Why there is no more worker.
  #ended;

  /// Starts the worker, or takes the `worker` given. `wasm` is `load`'s, and fetched at once.
  constructor({ worker, wasm } = {}) {
    this.#worker = worker ?? new Worker(new URL('./ceremony-worker.js', import.meta.url), { type: 'module' });
    this.#worker.onmessage = ({ data: { id, ok, value, data, error, said } }) => {
      const p = this.#pending.get(id);
      if (!p) return;
      // Not a reply: the call is still running.
      if (said) return p.tell?.(...said);
      this.#pending.delete(id);
      if (ok) p.resolve({ value, data });
      else p.reject(new Error(error));
    };
    this.#worker.onerror = (e) => this.#end(new Error(`ceremony worker failed: ${e.message ?? e}`));
    if (wasm !== undefined) this.#worker.postMessage({ wasm });
    Object.assign(this, namespaces((...call) => this.#run(...call)));
  }

  /// The files are copied before this returns, or with `transfer` moved, each into a buffer
  /// of its own: posting a view would post all of the buffer it looks at.
  #run(op, files, args, tell, transfer) {
    if (this.#ended) return Promise.reject(this.#ended);
    const sent = transfer ? files : files.map((bytes) => bytes.slice());
    const id = ++this.#next;
    return new Promise((resolve, reject) => {
      const buffers = [...new Set(sent.map((bytes) => bytes.buffer))];
      this.#worker.postMessage({ id, op, files: sent, args, tell: !!tell }, buffers);
      this.#pending.set(id, { resolve, reject, tell });
    });
  }

  #end(why) {
    this.#ended ??= why;
    this.#worker.terminate();
    for (const p of this.#pending.values()) p.reject(this.#ended);
    this.#pending.clear();
  }

  /// Ends the worker and what it is doing, whose promises reject.
  close() {
    this.#end(new Error('this CeremonyWorker is closed'));
  }
}
