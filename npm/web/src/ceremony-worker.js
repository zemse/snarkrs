// The worker side of `CeremonyWorker`: one call per message, answered by its id.
import { load, run } from './ceremony-run.js';

self.onmessage = async ({ data: { id, wasm, op, files, args, tell } }) => {
  const report = tell ? (...said) => self.postMessage({ id, said }) : undefined;
  try {
    // The first message, which is not a call.
    if (!op) return await load({ wasm });
    const { value, data } = await run(op, files, args, report);
    self.postMessage({ id, ok: true, value, data }, data ? [data.buffer] : []);
  } catch (e) {
    // What does not load is said by the call that needed it.
    if (op) self.postMessage({ id, ok: false, error: String(e?.message ?? e) });
  }
};
