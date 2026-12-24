// The worker side of `ProverWorker`: one Prover per worker, driven by request/response
// messages keyed on an id.
import { Prover } from './index.js';

let prover = null;

const handlers = {
  async load({ zkey, options }) {
    prover?.close();
    prover = null;
    prover = await Prover.load(zkey, options);
    return { curve: prover.curve, info: prover.info };
  },
  prove({ wtns }) {
    if (!prover) throw new Error('no key loaded');
    return prover.prove(wtns);
  },
  verify({ vkey, publicSignals, proof, options }) {
    return Prover.verify(vkey, publicSignals, proof, options);
  },
  close() {
    prover?.close();
    prover = null;
    return null;
  }
};

self.onmessage = async ({ data: { id, type, args } }) => {
  try {
    const h = handlers[type];
    if (!h) throw new Error(`unknown message type ${JSON.stringify(type)}`);
    self.postMessage({ id, ok: true, value: await h(args) });
  } catch (e) {
    self.postMessage({ id, ok: false, error: String(e?.message ?? e) });
  }
};
