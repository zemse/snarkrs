// The calls of `@snarkrs/web/ceremony` on this thread: the module compiled once, and a fresh
// instance of it for each call.
//
// A Rust panic traps, and an instance that trapped is not one to call again. One instance a
// call makes that the call's own trouble. It also gives back the call's memory, which a wasm
// instance never shrinks, and lets the whole of it be zeroed, so what a contribution knew of
// its key does not wait for the garbage collector.

/// Promise of the glue and the compiled module.
let loading;
/// What `load` was given, for a call that has to try again.
let from;
/// The last call, which the next one waits for: the glue has one instance at a time.
let last = Promise.resolve();

/// The compiled module from where it is served, or as it was given.
async function compile(wasm) {
  if (wasm instanceof WebAssembly.Module) return wasm;
  if (ArrayBuffer.isView(wasm) || wasm instanceof ArrayBuffer) return WebAssembly.compile(wasm);
  // In this form bundlers rewrite it to the emitted asset.
  const url = wasm ?? new URL('../dist/ceremony/snarkrs_web_ceremony_bg.wasm', import.meta.url);
  const response = await fetch(url);
  if (!response.ok) throw new Error(`fetching ${url}: HTTP ${response.status}`);
  // compileStreaming takes no other type, and not every server knows this one.
  const typed = /^application\/wasm\b/.test(response.headers.get('Content-Type') ?? '');
  if (typed && WebAssembly.compileStreaming) return WebAssembly.compileStreaming(response);
  return WebAssembly.compile(await response.arrayBuffer());
}

async function both() {
  const imported = import('../dist/ceremony/snarkrs_web_ceremony.js');
  const [module, glue] = await Promise.all([compile(from), imported]);
  return { module, glue };
}

function loaded() {
  if (!loading) {
    loading = both();
    // The next call tries again.
    loading.catch(() => (loading = undefined));
  }
  return loading;
}

/// Fetches and compiles the wasm ahead of the first call, `wasm` naming where it is served or
/// being the module itself. Nothing once it is loaded.
export async function load({ wasm } = {}) {
  if (wasm !== undefined) from = wasm;
  await loaded();
}

/// The most bytes one file can be: Rust's largest allocation on wasm32.
const MAX_FILE = 2 ** 31 - 1;

/// One call of the module's `op`: its files copied in, its own arguments, `tell` told what it
/// reports. Resolves to what it returned and, in `data`, the file it wrote.
export function run(op, files, args, tell) {
  const call = last.then(async () => {
    const { glue, module } = await loaded();
    return once(glue, module, op, files, args, tell);
  });
  last = call.catch(() => {});
  return call;
}

async function once(glue, module, op, files, args, tell) {
  const { memory } = await glue.default({ module_or_path: module });
  let panicked;
  try {
    glue.start((kind, line, done, total) => {
      if (kind === 'panic') panicked = line;
      else tell?.(kind, line, done, total);
    });
    for (const bytes of files) {
      if (bytes.length > MAX_FILE) {
        throw new Error(`a file of ${bytes.length} bytes is over the 2 GB one can have in wasm`);
      }
      const at = glue.input(bytes.length);
      // The view is built after `input`, which can grow the memory and detach an earlier one.
      new Uint8Array(memory.buffer, at, bytes.length).set(bytes);
    }
    const value = glue[op](...args);
    return { value, data: glue.output() };
  } catch (e) {
    throw e instanceof WebAssembly.RuntimeError ? trapped(panicked, memory, e) : e;
  } finally {
    new Uint8Array(memory.buffer).fill(0);
    glue.reset();
  }
}

/// A trap's error. One without a panic is an allocation that failed.
function trapped(panicked, memory, cause) {
  const mb = Math.round(memory.buffer.byteLength / 2 ** 20);
  const why = panicked
    ? `it panicked at ${panicked}, which is a bug in snarkrs`
    : `most likely out of memory, with ${mb} MB of wasm's 4096 in use`;
  return new Error(`the ceremony's wasm stopped (${cause.message}): ${why}`, { cause });
}
