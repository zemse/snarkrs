// Witness generation from a circuit's own `circuit.wasm`, for circom 2 output. The module
// computes the witness; this passes it the input signals 32 bits at a time through its shared
// field element and writes what comes back as a `.wtns` file.

/// The scalar field of each curve, as the wasm's `getRawPrime` returns it.
const primes = {
  bn128: 0x30644e72e131a029b85045b68181585d2833e84879b9709143e1f593f0000001n,
  bls12381: 0x73eda753299d7d483339d80809a1d80553bda402fffe5bfeffffffff00000001n
};

/// What the module's `exceptionHandler(code)` codes mean.
const failures = {
  1: 'an input signal was not found',
  2: 'too many input signals were set',
  3: 'an input signal was set twice',
  4: 'an assert failed',
  5: 'the circuit ran out of memory',
  6: 'an input signal array was accessed past its size'
};

const required = [
  'init', 'getFieldNumLen32', 'getRawPrime', 'readSharedRWMemory', 'writeSharedRWMemory',
  'getWitnessSize', 'getWitness', 'setInputSignal', 'getInputSignalSize', 'getInputSize'
];

const isList = (v) => Array.isArray(v) || (ArrayBuffer.isView(v) && !(v instanceof DataView));
const isObject = (v) => typeof v === 'object' && v !== null && !isList(v);

/// The elements of nested arrays in order, the last index moving fastest.
function flatten(value, out = []) {
  if (!isList(value)) out.push(value);
  else for (const v of value) flatten(v, out);
  return out;
}

/// Calls `f(name, values)` for every signal of an input object. A bus is an object, so its
/// fields are the signals `bus.field`, and `bus[i].field` in an array of buses.
function eachSignal(value, name, f) {
  if (isObject(value)) {
    for (const [k, v] of Object.entries(value)) eachSignal(v, name ? `${name}.${k}` : k, f);
    return;
  }
  const values = flatten(value);
  if (values.some(isObject)) {
    if (!isList(value)) throw new TypeError(`input signal "${name}" is not a number`);
    value.forEach((v, i) => eachSignal(v, `${name}[${i}]`, f));
  } else {
    f(name, values);
  }
}

/// One input value as an element of the field: negative values wrap, as in circom.
function toField(v, prime, where) {
  let n;
  if (typeof v === 'bigint') n = v;
  else if (typeof v === 'boolean') n = v ? 1n : 0n;
  else if (typeof v === 'number') {
    if (!Number.isInteger(v)) throw new TypeError(`${where} is not an integer`);
    if (!Number.isSafeInteger(v)) {
      throw new RangeError(`${where} is past 2^53, where a number loses digits; pass a bigint or a string`);
    }
    n = BigInt(v);
  } else if (typeof v === 'string') {
    const m = /^\s*(-?)(0x[0-9a-f]+|[0-9]+)\s*$/i.exec(v);
    if (!m) throw new TypeError(`${where} is not a decimal or 0x number`);
    n = m[1] ? -BigInt(m[2]) : BigInt(m[2]);
  } else {
    throw new TypeError(`${where} is ${v === null ? 'null' : `of type ${typeof v}`}, not a number`);
  }
  n %= prime;
  return n < 0n ? n + prime : n;
}

/// The 64-bit FNV-1a hash circom names a signal by.
function signalHash(name) {
  let h = 0xcbf29ce484222325n;
  for (const byte of new TextEncoder().encode(name)) {
    h = BigInt.asUintN(64, (h ^ BigInt(byte)) * 0x100000001b3n);
  }
  return [Number(h >> 32n), Number(h & 0xffffffffn)];
}

async function instantiate(wasm) {
  let module = wasm;
  if (!(wasm instanceof WebAssembly.Module)) {
    if (!(wasm instanceof ArrayBuffer) && !ArrayBuffer.isView(wasm)) {
      throw new TypeError('wasm must be a Uint8Array, an ArrayBuffer or a WebAssembly.Module');
    }
    try {
      module = await WebAssembly.compile(wasm);
    } catch (e) {
      throw new Error(`circuit.wasm does not compile: ${e.message}`);
    }
  }
  const names = new Set(WebAssembly.Module.exports(module).map((x) => x.name));
  const missing = required.filter((n) => !names.has(n));
  if (missing.length) {
    throw new Error(
      names.has('getPWitness')
        ? 'circuit.wasm is circom 1 output; compile the circuit with circom 2'
        : `circuit.wasm is not a circom 2 witness calculator: it does not export ${missing.join(', ')}`
    );
  }

  let ex;
  const message = () => {
    const chars = [];
    for (let c = ex.getMessageChar?.(); c; c = ex.getMessageChar()) chars.push(c);
    return new TextDecoder().decode(new Uint8Array(chars));
  };
  const trace = [];
  let line = [];
  const runtime = {
    exceptionHandler(code) {
      const at = trace.length ? `: ${trace.join('; ')}` : '';
      throw new Error(`witness: ${failures[code] ?? `the circuit failed with code ${code}`}${at}`);
    },
    printErrorMessage() {
      trace.push(message().trim());
    },
    // The circuit's `log(...)`: its items one by one, then a newline.
    writeBufferMessage() {
      const m = message();
      if (m !== '\n') return void line.push(m);
      console.log(line.join(' '));
      line = [];
    },
    showSharedRWMemory() {
      line.push(String(readShared(ex)));
    }
  };
  ex = (await WebAssembly.instantiate(module, { runtime })).exports;
  return ex;
}

/// The module's shared field element as a bigint; its words are least significant first.
function readShared(ex) {
  let n = 0n;
  for (let i = ex.getFieldNumLen32() - 1; i >= 0; i--) {
    n = (n << 32n) | BigInt(ex.readSharedRWMemory(i) >>> 0);
  }
  return n;
}

/// The `.wtns` bytes of `input`, as `snarkjs wtns calculate` writes them. `curve`, when given,
/// is the one the circuit has to be over.
///
/// A fresh instance per witness, so a failed one leaves nothing behind for the next.
export async function calculateWitness({ input, wasm } = {}, curve) {
  if (!isObject(input)) throw new TypeError('input must be an object of signal names to values');
  const ex = await instantiate(wasm);
  const n32 = ex.getFieldNumLen32();
  ex.getRawPrime();
  const prime = readShared(ex);
  if (curve && prime !== primes[curve]) {
    const of = Object.keys(primes).find((c) => primes[c] === prime);
    throw new Error(
      `circuit.wasm is compiled for ${of ?? `the prime ${prime}`} and the key is ${curve}`
    );
  }

  ex.init(0);
  const total = ex.getInputSize();
  let set = 0;
  const signals = [];
  // Every signal is checked before any is set, because setting the last one runs the circuit.
  eachSignal(input, '', (name, values) => {
    const hash = signalHash(name);
    const size = ex.getInputSignalSize(...hash);
    // Unknown names come back negative or as size 0, by circom's version.
    if (size < 0 || (size === 0 && values.length)) throw new Error(`the circuit has no input signal "${name}"`);
    if (values.length !== size) {
      throw new Error(`input signal "${name}" takes ${size} value${size === 1 ? '' : 's'}, got ${values.length}`);
    }
    const where = (i) => `input signal "${name}"${size === 1 ? '' : ` value ${i}`}`;
    signals.push([hash, values.map((v, i) => toField(v, prime, where(i)))]);
    set += size;
  });
  if (set !== total) {
    throw new Error(`the input sets ${set} of the circuit's ${total} input values; a signal is missing`);
  }
  try {
    for (const [hash, values] of signals) {
      values.forEach((v, i) => {
        for (let j = 0; j < n32; j++) {
          ex.writeSharedRWMemory(j, Number((v >> BigInt(32 * j)) & 0xffffffffn));
        }
        ex.setInputSignal(...hash, i);
      });
    }
  } catch (e) {
    if (e instanceof WebAssembly.RuntimeError) throw new Error(`witness: circuit.wasm trapped: ${e.message}`);
    throw e;
  }
  return wtnsFile(ex, n32);
}

/// Section 1 is `n8, prime, count`, section 2 the values.
function wtnsFile(ex, n32) {
  const n8 = n32 * 4;
  const count = ex.getWitnessSize();
  const head = 12 + 12 + 4 + n8 + 4 + 12;
  const out = new Uint8Array(head + n8 * count);
  const dv = new DataView(out.buffer);
  const field = (at) => {
    for (let j = 0; j < n32; j++) dv.setUint32(at + 4 * j, ex.readSharedRWMemory(j), true);
  };
  out.set([0x77, 0x74, 0x6e, 0x73]); // "wtns"
  dv.setUint32(4, 2, true);
  dv.setUint32(8, 2, true);
  dv.setUint32(12, 1, true);
  dv.setBigUint64(16, BigInt(8 + n8), true);
  dv.setUint32(24, n8, true);
  ex.getRawPrime();
  field(28);
  dv.setUint32(28 + n8, count, true);
  dv.setUint32(32 + n8, 2, true);
  dv.setBigUint64(36 + n8, BigInt(n8) * BigInt(count), true);
  for (let i = 0; i < count; i++) {
    ex.getWitness(i);
    field(head + n8 * i);
  }
  return out;
}
