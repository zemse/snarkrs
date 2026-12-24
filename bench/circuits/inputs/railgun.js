// Emit input.json for the BLS12-381 twin of railgun's JoinSplit(nInputs, nOutputs, 16).
//
// Everything the circuit recomputes is field arithmetic, so on BLS12-381 every public input
// and the signature are other values: the note commitments, the Merkle root over them, the
// nullifiers, the output commitments and the EdDSA signature over the Poseidon hash of the
// public inputs. Poseidon comes from railgun-hashes.circom compiled for the target field, as
// tornado.js takes its hashes from tornado-hashes.circom. The signature is on Jubjub, the
// curve gen-real-bls12381.sh's patched circomlib verifies against.
//
// Kept from the BN254 input: token, boundParamsHash, randomIn, valueIn, leavesIndices,
// nullifyingKey, npkOut and valueOut. The input notes are the only leaves of a depth 16 tree
// whose empty leaves are 0. The key is fixed (SK below), so the input is deterministic.
//
// circomlib's verifier checks S*B8 == R8 + h*(8*A), with A = sk*B8 and R8 = k*B8, so
// S = k + 8*h*sk mod l. h goes through Num2Bits_strict, whose bound is BN254's: 254 bits,
// then AliasCheck against (q - 1) mod 2^254 on this field. A Poseidon output passes that
// about 45% of the time, so the nonce k counts up from K0 until h does.
//
// usage: node railgun.js <railgun-hashes_js dir> <base input.json> [out]
const fs = require("fs");
const path = require("path");

// BLS12-381's scalar field, Jubjub's base field
const Q = 0x73eda753299d7d483339d80809a1d80553bda402fffe5bfeffffffff00000001n;
// Jubjub: -u^2 + v^2 = 1 + d*u^2*v^2, prime subgroup order l, cofactor 8
const A_ = Q - 1n;
const D = 19257038036680949359750312669786877991949435402254120286184196891950884077233n;
const L = 0x0e7db4ea6533afa906673b0101343b00a6682093ccc81082d0970e5ed6f72cb7n;
// 8 times the jubjub crate's generator (u, 11)
const B8 = [
  28336281903124990867587793011069573392383982287722241916350956173377953689573n,
  39385640392217313770878525135509063452020585410343666726093009378539878503883n,
];
const ALIAS_MAX = (Q - 1n) % (1n << 254n);
const SK = 0x0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdefn % L;
const K0 = 0x0fedcba9876543210fedcba9876543210fedcba9876543210fedcba987654321n % L;
const DEPTH = 16;

const mod = (x) => ((x % Q) + Q) % Q;
function inv(x) {
  let [a, b, u, v] = [mod(x), Q, 1n, 0n];
  while (a !== 0n) {
    const t = b / a;
    [a, b] = [b - t * a, a];
    [u, v] = [v - t * u, u];
  }
  return mod(v);
}
function add([x1, y1], [x2, y2]) {
  const t = mod(D * x1 * x2 * y1 * y2);
  return [mod((x1 * y2 + y1 * x2) * inv(1n + t)), mod((y1 * y2 - A_ * x1 * x2) * inv(1n - t))];
}
function mul(k, p) {
  let r = [0n, 1n];
  for (; k > 0n; k >>= 1n, p = add(p, p)) if (k & 1n) r = add(r, p);
  return r;
}
const onCurve = ([x, y]) => mod(A_ * x * x + y * y - 1n - D * x * x * y * y) === 0n;

async function main() {
  const [dir, base, out] = process.argv.slice(2);
  if (!dir || !base) throw new Error("usage: node railgun.js <railgun-hashes_js dir> <base input.json> [out]");
  const input = JSON.parse(fs.readFileSync(base, "utf8"));
  const builder = require(path.resolve(dir, "witness_calculator.js"));
  const wc = await builder(fs.readFileSync(path.join(dir, "railgun-hashes.wasm")));
  if (BigInt(wc.prime) !== Q) throw new Error(`railgun-hashes is compiled for ${wc.prime}, not BLS12-381`);
  if (!onCurve(B8) || mul(L, B8)[0] !== 0n || mul(L, B8)[1] !== 1n) throw new Error("B8 is not of order l");

  const arity = { 2: 1, 3: 2, 4: 3, 5: 4, 16: 5 };
  async function poseidon(xs) {
    const sig = { in2: [], in3: [], in4: [], in5: [], in16: [] };
    for (const n of [2, 3, 4, 5, 16]) {
      sig[`in${n}`] = n === xs.length ? xs.map(String) : Array(n).fill("0");
    }
    if (!(xs.length in arity)) throw new Error(`no Poseidon(${xs.length}) in railgun-hashes`);
    // outputs come first after the constant 1, in declaration order
    return BigInt((await wc.calculateWitness(sig, true))[arity[xs.length]]);
  }

  const nIn = input.nullifiers.length;
  const token = BigInt(input.token);
  const nk = BigInt(input.nullifyingKey);
  const pk = mul(SK, B8);
  const mpk = await poseidon([pk[0], pk[1], nk]);

  // the input notes, as leaves
  const level = new Map();
  for (let i = 0; i < nIn; i++) {
    const npk = await poseidon([mpk, BigInt(input.randomIn[i])]);
    level.set(Number(input.leavesIndices[i]), await poseidon([npk, token, BigInt(input.valueIn[i])]));
  }
  // the tree, keeping only the subtrees that hold a note
  const levels = [level];
  const zero = [0n];
  for (let h = 0; h < DEPTH; h++) {
    const below = levels[h], above = new Map();
    for (const i of below.keys()) {
      const p = i >> 1;
      if (above.has(p)) continue;
      above.set(p, await poseidon([below.get(2 * p) ?? zero[h], below.get(2 * p + 1) ?? zero[h]]));
    }
    levels.push(above);
    zero.push(await poseidon([zero[h], zero[h]]));
  }
  const root = levels[DEPTH].get(0);
  input.merkleRoot = root.toString();
  input.pathElements = input.leavesIndices.map((idx) => {
    let i = Number(idx);
    const path = [];
    for (let h = 0; h < DEPTH; h++, i >>= 1) path.push((levels[h].get(i ^ 1) ?? zero[h]).toString());
    return path;
  });

  const nullifiers = [];
  for (let i = 0; i < nIn; i++) nullifiers.push(await poseidon([nk, BigInt(input.leavesIndices[i])]));
  input.nullifiers = nullifiers.map(String);
  const commitments = [];
  for (let i = 0; i < input.npkOut.length; i++) {
    commitments.push(await poseidon([BigInt(input.npkOut[i]), token, BigInt(input.valueOut[i])]));
  }
  input.commitmentsOut = commitments.map(String);

  const msg = await poseidon([root, BigInt(input.boundParamsHash), ...nullifiers, ...commitments]);
  let k = K0, r8, h;
  for (;; k = (k + 1n) % L) {
    r8 = mul(k, B8);
    h = await poseidon([r8[0], r8[1], pk[0], pk[1], msg]);
    if (h <= ALIAS_MAX) break;
  }
  const s = (k + 8n * h * SK) % L;
  // the verifier's equation, off circuit
  const left = mul(s, B8), right = add(r8, mul(h, mul(8n, pk)));
  if (left[0] !== right[0] || left[1] !== right[1]) throw new Error("signature does not verify");
  input.publicKey = pk.map(String);
  input.signature = [r8[0], r8[1], s].map(String);

  fs.writeFileSync(out || "input.json", JSON.stringify(input) + "\n");
  console.log(`root ${input.merkleRoot}\nnonce k0+${k - K0}, h ${h}`);
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
