// BLS12-381 Fr roots of unity as snarkjs takes them, and the check that they are the
// powers of 5 and not ark-bls12-381's generator 7.
//
// ffjavascript sets w[s] = nqr^t with nqr the smallest quadratic non-residue (5 on
// BLS12-381 Fr) and squares down; snarkjs proves on w[power+1]. ark-bls12-381 0.5 builds
// TWO_ADIC_ROOT_OF_UNITY from 7, a different 2^32-th root, so a domain built from ark's
// root pairs zkey section 9 with the wrong Lagrange bases.
//
// usage: node gen-bls12381-roots.mjs <out.json>
import { buildBls12381, Scalar } from "ffjavascript";
import fs from "fs";

const curve = await buildBls12381();
const Fr = curve.Fr;
const r = Scalar.e("73eda753299d7d483339d80809a1d80553bda402fffe5bfeffffffff00000001", 16);
const s = 32;
const t = (r - 1n) >> BigInt(s);
const pow = (b, e) => { let x = 1n; b %= r; while (e > 0n) { if (e & 1n) x = x * b % r; b = b * b % r; e >>= 1n; } return x; };

const nqr = BigInt(Fr.toString(Fr.nqr));
if (nqr !== 5n) throw new Error(`nqr is ${nqr}, expected 5`);
if (Fr.s !== s) throw new Error(`Fr.s is ${Fr.s}, expected ${s}`);

// w5[k] = 5^(t * 2^(32-k)), w7[k] the same from 7
const w5 = [], w7 = [];
let x5 = pow(5n, t), x7 = pow(7n, t);
for (let k = s; k >= 0; k--) { w5[k] = x5; w7[k] = x7; x5 = x5 * x5 % r; x7 = x7 * x7 % r; }

const roots = [];
for (let k = 0; k <= s; k++) {
  const w = BigInt(Fr.toString(Fr.w[k]));
  if (w !== w5[k]) throw new Error(`Fr.w[${k}] = ${w} is not 5^(t 2^(32-${k})) = ${w5[k]}`);
  roots.push(w.toString());
}
const differ = roots.filter((w, k) => BigInt(w) !== w7[k]).length;
const shift = Fr.toString(Fr.shift);
fs.writeFileSync(process.argv[2], JSON.stringify({ curve: "bls12381", nqr: nqr.toString(), s, shift, w: roots }, null, 1));
console.log(`nqr ${nqr}, s ${s}, shift ${shift}; Fr.w[k] = 5^(t 2^(32-k)) for k = 0..${s}; ${differ} of ${s + 1} differ from the 7-based roots`);
await curve.terminate();
