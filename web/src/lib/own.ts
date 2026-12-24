/// The visitor's own key: its files checked by their headers, before anything large is read.
///
/// Everything here reads slices of `File`s in this tab. Nothing is fetched and nothing is
/// sent. What the headers cannot say, whether the witness satisfies the circuit, is found by
/// proving; see `Run.blameWitness`.

import { cannotRun, type Circuit } from './circuits';

type KeyCurve = 'bn128' | 'bls12381';

/// What the visitor picked, checked, and the row it runs as.
export type OwnFiles = {
  zkey: File;
  wtns: File;
  /// Their `verification_key.json`. Without one the page takes it out of the zkey.
  vkey?: Record<string, unknown>;
  circuit: Circuit;
};

/// Files refused for what they are, rather than a prover that failed on them.
export class Refusal extends Error {}

/// Both scalar fields, by which a zkey and a witness say what curve they are for.
const FIELDS: Record<string, KeyCurve> = {
  '30644e72e131a029b85045b68181585d2833e84879b9709143e1f593f0000001': 'bn128',
  '73eda753299d7d483339d80809a1d80553bda402fffe5bfeffffffff00000001': 'bls12381'
};
export const curveLabel = (c: KeyCurve) => (c === 'bls12381' ? 'BLS12-381' : 'BN254');

/// Files that start with a four-letter name of their own, for saying what was picked instead.
const KINDS: Record<string, string> = {
  zkey: 'a proving key (.zkey)',
  wtns: 'a witness (.wtns)',
  r1cs: 'a constraint system (.r1cs)',
  ptau: 'a powers of tau file (.ptau)'
};

const PROTOCOLS: Record<number, string> = { 2: 'a PLONK', 10: 'an FFLONK' };

/// The most one allocation can hold in the prover's 32-bit wasm memory, which the key is
/// read into whole.
const MAX_KEY_BYTES = 2 ** 31 - 1;

type Section = { at: number; size: number };

async function view(file: File, at: number, size: number) {
  if (at + size > file.size) throw new Refusal(`${file.name} is cut short`);
  return new DataView(await file.slice(at, at + size).arrayBuffer());
}

/// The section table of a snarkjs binary file, after its magic and version are checked.
async function sections(file: File, magic: 'zkey' | 'wtns', version: number) {
  const head = file.size >= 12 ? await view(file, 0, 12) : null;
  const found = head
    ? String.fromCharCode(...new Uint8Array(head.buffer, 0, 4))
    : '';
  if (!head || found !== magic) {
    const is = KINDS[found] ? `it is ${KINDS[found]}` : `it does not start with "${magic}"`;
    throw new Refusal(`${file.name} is not ${KINDS[magic]}: ${is}`);
  }
  if (head.getUint32(4, true) !== version) {
    throw new Refusal(`${file.name} is version ${head.getUint32(4, true)} of its format, not ${version}`);
  }
  const out = new Map<number, Section>();
  let at = 12;
  for (let i = head.getUint32(8, true); i > 0; i--) {
    const h = await view(file, at, 12);
    const s = { at: at + 12, size: Number(h.getBigUint64(4, true)) };
    if (s.at + s.size > file.size) throw new Refusal(`${file.name} is cut short`);
    if (!out.has(h.getUint32(0, true))) out.set(h.getUint32(0, true), s);
    at = s.at + s.size;
  }
  return (id: number) => {
    const s = out.get(id);
    if (!s) throw new Refusal(`${file.name} has no section ${id}`);
    return s;
  };
}

/// A little-endian field modulus as hex.
const modulus = (v: DataView, at: number, n: number) =>
  [...new Uint8Array(v.buffer, at, n)].reverse().map((b) => b.toString(16).padStart(2, '0')).join('');

export async function readKey(file: File) {
  const section = await sections(file, 'zkey', 1);
  const protocol = (await view(file, section(1).at, 4)).getUint32(0, true);
  if (protocol !== 1) {
    throw new Refusal(
      `${file.name} is ${PROTOCOLS[protocol] ? `${PROTOCOLS[protocol]} key` : `for protocol ${protocol}`}, and this prover does Groth16 only`
    );
  }
  // n8q, q, n8r, r, nVars, nPublic, domainSize.
  const { at } = section(2);
  const n8q = (await view(file, at, 4)).getUint32(0, true);
  const curve: KeyCurve | null = n8q === 32 ? 'bn128' : n8q === 48 ? 'bls12381' : null;
  const h = curve && (await view(file, at, 4 + n8q + 4 + 32 + 12));
  if (!curve || !h || FIELDS[modulus(h, 8 + n8q, 32)] !== curve) {
    throw new Refusal(`${file.name} is on a curve other than BN254 and BLS12-381`);
  }
  const n = 40 + n8q;
  const nPublic = h.getUint32(n + 4, true);
  // Section 4 ends with a row per public signal after the circuit's own, so its last entry
  // (matrix, row, wire, value) is at row `constraints + nPublic`.
  const coeffs = section(4);
  if (coeffs.size < 4 + 44) throw new Refusal(`${file.name} has no constraints in it`);
  const last = await view(file, coeffs.at + coeffs.size - 44, 12);
  return {
    curve,
    wires: h.getUint32(n, true),
    constraints: last.getUint32(4, true) - nPublic,
    nPublic
  };
}

export type OwnKey = Awaited<ReturnType<typeof readKey>>;

export async function readWitness(file: File) {
  const section = await sections(file, 'wtns', 2);
  const { at } = section(1);
  const n8 = (await view(file, at, 4)).getUint32(0, true);
  const h = n8 === 32 ? await view(file, at, 4 + n8 + 4) : null;
  const curve = h && FIELDS[modulus(h, 4, n8)];
  if (!h || !curve) throw new Refusal(`${file.name} is over neither curve's scalar field`);
  return { curve, wires: h.getUint32(4 + n8, true) };
}

export async function readVkey(file: File): Promise<Record<string, unknown>> {
  let v: any;
  try {
    v = JSON.parse(await file.text());
  } catch {
    throw new Refusal(`${file.name} is not JSON`);
  }
  if (!v || typeof v !== 'object' || !('vk_alpha_1' in v)) {
    throw new Refusal(`${file.name} is not a Groth16 verification key`);
  }
  return v;
}

/// Checks what has been picked so far, each file alone and then against the others. `files`
/// stays undefined until there is enough to prove.
export async function checkOwn(
  zkey: File | null,
  wtns: File | null,
  vkeyFile: File | null
): Promise<{ key?: OwnKey; files?: OwnFiles }> {
  const key = zkey ? await readKey(zkey) : undefined;
  const witness = wtns ? await readWitness(wtns) : undefined;
  const vkey = vkeyFile ? await readVkey(vkeyFile) : undefined;
  if (vkey && key && (vkey.curve !== key.curve || vkey.nPublic !== key.nPublic)) {
    throw new Refusal(
      `${vkeyFile!.name} is not this key's: it is for ${vkey.curve} with ${vkey.nPublic} public signals, ` +
        `the key for ${key.curve} with ${key.nPublic}`
    );
  }
  if (!zkey || !wtns || !key || !witness) return { key };
  if (witness.curve !== key.curve) {
    throw new Refusal(
      `the witness does not match the key: it is over ${curveLabel(witness.curve)} and the key is on ${curveLabel(key.curve)}`
    );
  }
  if (witness.wires !== key.wires) {
    throw new Refusal(
      `the witness does not match the key: it has ${witness.wires.toLocaleString('en-US')} values ` +
        `and the key's circuit has ${key.wires.toLocaleString('en-US')} wires`
    );
  }
  const circuit: Circuit = {
    name: 'own',
    label: zkey.name,
    blurb: `Your key, on ${curveLabel(key.curve)}. Read in this tab, not uploaded.`,
    constraints: key.constraints,
    wires: key.wires,
    zkeyBytes: zkey.size,
    wtnsBytes: wtns.size,
    curve: key.curve === 'bls12381' ? 'bls12381' : undefined
  };
  return { key, files: { zkey, wtns, vkey, circuit } };
}

/// Why this device cannot prove with this key, or `null` if it can.
export function tooLarge(c: Circuit, granted: number): string | null {
  if (c.zkeyBytes > MAX_KEY_BYTES) {
    return `${c.label} is ${(c.zkeyBytes / 1024 ** 3).toFixed(2)} GB, and a browser prover can hold a key of up to 2 GB`;
  }
  const why = cannotRun(c, granted);
  return why && `this circuit is too large for this device: it ${why}`;
}

/// The two verification keys agree on everything a proof is checked against. The derived
/// `vk_alphabeta_12` is left out, since not every exporter writes it.
export function sameVkey(a: Record<string, unknown>, b: Record<string, unknown>) {
  return ['vk_alpha_1', 'vk_beta_2', 'vk_gamma_2', 'vk_delta_2', 'IC'].every(
    (k) => JSON.stringify(a[k]) === JSON.stringify(b[k])
  );
}
