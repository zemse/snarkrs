/// The circuit ladder, smallest first.
///
/// Only circuits that are actually in the artifact bucket are here. The synthetic `js_*`
/// ladder the native harness uses is local-only, and `railgun-*` was never uploaded, so
/// neither can be part of a test a stranger's browser runs.
///
/// `constraints` and `wires` are snarkjs' own counts from each artifact's `r1cs-info.txt`.
/// `zkeyBytes` and `wtnsBytes` are the S3 objects' `Content-Length`, recorded here rather
/// than discovered with a HEAD request so the page can show a total download size and an
/// ETA before it has made a single request.

export type Circuit = {
  name: string;
  label: string;
  blurb: string;
  constraints: number;
  wires: number;
  zkeyBytes: number;
  wtnsBytes: number;
  /// Absent means BN254. The worker picks the package from the key itself; this is for
  /// what the page decides before it has one.
  curve?: 'bls12381';
};

/// The storage-binding size every WebGPU implementation guarantees, and the only size that
/// may be assumed before an adapter has answered. 128 MiB.
export const FLOOR_STORAGE_BINDING = 128 * 1024 * 1024;

/// Bytes of one G2 base point: `(x, y)` with both in Fq2, so four Fq, each a 254-bit number
/// stored in 32 bytes.
const G2_POINT_BYTES = 128;

/// The largest single storage binding a circuit needs, which is stage 6's G2 base vector:
/// one point per wire, contiguous, bound whole.
///
/// This is the ceiling that decides whether a device can prove a circuit at all, and it is
/// computed rather than recorded per circuit so a new row cannot be added with a stale
/// answer. The G1 bases are half the size per point and never the binding that overflows.
export const g2BindingBytes = (c: Circuit) => c.wires * G2_POINT_BYTES;

/// Why this device cannot prove this circuit, or `null` if it can.
///
/// `granted` is the adapter's own `maxStorageBufferBindingSize`, not the WebGPU floor. The
/// prover opens its device at the `auto` profile, which asks for exactly that number, so a
/// GPU with headroom gets to use it. A stock floor-only device gets the 128 MiB the
/// specification guarantees and the largest circuits are simply out of reach there, which is
/// a fact about the device and is reported as one.
export function cannotRun(c: Circuit, granted: number): string | null {
  // The BLS12-381 prover cuts every base vector into pieces under the floor binding, so
  // no circuit of it is refused for its size.
  if (c.curve === 'bls12381') return null;
  const need = g2BindingBytes(c);
  if (need <= granted) return null;
  const mib = (n: number) => `${(n / 1024 ** 2).toFixed(1)} MiB`;
  return (
    `needs ${mib(need)} in one GPU buffer binding for its ${c.wires.toLocaleString()} G2 ` +
    `base points, and this device grants ${mib(granted)}`
  );
}

export const CIRCUITS: Circuit[] = [
  {
    name: 'railgun-01x01',
    label: 'Railgun 1x1',
    blurb: 'A private transfer with one input note and one output. The small end.',
    constraints: 20135,
    wires: 20154,
    zkeyBytes: 10010885,
    wtnsBytes: 645004
  },
  {
    name: 'tornado',
    label: 'Tornado Cash',
    blurb: 'A Merkle membership proof, the shape most mixers and airdrops use.',
    constraints: 28275,
    wires: 28300,
    zkeyBytes: 15025241,
    wtnsBytes: 905676
  },
  {
    name: 'sha256',
    label: 'SHA-256',
    blurb: 'One SHA-256 compression, proved in-circuit. Bit-heavy and unfriendly.',
    constraints: 59281,
    wires: 59170,
    zkeyBytes: 33867697,
    wtnsBytes: 1893516
  },
  {
    name: 'railgun-13x01',
    label: 'Railgun 13x1',
    blurb: 'The same private transfer with thirteen input notes. Five times the work.',
    constraints: 141276,
    wires: 141499,
    zkeyBytes: 68499861,
    wtnsBytes: 4528044
  },
  {
    name: 'rsa2048',
    label: 'RSA-2048',
    blurb: 'A 2048-bit RSA signature check, as used for passport and email proofs.',
    constraints: 190945,
    wires: 190035,
    zkeyBytes: 103530421,
    wtnsBytes: 6081196
  },
  {
    name: 'keccak256',
    label: 'Keccak-256',
    blurb: "Ethereum's hash, the expensive one. 239k constraints of bit twiddling.",
    constraints: 239176,
    wires: 240257,
    zkeyBytes: 108112489,
    wtnsBytes: 7688300
  },
  {
    // 1,101,048 wires, so 140,934,144 bytes of G2 bases against WebGPU's guaranteed
    // 134,217,728 byte storage binding: 5% too big for a device that only offers the floor,
    // and comfortable on one that offers more. It proves in about 1.8 s on an M2 Max, whose
    // adapter grants 4 GiB. `cannotRun` decides per device rather than per circuit, which is
    // why there is no hardcoded refusal here any more.
    //
    // Chunked base bindings would put it in reach of floor-only devices too, and are not
    // written yet.
    name: 'anon-aadhaar',
    label: 'Anon Aadhaar',
    blurb: 'India\u2019s identity circuit. 1.1M constraints and a 631 MB proving key.',
    constraints: 1115080,
    wires: 1101048,
    zkeyBytes: 631413453,
    wtnsBytes: 35233612
  }
];

/// BLS12-381, under `bls12381/` beside the BN254 artifacts: the real circuits above compiled
/// with `-p bls12381` by `gen-real-bls12381.sh`, then the synthetic ladder the native harness
/// uses. The default run's ladder unless the page's curve picker says BN254. Counts and sizes
/// as above, from `bench/artifacts-bls12381`. Railgun has no twin: its EdDSA is on BabyJubJub,
/// which is not a group over this field.
export const BLS_CIRCUITS: Circuit[] = [
  {
    name: 'bls12381/tornado',
    label: 'BLS12-381 Tornado Cash',
    blurb: 'The Merkle membership proof on BLS12-381. Its MiMC and Pedersen keep BN254 constants, so a benchmark, not a secure hash.',
    constraints: 28275,
    wires: 28300,
    zkeyBytes: 20540568,
    wtnsBytes: 905676,
    curve: 'bls12381'
  },
  {
    name: 'bls12381/sha256',
    label: 'BLS12-381 SHA-256',
    blurb: 'The same SHA-256 circuit on BLS12-381, 59k constraints.',
    constraints: 59281,
    wires: 59170,
    zkeyBytes: 45433104,
    wtnsBytes: 1893516,
    curve: 'bls12381'
  },
  {
    name: 'bls12381/rsa2048',
    label: 'BLS12-381 RSA-2048',
    blurb: 'The 2048-bit RSA signature check on BLS12-381, 191k constraints.',
    constraints: 190945,
    wires: 190035,
    zkeyBytes: 142325684,
    wtnsBytes: 6081196,
    curve: 'bls12381'
  },
  {
    name: 'bls12381/keccak256',
    label: 'BLS12-381 Keccak-256',
    blurb: 'Ethereum\u2019s hash on BLS12-381, 239k constraints and a 155 MB key.',
    constraints: 239176,
    wires: 240257,
    zkeyBytes: 154943272,
    wtnsBytes: 7688300,
    curve: 'bls12381'
  },
  {
    name: 'bls12381/js_2x2_d16',
    label: 'BLS12-381 2x2',
    blurb: 'The synthetic ladder on BLS12-381, 10k constraints.',
    constraints: 10153,
    wires: 10194,
    zkeyBytes: 9242443,
    wtnsBytes: 326284,
    curve: 'bls12381'
  },
  {
    name: 'bls12381/js_8x8_d32',
    label: 'BLS12-381 8x8',
    blurb: 'The synthetic ladder on BLS12-381, 70k constraints.',
    constraints: 70357,
    wires: 70640,
    zkeyBytes: 62805019,
    wtnsBytes: 2260556,
    curve: 'bls12381'
  },
  {
    name: 'bls12381/js_16x16_d32',
    label: 'BLS12-381 16x16',
    blurb: 'The synthetic ladder on BLS12-381, 140k constraints and a 125 MB key.',
    constraints: 140261,
    wires: 140824,
    zkeyBytes: 125319643,
    wtnsBytes: 4506444,
    curve: 'bls12381'
  }
];

/// Rows only `?circuits=` reaches, never a default run. Anon Aadhaar's BLS12-381 key is 897 MB,
/// and the worker holds it twice at once (the wasm copy it parses and the bytes kept for
/// snarkjs), so about 1.8 GB before any GPU buffer: past what a phone tab survives. Its
/// circuit is the vendored anon-aadhaar and zk-email sources, 37,808 constraints more than
/// the BN254 key was built from, and its Poseidon keeps BN254's constants, so a benchmark
/// instance, not a secure one.
export const OPT_IN_CIRCUITS: Circuit[] = [
  {
    name: 'bls12381/anon-aadhaar',
    label: 'BLS12-381 Anon Aadhaar',
    blurb: 'India\u2019s identity circuit on BLS12-381. 1.15M constraints and an 897 MB key; Poseidon keeps BN254 constants.',
    constraints: 1152888,
    wires: 1138550,
    zkeyBytes: 897468740,
    wtnsBytes: 36433676,
    curve: 'bls12381'
  }
];

/// The two ladders the page offers. BLS12-381 is the default.
export type Curve = 'bls12381' | 'bn254';

/// The curve a page load starts on: `?curve=bn254` or the default.
export const initialCurve = (search: string): Curve =>
  new URLSearchParams(search).get('curve') === 'bn254' ? 'bn254' : 'bls12381';

/// Every circuit of the curve, including any this device cannot hold. Those are shown as a
/// skipped row rather than filtered out, which costs nothing (a skipped row downloads
/// nothing) and keeps the prover's ceiling on the page. `?circuits=a,b` narrows it, from
/// either curve and the opt-in rows, and then the curve is ignored.
///
/// A refusal is a result. Dropping the row would leave a page whose largest circuit is the
/// largest one that happens to work, which is how a benchmark ends up flattering itself
/// without anybody deciding to.
export function selectCircuits(search: string, curve: Curve = initialCurve(search)): Circuit[] {
  const only = new URLSearchParams(search).get('circuits');
  if (!only) return curve === 'bls12381' ? BLS_CIRCUITS : CIRCUITS;
  const want = only.split(',').map((s) => s.trim());
  return [...CIRCUITS, ...BLS_CIRCUITS, ...OPT_IN_CIRCUITS].filter((c) => want.includes(c.name));
}

/// What a run will actually fetch on a device with this binding limit. The rows that cannot
/// run are excluded, so the figure on the button is what the visitor is agreeing to download
/// and not a number that includes a 631 MB key nothing will ask for.
export const totalBytes = (cs: Circuit[], granted: number) =>
  cs
    .filter((c) => !cannotRun(c, granted))
    .reduce((n, c) => n + c.zkeyBytes + c.wtnsBytes, 0);
