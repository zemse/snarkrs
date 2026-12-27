//! Phase 2 through bellman's `MPCParameters`: `zkey export bellman`, `zkey bellman
//! contribute` and `zkey import bellman`.
//!
//! The `.mpcparams` file is the one Zcash's `phase2` crate reads and writes, so a zkey
//! ceremony can take contributions from that tool. It carries the same key as the zkey in
//! bellman's shapes and encodings, every point **uncompressed** (non-Montgomery
//! big-endian, G2 `c1` first) and every count a **big-endian** u32
//! (`zkey_export_bellman.js`):
//!
//! ```text
//! alpha1 beta1 beta2 gamma2 delta1 delta2
//! u32 nIC   IC      (zkey section 3)
//! u32 nH    H       (domainSize - 1 points, derived from section 9, see below)
//! u32 nL    L       (section 8)
//! u32 nA    A       (section 5)
//! u32 nB1   B1      (section 6)
//! u32 nB2   B2      (section 7, G2)
//! csHash, u32 nContributions, then per contribution
//!     deltaAfter g1_s g1_sx (G1)  g2_spx (G2)  transcript (64 bytes)
//! ```
//!
//! Section 9 does not hold bellman's `H` query. snarkjs stores the odd-coset Lagrange
//! basis there, and bellman wants `tau^i Z(tau) / delta` for `i < domainSize - 1`. Export
//! converts with a forward group FFT, then scales point `i` by `-2 w^i` with `w` the
//! primitive `2^(power+1)`-th root, then drops the last point (`zkey_export_bellman.js:
//! 48-54`). Import inverts it: pad with the identity, scale by `-(1/2) w^-i`, inverse FFT
//! (`zkey_import_bellman.js:128-138`). ffjavascript's forward FFT is the plain DFT
//! `out[k] = sum_j in[j] w_n^(jk)` and its inverse is [`crate::prepare::group_ifft_g1`],
//! so the forward one is computed here as `n * ifft(in)[-k mod n]`, folding the `n` into
//! the export scale rather than adding a second transform to the crate.
//!
//! A contribution rescales `delta` and the `H` and `L` queries exactly as `zkey
//! contribute` does, from the same RNG draws in the same order (`Fr` for delta, then one
//! `G1` for `g1_s`) and the same transcript (`zkey_bellman_contribute.js:35-138`).
//!
//! Import takes only `delta` and the `H` and `L` queries from the file; every other section
//! is copied from the old zkey and the counts in the file are only checked. It writes a
//! **version 1** zkey in the section order `1, 2, 3, 4, 9, 8, 5, 6, 7, 10`
//! (`zkey_import_bellman.js:98-167`). A mismatched `csHash`, a chain shorter than the old
//! one, or a previous contribution that differs makes snarkjs log an error and return
//! `false` without writing anything; each is a [`CeremonyError::Verification`] here.

use std::io::{BufReader, BufWriter, Read, Write};
#[cfg(not(target_family = "wasm"))]
use std::path::Path;

use rayon::prelude::*;
use snarkrs_field::{AffineRepr, CurveGroup, Domain, FftField, Field};
use snarkrs_formats::binfile;
use snarkrs_formats::io::{self, Draft};
use snarkrs_formats::zkey::Header;
use snarkrs_msm::KeyScale;

use crate::contribute::{
    accumulated_transcript, check_delta, contribution_hash, MpcParams, ZkeyContribution,
};
use crate::memory::Custody;
use crate::progress::ContributeOptions;
use crate::transcript::{
    g1_from_uncompressed, g1_uncompressed_into, g2_from_uncompressed, g2_uncompressed_into, Digest,
};
use crate::zkey::{S_A, S_B1, S_B2, S_C, S_COEFFS, S_H, S_HEADER, S_IC, S_MPC_PARAMS};
use crate::{
    CeremonyCurve, CeremonyError, ContributionKind, ContributionParams, ContributionState, Group,
    Input, KeySource, Output, Seed, G1,
};

/// Points per read or write while streaming a query. A buffering choice only: nothing
/// hashes these bytes.
const CHUNK_POINTS: usize = 1 << 16;

/// Bytes of the six verification-key points that open the file.
const fn vk_bytes<C: CeremonyCurve>() -> usize {
    3 * C::SG1 + 3 * C::SG2
}

/// `Fr.w[power + 1]`, the primitive `2^(power+1)`-th root of unity, squared down from
/// snarkjs' root the way ffjavascript builds its table (`build_fft.js:44-63`). Not
/// arkworks' `get_root_of_unity`, which on BLS12-381 starts from another root.
fn coset_root<C: CeremonyCurve>(power: u32) -> Result<C::ScalarField, CeremonyError> {
    if power + 1 > <C::ScalarField as FftField>::TWO_ADICITY {
        return Err(CeremonyError::CircuitTooBig(power));
    }
    Ok(Domain::<C>::new(1usize << (power + 1))
        .map_err(|_| CeremonyError::CircuitTooBig(power))?
        .group_gen())
}

fn log2_domain<C: CeremonyCurve>(header: &Header<C>) -> Result<u32, CeremonyError> {
    let n = header.domain_size;
    if !n.is_power_of_two() {
        return Err(CeremonyError::malformed(
            S_HEADER,
            format!("domain size {n} is not a power of two"),
        ));
    }
    Ok(n.trailing_zeros())
}

fn decode_g1<C: CeremonyCurve>(body: &[u8], id: u32) -> Result<Vec<C::G1Affine>, CeremonyError> {
    if !body.len().is_multiple_of(C::SG1) {
        return Err(CeremonyError::malformed(
            id,
            format!("{} bytes is not a whole number of G1 points", body.len()),
        ));
    }
    Ok(binfile::decode_records(
        body,
        C::SG1,
        C::G1Affine::identity(),
        |_, b| binfile::g1::<C>(b),
    )?)
}

/// `p` uncompressed, as a vector.
fn g1_u<C: CeremonyCurve>(p: &C::G1Affine) -> Vec<u8> {
    let mut out = vec![0u8; C::SG1];
    g1_uncompressed_into::<C>(p, &mut out);
    out
}

/// [`g1_u`] for G2.
fn g2_u<C: CeremonyCurve>(p: &C::G2Affine) -> Vec<u8> {
    let mut out = vec![0u8; C::SG2];
    g2_uncompressed_into::<C>(p, &mut out);
    out
}

fn write_count(w: &mut impl Write, n: usize) -> Result<(), CeremonyError> {
    w.write_all(&(n as u32).to_be_bytes())?;
    Ok(())
}

/// A LEM section as a counted array of uncompressed points (`writePointArray`).
fn export_array<C: CeremonyCurve>(
    w: &mut impl Write,
    body: &[u8],
    sg: usize,
    id: u32,
) -> Result<(), CeremonyError> {
    if !body.len().is_multiple_of(sg) {
        return Err(CeremonyError::malformed(
            id,
            format!("{} bytes is not a whole number of points", body.len()),
        ));
    }
    write_count(w, body.len() / sg)?;
    let mut out = vec![0u8; body.len().min(CHUNK_POINTS * sg)];
    for chunk in body.chunks(CHUNK_POINTS * sg) {
        let dst = &mut out[..chunk.len()];
        chunk
            .par_chunks_exact(sg)
            .zip(dst.par_chunks_exact_mut(sg))
            .try_for_each(|(src, dst)| -> Result<(), CeremonyError> {
                if sg == C::SG1 {
                    g1_uncompressed_into::<C>(&binfile::g1::<C>(src)?, dst);
                } else {
                    g2_uncompressed_into::<C>(&binfile::g2::<C>(src)?, dst);
                }
                Ok(())
            })?;
        w.write_all(dst)?;
    }
    Ok(())
}

/// Section 9 in bellman's form: `DFT(H)[i] * -2 w^i` for `i < n - 1`.
fn export_h<C: CeremonyCurve>(
    section: &[u8],
    power: u32,
) -> Result<Vec<C::G1Affine>, CeremonyError> {
    let points = decode_g1::<C>(section, S_H)?;
    let n = points.len();
    if n != 1usize << power {
        return Err(CeremonyError::malformed(
            S_H,
            format!("{n} points, the domain is 2^{power}"),
        ));
    }
    let mut a: Vec<C::G1> = points.par_iter().map(|p| p.into_group()).collect();
    C::group_ifft_g1(&mut a)?;
    // `ifft` leaves `(1/n) DFT[-k]` at `k`; undo the reversal, and put `n` in the scale.
    a[1..].reverse();
    let mut affine = C::G1::normalize_batch(&a);
    let first = -C::ScalarField::from(2u64) * C::ScalarField::from(n as u64);
    <G1 as Group<C>>::apply_key(
        C::cpu_key_scale(),
        &mut affine,
        first,
        coset_root::<C>(power)?,
    )?;
    affine.pop();
    Ok(affine)
}

/// Write the zkey at `zkey`, on `C`, as a bellman `MPCParameters` file. Backs `snarkjs zkey
/// export bellman`.
#[cfg(not(target_family = "wasm"))]
pub fn export_bellman<C: CeremonyCurve>(zkey: &Path, out: &Path) -> Result<(), CeremonyError> {
    export_bellman_io::<C>(zkey, out)
}

/// [`export_bellman`] of files at a path or in memory.
pub fn export_bellman_io<'o, C: CeremonyCurve>(
    zkey: impl Into<Input>,
    out: impl Into<Output<'o>>,
) -> Result<(), CeremonyError> {
    let zkey = zkey.into();
    (out.into()).write_buffered(|w| export_bellman_inner::<C>(&zkey, w))
}

fn export_bellman_inner<C: CeremonyCurve>(
    zkey: &Input,
    mut w: &mut BufWriter<Draft>,
) -> Result<(), CeremonyError> {
    let (sg1, sg2) = (C::SG1, C::SG2);
    let zkey = crate::zkey::ZkeyFile::<C>::open_io(zkey)?;
    let (file, header, mpc) = (zkey.file(), zkey.header.clone(), zkey.mpc()?);
    let power = log2_domain(&header)?;
    let h = export_h::<C>(file.unique_section(S_H)?, power)?;

    w.get_mut().reserve(file.total_len() as u64)?;
    w.write_all(&g1_u::<C>(&header.alpha_g1))?;
    w.write_all(&g1_u::<C>(&header.beta_g1))?;
    w.write_all(&g2_u::<C>(&header.beta_g2))?;
    w.write_all(&g2_u::<C>(&header.gamma_g2))?;
    w.write_all(&g1_u::<C>(&header.delta_g1))?;
    w.write_all(&g2_u::<C>(&header.delta_g2))?;
    export_array::<C>(&mut w, file.unique_section(S_IC)?, sg1, S_IC)?;
    write_count(&mut w, h.len())?;
    for p in &h {
        w.write_all(&g1_u::<C>(p))?;
    }
    export_array::<C>(&mut w, file.unique_section(S_C)?, sg1, S_C)?;
    export_array::<C>(&mut w, file.unique_section(S_A)?, sg1, S_A)?;
    export_array::<C>(&mut w, file.unique_section(S_B1)?, sg1, S_B1)?;
    export_array::<C>(&mut w, file.unique_section(S_B2)?, sg2, S_B2)?;
    w.write_all(&mpc.cs_hash)?;
    write_count(&mut w, mpc.contributions.len())?;
    for c in &mpc.contributions {
        write_contribution(&mut w, c)?;
    }
    Ok(())
}

fn write_contribution<C: CeremonyCurve>(
    w: &mut impl Write,
    c: &ZkeyContribution<C>,
) -> Result<(), CeremonyError> {
    w.write_all(&g1_u::<C>(&c.delta_after))?;
    w.write_all(&g1_u::<C>(&c.g1_s))?;
    w.write_all(&g1_u::<C>(&c.g1_sx))?;
    w.write_all(&g2_u::<C>(&c.g2_spx))?;
    w.write_all(&c.transcript)?;
    Ok(())
}

/// A sequential reader over an `.mpcparams` file.
struct Reader<'a> {
    inner: BufReader<io::Reader<'a>>,
    /// Bytes of the whole file, which bound what is allocated for a part of it.
    total: u64,
}

impl<'a> Reader<'a> {
    fn open(file: &'a Input) -> Result<Self, CeremonyError> {
        let file = file.reader()?;
        Ok(Self {
            total: file.total_len()?,
            inner: BufReader::new(file),
        })
    }
    fn bytes(&mut self, n: usize) -> Result<Vec<u8>, CeremonyError> {
        if n as u64 > self.total {
            return Err(std::io::Error::from(std::io::ErrorKind::UnexpectedEof).into());
        }
        let mut out = vec![0u8; n];
        self.inner.read_exact(&mut out)?;
        Ok(out)
    }
    /// `n` points of `sg` bytes each.
    fn points(&mut self, n: usize, sg: usize) -> Result<Vec<u8>, CeremonyError> {
        self.bytes(n.saturating_mul(sg))
    }
    fn u32(&mut self) -> Result<u32, CeremonyError> {
        let mut b = [0u8; 4];
        self.inner.read_exact(&mut b)?;
        Ok(u32::from_be_bytes(b))
    }
    fn g1<C: CeremonyCurve>(&mut self) -> Result<C::G1Affine, CeremonyError> {
        g1_from_uncompressed::<C>(&self.bytes(C::SG1)?)
    }
    fn g2<C: CeremonyCurve>(&mut self) -> Result<C::G2Affine, CeremonyError> {
        g2_from_uncompressed::<C>(&self.bytes(C::SG2)?)
    }
    fn digest(&mut self) -> Result<Digest, CeremonyError> {
        let mut d = [0u8; 64];
        self.inner.read_exact(&mut d)?;
        Ok(d)
    }
    /// The contribution records, as `readMPCParams`' bellman twin reads them. Type and
    /// params are not in the file.
    #[allow(clippy::type_complexity)]
    fn contributions<C: CeremonyCurve>(
        &mut self,
    ) -> Result<(Digest, Vec<ZkeyContribution<C>>), CeremonyError> {
        let cs_hash = self.digest()?;
        let n = self.u32()?;
        let mut out = Vec::with_capacity((n as usize).min(1024));
        for _ in 0..n {
            out.push(ZkeyContribution {
                delta_after: self.g1::<C>()?,
                g1_s: self.g1::<C>()?,
                g1_sx: self.g1::<C>()?,
                g2_spx: self.g2::<C>()?,
                transcript: self.digest()?,
                kind: ContributionKind::Contribute,
                params: ContributionParams::default(),
            });
        }
        Ok((cs_hash, out))
    }
}

/// Contribute to the `.mpcparams` at `input` with the key `source` gives, writing the
/// result to `output` and returning the contribution hash. Backs `snarkjs zkey bellman
/// contribute`.
/// A [`KeySource::Beacon`] is refused: the format records no kind, and snarkjs has no
/// beacon form of the command. [`KeySource::Rng`] is the hook a run is held against
/// snarkjs' bytes with.
#[cfg(not(target_family = "wasm"))]
pub fn bellman_contribute<C: CeremonyCurve>(
    input: &Path,
    output: &Path,
    source: KeySource<'_>,
    scale: &dyn KeyScale<C>,
) -> Result<Digest, CeremonyError> {
    bellman_contribute_with::<C>(input, output, source, scale, &Default::default())
}

/// [`bellman_contribute`] of files at a path or in memory.
pub fn bellman_contribute_io<'o, C: CeremonyCurve>(
    input: impl Into<Input>,
    output: impl Into<Output<'o>>,
    source: KeySource<'_>,
    scale: &dyn KeyScale<C>,
) -> Result<Digest, CeremonyError> {
    bellman_contribute_with::<C>(input, output, source, scale, &Default::default())
}

/// [`bellman_contribute_io`] under `options`, whose progress is told of the memory alone.
pub fn bellman_contribute_with<'o, C: CeremonyCurve>(
    input: impl Into<Input>,
    output: impl Into<Output<'o>>,
    source: KeySource<'_>,
    scale: &dyn KeyScale<C>,
    options: &ContributeOptions,
) -> Result<Digest, CeremonyError> {
    let seed = source.secret_seed("zkey bellman contribute")?;
    let input = input.into();
    (output.into())
        .write_buffered(|w| bellman_contribute_inner::<C>(&input, w, seed, scale, options))
}

/// What a contribution to the parameters at `input` builds on, as
/// [`crate::contribute::contribution_state`] for a zkey. The format keeps no names. It reads
/// the whole file, whose chain is at its end.
pub fn contribution_state<C: CeremonyCurve>(
    input: impl Into<Input>,
) -> Result<ContributionState, CeremonyError> {
    Ok(Params::<C>::read(&input.into())?.mpc.state())
}

/// A `.mpcparams` file in memory.
struct Params<C: CeremonyCurve> {
    /// The key's six points as they are in the file.
    head: Vec<u8>,
    delta1: C::G1Affine,
    delta2: C::G2Affine,
    /// The six queries: points and bytes.
    arrays: Vec<(usize, Vec<u8>)>,
    mpc: MpcParams<C>,
}

impl<C: CeremonyCurve> Params<C> {
    /// The chain sits after every query and the key's transcript absorbs it, so the whole
    /// file is read before the key is drawn. `zkey contribute` streams instead, but it
    /// reads the chain from section 10 first; this file offers no such order.
    fn read(input: &Input) -> Result<Self, CeremonyError> {
        let (sg1, sg2) = (C::SG1, C::SG2);
        let mut r = Reader::open(input)?;
        // What the file has left bounds each count before anything is allocated for it.
        let mut left = r.total;
        let head = r.bytes(vk_bytes::<C>())?;
        left -= vk_bytes::<C>() as u64;
        let delta1 = g1_from_uncompressed::<C>(&head[2 * sg1 + 2 * sg2..3 * sg1 + 2 * sg2])?;
        let delta2 = g2_from_uncompressed::<C>(&head[3 * sg1 + 2 * sg2..])?;
        let mut arrays = Vec::with_capacity(6);
        for sg in [sg1, sg1, sg1, sg1, sg1, sg2] {
            let n = r.u32()? as usize;
            left = left.saturating_sub(4);
            let len = n as u64 * sg as u64;
            if len > left {
                return Err(CeremonyError::malformed(
                    0,
                    format!(
                        "a count of {n} points is {len} bytes, past the {left} left in the file"
                    ),
                ));
            }
            left -= len;
            arrays.push((n, r.points(n, sg)?));
        }
        let (cs_hash, contributions) = r.contributions::<C>()?;
        Ok(Params {
            head,
            delta1,
            delta2,
            arrays,
            mpc: MpcParams {
                cs_hash,
                contributions,
            },
        })
    }
}

fn bellman_contribute_inner<C: CeremonyCurve>(
    input: &Input,
    w: &mut BufWriter<Draft>,
    seed: Seed<'_>,
    scale: &dyn KeyScale<C>,
    options: &ContributeOptions,
) -> Result<Digest, CeremonyError> {
    // The file and a record more.
    w.get_mut()
        .reserve(input.reader()?.total_len()? + (1 << 12))?;
    let mut params = Params::<C>::read(input)?;
    options.check_state(&params.mpc.state().hash)?;
    crate::secret::check::<C, crate::G1>(&[params.delta1], 0, "delta", 0)?;
    crate::secret::check::<C, crate::G2>(&[params.delta2], 0, "delta", 0)?;
    check_delta::<C>(&params.delta1, &params.delta2, &params.mpc)?;

    let custody = Custody::of::<C>(true, &seed, options, scale)?;
    let prior = accumulated_transcript(&params.mpc);
    let (delta, inv_delta) =
        crate::secret::draw_delta::<C>(&custody, seed, prior, &params.delta1, &params.delta2)?;
    let current = ZkeyContribution::<C> {
        delta_after: delta.delta_g1,
        g1_s: delta.g1_s,
        g1_sx: delta.g1_sx,
        g2_spx: delta.g2_spx,
        transcript: delta.transcript,
        kind: ContributionKind::Contribute,
        params: ContributionParams::default(),
    };

    let sg1 = C::SG1;
    let mut w = w;
    w.write_all(&params.head[..2 * sg1 + 2 * C::SG2])?;
    w.write_all(&g1_u::<C>(&delta.delta_g1))?;
    w.write_all(&g2_u::<C>(&delta.delta_g2))?;
    for (i, (n, body)) in params.arrays.iter().enumerate() {
        write_count(&mut w, *n)?;
        // IC, A, B1 and B2 are copied; H (1) and L (2) are divided by delta
        // (`applyKeyToChallengeSection` with `first = invDelta`, `inc = 1`).
        if i == 1 || i == 2 {
            let what = if i == 1 { "H" } else { "L" };
            for (k, chunk) in body.chunks(CHUNK_POINTS * sg1).enumerate() {
                let mut points = chunk
                    .par_chunks_exact(sg1)
                    .map(g1_from_uncompressed::<C>)
                    .collect::<Result<Vec<_>, _>>()?;
                let at = k * CHUNK_POINTS;
                crate::secret::apply_key::<C, G1>(
                    &custody,
                    scale,
                    &mut points,
                    &inv_delta,
                    0,
                    what,
                    at,
                )?;
                for p in &points {
                    w.write_all(&g1_u::<C>(p))?;
                }
            }
        } else {
            w.write_all(body)?;
        }
    }
    drop(inv_delta);
    custody.close()?;
    params.mpc.contributions.push(current.clone());

    w.write_all(&params.mpc.cs_hash)?;
    write_count(&mut w, params.mpc.contributions.len())?;
    for c in &params.mpc.contributions {
        write_contribution(&mut w, c)?;
    }
    Ok(contribution_hash(&current))
}

/// What `import bellman` wrote.
#[derive(Clone, Debug)]
pub struct BellmanImport {
    /// Contributions the old zkey already had.
    pub n_prior: usize,
    /// The whole new chain, with a hash per contribution as `zkey verify` prints them.
    pub contribution_hashes: Vec<Digest>,
}

fn import_failed(what: &str) -> CeremonyError {
    CeremonyError::Verification(what.to_owned())
}

/// Import the `.mpcparams` at `mpcparams` onto `zkey_old`, on `C`, writing `zkey_new`.
/// `name` labels every contribution the file adds. Backs `snarkjs zkey import bellman`.
#[cfg(not(target_family = "wasm"))]
pub fn import_bellman<C: CeremonyCurve>(
    zkey_old: &Path,
    mpcparams: &Path,
    zkey_new: &Path,
    name: Option<&str>,
) -> Result<BellmanImport, CeremonyError> {
    import_bellman_io::<C>(zkey_old, mpcparams, zkey_new, name)
}

/// [`import_bellman`] of files at a path or in memory.
pub fn import_bellman_io<'o, C: CeremonyCurve>(
    zkey_old: impl Into<Input>,
    mpcparams: impl Into<Input>,
    zkey_new: impl Into<Output<'o>>,
    name: Option<&str>,
) -> Result<BellmanImport, CeremonyError> {
    let (zkey_old, mpcparams) = (zkey_old.into(), mpcparams.into());
    (zkey_new.into()).write(|draft| import_bellman_inner::<C>(&zkey_old, &mpcparams, draft, name))
}

fn import_bellman_inner<C: CeremonyCurve>(
    zkey_old: &Input,
    mpcparams: &Input,
    zkey_new: Draft,
    name: Option<&str>,
) -> Result<(BellmanImport, Draft), CeremonyError> {
    let (sg1, sg2) = (C::SG1, C::SG2);
    let zkey = crate::zkey::ZkeyFile::<C>::open_io(zkey_old)?;
    let (file, mut header, old) = (zkey.file(), zkey.header.clone(), zkey.mpc()?);
    let power = log2_domain(&header)?;
    let n_vars = header.n_vars as usize;
    let n_public = header.n_public as usize;
    let domain = header.domain_size as usize;

    let mut r = Reader::open(mpcparams)?;
    // The chain first, at the offset the old header's counts imply
    // (`zkey_import_bellman.js:42-48`), so a mismatch is refused before anything is
    // decoded or written.
    let (g1, g2, vars) = (sg1 as u64, sg2 as u64, n_vars as u64);
    let skip = vk_bytes::<C>() as u64
        + 8
        + g1 * vars
        + 4
        + g1 * (domain as u64 - 1)
        + 4
        + g1 * vars
        + 4
        + g1 * vars
        + 4
        + g2 * vars;
    std::io::copy(&mut (&mut r.inner).take(skip), &mut std::io::sink())?;
    let (cs_hash, mut contributions) = r.contributions::<C>()?;
    if cs_hash != old.cs_hash {
        return Err(import_failed(
            "hash of the original circuit does not match with the MPC one",
        ));
    }
    if old.contributions.len() > contributions.len() {
        return Err(import_failed(
            "the imported file does not include new contributions",
        ));
    }
    for (i, (was, now)) in old.contributions.iter().zip(&contributions).enumerate() {
        let same = was.delta_after == now.delta_after
            && was.g1_s == now.g1_s
            && was.g1_sx == now.g1_sx
            && was.g2_spx == now.g2_spx
            && was.transcript == now.transcript;
        if !same {
            return Err(import_failed(&format!(
                "previous contribution {i} does not match"
            )));
        }
    }
    // Old records keep their type, beacon params and name; new ones are type 0, named
    // `name` when one is given (`:55-68`, `:90-94`).
    for (was, now) in old.contributions.iter().zip(contributions.iter_mut()) {
        now.kind = was.kind;
        now.params = was.params.clone();
    }
    let params = ContributionParams {
        name: name.filter(|s| !s.is_empty()).map(str::to_owned),
        ..Default::default()
    };
    params.encode()?;
    for now in contributions.iter_mut().skip(old.contributions.len()) {
        now.params = params.clone();
    }
    let new_mpc = MpcParams::<C> {
        cs_hash,
        contributions,
    };

    // Now the points, from the start.
    let mut r = Reader::open(mpcparams)?;
    r.bytes(2 * sg1 + 2 * sg2)?;
    header.delta_g1 = r.g1::<C>()?;
    header.delta_g2 = r.g2::<C>()?;
    let expect = |got: u32, want: usize, what: &str| {
        if got as usize != want {
            return Err(import_failed(&format!(
                "invalid number of points in {what}"
            )));
        }
        Ok(())
    };

    let mut w = crate::zkey::create_on::<C>(zkey_new, &header)?;
    // The old file and the new records, which are part of the params.
    let records = new_mpc.contributions.len() as u64 * (1 << 12);
    w.reserve(file.total_len() as u64 + records)?;

    expect(r.u32()?, n_public + 1, "IC")?;
    r.points(n_public + 1, sg1)?;
    w.write_section_verbatim(S_IC, file.unique_section(S_IC)?)?;
    w.write_section_verbatim(S_COEFFS, file.unique_section(S_COEFFS)?)?;

    expect(r.u32()?, domain - 1, "H")?;
    let mut h = Vec::with_capacity(domain);
    for chunk in r.points(domain - 1, sg1)?.chunks_exact(sg1) {
        h.push(g1_from_uncompressed::<C>(chunk)?);
    }
    h.push(C::G1Affine::identity());
    let w_inv = coset_root::<C>(power)?
        .inverse()
        .expect("a root of unity is a unit");
    let half = C::ScalarField::from(2u64)
        .inverse()
        .expect("2 is a unit mod r");
    <G1 as Group<C>>::apply_key(C::cpu_key_scale(), &mut h, -half, w_inv)?;
    let mut a: Vec<C::G1> = h.par_iter().map(|p| p.into_group()).collect();
    C::group_ifft_g1(&mut a)?;
    w.start_section(S_H)?;
    w.write_g1_slice::<C>(&C::G1::normalize_batch(&a))?;
    w.end_section()?;

    let n_l = n_vars - n_public - 1;
    expect(r.u32()?, n_l, "L")?;
    let l = r.points(n_l, sg1)?;
    w.start_section(S_C)?;
    for chunk in l.chunks(CHUNK_POINTS * sg1) {
        let points = chunk
            .par_chunks_exact(sg1)
            .map(g1_from_uncompressed::<C>)
            .collect::<Result<Vec<_>, _>>()?;
        w.write_g1_slice::<C>(&points)?;
    }
    w.end_section()?;

    for (id, sg, what) in [(S_A, sg1, "A"), (S_B1, sg1, "B1"), (S_B2, sg2, "B2")] {
        expect(r.u32()?, n_vars, what)?;
        r.points(n_vars, sg)?;
        w.write_section_verbatim(id, file.unique_section(id)?)?;
    }

    w.start_section(S_MPC_PARAMS)?;
    new_mpc.write(&mut w)?;
    w.end_section()?;
    let draft = w.into_draft()?;

    let done = BellmanImport {
        n_prior: old.contributions.len(),
        contribution_hashes: new_mpc
            .contributions
            .iter()
            .map(contribution_hash::<C>)
            .collect(),
    };
    Ok((done, draft))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CpuGroupFft, CpuKeyScale};
    use snarkrs_field::Bn254;
    use snarkrs_field::{Fr, G1Affine, G1Projective, UniformRand};

    /// Export's H transform followed by import's is the identity on any vector whose DFT
    /// ends in zero, which is the shape the dropped last point assumes. Checked here on
    /// a random vector with that property built directly, so the two directions are held
    /// against each other without a zkey.
    #[test]
    fn the_h_transforms_invert_each_other() {
        let mut rng = seeded_rng();
        let power = 3u32;
        let n = 1usize << power;
        // Build DFT-space values with the last one zero, then go back with the inverse.
        let mut dft: Vec<G1Projective> = (0..n)
            .map(|i| {
                if i + 1 == n {
                    G1Projective::default()
                } else {
                    G1Projective::rand(&mut rng)
                }
            })
            .collect();
        // ifft(dft)[m] = (1/n) sum dft_j w^-jm, and the forward DFT of that is dft again.
        crate::prepare::group_ifft_g1(&mut dft, &CpuGroupFft).unwrap();
        let h = G1Projective::normalize_batch(&dft);
        let mut section = Vec::new();
        for p in &h {
            section.extend_from_slice(&crate::write::g1_lem::<Bn254>(p));
        }
        let exported = export_h::<Bn254>(&section, power).unwrap();
        assert_eq!(exported.len(), n - 1);

        let mut back = exported.clone();
        back.push(G1Affine::identity());
        let w_inv = coset_root::<Bn254>(power).unwrap().inverse().unwrap();
        let half = Fr::from(2u64).inverse().unwrap();
        CpuKeyScale.apply_key_g1(&mut back, -half, w_inv).unwrap();
        let mut a: Vec<G1Projective> = back.iter().map(|p| p.into_group()).collect();
        crate::prepare::group_ifft_g1(&mut a, &CpuGroupFft).unwrap();
        assert_eq!(G1Projective::normalize_batch(&a), h);
    }

    fn seeded_rng() -> impl ark_std::rand::RngCore {
        use ark_std::rand::SeedableRng;
        ark_std::rand::rngs::StdRng::seed_from_u64(7)
    }
}
