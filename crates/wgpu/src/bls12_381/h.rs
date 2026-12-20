//! Stages 0 to 4 on the device: the CSR gather, the three coset transforms and `A*B - C`,
//! one submission.
//!
//! The transform is the CPU's (`snarkrs_ntt::bls12_381`): a decimation-in-frequency
//! inverse (natural in, bit-reversed out), the coset scale `shift^i / n` in that
//! bit-reversed order, and a decimation-in-time forward (bit-reversed in, natural out), so
//! no permutation pass exists. The wide passes are one dispatch each; the last `log BL`
//! inverse passes, the scale and the first `log BL` forward passes run on one `BL`-element
//! block in workgroup memory, one dispatch for all three. Roots are `DomainOf`'s, snarkjs'
//! `5^t`, not ark's.
//!
//! A gnark key has no matrices and its own domain (`DomainOf::gnark`, ark's `7^t`): the
//! caller writes A, B and C, the transforms run on that domain's tables, the join leaves
//! `A*B - C` on the odd coset in Montgomery form, and a fourth inverse takes it to `-1/2`
//! times its coefficients (`1/t` on that coset), bit-reversed as the inverse leaves them,
//! which is the order of gnark's `G1.Z`. It is `bls-cpu`'s `coset_to_coefficients`.

use rayon::prelude::*;
use snarkrs_field::bls12_381::{Bls12_381, Fr};
use snarkrs_field::{powers, DomainOf, Field};
use snarkrs_formats::CoefficientsOf;
use snarkrs_gpu_layout::as_bytes;
use snarkrs_gpu_layout::bls12_381::PackedFr;
use snarkrs_groth16::ProveError;
use wgpu::util::DeviceExt as _;

use super::gen::{bind, entry, NTT_LOCAL_MAX_LOG, WG};
use super::pipes::{uniform, whole, Module, Params, Steps};
use crate::device::{bad, WgpuBackend};
use crate::msm::Work;

/// Witness-independent stage 0 to 4 data, on the device.
pub struct HTables {
    pub n: u32,
    pub local_log: u32,
    rows_a: u32,
    rows_b: u32,
    rp_b: u32,
    rp: wgpu::Buffer,
    /// The domain's rows by their terms in A and B together, most first: the row each
    /// gather thread takes.
    order: wgpu::Buffer,
    sv: wgpu::Buffer,
    values: wgpu::Buffer,
    tw: wgpu::Buffer,
    twi: wgpu::Buffer,
    coset: wgpu::Buffer,
    /// A gnark key's `-1/2 * shift^-bitrev(p) / n` at each position `p`; `None` for a zkey.
    back: Option<wgpu::Buffer>,
    /// [`Work::Constant`]: the gather multiplies every term.
    work: Work,
}

fn init(device: &WgpuBackend, label: &str, bytes: &[u8]) -> wgpu::Buffer {
    let pad = [0u8; 32];
    device
        .device()
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: if bytes.is_empty() { &pad } else { bytes },
            usage: wgpu::BufferUsages::STORAGE,
        })
}

fn pack(xs: &[Fr]) -> Vec<PackedFr> {
    let mut out = vec![PackedFr::default(); xs.len()];
    out.par_chunks_mut(1 << 12)
        .zip(xs.par_chunks(1 << 12))
        .for_each(|(o, x)| PackedFr::pack_into(x, o));
    out
}

/// The NTT's local block: `2^min(log n, 8)`.
pub fn local_log(n: usize) -> u32 {
    n.trailing_zeros().min(NTT_LOCAL_MAX_LOG)
}

/// `scale * base^bitrev(p)` for every position `p` of an `n = 2^log` domain.
fn bitrev_scaled(n: usize, log: u32, base: Fr, scale: Fr) -> Vec<Fr> {
    let pw = powers(base, n);
    (0..n)
        .into_par_iter()
        .map(|p| pw[p.reverse_bits() >> (usize::BITS - log)] * scale)
        .collect()
}

impl HTables {
    /// The tables of `domain`, and with `gnark` the one back to coefficients; `coeffs` is
    /// empty for a gnark key. Under [`Work::Constant`] the gather multiplies every term,
    /// with no zero or one shortcut.
    pub fn new(
        device: &WgpuBackend,
        domain: &DomainOf<Bls12_381>,
        shift: Fr,
        coeffs: &CoefficientsOf<Fr>,
        gnark: bool,
        work: Work,
    ) -> Result<Self, ProveError> {
        let n = domain.size();
        if n < 2 {
            return Err(bad("a domain of one element has no transform here"));
        }
        let log = n.trailing_zeros();
        let [ra, rb] = &coeffs.row_ptr;
        let sig_a = coeffs.signal[0].len() as u32;
        let mut rp: Vec<u32> = Vec::with_capacity(ra.len() + rb.len());
        rp.extend_from_slice(ra);
        rp.extend(rb.iter().map(|&p| p + sig_a));
        let mut sv: Vec<u32> =
            Vec::with_capacity(2 * (coeffs.signal[0].len() + coeffs.signal[1].len()));
        for m in 0..2 {
            for (&s, &v) in coeffs.signal[m].iter().zip(&coeffs.value_id[m]) {
                sv.push(s);
                sv.push(v);
            }
        }
        let terms = |rp: &[u32], r: usize| match rp.get(r + 1) {
            Some(&end) => end - rp[r],
            None => 0,
        };
        let mut order: Vec<u32> = (0..n as u32).collect();
        order.sort_by_key(|&r| std::cmp::Reverse(terms(ra, r as usize) + terms(rb, r as usize)));
        let tw = powers(domain.group_gen(), n / 2);
        let twi = powers(domain.group_gen_inv(), n / 2);
        let coset = bitrev_scaled(n, log, shift, domain.size_inv());
        let back = gnark.then(|| {
            let half = Fr::from(2u64).inverse().expect("2 is a unit mod r");
            let shift_inv = shift.inverse().expect("a coset shift is nonzero");
            let table = bitrev_scaled(n, log, shift_inv, -half * domain.size_inv());
            init(device, "bls ntt gnark back", as_bytes(&pack(&table)))
        });
        Ok(Self {
            n: n as u32,
            local_log: local_log(n),
            rows_a: ra.len().saturating_sub(1) as u32,
            rows_b: rb.len().saturating_sub(1) as u32,
            rp_b: ra.len() as u32,
            rp: init(device, "bls csr row pointers", bytemuck::cast_slice(&rp)),
            order: init(device, "bls csr row order", bytemuck::cast_slice(&order)),
            sv: init(device, "bls csr signal/value", bytemuck::cast_slice(&sv)),
            values: init(device, "bls csr values", as_bytes(&pack(&coeffs.values))),
            tw: init(device, "bls ntt twiddles", as_bytes(&pack(&tw))),
            twi: init(device, "bls ntt inverse twiddles", as_bytes(&pack(&twi))),
            coset: init(device, "bls ntt coset", as_bytes(&pack(&coset))),
            back,
            work,
        })
    }

    /// Whether these are a gnark key's: no matrices, and H leaves as coefficients.
    pub fn gnark(&self) -> bool {
        self.back.is_some()
    }

    pub fn bytes(&self) -> u64 {
        [
            &self.rp,
            &self.order,
            &self.sv,
            &self.values,
            &self.tw,
            &self.twi,
            &self.coset,
        ]
        .iter()
        .map(|b| b.size())
        .sum::<u64>()
            + self.back.as_ref().map_or(0, |b| b.size())
    }

    /// Gather from the Montgomery witness `wm` into `abc`, transform all three, and write
    /// `H` in standard form to `h`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode<'m>(
        &self,
        device: &WgpuBackend,
        int: &'m Module,
        params: &mut Params,
        pbuf: &wgpu::Buffer,
        out: &mut Steps<'m>,
        wm: &wgpu::Buffer,
        abc: [&wgpu::Buffer; 3],
        h: &wgpu::Buffer,
    ) -> Result<(), ProveError> {
        let n = self.n;
        let cw = u32::from(self.work == Work::Constant);
        let pg = params.push([n, self.rows_a, self.rows_b, self.rp_b, cw, 0, 0, 0])?;
        let bg = int.bind(
            device,
            entry::GATHER,
            &[
                (bind::G_RP, whole(&self.rp)),
                (bind::G_SV, whole(&self.sv)),
                (bind::G_VAL, whole(&self.values)),
                (bind::G_W, whole(wm)),
                (bind::G_A, whole(abc[0])),
                (bind::G_B, whole(abc[1])),
                (bind::G_C, whole(abc[2])),
                (bind::G_P, uniform(pbuf, pg)),
                (bind::G_ORDER, whole(&self.order)),
            ],
        )?;
        out.tag("gather");
        out.push(int.pipeline(entry::GATHER)?, bg, n.div_ceil(WG), 0.0);
        // `G16_BLS_H_UPTO=gather|wide|local`: a profiling cut, never set on a proving path.
        if std::env::var("G16_BLS_H_UPTO").is_ok_and(|v| v == "gather") {
            return Ok(());
        }
        self.encode_transforms(device, int, params, pbuf, out, abc, h)
    }

    /// Stages 1 to 4 on the A, B and C `abc` hold (Montgomery, domain-sized each), `H` in
    /// standard form to `h`. A gnark key's join writes `A*B - C` to `h` in Montgomery form
    /// instead, and a fourth inverse takes it to coefficients there in place.
    ///
    /// Re-runnable only from A, B and C as the caller or the gather wrote them: the
    /// transforms run in place.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_transforms<'m>(
        &self,
        device: &WgpuBackend,
        int: &'m Module,
        params: &mut Params,
        pbuf: &wgpu::Buffer,
        out: &mut Steps<'m>,
        abc: [&wgpu::Buffer; 3],
        h: &wgpu::Buffer,
    ) -> Result<(), ProveError> {
        let n = self.n;
        let groups = n.div_ceil(WG);
        let mut steps: Vec<(&str, wgpu::BindGroup, u32)> = Vec::new();
        let upto = std::env::var("G16_BLS_H_UPTO").unwrap_or_default();
        let bl = 1u32 << self.local_log;
        let half = (n / 2).div_ceil(WG);
        let quarter = (n / 4).div_ceil(WG);
        // The wide passes, inverse order (len = n down to 2 BL), one radix-2 dispatch each.
        // `G16_BLS_NTT_RADIX=4` pairs them into radix-4 dispatches (half the dispatches and
        // the traffic), which measured slower: stages 0 to 4 at js_16x16_d32, best of 4
        // under the bench lock at load 7 to 13, 27 to 30 ms radix 2 against 36 to 38.
        let radix4 = std::env::var("G16_BLS_NTT_RADIX").is_ok_and(|v| v == "4");
        let mut wide_p: Vec<(bool, u64)> = Vec::new();
        let mut len = n;
        while len > bl {
            if radix4 && len / 2 > bl {
                wide_p.push((true, params.push([n, len, 0, 0, 0, 0, 0, 0])?));
                len /= 4;
            } else {
                wide_p.push((false, params.push([n, len, 0, 0, 0, 0, 0, 0])?));
                len /= 2;
            }
        }
        let pl = params.push([n, 0, 0, 0, 0, 0, 0, 0])?;
        for x in abc {
            if upto == "local" {
                steps.push((
                    entry::NTT_LOCAL,
                    int.bind(
                        device,
                        entry::NTT_LOCAL,
                        &[
                            (bind::N_X, whole(x)),
                            (bind::N_TW, whole(&self.tw)),
                            (bind::N_TWI, whole(&self.twi)),
                            (bind::N_COSET, whole(&self.coset)),
                            (bind::N_P, uniform(pbuf, pl)),
                        ],
                    )?,
                    n / bl,
                ));
                continue;
            }
            for &(four, p) in &wide_p {
                let (e, g) = match four {
                    true => (entry::DIF_WIDE4, quarter),
                    false => (entry::DIF_WIDE, half),
                };
                steps.push((
                    e,
                    int.bind(
                        device,
                        e,
                        &[
                            (bind::N_X, whole(x)),
                            (bind::N_TWI, whole(&self.twi)),
                            (bind::N_P, uniform(pbuf, p)),
                        ],
                    )?,
                    g,
                ));
            }
            steps.push((
                entry::NTT_LOCAL,
                int.bind(
                    device,
                    entry::NTT_LOCAL,
                    &[
                        (bind::N_X, whole(x)),
                        (bind::N_TW, whole(&self.tw)),
                        (bind::N_TWI, whole(&self.twi)),
                        (bind::N_COSET, whole(&self.coset)),
                        (bind::N_P, uniform(pbuf, pl)),
                    ],
                )?,
                n / bl,
            ));
            for &(four, p) in wide_p.iter().rev() {
                let (e, g) = match four {
                    true => (entry::DIT_WIDE4, quarter),
                    false => (entry::DIT_WIDE, half),
                };
                steps.push((
                    e,
                    int.bind(
                        device,
                        e,
                        &[
                            (bind::N_X, whole(x)),
                            (bind::N_TW, whole(&self.tw)),
                            (bind::N_P, uniform(pbuf, p)),
                        ],
                    )?,
                    g,
                ));
            }
        }
        let pp = params.push([n, u32::from(self.gnark()), 0, 0, 0, 0, 0, 0])?;
        steps.push((
            entry::POINTWISE,
            int.bind(
                device,
                entry::POINTWISE,
                &[
                    (bind::PW_A, whole(abc[0])),
                    (bind::PW_B, whole(abc[1])),
                    (bind::PW_C, whole(abc[2])),
                    (bind::PW_H, whole(h)),
                    (bind::PW_P, uniform(pbuf, pp)),
                ],
            )?,
            groups,
        ));
        if let Some(back) = &self.back {
            for &(four, p) in &wide_p {
                let (e, g) = match four {
                    true => (entry::DIF_WIDE4, quarter),
                    false => (entry::DIF_WIDE, half),
                };
                steps.push((
                    e,
                    int.bind(
                        device,
                        e,
                        &[
                            (bind::N_X, whole(h)),
                            (bind::N_TWI, whole(&self.twi)),
                            (bind::N_P, uniform(pbuf, p)),
                        ],
                    )?,
                    g,
                ));
            }
            let pi = params.push([n, 0, 1, 0, 0, 0, 0, 0])?;
            steps.push((
                entry::NTT_LOCAL,
                int.bind(
                    device,
                    entry::NTT_LOCAL,
                    &[
                        (bind::N_X, whole(h)),
                        (bind::N_TW, whole(&self.tw)),
                        (bind::N_TWI, whole(&self.twi)),
                        (bind::N_COSET, whole(back)),
                        (bind::N_P, uniform(pbuf, pi)),
                    ],
                )?,
                n / bl,
            ));
        }
        for (e, bg, g) in steps {
            out.tag(match e {
                entry::NTT_LOCAL => "ntt local",
                entry::POINTWISE => "pointwise",
                _ => "ntt wide",
            });
            out.push(int.pipeline(e)?, bg, g, 0.0);
        }
        Ok(())
    }
}

/// `n` field elements of device storage.
pub(crate) fn fr_buffer(device: &WgpuBackend, label: &str, n: usize) -> wgpu::Buffer {
    device.device().create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: (n.max(1) as u64 * 32).next_multiple_of(256),
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}

/// Encodes `dst[i] = from_mont(src[i])` for `n` elements.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_to_std<'m>(
    device: &WgpuBackend,
    int: &'m Module,
    params: &mut Params,
    pbuf: &wgpu::Buffer,
    out: &mut Steps<'m>,
    src: &wgpu::Buffer,
    dst: &wgpu::Buffer,
    n: u32,
) -> Result<(), ProveError> {
    let p = params.push([n, 0, 0, 0, 0, 0, 0, 0])?;
    let bg = int.bind(
        device,
        entry::TO_STD,
        &[
            (bind::TS_SRC, whole(src)),
            (bind::TS_DST, whole(dst)),
            (bind::TS_P, uniform(pbuf, p)),
        ],
    )?;
    out.tag("to_std");
    out.push(int.pipeline(entry::TO_STD)?, bg, n.div_ceil(WG), 0.0);
    Ok(())
}

/// A witness of `Fr` as the device's Montgomery limbs.
pub(crate) fn witness_bytes(w: &[Fr]) -> Vec<PackedFr> {
    pack(w)
}
