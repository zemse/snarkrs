//! The structs the MSM kernels read and write, mirrored field for field from
//! `msm.metal`, and the conversion of the XYZZ points they hand back.

use snarkrs_field::raw::{RawFq, RawFq2};
use snarkrs_msm::xyzz::Xyzz;

/// Mirrors `struct MsmParams` in `msm.metal`. All counts, no pointers, passed by
/// `setBytes` so it never needs a buffer.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct MsmParams {
    pub(super) n: u32,
    pub(super) c: u32,
    pub(super) n_windows: u32,
    pub(super) n_buckets: u32,
    pub(super) cap: u32,
    pub(super) scalar_off: u32,
    pub(super) base_off: u32,
    pub(super) ones_groups: u32,
    pub(super) slice_len: u32,
    pub(super) slices: u32,
    pub(super) reduce_groups: u32,
    pub(super) merge_wide_base: u32,
    pub(super) merge_wide_rows: u32,
    pub(super) separate_ones: u32,
    pub(super) dummy_rows: u32,
    pub(super) seg_first: u32,
    pub(super) skip: u32,
}

/// The XYZZ wire structs are `snarkrs_gpu_layout`'s, shared with CUDA.
pub use snarkrs_gpu_layout::{PackedXyzzG1, PackedXyzzG2};

const _: () = assert!(core::mem::size_of::<MsmParams>() == 68);

/// The raw-field point of a G1 readback, for the readback checks. Only after
/// [`Reduced::reduced`](crate::check::Reduced) said every word is a residue.
pub(crate) fn raw_g1(p: &PackedXyzzG1) -> Xyzz<RawFq> {
    Xyzz {
        x: RawFq::from_fq(&p.x.to_fq()),
        y: RawFq::from_fq(&p.y.to_fq()),
        zz: RawFq::from_fq(&p.zz.to_fq()),
        zzz: RawFq::from_fq(&p.zzz.to_fq()),
    }
}

/// The G2 twin of [`raw_g1`].
pub(crate) fn raw_g2(p: &PackedXyzzG2) -> Xyzz<RawFq2> {
    Xyzz {
        x: RawFq2::from_fq2(&p.x.to_fq2()),
        y: RawFq2::from_fq2(&p.y.to_fq2()),
        zz: RawFq2::from_fq2(&p.zz.to_fq2()),
        zzz: RawFq2::from_fq2(&p.zzz.to_fq2()),
    }
}
