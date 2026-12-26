//! Parsing the committed toy fixture, and refusing every way of breaking it. The fixture
//! comes from `test-support/gnark` (`go run . gen toy`).

use super::*;
use crate::pk::DumpHeader;
use crate::witness::fr_slice;
use std::path::PathBuf;

fn toy(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../test-support/gnark/toy")
        .join(name)
}

fn bytes(name: &str) -> Vec<u8> {
    std::fs::read(toy(name)).unwrap()
}

/// Byte offsets into the toy dump, from the layout in `pk.rs`.
const DOMAIN: usize = 8;
const GENERATOR: usize = DOMAIN + 8 + 32;
const ALPHA: usize = DOMAIN + 169;
const WIRES: usize = ALPHA + 3 * 64 + 2 * 128;
const FLAGS: usize = WIRES + 24;

fn wires(pk: &[u8]) -> usize {
    u64::from_be_bytes(pk[WIRES..WIRES + 8].try_into().unwrap()) as usize
}

/// Where the `u32` commitment count and then the first dumped slice's length sit.
fn after_flags(pk: &[u8]) -> usize {
    FLAGS + 2 * wires(pk)
}

#[test]
fn reads_the_toy_dump() {
    let pk = GnarkProvingKey::<Bn254>::read_dump(&toy("pk.dump")).unwrap();
    let h = &pk.header;
    assert_eq!(h.domain_size, 4096);
    assert_eq!(h.n_wires, 3072);
    // X, Y, Sum, Low and the constant wire.
    assert_eq!(h.n_public_wires(), 5);
    assert_eq!(h.g1_z, 4095);
    // The 64 bits of S[0] appear in no A or B row, so both drop points.
    assert!(h.nb_infinity_a > 0 && h.nb_infinity_b > 0, "{h:?}");
    assert_eq!(h.g1_a + h.nb_infinity_a, h.n_wires);
    assert_eq!(h.g2_b + h.nb_infinity_b, h.n_wires);
    for v in [&pk.a, &pk.b_g1, &pk.k, &pk.z] {
        assert!(v.iter().all(|p| p.is_on_curve()));
    }
    assert_eq!(pk.a.len(), h.n_wires);
    assert_eq!(pk.b_g2.len(), h.n_wires);
    assert_eq!(pk.k.len(), h.n_wires - 5);
    assert_eq!(
        pk.a.iter().filter(|p| p.is_zero()).count(),
        h.nb_infinity_a,
        "only the flagged wires are infinity in A"
    );
    assert_eq!(
        DumpHeader::read::<Bn254>(&toy("pk.dump")).unwrap(),
        pk.header
    );
}

#[test]
fn the_verifying_key_matches_the_proving_key() {
    let pk = GnarkProvingKey::<Bn254>::read_dump(&toy("pk.dump")).unwrap();
    let vk = GnarkVerifyingKey::<Bn254>::read(&toy("vk.bin")).unwrap();
    assert_eq!(vk.alpha_g1, pk.alpha_g1);
    assert_eq!(vk.beta_g1, pk.beta_g1);
    assert_eq!(vk.delta_g1, pk.delta_g1);
    assert_eq!(vk.beta_g2, pk.beta_g2);
    assert_eq!(vk.delta_g2, pk.delta_g2);
    assert_eq!(vk.k.len(), pk.header.n_public_wires());
    assert_eq!(vk.n_public(), 4);
}

#[test]
fn compressed_and_raw_points_decode_alike() {
    let vk = GnarkVerifyingKey::<Bn254>::read(&toy("vk.bin")).unwrap();
    for p in vk.k.iter().chain([&vk.alpha_g1, &vk.beta_g1, &vk.delta_g1]) {
        assert_eq!(encoded_g1::<Bn254>(&raw_g1::<Bn254>(p)).unwrap(), *p);
    }
    for p in [&vk.beta_g2, &vk.gamma_g2, &vk.delta_g2] {
        assert_eq!(encoded_g2::<Bn254>(&raw_g2::<Bn254>(p)).unwrap(), *p);
    }
    assert!(encoded_g1::<Bn254>(&raw_g1::<Bn254>(&G1Affine::identity()))
        .unwrap()
        .is_zero());
    assert!(encoded_g2::<Bn254>(&raw_g2::<Bn254>(&G2Affine::identity()))
        .unwrap()
        .is_zero());
    // Both signs of Y, through the compressed form gnark writes into vk.bin.
    let g = G1Affine::generator();
    let mut c = [0u8; 32];
    c.copy_from_slice(&raw_g1::<Bn254>(&g)[..32]);
    c[0] |= Bn254::COMPRESSED_SMALLEST;
    let small = encoded_g1::<Bn254>(&c).unwrap();
    c[0] |= Bn254::COMPRESSED_LARGEST;
    let large = encoded_g1::<Bn254>(&c).unwrap();
    assert_eq!(small, -large);
    assert!(small == g || large == g);
}

#[test]
fn reads_the_toy_witness() {
    let w = GnarkWitness::<Bn254>::read_dump(&toy("witness.bin")).unwrap();
    assert_eq!(w.w().len(), 3072);
    assert_eq!(w.n_constraints(), 2071);
    assert_eq!(w.bw().len(), 2071);
    let public: Vec<Fr> = bytes("public.bin")
        .chunks(32)
        .map(|b| fr_be::<Bn254>(b).unwrap())
        .collect();
    assert_eq!(w.public(4).unwrap(), &public[..]);
    // X = 5 is the first public input.
    assert_eq!(public[0], Fr::from(5u64));
}

/// Every prefix of each file is refused, and none panics.
#[test]
fn every_truncation_is_refused() {
    let pk = bytes("pk.dump");
    let step = (pk.len() / 997).max(1);
    for cut in (0..pk.len()).step_by(step).chain([pk.len() - 1]) {
        assert!(
            GnarkProvingKey::<Bn254>::from_bytes(&pk[..cut]).is_err(),
            "pk cut at {cut}"
        );
    }
    let vk = bytes("vk.bin");
    for cut in 0..vk.len() {
        assert!(
            GnarkVerifyingKey::<Bn254>::from_bytes(&vk[..cut]).is_err(),
            "vk cut at {cut}"
        );
    }
    let w = bytes("witness.bin");
    for cut in (0..w.len()).step_by(97).chain([w.len() - 1]) {
        assert!(
            GnarkWitness::<Bn254>::from_bytes(&w[..cut]).is_err(),
            "witness cut at {cut}"
        );
    }
}

#[test]
fn trailing_bytes_are_refused() {
    for name in ["pk.dump", "vk.bin", "witness.bin"] {
        let mut b = bytes(name);
        b.push(0);
        let err = match name {
            "pk.dump" => GnarkProvingKey::<Bn254>::from_bytes(&b).err(),
            "vk.bin" => GnarkVerifyingKey::<Bn254>::from_bytes(&b).err(),
            _ => GnarkWitness::<Bn254>::from_bytes(&b).err(),
        };
        assert!(err.unwrap().to_string().contains("trailing"), "{name}");
    }
}

/// A length that claims more than the file holds is refused before it is allocated. Were
/// it trusted, `u64::MAX` points would be an abort and 2^40 would be 64 TB.
#[test]
fn oversized_lengths_are_refused_without_allocating() {
    let pk = bytes("pk.dump");
    for huge in [u64::MAX, 1 << 40, (pk.len() as u64) / 64 + 1] {
        let mut b = pk.clone();
        b[WIRES..WIRES + 8].copy_from_slice(&huge.to_be_bytes());
        assert!(
            GnarkProvingKey::<Bn254>::from_bytes(&b).is_err(),
            "nbWires {huge}"
        );

        let mut b = pk.clone();
        let at = after_flags(&pk) + 4;
        b[at..at + 8].copy_from_slice(&huge.to_le_bytes());
        let err = GnarkProvingKey::<Bn254>::from_bytes(&b)
            .err()
            .unwrap()
            .to_string();
        assert!(err.contains("G1.A"), "{err}");
    }

    let w = bytes("witness.bin");
    for huge in [u64::MAX, 1 << 40] {
        let mut b = w.clone();
        b[8..16].copy_from_slice(&huge.to_le_bytes());
        assert!(
            GnarkWitness::<Bn254>::from_bytes(&b).is_err(),
            "W length {huge}"
        );
    }

    let vk = bytes("vk.bin");
    // G1.K's count follows three compressed G1 and three compressed G2 points.
    let at = 3 * 32 + 3 * 64;
    for huge in [u32::MAX, 1 << 24] {
        let mut b = vk.clone();
        b[at..at + 4].copy_from_slice(&huge.to_be_bytes());
        let err = GnarkVerifyingKey::<Bn254>::from_bytes(&b)
            .err()
            .unwrap()
            .to_string();
        assert!(err.contains("G1.K"), "{err}");
    }
}

#[test]
fn a_slice_length_that_disagrees_with_the_flags_is_refused() {
    // Moving one wire's flag in InfinityA leaves G1.A one point short of the header.
    let mut b = bytes("pk.dump");
    let n = wires(&b);
    let i = (0..n).find(|&i| b[FLAGS + i] == 0).unwrap();
    b[FLAGS + i] = 1;
    let err = GnarkProvingKey::<Bn254>::from_bytes(&b)
        .err()
        .unwrap()
        .to_string();
    assert!(err.contains("InfinityA"), "{err}");
    // And a flag that is not a bool.
    let mut b = bytes("pk.dump");
    b[FLAGS] = 2;
    let err = GnarkProvingKey::<Bn254>::from_bytes(&b)
        .err()
        .unwrap()
        .to_string();
    assert!(err.contains("not a bool"), "{err}");
}

#[test]
fn commitments_are_refused() {
    let mut b = bytes("pk.dump");
    let at = after_flags(&b);
    b[at..at + 4].copy_from_slice(&1u32.to_be_bytes());
    assert!(matches!(
        GnarkProvingKey::<Bn254>::from_bytes(&b),
        Err(GnarkError::Commitments { count: 1, .. })
    ));
    let mut b = bytes("vk.bin");
    let at = b.len() - 4;
    b[at..].copy_from_slice(&1u32.to_be_bytes());
    assert!(matches!(
        GnarkVerifyingKey::<Bn254>::from_bytes(&b),
        Err(GnarkError::Commitments { count: 1, .. })
    ));
}

#[test]
fn a_foreign_domain_is_refused() {
    let mut b = bytes("pk.dump");
    b[GENERATOR + 31] ^= 1;
    let err = GnarkProvingKey::<Bn254>::from_bytes(&b)
        .err()
        .unwrap()
        .to_string();
    assert!(err.contains("Generator"), "{err}");
    let mut b = bytes("pk.dump");
    b[DOMAIN..DOMAIN + 8].copy_from_slice(&3000u64.to_be_bytes());
    let err = GnarkProvingKey::<Bn254>::from_bytes(&b)
        .err()
        .unwrap()
        .to_string();
    assert!(err.contains("power of two"), "{err}");
}

#[test]
fn a_bad_marker_is_refused() {
    for name in ["pk.dump", "witness.bin"] {
        let mut b = bytes(name);
        b[..8].copy_from_slice(&0xdead_beef_u64.to_be_bytes());
        let err = match name {
            "pk.dump" => GnarkProvingKey::<Bn254>::from_bytes(&b).err(),
            _ => GnarkWitness::<Bn254>::from_bytes(&b).err(),
        };
        assert!(matches!(err, Some(GnarkError::BadMarker(_))), "{name}");
    }
}

#[test]
fn a_zeroed_header_point_is_refused() {
    let mut b = bytes("pk.dump");
    // G1.Beta, the second raw header point.
    b[ALPHA + 64..ALPHA + 128].fill(0);
    let err = GnarkProvingKey::<Bn254>::from_bytes(&b)
        .err()
        .unwrap()
        .to_string();
    assert!(err.contains("G1.Beta is the point at infinity"), "{err}");
}

#[test]
fn an_off_curve_query_point_is_refused() {
    let mut b = bytes("pk.dump");
    // The first point of G1.A: its x limb 0, one past the slice length.
    let at = after_flags(&b) + 4 + 8;
    b[at] ^= 1;
    let err = GnarkProvingKey::<Bn254>::from_bytes(&b)
        .err()
        .unwrap()
        .to_string();
    assert!(
        err.contains("G1.A") && err.contains("not on the curve"),
        "{err}"
    );
}

#[test]
fn an_off_curve_vk_point_is_refused() {
    let mut b = bytes("vk.bin");
    // Alpha's x, compressed: most x are not the abscissa of a point, so walk the low byte
    // until one is refused.
    let refused = (0..=255u8).any(|v| {
        b[31] = v;
        GnarkVerifyingKey::<Bn254>::from_bytes(&b).is_err()
    });
    assert!(refused);
}

#[test]
fn witness_shape_is_checked() {
    let w = GnarkWitness::<Bn254>::read_dump(&toy("witness.bin")).unwrap();
    let (mut ww, aw, bw) = (w.w().to_vec(), w.aw().to_vec(), w.bw().to_vec());
    assert!(GnarkWitness::<Bn254>::from_parts(&ww, &aw, &bw[1..]).is_err());
    ww[0] = Fr::from(2u64);
    let err = GnarkWitness::<Bn254>::from_parts(&ww, &aw, &bw)
        .err()
        .unwrap()
        .to_string();
    assert!(err.contains("W[0]"), "{err}");

    // An element at the modulus, from the file and from memory.
    let mut b = bytes("witness.bin");
    b[16..48].copy_from_slice(&Fr::MODULUS.to_bytes_le());
    let err = GnarkWitness::<Bn254>::from_bytes(&b)
        .err()
        .unwrap()
        .to_string();
    assert!(err.contains("not below the scalar modulus"), "{err}");
    assert!(fr_slice(&[Fr::MODULUS.0]).is_none());
}

/// What a caller handing in gnark's solver buffers relies on: the dump's raw bytes, read as
/// limbs and reinterpreted in place, are the same `Fr` values the decoder produces.
#[test]
fn dumped_bytes_reinterpret_as_fr() {
    let w = GnarkWitness::<Bn254>::read_dump(&toy("witness.bin")).unwrap();
    let b = bytes("witness.bin");
    let limbs = |off: usize, n: usize| -> Vec<[u64; 4]> {
        b[off..off + 32 * n]
            .as_chunks::<32>()
            .0
            .iter()
            .map(|c| {
                std::array::from_fn(|i| u64::from_le_bytes(c[8 * i..8 * i + 8].try_into().unwrap()))
            })
            .collect()
    };
    let n_w = w.w().len();
    let n_c = w.n_constraints();
    let w_limbs = limbs(16, n_w);
    let aw_limbs = limbs(16 + 32 * n_w + 8, n_c);
    let bw_limbs = limbs(16 + 32 * n_w + 8 + 32 * n_c + 8, n_c);
    let (wv, awv, bwv) = (
        fr_slice(&w_limbs).unwrap(),
        fr_slice(&aw_limbs).unwrap(),
        fr_slice(&bw_limbs).unwrap(),
    );
    assert_eq!(wv, w.w());
    assert_eq!(awv, w.aw());
    assert_eq!(bwv, w.bw());
    assert_eq!(wv[0], Fr::ONE);
    // The borrowed witness points at the caller's memory, not a copy of it.
    let borrowed = GnarkWitness::<Bn254>::from_parts(wv, awv, bwv).unwrap();
    assert_eq!(borrowed.w().as_ptr(), w_limbs.as_ptr().cast());
    // And the values are the field elements, not just the same bits: the public X is 5.
    assert_eq!(wv[1] * wv[1], Fr::from(25u64));
}

/// Every query streamed through `GnarkDump::read_points` in runs that start and end
/// anywhere, across an `EXPAND_BLOCK` boundary too, gives byte for byte what `read_dump`
/// expands, with the identity as zero bytes in the flagged slots.
#[test]
fn a_streamed_dump_reads_what_read_dump_decodes() {
    let pk = GnarkProvingKey::<Bn254>::read_dump(&toy("pk.dump")).unwrap();
    // The toy key is smaller than one `EXPAND_BLOCK`, so a small block is what makes the
    // runs cross block boundaries, partway into a block and exactly at one.
    for block in [1 << 14, 1000, 1] {
        streamed_matches(
            &pk,
            &GnarkDump::<Bn254>::open_blocked(&toy("pk.dump"), block).unwrap(),
        );
    }
}

/// A point as a dump holds it: Montgomery limbs, `x` then `y`, all zero for the identity.
fn dumped_g1<C: GnarkCurve>(p: &C::G1Affine) -> Vec<u8> {
    let n = C::N8Q;
    let mut out = vec![0u8; 2 * n];
    if !p.is_zero() {
        C::fq_to_montgomery_le(&p.x, &mut out[..n]);
        C::fq_to_montgomery_le(&p.y, &mut out[n..]);
    }
    out
}

/// [`dumped_g1`] on G2, `A0` before `A1` in each coordinate.
fn dumped_g2<C: GnarkCurve>(p: &C::G2Affine) -> Vec<u8> {
    let n = C::N8Q;
    let mut out = vec![0u8; 4 * n];
    if !p.is_zero() {
        for (i, c) in [p.x.c0, p.x.c1, p.y.c0, p.y.c1].iter().enumerate() {
            C::fq_to_montgomery_le(c, &mut out[i * n..(i + 1) * n]);
        }
    }
    out
}

fn streamed_matches<C: GnarkCurve>(pk: &GnarkProvingKey<C>, dump: &GnarkDump<C>) {
    assert_eq!(dump.header(), &pk.header);
    for q in Query::ALL {
        let stride = q.stride::<C>();
        let n = dump.len(q);
        let (want, want_live): (Vec<u8>, usize) = match q {
            Query::G2B => (
                pk.b_g2.iter().flat_map(dumped_g2::<C>).collect(),
                pk.b_g2.iter().filter(|p| !p.is_zero()).count(),
            ),
            _ => {
                let v = match q {
                    Query::G1A => &pk.a,
                    Query::G1B => &pk.b_g1,
                    Query::G1Z => &pk.z,
                    _ => &pk.k,
                };
                (
                    v.iter().flat_map(dumped_g1::<C>).collect(),
                    v.iter().filter(|p| !p.is_zero()).count(),
                )
            }
        };
        assert_eq!(want.len(), n * stride, "{q:?}");
        for run in [1, 7, 1000, n] {
            let mut bytes = Vec::new();
            let mut live = 0;
            let mut at = 0;
            while at < n {
                let m = run.min(n - at);
                let mut out = vec![0xa5u8; m * stride];
                live += dump.read_points(q, at, &mut out).unwrap();
                bytes.extend_from_slice(&out);
                at += m;
            }
            assert!(bytes == want, "{q:?} run {run}");
            assert_eq!(live, want_live, "{q:?} run {run}");
            dump.check_not_all_infinity(q, live).unwrap();
        }
    }
    assert!(dump.check_not_all_infinity(Query::G1A, 0).is_err());
    dump.check_not_all_infinity(Query::G1K, 0).unwrap();
}

/// A run past the end, or one that is not whole points, is refused rather than read short.
#[test]
fn a_streamed_run_out_of_range_is_refused() {
    let dump = GnarkDump::<Bn254>::open(&toy("pk.dump")).unwrap();
    let n = dump.len(Query::G1Z);
    assert!(dump.read_points(Query::G1Z, n, &mut [0u8; 64]).is_err());
    assert!(dump.read_points(Query::G1Z, 0, &mut [0u8; 65]).is_err());
    assert_eq!(dump.read_points(Query::G1Z, n, &mut []).unwrap(), 0);
}

/// The header-only key is `into_proving_key`'s with the queries left out.
#[test]
fn a_streamed_dump_gives_the_key_without_its_queries() {
    let vk = GnarkVerifyingKey::<Bn254>::read(&toy("vk.bin")).unwrap();
    let full = GnarkProvingKey::<Bn254>::read_dump(&toy("pk.dump"))
        .unwrap()
        .into_proving_key(&vk)
        .unwrap();
    let key = GnarkDump::<Bn254>::open(&toy("pk.dump"))
        .unwrap()
        .proving_key(&vk)
        .unwrap();
    assert_eq!(
        (key.n_vars, key.n_public, key.domain_size, key.h_basis),
        (full.n_vars, full.n_public, full.domain_size, full.h_basis)
    );
    assert_eq!(
        (key.alpha_g1, key.beta_g1, key.delta_g1),
        (full.alpha_g1, full.beta_g1, full.delta_g1)
    );
    assert_eq!((key.beta_g2, key.delta_g2), (full.beta_g2, full.delta_g2));
    assert_eq!(key.vk.ic, full.vk.ic);
    assert!(key.a_query.is_empty() && key.h_query.is_empty() && key.l_query.is_empty());
}

/// A query point off the curve is refused by the streamed read too, by the read that
/// covers it and no other.
#[test]
fn a_streamed_off_curve_point_is_refused() {
    let mut b = bytes("pk.dump");
    let at = after_flags(&b) + 4 + 8;
    b[at] ^= 1;
    let dir = std::env::temp_dir().join(format!("snarkrs-gnark-dump-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("pk.dump");
    std::fs::write(&path, &b).unwrap();
    let dump = GnarkDump::<Bn254>::open(&path).unwrap();
    let mut out = vec![0u8; dump.len(Query::G1A) * 64];
    let err = dump
        .read_points(Query::G1A, 0, &mut out)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("G1.A") && err.contains("not on the curve"),
        "{err}"
    );
    let mut out = vec![0u8; dump.len(Query::G1B) * 64];
    dump.read_points(Query::G1B, 0, &mut out).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The BLS12-381 fixture, `test-support/gnark/toy-bls12-381` (`go run . -curve bls12-381 gen
/// toy-bls12-381`): 48-byte coordinates, three flag bits, and cofactors in both groups.
mod bls12_381 {
    use super::*;
    use snarkrs_field::bls12_381::{Bls12_381, Fq, Fq2, Fr, G1Affine, G2Affine};

    type Pk = GnarkProvingKey<Bls12_381>;
    type Vk = GnarkVerifyingKey<Bls12_381>;

    fn toy(name: &str) -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../test-support/gnark/toy-bls12-381")
            .join(name)
    }

    fn bytes(name: &str) -> Vec<u8> {
        std::fs::read(toy(name)).unwrap()
    }

    /// Byte offsets into the toy dump: the marker, the domain, three raw G1 and two raw G2
    /// header points of 96 and 192 bytes, then the three counts.
    const ALPHA: usize = 8 + 169;
    const WIRES: usize = ALPHA + 3 * 96 + 2 * 192;
    const FLAGS: usize = WIRES + 24;

    fn after_flags(pk: &[u8]) -> usize {
        let wires = u64::from_be_bytes(pk[WIRES..WIRES + 8].try_into().unwrap()) as usize;
        FLAGS + 2 * wires
    }

    /// A point on each curve outside the prime-order subgroup: the first `x` (in G2,
    /// `x + 0u`) that is an abscissa at all. G1's cofactor is about 2^126, so it is not in
    /// the subgroup, which the assertion checks.
    fn off_subgroup() -> (G1Affine, G2Affine) {
        use ark_ec::short_weierstrass::SWCurveConfig;
        let g1 = (1u64..)
            .find_map(|x| {
                let x = Fq::from(x);
                let y = (x.square() * x + snarkrs_field::bls12_381::g1::Config::COEFF_B).sqrt()?;
                Some(G1Affine::new_unchecked(x, y))
            })
            .unwrap();
        let g2 = (1u64..)
            .find_map(|x| {
                let x = Fq2::new(Fq::from(x), Fq::zero());
                let y = (x.square() * x + snarkrs_field::bls12_381::g2::Config::COEFF_B).sqrt()?;
                Some(G2Affine::new_unchecked(x, y))
            })
            .unwrap();
        assert!(g1.is_on_curve() && !g1.is_in_correct_subgroup_assuming_on_curve());
        assert!(g2.is_on_curve() && !g2.is_in_correct_subgroup_assuming_on_curve());
        (g1, g2)
    }

    fn mont<const N: usize>(xs: &[Fq]) -> Vec<u8> {
        let mut out = vec![0u8; 48 * N];
        for (i, x) in xs.iter().enumerate() {
            Bls12_381::fq_to_montgomery_le(x, &mut out[48 * i..48 * (i + 1)]);
        }
        out
    }

    #[test]
    fn reads_the_toy_dump_and_vk() {
        let pk = Pk::read_dump(&toy("pk.dump")).unwrap();
        let h = &pk.header;
        assert_eq!(
            (h.domain_size, h.n_wires, h.n_public_wires()),
            (4096, 3072, 5)
        );
        assert_eq!(h.g1_z, 4095);
        assert!(h.nb_infinity_a > 0 && h.nb_infinity_b > 0, "{h:?}");
        assert_eq!(
            pk.a.iter().filter(|p| p.is_zero()).count(),
            h.nb_infinity_a,
            "only the flagged wires are infinity in A"
        );
        assert_eq!(
            DumpHeader::read::<Bls12_381>(&toy("pk.dump")).unwrap(),
            pk.header
        );
        let vk = Vk::read(&toy("vk.bin")).unwrap();
        assert_eq!(
            (vk.alpha_g1, vk.beta_g1, vk.delta_g1),
            (pk.alpha_g1, pk.beta_g1, pk.delta_g1)
        );
        assert_eq!((vk.beta_g2, vk.delta_g2), (pk.beta_g2, pk.delta_g2));
        assert_eq!(vk.n_public(), 4);
        let w = GnarkWitness::<Bls12_381>::read_dump(&toy("witness.bin")).unwrap();
        assert_eq!((w.w().len(), w.n_constraints()), (3072, 2071));
        assert_eq!(w.public(4).unwrap()[0], Fr::from(5u64));
    }

    /// Raw and compressed, both signs of Y, and both infinities, against what gnark wrote:
    /// vk.bin is `WriteTo`, compressed, so re-encoding it gives the file back.
    #[test]
    fn encodings_round_trip_through_gnarks_bytes() {
        let vk = Vk::read(&toy("vk.bin")).unwrap();
        let file = bytes("vk.bin");
        let mut again = Vec::new();
        for p in [&vk.alpha_g1, &vk.beta_g1] {
            again.extend(compressed_g1::<Bls12_381>(p));
        }
        for p in [&vk.beta_g2, &vk.gamma_g2] {
            again.extend(compressed_g2::<Bls12_381>(p));
        }
        again.extend(compressed_g1::<Bls12_381>(&vk.delta_g1));
        again.extend(compressed_g2::<Bls12_381>(&vk.delta_g2));
        assert_eq!(again[..], file[..again.len()]);

        for p in vk.k.iter().chain([&vk.alpha_g1, &vk.beta_g1, &vk.delta_g1]) {
            assert_eq!(
                encoded_g1::<Bls12_381>(&raw_g1::<Bls12_381>(p)).unwrap(),
                *p
            );
            assert_eq!(
                encoded_g1::<Bls12_381>(&compressed_g1::<Bls12_381>(&-*p)).unwrap(),
                -*p
            );
        }
        for p in [&vk.beta_g2, &vk.gamma_g2, &vk.delta_g2] {
            assert_eq!(
                encoded_g2::<Bls12_381>(&raw_g2::<Bls12_381>(p)).unwrap(),
                *p
            );
            assert_eq!(
                encoded_g2::<Bls12_381>(&compressed_g2::<Bls12_381>(&-*p)).unwrap(),
                -*p
            );
        }
        let inf1 = G1Affine::identity();
        let inf2 = G2Affine::identity();
        assert_eq!(raw_g1::<Bls12_381>(&inf1)[0], 0x40);
        assert_eq!(compressed_g1::<Bls12_381>(&inf1)[0], 0xc0);
        for b in [
            raw_g1::<Bls12_381>(&inf1),
            compressed_g1::<Bls12_381>(&inf1),
        ] {
            assert!(encoded_g1::<Bls12_381>(&b).unwrap().is_zero());
        }
        for b in [
            raw_g2::<Bls12_381>(&inf2),
            compressed_g2::<Bls12_381>(&inf2),
        ] {
            assert!(encoded_g2::<Bls12_381>(&b).unwrap().is_zero());
        }
    }

    /// The three masks no gnark encoder writes, and an infinity with a stray bit.
    #[test]
    fn foreign_flags_are_refused() {
        let g = compressed_g1::<Bls12_381>(&G1Affine::generator());
        for flag in [0b001u8, 0b011, 0b111] {
            let mut b = g.clone();
            b[0] = (b[0] & 0x1f) | (flag << 5);
            let err = encoded_g1::<Bls12_381>(&b).unwrap_err();
            assert!(err.contains("not a gnark encoding"), "{flag:03b}: {err}");
        }
        let mut b = compressed_g1::<Bls12_381>(&G1Affine::identity());
        b[47] = 1;
        assert!(encoded_g1::<Bls12_381>(&b).is_err());
        let mut b = raw_g2::<Bls12_381>(&G2Affine::identity());
        b[150] = 1;
        assert!(encoded_g2::<Bls12_381>(&b).is_err());
    }

    /// On the curve but outside the subgroup: refused in an encoder point (gnark's decoder
    /// refuses it too) and in every query, G2 included, before a GLV MSM could see it.
    #[test]
    fn off_subgroup_points_are_refused() {
        let (p1, p2) = off_subgroup();
        let err = encoded_g1::<Bls12_381>(&raw_g1::<Bls12_381>(&p1)).unwrap_err();
        assert!(err.contains("subgroup"), "{err}");
        let err = encoded_g1::<Bls12_381>(&compressed_g1::<Bls12_381>(&p1)).unwrap_err();
        assert!(err.contains("subgroup"), "{err}");
        let err = encoded_g2::<Bls12_381>(&raw_g2::<Bls12_381>(&p2)).unwrap_err();
        assert!(err.contains("subgroup"), "{err}");

        let pk = Pk::read_dump(&toy("pk.dump")).unwrap();
        let h = pk.header.clone();
        let file = bytes("pk.dump");
        // The first point of each dumped slice, past each one's u64 length.
        let g1a = after_flags(&file) + 4 + 8;
        let g1b = g1a + 96 * h.g1_a + 8;
        let g1z = g1b + 96 * h.g1_b + 8;
        let g1k = g1z + 96 * h.g1_z + 8;
        let g2b = g1k + 96 * h.g1_k + 8;
        for (at, part) in [(g1a, "G1.A"), (g1b, "G1.B"), (g1z, "G1.Z"), (g1k, "G1.K")] {
            let mut b = file.clone();
            b[at..at + 96].copy_from_slice(&mont::<2>(&[p1.x, p1.y]));
            let err = Pk::from_bytes(&b).err().unwrap().to_string();
            assert!(
                err.contains(part) && err.contains("subgroup"),
                "{part}: {err}"
            );
        }
        let mut b = file;
        b[g2b..g2b + 192].copy_from_slice(&mont::<4>(&[p2.x.c0, p2.x.c1, p2.y.c0, p2.y.c1]));
        let err = Pk::from_bytes(&b).err().unwrap().to_string();
        assert!(err.contains("G2.B") && err.contains("subgroup"), "{err}");
    }

    /// The streamed reader on BLS12-381 gives what `read_dump` expands, byte for byte, in
    /// runs across block boundaries.
    #[test]
    fn a_streamed_dump_reads_what_read_dump_decodes() {
        let pk = Pk::read_dump(&toy("pk.dump")).unwrap();
        for block in [1 << 14, 1000, 1] {
            streamed_matches(
                &pk,
                &GnarkDump::<Bls12_381>::open_blocked(&toy("pk.dump"), block).unwrap(),
            );
        }
        let vk = Vk::read(&toy("vk.bin")).unwrap();
        let key = GnarkDump::<Bls12_381>::open(&toy("pk.dump"))
            .unwrap()
            .proving_key(&vk)
            .unwrap();
        let full = pk.into_proving_key(&vk).unwrap();
        assert_eq!(
            (key.n_vars, key.n_public, key.domain_size, key.h_basis),
            (full.n_vars, full.n_public, full.domain_size, full.h_basis)
        );
        assert_eq!((key.alpha_g1, key.delta_g2), (full.alpha_g1, full.delta_g2));
    }

    /// A query point on the curve but outside the subgroup is refused by the streamed read
    /// that covers it, at its index, and by no other.
    #[test]
    fn a_streamed_off_subgroup_point_is_refused() {
        let (p1, p2) = off_subgroup();
        let h = Pk::read_dump(&toy("pk.dump")).unwrap().header;
        let file = bytes("pk.dump");
        let g1k = after_flags(&file) + 4 + 8 + 96 * (h.g1_a + h.g1_b + h.g1_z) + 3 * 8;
        let g2b = g1k + 96 * h.g1_k + 8;
        let dir =
            std::env::temp_dir().join(format!("snarkrs-gnark-bls-dump-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for (q, part, at, point) in [
            (Query::G1K, "G1.K", g1k + 96 * 5, mont::<2>(&[p1.x, p1.y])),
            (
                Query::G2B,
                "G2.B",
                g2b + 192 * 5,
                mont::<4>(&[p2.x.c0, p2.x.c1, p2.y.c0, p2.y.c1]),
            ),
        ] {
            let mut b = file.clone();
            b[at..at + point.len()].copy_from_slice(&point);
            let path = dir.join("pk.dump");
            std::fs::write(&path, &b).unwrap();
            let dump = GnarkDump::<Bls12_381>::open(&path).unwrap();
            let stride = q.stride::<Bls12_381>();
            let mut out = vec![0u8; dump.len(q) * stride];
            let err = dump.read_points(q, 0, &mut out).unwrap_err().to_string();
            assert!(
                err.contains(part) && err.contains("point 5 ") && err.contains("subgroup"),
                "{q:?}: {err}"
            );
            if q == Query::G1K {
                // A run too short for the batched check tests the point by itself.
                let err = dump.read_points(q, 5, &mut out[..stride]).unwrap_err();
                assert!(err.to_string().contains("subgroup"), "{err}");
                dump.read_points(q, 6, &mut out[..stride]).unwrap();
            }
            let mut out = vec![0u8; dump.len(Query::G1A) * 96];
            dump.read_points(Query::G1A, 0, &mut out).unwrap();
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A dump whose domain generator is snarkjs' root of the same size, not gnark's.
    #[test]
    fn a_snarkjs_domain_is_refused() {
        let mut b = bytes("pk.dump");
        let g = snarkrs_field::Domain::<snarkrs_field::bls12_381::Bls12_381>::new(4096)
            .unwrap()
            .group_gen();
        b[8 + 8 + 32..8 + 8 + 64].copy_from_slice(&g.into_bigint().to_bytes_be());
        let err = Pk::from_bytes(&b).err().unwrap().to_string();
        assert!(err.contains("Generator"), "{err}");
    }

    #[test]
    fn every_truncation_is_refused() {
        for name in ["vk.bin", "proof.bin", "witness.bin"] {
            let b = bytes(name);
            for len in 0..b.len() {
                let cut = &b[..len];
                let refused = match name {
                    "vk.bin" => Vk::from_bytes(cut).is_err(),
                    "proof.bin" => crate::proof::read_proof::<Bls12_381>(cut).is_err(),
                    _ => GnarkWitness::<Bls12_381>::from_bytes(cut).is_err(),
                };
                assert!(refused, "{name} cut at {len}");
            }
        }
        let b = bytes("pk.dump");
        for len in (0..b.len()).step_by(1009).chain([b.len() - 1]) {
            assert!(Pk::from_bytes(&b[..len]).is_err(), "pk.dump cut at {len}");
        }
    }
}

/// Each of gnark's files is told apart from the others and from the other curve's, a proving
/// key `WriteTo` wrote is named as that, and what is not gnark's is nothing.
#[test]
fn a_file_is_known_by_its_contents() {
    use crate::probe::{probe, probe_bytes, FileKind, Probed};
    for (dir, curve) in [
        ("toy", CurveId::Bn254),
        ("toy-bls12-381", CurveId::Bls12_381),
    ] {
        let at = |name: &str| toy(name).parent().unwrap().with_file_name(dir).join(name);
        for (name, kind) in [
            ("pk.dump", FileKind::ProvingKey),
            ("vk.bin", FileKind::VerifyingKey),
            ("witness.bin", FileKind::Solution),
            ("proof.bin", FileKind::Proof),
            ("circuit.r1cs", FileKind::R1cs),
        ] {
            let curve = (kind != FileKind::R1cs).then_some(curve);
            assert_eq!(probe(&at(name)).unwrap(), Some(Probed { kind, curve }));
        }
        let pk = std::fs::read(at("pk.dump")).unwrap();
        let found = probe_bytes(&pk[DOMAIN..]).unwrap();
        assert_eq!(found.kind, FileKind::EncodedProvingKey);
        let mut other_field = pk;
        // FrMultiplicativeGen's low byte.
        other_field[DOMAIN + 8 + 4 * 32 - 1] = 22;
        assert_eq!(probe_bytes(&other_field), None);
    }
    let witness = [&[0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 2][..], &[0; 64]].concat();
    let found = probe_bytes(&witness).unwrap();
    assert_eq!((found.kind, found.curve), (FileKind::Witness, None));
    for bytes in [
        &[][..],
        &[0; 31],
        &[0; 4096],
        &DUMP_MARKER,
        b"zkey\x01\0\0\0",
    ] {
        assert_eq!(probe_bytes(bytes), None);
    }
}

/// `witness.WriteTo`'s two halves, and no count the file does not fill.
#[test]
fn inputs_are_split_as_the_header_says() {
    use crate::witness::read_inputs;
    let mut file = [&[0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 3][..], &[0; 96]].concat();
    for (i, x) in [5, 6, 7].into_iter().enumerate() {
        file[12 + 32 * i + 31] = x;
    }
    let [public, secret] = read_inputs::<Bn254>(&file).unwrap();
    assert_eq!(public[..], [Fr::from(5u64)]);
    assert_eq!(secret[..], [6u64, 7].map(Fr::from));
    assert!(read_inputs::<Bn254>(&file[..file.len() - 1]).is_err());
    assert!(read_inputs::<Bn254>(&[&file[..], &[0]].concat()).is_err());
    let mut bad = file.clone();
    bad[3] = 2;
    assert!(read_inputs::<Bn254>(&bad).is_err());
    bad[..12].fill(0xff);
    assert!(read_inputs::<Bn254>(&bad).is_err());
    file[12..44].fill(0xff);
    let e = read_inputs::<Bn254>(&file).err().unwrap().to_string();
    assert!(e.contains("public 0 is not below"), "{e}");
}
