//! The field and curve types of both curves and the evaluation domain, shared by every
//! crate and every backend, with what the hot loops build on below arkworks: raw
//! Montgomery fields ([`raw`], [`mont`], `bls12_381::raw`), the constant-time vocabulary
//! ([`ct`]), scratch wiping ([`wipe`]), locked memory and threads for secrets ([`secmem`]),
//! the memory of large buffers ([`pages`]), the IFMA probe ([`ifma`]), the MSM work policy
//! ([`Work`]) and the timers of a key's load ([`stages`]).
//!
//! The root re-exports are BN254's. BLS12-381 is reached through [`bls12_381`], and code
//! that serves both is generic over [`Curve`].

pub mod biguint;
pub mod ct;
pub mod curve;
pub mod ifma;
pub mod mont;
pub mod pages;
pub mod raw;
pub mod secmem;
pub mod stages;
pub mod wipe;
pub mod work;

pub use ark_bn254::{g1, g2, Bn254, Fq, Fq2, Fr, G1Affine, G1Projective, G2Affine, G2Projective};
pub use curve::{Curve, CurveId};
pub use work::Work;

/// BLS12-381's types, named as the root names BN254's.
pub mod bls12_381 {
    pub use ark_bls12_381::{
        g1, g2, Bls12_381, Fq, Fq2, Fr, G1Affine, G1Projective, G2Affine, G2Projective,
    };

    pub mod fill;
    pub mod point;
    pub mod raw;
    pub mod subgroup;
}
pub use ark_ec::{pairing::Pairing, AffineRepr, CurveGroup, PrimeGroup};
pub use ark_ff::{BigInteger, FftField, Field, One, PrimeField, UniformRand, Zero};

/// Whether this is an x86_64 build with `+adx,+bmi2`. That buys LLVM's mulx, not ark-ff's
/// assembly multiply, which BN254 never reaches (see this crate's Cargo.toml).
pub const ADX_BMI2: bool = cfg!(all(
    target_arch = "x86_64",
    target_feature = "adx",
    target_feature = "bmi2"
));

/// A radix-2 evaluation domain over the scalar field of `C`.
///
/// The prover needs the `size`-th roots of unity for the NTT and their inverses for the
/// iNTT. The coset shift comes from [`Domain::proving_coset_shift`], not from a coset
/// generator such as `Fr::GENERATOR`: that is a valid coset which snarkjs rejects.
///
/// The roots are snarkjs' ([`Curve::snarkjs_two_adic_root`]), which on BLS12-381 are not
/// arkworks' `TWO_ADIC_ROOT_OF_UNITY`. [`Domain::gnark`] builds gnark-crypto's instead.
///
/// The fields are private so every domain comes out of [`Domain::new`]: `size` is a
/// power of two, `log_size` is its log, and the three field elements are the ones derived
/// from it. Consumers rely on that instead of re-checking it.
#[derive(Clone, Debug)]
pub struct Domain<C: Curve = Bn254> {
    size: usize,
    log_size: u32,
    group_gen: C::ScalarField,
    group_gen_inv: C::ScalarField,
    size_inv: C::ScalarField,
    /// The `2^TWO_ADICITY`-th root `group_gen` is squared down from, so that
    /// [`Domain::proving_coset_shift`] squares down from the same one.
    root: C::ScalarField,
}

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum DomainError {
    #[error("domain size {0} exceeds the 2-adicity of the scalar field")]
    TooLarge(usize),
}

impl<C: Curve> Domain<C> {
    /// Smallest power-of-two domain with at least `min_size` points.
    pub fn new(min_size: usize) -> Result<Self, DomainError> {
        Self::with_two_adic_root(min_size, C::snarkjs_two_adic_root())
    }

    /// [`Self::new`] on gnark-crypto's roots ([`Curve::gnark_two_adic_root`]), the domain a
    /// gnark proving key is built on. The same as [`Self::new`] on BN254.
    pub fn gnark(min_size: usize) -> Result<Self, DomainError> {
        Self::with_two_adic_root(min_size, C::gnark_two_adic_root())
    }

    /// The domain squared down from `root`, which must be a primitive
    /// `2^TWO_ADICITY`-th root of unity.
    fn with_two_adic_root(min_size: usize, root: C::ScalarField) -> Result<Self, DomainError> {
        // A zero-length constraint system still needs one evaluation point, and
        // `checked_next_power_of_two` is the only rounding that cannot panic on a
        // bogus caller-supplied length.
        let size = min_size
            .max(1)
            .checked_next_power_of_two()
            .ok_or(DomainError::TooLarge(min_size))?;
        let log_size = size.trailing_zeros();

        // BN254's Fr has 2-adicity 28 (BLS12-381's 32), so 2^28 is the largest radix-2
        // domain that exists at all. Anything bigger has no primitive root to build from.
        let two_adicity = <C::ScalarField as FftField>::TWO_ADICITY;
        if log_size > two_adicity {
            return Err(DomainError::TooLarge(size));
        }

        // The root has order exactly 2^28. Each squaring halves the order, so
        // 28 - log_size squarings land on a primitive `size`-th root.
        let mut group_gen = root;
        for _ in log_size..two_adicity {
            group_gen.square_in_place();
        }

        Ok(Self {
            size,
            log_size,
            group_gen,
            // Both inverses are of nonzero elements: a root of unity is never zero,
            // and `size` is a power of two far below the modulus.
            group_gen_inv: group_gen.inverse().expect("root of unity is nonzero"),
            size_inv: C::ScalarField::from(size as u64)
                .inverse()
                .expect("domain size is nonzero mod r"),
            root,
        })
    }

    /// Number of points, a power of two.
    #[inline]
    pub fn size(&self) -> usize {
        self.size
    }

    /// `log2(size)`.
    #[inline]
    pub fn log_size(&self) -> u32 {
        self.log_size
    }

    /// Primitive `size`-th root of unity.
    #[inline]
    pub fn group_gen(&self) -> C::ScalarField {
        self.group_gen
    }

    /// Inverse of [`Self::group_gen`].
    #[inline]
    pub fn group_gen_inv(&self) -> C::ScalarField {
        self.group_gen_inv
    }

    /// `Fr::from(size).inverse()`, the iNTT normalisation factor.
    #[inline]
    pub fn size_inv(&self) -> C::ScalarField {
        self.size_inv
    }

    /// The shift of the coset the prover evaluates A, B and C on: snarkjs' `inc`, a primitive
    /// `2*size`-th root of unity whose square is [`Self::group_gen`].
    ///
    /// snarkjs evaluates on the odd points of the `2*size`-th roots of unity (`inc =
    /// Fr.w[power+1]` in groth16_prove.js), and section 9 of the zkey holds the Lagrange
    /// basis of that same `2*size` domain restricted to its odd indices (`writeHs` in
    /// zkey_new.js takes `sTauG1[2i+1]`). Evaluation index `i` must land on `inc^(2i+1)`,
    /// which needs `Fr.w[power] == inc^2`. A shift built from `Fr::GENERATOR` is a valid
    /// coset but pairs the evaluations with the wrong Lagrange polynomials, so the proof
    /// fails to verify.
    pub fn proving_coset_shift(&self) -> Result<C::ScalarField, DomainError> {
        let doubled = self
            .size
            .checked_mul(2)
            .ok_or(DomainError::TooLarge(self.size))?;
        Ok(Self::with_two_adic_root(doubled, self.root)?.group_gen)
    }

    /// Forward twiddles: `[1, g, g^2, ..., g^(size/2 - 1)]`.
    pub fn twiddles(&self) -> Vec<C::ScalarField> {
        powers(self.group_gen, self.size / 2)
    }

    /// Inverse twiddles, for the iNTT.
    pub fn twiddles_inv(&self) -> Vec<C::ScalarField> {
        powers(self.group_gen_inv, self.size / 2)
    }
}

/// Tables shorter than this are built serially; above it the chunks run on rayon.
const POWERS_PARALLEL_THRESHOLD: usize = 1 << 14;

/// Smallest chunk worth a task of its own.
const POWERS_MIN_CHUNK: usize = 1 << 12;

/// Running product rather than `pow` per index: one multiplication per twiddle instead
/// of a full square-and-multiply ladder, which matters at 2^24 points.
pub fn powers<F: Field>(base: F, n: usize) -> Vec<F> {
    if n < POWERS_PARALLEL_THRESHOLD {
        return powers_serial(base, n);
    }
    powers_chunked(base, n)
}

fn powers_serial<F: Field>(base: F, n: usize) -> Vec<F> {
    let mut out = Vec::with_capacity(n);
    let mut acc = F::ONE;
    for _ in 0..n {
        out.push(acc);
        acc *= base;
    }
    out
}

/// The running product is a serial dependency chain, so each chunk re-enters it at its own
/// `base^(chunk_start)`: one ladder per chunk instead of one per element.
fn powers_chunked<F: Field>(base: F, n: usize) -> Vec<F> {
    use rayon::prelude::*;

    let mut out = vec![F::ONE; n];
    let chunk = n
        .div_ceil(rayon::current_num_threads().max(1))
        .max(POWERS_MIN_CHUNK);
    out.par_chunks_mut(chunk).enumerate().for_each(|(c, part)| {
        let mut acc = base.pow([(c * chunk) as u64]);
        for x in part.iter_mut() {
            *x = acc;
            acc *= base;
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn domains() -> Vec<Domain> {
        [1usize, 2, 8, 64, 1024]
            .iter()
            .map(|&n| Domain::<Bn254>::new(n).unwrap())
            .collect()
    }

    #[test]
    fn proving_coset_shift_is_the_2n_th_root_and_squares_to_group_gen() {
        for d in domains() {
            let shift = d.proving_coset_shift().unwrap();
            let doubled = Domain::<Bn254>::new(2 * d.size()).unwrap();
            assert_eq!(shift, doubled.group_gen(), "n = {}", d.size());
            assert_eq!(shift * shift, d.group_gen(), "n = {}", d.size());
        }
    }

    #[test]
    fn proving_coset_shift_fails_past_the_two_adicity() {
        let d = Domain::<Bn254>::new(1 << Fr::TWO_ADICITY).unwrap();
        assert!(matches!(
            d.proving_coset_shift(),
            Err(DomainError::TooLarge(_))
        ));
    }

    /// gnark's domains are snarkjs' on BN254 and their own on BLS12-381, where the coset
    /// shift still squares to the domain's generator and has order `2n`.
    #[test]
    fn gnark_domains() {
        for n in [1usize, 2, 1 << 10, 1 << 20] {
            let (s, g) = (
                Domain::<Bn254>::new(n).unwrap(),
                Domain::<Bn254>::gnark(n).unwrap(),
            );
            assert_eq!(s.group_gen(), g.group_gen());
            assert_eq!(
                s.proving_coset_shift().unwrap(),
                g.proving_coset_shift().unwrap()
            );

            let (s, g) = (
                Domain::<bls12_381::Bls12_381>::new(n).unwrap(),
                Domain::<bls12_381::Bls12_381>::gnark(n).unwrap(),
            );
            if n > 4 {
                assert_ne!(s.group_gen(), g.group_gen(), "n = {n}");
            }
            let shift = g.proving_coset_shift().unwrap();
            assert_eq!(shift.square(), g.group_gen(), "n = {n}");
            assert_eq!(shift.pow([n as u64]), -bls12_381::Fr::ONE, "n = {n}");
            assert_eq!(g.group_gen().pow([n as u64]), bls12_381::Fr::ONE, "n = {n}");
            assert_eq!(g.size_inv(), s.size_inv());
        }
    }

    #[test]
    fn rounds_up_to_a_power_of_two() {
        for (min, want_size, want_log) in [
            (0usize, 1usize, 0u32),
            (1, 1, 0),
            (3, 4, 2),
            (5, 8, 3),
            (1024, 1024, 10),
            (1025, 2048, 11),
        ] {
            let d = Domain::<Bn254>::new(min).unwrap();
            assert_eq!(
                (d.size, d.log_size),
                (want_size, want_log),
                "min_size {min}"
            );
        }
    }

    #[test]
    fn rejects_sizes_past_the_two_adicity() {
        let max = 1usize << Fr::TWO_ADICITY;
        assert!(Domain::<Bn254>::new(max).is_ok());
        assert!(matches!(
            Domain::<Bn254>::new(max + 1),
            Err(DomainError::TooLarge(_))
        ));
    }

    #[test]
    fn group_gen_has_exact_order_size() {
        for d in domains() {
            assert_eq!(d.group_gen.pow([d.size as u64]), Fr::ONE, "size {}", d.size);
            if d.size > 1 {
                // Order is a divisor of size, so a primitive root is the one that
                // survives the single largest proper divisor.
                assert_ne!(
                    d.group_gen.pow([(d.size / 2) as u64]),
                    Fr::ONE,
                    "size {}",
                    d.size
                );
            }
            assert_eq!(d.group_gen * d.group_gen_inv, Fr::ONE);
        }
    }

    #[test]
    fn chunked_powers_match_the_serial_chain() {
        let bases = [
            Fr::from(0u64),
            Fr::ONE,
            Fr::from(7u64),
            Domain::<Bn254>::new(1 << 12).unwrap().group_gen(),
            Domain::<Bn254>::new(1 << 12).unwrap().group_gen_inv(),
        ];
        let chunk = POWERS_MIN_CHUNK;
        for base in bases {
            for n in [
                0,
                1,
                2,
                chunk - 1,
                chunk,
                chunk + 1,
                2 * chunk,
                3 * chunk + 5,
                POWERS_PARALLEL_THRESHOLD - 1,
                POWERS_PARALLEL_THRESHOLD,
                POWERS_PARALLEL_THRESHOLD + 3,
            ] {
                assert_eq!(powers_chunked(base, n), powers_serial(base, n), "n = {n}");
                assert_eq!(powers(base, n), powers_serial(base, n), "n = {n}");
            }
        }
    }

    #[test]
    fn twiddles_are_powers_of_group_gen() {
        for d in domains() {
            let tw = d.twiddles();
            let tw_inv = d.twiddles_inv();
            assert_eq!(tw.len(), d.size / 2);
            assert_eq!(tw_inv.len(), d.size / 2);
            for (i, (&w, &w_inv)) in tw.iter().zip(tw_inv.iter()).enumerate() {
                assert_eq!(w, d.group_gen.pow([i as u64]), "size {} index {i}", d.size);
                assert_eq!(w * w_inv, Fr::ONE, "size {} index {i}", d.size);
            }
        }
    }

    #[test]
    fn size_inv_normalises() {
        for d in domains() {
            assert_eq!(
                d.size_inv * Fr::from(d.size as u64),
                Fr::ONE,
                "size {}",
                d.size
            );
        }
    }

    #[test]
    fn subgroup_has_size_distinct_elements() {
        for d in domains() {
            let subgroup: Vec<Fr> = powers(d.group_gen, d.size);
            // `size` distinct elements is what "group of order size" means; a root of
            // too-small order would fold the subgroup onto itself and every NTT built
            // from it would silently alias.
            for i in 0..subgroup.len() {
                for j in (i + 1)..subgroup.len() {
                    assert_ne!(
                        subgroup[i], subgroup[j],
                        "size {} collision {i},{j}",
                        d.size
                    );
                }
            }
        }
    }

    /// ffjavascript's `Fr.w[k]` on bls12381, k = 0..=32, as `gen-bls12381-roots.mjs`
    /// prints it from snarkjs 0.7.6.
    const SNARKJS_BLS12_381_W: [&str; 33] = [
        "1",
        "52435875175126190479447740508185965837690552500527637822603658699938581184512",
        "3465144826073652318776269530687742778270252468765361963008",
        "28761180743467419819834788392525162889723178799021384024940474588120723734663",
        "35811073542294463015946892559272836998938171743018714161809767624935956676211",
        "32311457133713125762627935188100354218453688428796477340173861531654182464166",
        "6460039226971164073848821215333189185736442942708452192605981749202491651199",
        "3535074550574477753284711575859241084625659976293648650204577841347885064712",
        "21071158244812412064791010377580296085971058123779034548857891862303448703672",
        "12531186154666751577774347439625638674013361494693625348921624593362229945844",
        "21328829733576761151404230261968752855781179864716879432436835449516750606329",
        "30450688096165933124094588052280452792793350252342406284806180166247113753719",
        "7712148129911606624315688729500842900222944762233088101895611600385646063109",
        "4862464726302065505506688039068558711848980475932963135959468859464391638674",
        "36362449573598723777784795308133589731870287401357111047147227126550012376068",
        "30195699792882346185164345110260439085017223719129789169349923251189180189908",
        "46605497109352149548364111935960392432509601054990529243781317021485154656122",
        "2655041105015028463885489289298747241391034429256407017976816639065944350782",
        "42951892408294048319804799042074961265671975460177021439280319919049700054024",
        "26418991338149459552592774439099778547711964145195139895155358980955972635668",
        "23615957371642610195417524132420957372617874794160903688435201581369949179370",
        "50175287592170768174834711592572954584642344504509533259061679462536255873767",
        "1664636601308506509114953536181560970565082534259883289958489163769791010513",
        "36760611456605667464829527713580332378026420759024973496498144810075444759800",
        "13205172441828670567663721566567600707419662718089030114959677511969243860524",
        "10335750295308996628517187959952958185340736185617535179904464397821611796715",
        "51191008403851428225654722580004101559877486754971092640244441973868858562750",
        "24000695595003793337811426892222725080715952703482855734008731462871475089715",
        "18727201054581607001749469507512963489976863652151448843860599973148080906836",
        "50819341139666003587274541409207395600071402220052213520254526953892511091577",
        "3811138593988695298394477416060533432572377403639180677141944665584601642504",
        "43599901455287962219281063402626541872197057165786841304067502694013639882090",
        "937917089079007706106976984802249742464848817460758522850752807661925904159",
    ];

    #[test]
    fn bls12_381_domain_roots_match_snarkjs() {
        use crate::bls12_381;
        for (k, w) in SNARKJS_BLS12_381_W.iter().enumerate() {
            let want: bls12_381::Fr = w.parse().unwrap();
            let d = Domain::<bls12_381::Bls12_381>::new(1 << k).unwrap();
            assert_eq!(d.group_gen(), want, "Fr.w[{k}]");
            assert_eq!(d.group_gen() * d.group_gen_inv(), bls12_381::Fr::ONE);
            // snarkjs' `inc` for a domain of 2^k is `Fr.w[k + 1]`
            if k < 32 {
                let inc: bls12_381::Fr = SNARKJS_BLS12_381_W[k + 1].parse().unwrap();
                assert_eq!(d.proving_coset_shift().unwrap(), inc, "inc for 2^{k}");
            }
        }
        // ark's own root is another 2^32-th root, and the one snarkjs keys do not use
        let ark = bls12_381::Fr::TWO_ADIC_ROOT_OF_UNITY;
        assert_ne!(
            Domain::<bls12_381::Bls12_381>::new(1 << 32)
                .unwrap()
                .group_gen(),
            ark
        );
    }

    #[test]
    fn bn254_domain_keeps_arks_root() {
        for log in 0..=Fr::TWO_ADICITY {
            let mut want = Fr::TWO_ADIC_ROOT_OF_UNITY;
            for _ in log..Fr::TWO_ADICITY {
                want.square_in_place();
            }
            assert_eq!(
                Domain::<Bn254>::new(1 << log).unwrap().group_gen(),
                want,
                "2^{log}"
            );
        }
    }

    #[test]
    fn vanishing_is_zero_on_the_domain_itself() {
        let d = Domain::<Bn254>::new(16).unwrap();
        for h in powers(d.group_gen, d.size) {
            assert!((h.pow([d.size as u64]) - Fr::ONE).is_zero());
        }
    }
}
