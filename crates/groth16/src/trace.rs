//! A deterministic execution trace, for finding where two machines disagree.
//!
//! **Debugging only. Never a proving path.** Stage 10's blinders are fixed constants here,
//! and a reused `(r, s)` across two proofs of different witnesses leaks the witness. Nothing
//! in this module is reachable from [`crate::prove::prove`]; the entry points that use it say
//! `trace` in their name, return a `Trace` rather than a `Proof`, and the CLI's `trace`
//! subcommand refuses to write a `proof.json`.
//!
//! **A trace reveals the witness to anyone who can guess it.** With the blinders public, every
//! MSM row and the proof are a function of the witness alone, so a guess is confirmed by
//! recomputing `msm_a_g1`. Trace only test witnesses, and never share a trace of a real one.
//! There is no digest of the whole witness here for that reason: it was the cheapest oracle of
//! all and no comparison needed it, since `witness_len`, `public_digest` and the MSM rows
//! already tell two different witnesses apart. The browser exports are behind
//! `snarkrs-wgpu`'s `debug-trace` feature, off in the shipped packages.
//!
//! # What it is for
//!
//! An iPhone runs the WebGPU backend to completion and produces a proof snarkjs rejects,
//! deterministically, while the public signals match. The failure is therefore somewhere
//! between the witness and the five MSM outputs, and a wrong 256-bit number carries no
//! information about which stage wrote it. Given the same zkey and the same witness, stages 0
//! to 9 are a pure function: two correct machines must agree on every intermediate value.
//! Pin the blinders and stage 11 becomes pure too, so the whole proof is comparable and a
//! diff between a laptop's trace and a phone's names the first stage that disagrees.
//!
//! # Two things would make a naive version of this useless
//!
//! **Points have no canonical form.** The MSMs accumulate in projective coordinates, where
//! one curve point has many representations depending on the order the additions happened in,
//! and the scatter that feeds them is built with atomics, so that order is not even stable
//! between two runs on the same device. Every point here is normalised to affine before it is
//! written, which is the only representation two machines can be held to.
//!
//! **A single digest of `H` says "different" and stops.** The coefficients are digested in
//! [`H_CHUNKS`] equal pieces instead, so a divergence is localised to one chunk of the domain
//! without the trace carrying a megabyte of field elements. The chunk index is a real lead:
//! stage 4 is elementwise, so a wrong chunk is a wrong range of dispatches.
//!
//! # The digest
//!
//! FNV-1a over the canonical little-endian bytes. Not a cryptographic hash and it does not
//! need to be: the two sides of this comparison are two runs of our own code, not an
//! adversary, and the alternative was a dependency this workspace does not otherwise have.

use crate::{MsmOutputsOf, ProofOf};
use snarkrs_field::*;

/// Stage 10's `r`, pinned. An arbitrary constant, and arbitrary is the point: a value with
/// structure (0, 1, a power of two) would let a bug that drops a whole term still produce
/// matching traces.
pub const TRACE_R: u64 = 0x5772_6f6e_6720_5231;
/// Stage 10's `s`, pinned. See [`TRACE_R`].
pub const TRACE_S: u64 = 0x5772_6f6e_6720_5332;

/// How many pieces the `H` coefficients are digested in. 64 puts a 2^18 domain into 4,096
/// coefficients per chunk, which is narrow enough to point at a range of stage 4 dispatches
/// and short enough that the trace stays a page of text.
pub const H_CHUNKS: usize = 64;

/// The fixed blinders. See the module docs for why this is not an argument someone can reach
/// for by accident.
pub fn blinders() -> (Fr, Fr) {
    blinders_of()
}

/// [`blinders`] in any scalar field. Both constants are below every modulus, so the
/// integers are the same on every curve.
pub fn blinders_of<F: PrimeField>() -> (F, F) {
    (F::from(TRACE_R), F::from(TRACE_S))
}

/// FNV-1a 64 over the canonical little-endian bytes of a run of field elements.
///
/// `into_bigint` rather than the in-memory representation, because the CPU backend keeps `Fr`
/// in Montgomery form and a GPU backend that read its buffer back in standard form would
/// disagree with it over values that are equal.
fn digest_fr<F: PrimeField>(xs: &[F]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for x in xs {
        for b in x.into_bigint().to_bytes_le() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// One named intermediate value, rendered.
struct Row {
    name: &'static str,
    value: String,
}

/// The comparable state of one proof, from the witness to the assembled proof.
///
/// Held as rendered strings rather than as points and field elements, because the only thing
/// anybody does with it is diff it against another one. Building it is where the
/// normalisation and the digesting happen, so a `Trace` cannot be constructed carrying a
/// projective coordinate that would compare unequal to an equal point.
pub struct Trace {
    backend: &'static str,
    shape: Vec<Row>,
    rows: Vec<Row>,
    h_chunks: Option<Vec<u64>>,
}

impl Trace {
    /// `h` is the stage 0-4 output, if the backend can hand it over. A GPU backend leaves it
    /// in device memory and reading it down is a deliberate extra round trip, so this takes
    /// an `Option` rather than forcing every caller to pay for it: without it the trace still
    /// carries `h_g1`, which is a digest of the same data through the MSM.
    #[allow(clippy::too_many_arguments)]
    pub fn build<C: Curve>(
        backend: &'static str,
        n_vars: usize,
        n_public: usize,
        domain_size: usize,
        witness: &[C::ScalarField],
        h: Option<&[C::ScalarField]>,
        m: &MsmOutputsOf<C>,
        proof: &ProofOf<C>,
    ) -> Self {
        // `.min` alone still panics on an empty witness: the range becomes `1..0`, and a
        // slice range whose start runs past its end is not empty, it is out of bounds.
        let end = (n_public + 1).min(witness.len());
        let public = witness.get(1..end).unwrap_or(&[]);
        let (r, s) = blinders_of::<C::ScalarField>();

        let shape = vec![
            Row {
                name: "backend",
                value: backend.to_string(),
            },
            Row {
                name: "n_vars",
                value: n_vars.to_string(),
            },
            Row {
                name: "n_public",
                value: n_public.to_string(),
            },
            Row {
                name: "domain_size",
                value: domain_size.to_string(),
            },
            Row {
                name: "witness_len",
                value: witness.len().to_string(),
            },
            Row {
                name: "public_digest",
                value: hex64(digest_fr(public)),
            },
            Row {
                name: "r",
                value: crate::json::dec(r),
            },
            Row {
                name: "s",
                value: crate::json::dec(s),
            },
        ];

        let rows = vec![
            Row {
                name: "h_len",
                value: h.map_or_else(|| "-".into(), |v| v.len().to_string()),
            },
            Row {
                name: "h_digest",
                value: h.map_or_else(|| "-".into(), |v| hex64(digest_fr(v))),
            },
            Row {
                name: "msm_a_g1",
                value: g1::<C>(m.a_g1),
            },
            Row {
                name: "msm_b_g2",
                value: g2::<C>(m.b_g2),
            },
            Row {
                name: "msm_b_g1",
                value: g1::<C>(m.b_g1),
            },
            Row {
                name: "msm_l_g1",
                value: g1::<C>(m.l_g1),
            },
            Row {
                name: "msm_h_g1",
                value: g1::<C>(m.h_g1),
            },
            Row {
                name: "proof_a",
                value: affine1::<C>(&proof.a),
            },
            Row {
                name: "proof_b",
                value: affine2::<C>(&proof.b),
            },
            Row {
                name: "proof_c",
                value: affine1::<C>(&proof.c),
            },
        ];

        Trace {
            backend,
            shape,
            rows,
            h_chunks: h.map(chunk_digests),
        }
    }

    /// The rows that must match between two correct machines, in stage order. The first one
    /// that differs is the lead.
    pub fn rows(&self) -> impl Iterator<Item = (&'static str, &str)> {
        self.rows.iter().map(|r| (r.name, r.value.as_str()))
    }

    pub fn backend(&self) -> &'static str {
        self.backend
    }

    /// Plain text, one `name value` per line, which is what `diff` wants. The shape block
    /// comes first and is separated by a blank line: a mismatch there means the two runs were
    /// not given the same problem and nothing below it means anything.
    pub fn to_text(&self) -> String {
        let mut out = String::new();
        for r in &self.shape {
            out.push_str(&format!("{:<16} {}\n", r.name, r.value));
        }
        out.push('\n');
        for r in &self.rows {
            out.push_str(&format!("{:<16} {}\n", r.name, r.value));
        }
        if let Some(chunks) = &self.h_chunks {
            out.push('\n');
            for (i, d) in chunks.iter().enumerate() {
                out.push_str(&format!("h_chunk[{i:02}]      {}\n", hex64(*d)));
            }
        }
        out
    }

    /// The same thing as JSON, for the browser, which posts it rather than printing it.
    /// Hand-written in the order above for the reason in [`crate::json`]: a sorted map makes
    /// the diff unreadable.
    pub fn to_json(&self) -> String {
        let member = |r: &Row| format!("\"{}\":{}", r.name, quote(&r.value));
        let shape: Vec<String> = self.shape.iter().map(member).collect();
        let rows: Vec<String> = self.rows.iter().map(member).collect();
        let chunks = match &self.h_chunks {
            Some(c) => {
                let items: Vec<String> = c.iter().map(|d| format!("\"{}\"", hex64(*d))).collect();
                format!("[{}]", items.join(","))
            }
            None => "null".into(),
        };
        format!(
            "{{\"shape\":{{{}}},\"rows\":{{{}}},\"h_chunks\":{}}}",
            shape.join(","),
            rows.join(","),
            chunks
        )
    }
}

/// Where two traces disagree, as `(name, left, right)`. Empty means the two runs computed the
/// same proof. Shape rows come first and are named `shape.<name>`: a hit there means the runs
/// were not given the same problem. Rows follow, then the H chunks as `h_chunk[NN]`, or one
/// `h_chunks` entry when only one side carries them or they are cut differently.
pub fn diff(a: &Trace, b: &Trace) -> Vec<(String, String, String)> {
    let mut out = Vec::new();
    for (x, y) in a.shape.iter().zip(&b.shape) {
        if x.value != y.value {
            out.push((
                format!("shape.{}", x.name),
                x.value.clone(),
                y.value.clone(),
            ));
        }
    }
    for ((name, x), (_, y)) in a.rows().zip(b.rows()) {
        if x != y {
            out.push((name.to_string(), x.to_string(), y.to_string()));
        }
    }
    match (&a.h_chunks, &b.h_chunks) {
        (Some(x), Some(y)) if x.len() == y.len() => {
            for (i, (dx, dy)) in x.iter().zip(y).enumerate() {
                if dx != dy {
                    out.push((format!("h_chunk[{i:02}]"), hex64(*dx), hex64(*dy)));
                }
            }
        }
        (None, None) => {}
        (x, y) => {
            let count =
                |c: &Option<Vec<u64>>| c.as_ref().map_or("-".into(), |c| c.len().to_string());
            out.push(("h_chunks".to_string(), count(x), count(y)));
        }
    }
    out
}

fn chunk_digests<F: PrimeField>(h: &[F]) -> Vec<u64> {
    if h.is_empty() {
        return Vec::new();
    }
    let per = h.len().div_ceil(H_CHUNKS);
    h.chunks(per).map(digest_fr).collect()
}

fn hex64(x: u64) -> String {
    format!("{x:016x}")
}

/// JSON string escaping is not needed: every value here is decimal digits, hex, or one of a
/// handful of fixed words. Asserting that rather than pulling in an escaper keeps the writer
/// as simple as the one in [`crate::json`].
fn quote(v: &str) -> String {
    debug_assert!(
        v.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b" ,.-_\"".contains(&b)),
        "trace value {v:?} needs escaping"
    );
    format!("\"{}\"", v.replace('"', "'"))
}

fn g1<C: Curve>(p: C::G1) -> String {
    affine1::<C>(&p.into_affine())
}

fn g2<C: Curve>(p: C::G2) -> String {
    affine2::<C>(&p.into_affine())
}

fn affine1<C: Curve>(p: &C::G1Affine) -> String {
    match p.xy() {
        Some((x, y)) => format!("{} {}", crate::json::dec(x), crate::json::dec(y)),
        None => "infinity".into(),
    }
}

fn affine2<C: Curve>(p: &C::G2Affine) -> String {
    match p.xy() {
        Some((x, y)) => format!(
            "{} {} {} {}",
            crate::json::dec(x.c0),
            crate::json::dec(x.c1),
            crate::json::dec(y.c0),
            crate::json::dec(y.c1)
        ),
        None => "infinity".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(name: &'static str, value: &str) -> Row {
        Row {
            name,
            value: value.into(),
        }
    }

    fn trace(n_vars: &str, h_chunks: Vec<u64>) -> Trace {
        Trace {
            backend: "test",
            shape: vec![row("n_vars", n_vars)],
            rows: vec![row("h_len", "8")],
            h_chunks: Some(h_chunks),
        }
    }

    #[test]
    fn identical_traces_do_not_differ() {
        assert!(diff(&trace("4", vec![1, 2]), &trace("4", vec![1, 2])).is_empty());
    }

    #[test]
    fn a_shape_only_difference_is_reported() {
        let d = diff(&trace("4", vec![1, 2]), &trace("5", vec![1, 2]));
        assert_eq!(
            d,
            vec![("shape.n_vars".to_string(), "4".to_string(), "5".to_string())]
        );
    }

    #[test]
    fn an_h_chunk_only_difference_names_the_chunk() {
        let d = diff(&trace("4", vec![1, 2]), &trace("4", vec![1, 3]));
        assert_eq!(d, vec![("h_chunk[01]".to_string(), hex64(2), hex64(3))]);
    }

    /// Two witnesses that differ only in a private wire give the same shape block: nothing in
    /// it digests the private part, which would confirm a guess of it for the cost of a hash.
    #[test]
    fn the_shape_block_carries_no_private_witness_digest() {
        use ark_ec::{AffineRepr, CurveGroup};
        let m = MsmOutputsOf::<Bn254> {
            a_g1: G1Affine::generator().into_group(),
            b_g2: G2Affine::generator().into_group(),
            b_g1: G1Affine::generator().into_group(),
            l_g1: G1Affine::generator().into_group(),
            h_g1: G1Affine::generator().into_group(),
        };
        let proof = ProofOf::<Bn254> {
            a: m.a_g1.into_affine(),
            b: m.b_g2.into_affine(),
            c: m.l_g1.into_affine(),
        };
        let shape = |private: u64| {
            let w = [Fr::from(1u64), Fr::from(7u64), Fr::from(private)];
            Trace::build::<Bn254>("test", 3, 1, 4, &w, None, &m, &proof).shape
        };
        let (a, b) = (shape(11), shape(12));
        assert!(a.iter().all(|r| r.name != "witness_digest"));
        assert!(a.iter().zip(&b).all(|(x, y)| x.value == y.value));
    }
}
