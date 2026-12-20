//! The browser entry point for BLS12-381: `bls_*` exports beside [`crate::wasm`]'s BN254 ones,
//! behind the `wasm-bls12-381` feature (`crates/web`'s `bls12-381`) so the BN254 package (`crates/web` without
//! `bls12-381`) carries none of it.
//!
//! Same shape as the BN254 worker API, with its own state: one device, one prover, one key
//! and witness at a time, one proof at a time. The page picks the curve before loading
//! anything with [`zkey_curve`] (the `n8q, q` at the head of zkey section 2, which is what
//! snarkjs' `getCurveFromQ` reads), then calls `bls_create_prover`, `bls_alloc` +
//! `bls_zkey_take` / `bls_wtns_take`, `bls_prepare` and `bls_prove`. `bls_selftest` runs the
//! emitted field and point code against the CPU oracle on the live device, and
//! `bls_prove_trace` (feature `debug-trace` only) returns the deterministic trace, which a laptop and a phone must agree
//! on byte for byte. `bls_verify` checks a proof in snarkjs' shapes and `bls_unload` drops
//! a circuit between circuits.
//!
//! Constant work (`snarkrs groth16 prove --constant-work`) is a property of the prepared
//! circuit here, not of one proof as on BN254: its stage 0 tables and MSM plans are built
//! from the key alone at `bls_prepare(true)`, by a second prover made the first time it is
//! asked for. `bls_prove` takes the same flag and refuses a circuit prepared in the other
//! mode rather than proving in a mode the page did not ask for.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

use wasm_bindgen::prelude::*;
use web_time::Instant;

use snarkrs_field::bls12_381::{Bls12_381, Fr};
use snarkrs_formats::wtns::WitnessOf;
use snarkrs_formats::ProvingKeyOf;
use snarkrs_groth16::{json, ProveError, StageTimings};

use crate::bls12_381::{selftest, BlsWgpuCircuit, BlsWgpuProver};
use crate::device::{LimitsProfile, WgpuBackend};
use crate::msm::Work;

struct State {
    device: Arc<WgpuBackend>,
    prover: Rc<BlsWgpuProver>,
    /// The constant-work prover, made by the first `bls_prepare(true)`.
    constant: Option<Rc<BlsWgpuProver>>,
    crypto: web_sys::Crypto,
    pk: Option<ProvingKeyOf<Bls12_381>>,
    circuit: Option<Rc<BlsWgpuCircuit>>,
    witness: Option<SharedWitness>,
    busy: bool,
}

thread_local! {
    static STATE: RefCell<Option<State>> = const { RefCell::new(None) };
    static ALLOCS: RefCell<Vec<(usize, usize)>> = const { RefCell::new(Vec::new()) };
}

fn js(e: impl std::fmt::Display) -> JsError {
    JsError::new(&e.to_string())
}

fn with_state<T>(f: impl FnOnce(&mut State) -> Result<T, JsError>) -> Result<T, JsError> {
    STATE.with(|s| match s.borrow_mut().as_mut() {
        Some(state) => f(state),
        None => Err(JsError::new(
            "bls_create_prover() has not run, or it failed; there is no device",
        )),
    })
}

/// The curve a zkey is on, from its first bytes (a few KiB is enough): `"bn128"`,
/// `"bls12381"`, or an error naming what was found.
#[wasm_bindgen]
pub fn zkey_curve(head: &[u8]) -> Result<String, JsError> {
    let u32_at = |o: usize| -> Option<u32> {
        head.get(o..o + 4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
    };
    if head.get(0..4) != Some(b"zkey") {
        return Err(JsError::new("not a zkey: the magic is not \"zkey\""));
    }
    let sections = u32_at(8).ok_or_else(|| JsError::new("zkey header is truncated"))?;
    let mut at = 12usize;
    for _ in 0..sections {
        let ty = u32_at(at).ok_or_else(|| JsError::new("section 2 is past the bytes given"))?;
        let size = head
            .get(at + 4..at + 12)
            .map(|b| u64::from_le_bytes(b.try_into().unwrap()))
            .ok_or_else(|| JsError::new("section 2 is past the bytes given"))?;
        at += 12;
        if ty == 2 {
            let n8q = u32_at(at).ok_or_else(|| JsError::new("section 2 is truncated"))? as usize;
            let q = head
                .get(at + 4..at + 4 + n8q)
                .ok_or_else(|| JsError::new("section 2's q is past the bytes given"))?;
            return snarkrs_field::CurveId::from_q_le(q)
                .map(|c| c.snarkjs_name().to_string())
                .ok_or_else(|| JsError::new("section 2's q is no curve snarkrs has"));
        }
        at = at.saturating_add(size as usize);
    }
    Err(JsError::new("no section 2 in the zkey"))
}

fn alloc(len: usize) -> *mut u8 {
    let mut v: Vec<u8> = Vec::new();
    if v.try_reserve_exact(len).is_err() {
        return std::ptr::null_mut();
    }
    v.resize(len, 0);
    let ptr = Box::into_raw(v.into_boxed_slice()) as *mut u8;
    ALLOCS.with(|a| a.borrow_mut().push((ptr as usize, len)));
    ptr
}

fn take(ptr: *mut u8, len: usize) -> Result<Vec<u8>, JsError> {
    let found = ALLOCS.with(|a| {
        let mut a = a.borrow_mut();
        match a.iter().position(|&(p, l)| p == ptr as usize && l == len) {
            Some(i) => {
                a.swap_remove(i);
                true
            }
            None => false,
        }
    });
    if !found {
        return Err(JsError::new(
            "that pointer and length are not a live allocation from bls_alloc",
        ));
    }
    // SAFETY: exactly what `alloc` returned, removed from the table so it cannot be taken
    // twice.
    let b = unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, len)) };
    Ok(b.into_vec())
}

/// `len` zeroed bytes for the page to stream a zkey or witness into; 0 when they could not
/// be reserved.
#[wasm_bindgen]
pub fn bls_alloc(len: usize) -> *mut u8 {
    alloc(len)
}

#[wasm_bindgen]
pub fn bls_free(ptr: *mut u8, len: usize) -> Result<(), JsError> {
    take(ptr, len).map(drop)
}

/// Opens the device (`profile` as [`crate::wasm::create_prover`] takes it, default
/// `"auto"`) and compiles the G1 point module; G2's and the integer module compile at
/// [`bls_prepare`]. On iOS it also cuts MSM submissions at `msm::SUBMIT_MADDS_IOS`.
#[wasm_bindgen]
pub async fn bls_create_prover(profile: Option<String>) -> Result<(), JsError> {
    let profile = LimitsProfile::parse(profile.as_deref().unwrap_or("auto")).map_err(js)?;
    let global = js_sys::global();
    let crypto: web_sys::Crypto = js_sys::Reflect::get(&global, &JsValue::from_str("crypto"))
        .map_err(|_| JsError::new("this context has no `crypto`"))?
        .dyn_into()
        .map_err(|_| JsError::new("`crypto` is not a Crypto object"))?;
    if is_ios(&global) {
        crate::bls12_381::backend::browser_profile::SUBMIT
            .with(|b| b.set(crate::bls12_381::msm::SUBMIT_MADDS_IOS));
    }
    let device = Arc::new(WgpuBackend::with_profile(profile).await.map_err(js)?);
    let prover = device
        .scoped("the BLS12-381 point module", || {
            BlsWgpuProver::with_device(device.clone())
        })
        .await
        .map_err(js)?;
    STATE.with(|s| {
        *s.borrow_mut() = Some(State {
            device,
            prover: Rc::new(prover),
            constant: None,
            crypto,
            pk: None,
            circuit: None,
            witness: None,
            busy: false,
        })
    });
    Ok(())
}

/// Whether the page runs on iOS, by its user agent. An iPad asking for the desktop site reads
/// as a Mac and keeps the Mac's cut.
fn is_ios(global: &JsValue) -> bool {
    js_sys::Reflect::get(global, &JsValue::from_str("navigator"))
        .and_then(|n| js_sys::Reflect::get(&n, &JsValue::from_str("userAgent")))
        .ok()
        .and_then(|ua| ua.as_string())
        .is_some_and(|ua| ["iPhone", "iPad", "iPod"].iter().any(|d| ua.contains(d)))
}

/// Parses the zkey the page streamed into [`bls_alloc`]'s bytes, fully checked.
#[wasm_bindgen]
pub fn bls_zkey_take(ptr: *mut u8, len: usize) -> Result<(), JsError> {
    let pk = ProvingKeyOf::<Bls12_381>::from_bytes(take(ptr, len)?).map_err(js)?;
    with_state(|s| {
        s.pk = Some(pk);
        s.circuit = None;
        Ok(())
    })
}

#[wasm_bindgen]
pub fn bls_wtns_take(ptr: *mut u8, len: usize) -> Result<(), JsError> {
    let w = WitnessOf::<Bls12_381>::from_bytes(take(ptr, len)?).map_err(js)?;
    with_state(|s| {
        s.witness = Some(Rc::new(zeroize::Zeroizing::new(w.0)));
        Ok(())
    })
}

/// Uploads the key taken by [`bls_zkey_take`], for constant-work proofs when
/// `constant_work` is true (absent or false is the variable path). JSON: `prepare_ms`,
/// `device_bytes`, `g2_on_device`, `constant_work`.
#[wasm_bindgen]
pub async fn bls_prepare(constant_work: Option<bool>) -> Result<String, JsError> {
    let work = work_of(constant_work);
    let (device, variable, constant) =
        with_state(|s| Ok((s.device.clone(), s.prover.clone(), s.constant.clone())))?;
    let prover = match (work, constant) {
        (Work::Variable, _) => variable,
        (Work::Constant, Some(constant)) => constant,
        (Work::Constant, None) => {
            let constant = Rc::new(
                device
                    .scoped("the BLS12-381 constant-work point module", || {
                        BlsWgpuProver::with_device_and_work(device.clone(), Work::Constant)
                    })
                    .await
                    .map_err(js)?,
            );
            with_state(|s| {
                s.constant = Some(constant.clone());
                Ok(())
            })?;
            constant
        }
    };
    let pk = with_state(|s| {
        s.pk.take()
            .ok_or_else(|| JsError::new("no zkey: call bls_zkey_take first"))
    })?;
    let circuit = device
        .scoped("preparing the BLS12-381 circuit", || {
            prover.prepare_circuit(pk)
        })
        .await
        .map_err(js)?;
    let out = format!(
        "{{\"prepare_ms\":{:.1},\"device_bytes\":{},\"g2_on_device\":{},\"constant_work\":{}}}",
        circuit.prepare_us() as f64 / 1e3,
        circuit.device_bytes(),
        circuit.g2_on_device(),
        circuit.work() == Work::Constant
    );
    with_state(|s| {
        s.circuit = Some(Rc::new(circuit));
        Ok(())
    })?;
    Ok(out)
}

/// Drops the key, the witness and the device buffers, between circuits, as
/// [`crate::wasm::unload`] does for BN254. The device and the compiled modules stay.
#[wasm_bindgen]
pub fn bls_unload() -> Result<(), JsError> {
    with_state(|s| {
        if s.busy {
            return Err(JsError::new("a BLS12-381 proof is running"));
        }
        s.pk = None;
        s.circuit = None;
        s.witness = None;
        Ok(())
    })
}

/// Our verifier over a BLS12-381 proof in snarkjs' shapes (the page checks snarkjs' proof
/// with it), as [`crate::wasm::verify`]: `false` only for a failed pairing, malformed or
/// mismatched input throws.
#[wasm_bindgen]
pub fn bls_verify(vkey_json: &str, public_json: &str, proof_json: &str) -> Result<bool, JsError> {
    let vk = snarkrs_formats::VerifyingKeyOf::<Bls12_381>::from_json_str(vkey_json).map_err(js)?;
    let public = json::public_from_str_of::<Fr>(public_json).map_err(js)?;
    let proof = json::proof_from_str_of::<Bls12_381>(proof_json).map_err(js)?;
    match snarkrs_groth16::verify::verify(&vk, &public, &proof) {
        Ok(()) => Ok(true),
        Err(snarkrs_groth16::verify::VerifyError::PairingFailed) => Ok(false),
        Err(e) => Err(js(e)),
    }
}

/// The circuit and witness for one proof, with the worker marked busy until [`Busy`] drops.
struct Busy;

impl Drop for Busy {
    fn drop(&mut self) {
        STATE.with(|s| {
            if let Some(s) = s.borrow_mut().as_mut() {
                s.busy = false;
            }
        });
    }
}

type SharedWitness = Rc<zeroize::Zeroizing<Vec<Fr>>>;

fn claim() -> Result<(Rc<BlsWgpuCircuit>, SharedWitness, Busy), JsError> {
    with_state(|s| {
        if s.busy {
            return Err(JsError::new("a BLS12-381 proof is already running"));
        }
        let c = s
            .circuit
            .clone()
            .ok_or_else(|| JsError::new("no circuit: call bls_prepare first"))?;
        let w = s
            .witness
            .clone()
            .ok_or_else(|| JsError::new("no witness: call bls_wtns_take first"))?;
        s.busy = true;
        Ok((c, w, Busy))
    })
}

async fn msms(
    c: &BlsWgpuCircuit,
    w: &[Fr],
    merged: bool,
    t: &mut StageTimings,
) -> Result<
    (
        snarkrs_groth16::HPolyOf<Bls12_381>,
        snarkrs_groth16::MsmOutputsOf<Bls12_381>,
    ),
    ProveError,
> {
    let h = c.compute_h_async(w, t).await?;
    let m = c.msms_async(w, &h, merged, t).await?;
    Ok((h, m))
}

/// The page's flag as a [`Work`]. Absent means variable, which is the native default too.
fn work_of(constant_work: Option<bool>) -> Work {
    if constant_work.unwrap_or(false) {
        Work::Constant
    } else {
        Work::Variable
    }
}

fn mode(work: Work) -> &'static str {
    match work {
        Work::Variable => "variable",
        Work::Constant => "constant",
    }
}

/// One proof, blinded from `crypto.getRandomValues` and checked here before it is returned.
/// `constant_work` must be the mode [`bls_prepare`] was given. JSON: `proof`, `public`
/// (snarkjs' shapes), `total_ms`, the stage timings and `constant_work`.
#[wasm_bindgen]
pub async fn bls_prove(constant_work: Option<bool>) -> Result<String, JsError> {
    let (c, w, _busy) = claim()?;
    let work = work_of(constant_work);
    if c.work() != work {
        return Err(JsError::new(&format!(
            "the circuit was prepared for {} work and this proof asks for {} work; \
             call bls_prepare with the same mode",
            mode(c.work()),
            mode(work)
        )));
    }
    let t0 = Instant::now();
    let mut t = StageTimings::default();
    let (_, m) = msms(&c, &w, true, &mut t).await.map_err(js)?;
    let mut rng = BrowserRng {
        crypto: with_state(|s| Ok(s.crypto.clone()))?,
    };
    let pk = c.pk();
    let proof = snarkrs_groth16::prove::assemble(pk, &m, &mut rng, &mut t).map_err(js)?;
    let public = &w[1..=pk.n_public];
    let checked = Instant::now();
    snarkrs_groth16::verify::verify(&pk.vk, public, &proof)
        .map_err(|e| js(ProveError::SelfVerify(e)))?;
    t.verify_us += checked.elapsed().as_micros() as u64;
    Ok(format!(
        "{{\"proof\":{},\"public\":{},\"total_ms\":{:.1},\"ntt_ms\":{:.1},\"msm_ms\":{:.1},\"verify_ms\":{:.1},\"constant_work\":{}}}",
        json::proof_to_string(&proof),
        json::public_to_string(public),
        t0.elapsed().as_secs_f64() * 1e3,
        t.ntt_us as f64 / 1e3,
        t.msm_us as f64 / 1e3,
        t.verify_us as f64 / 1e3,
        work == Work::Constant
    ))
}

/// The deterministic trace (H, the five MSMs separately, the proof at the trace's blinders)
/// as text: the laptop and the phone must agree on it byte for byte.
///
/// Behind the `debug-trace` feature, off in the shipped package: see `crate::wasm::prove_trace`.
#[cfg(feature = "debug-trace")]
#[wasm_bindgen]
pub async fn bls_prove_trace() -> Result<String, JsError> {
    let (c, w, _busy) = claim()?;
    let mut t = StageTimings::default();
    let (h, m) = msms(&c, &w, false, &mut t).await.map_err(js)?;
    let pk = c.pk();
    let proof = snarkrs_groth16::prove::assemble_trace(pk, &m, &mut t);
    let host_h = c.h_to_host_async(&h).await;
    Ok(snarkrs_groth16::trace::Trace::build(
        crate::bls12_381::NAME,
        pk.n_vars,
        pk.n_public,
        pk.domain_size,
        &w,
        host_h.as_deref(),
        &m,
        &proof,
    )
    .to_text())
}

/// The emitted field and point code against the CPU oracle on this device, `random`
/// random elements per probe beside the edge cases (default 256). JSON from
/// [`selftest::Report::to_json`].
#[wasm_bindgen]
pub async fn bls_selftest(random: Option<u32>) -> Result<String, JsError> {
    let device = with_state(|s| Ok(s.device.clone()))?;
    let o = crate::bls12_381::gen::options();
    let r = selftest::run(&device, &o, random.unwrap_or(256) as usize)
        .await
        .map_err(js)?;
    Ok(r.to_json())
}

/// The browser's `G16_BLS_PROFILE=1`: while on, every submission of a proof adds a line
/// (what it ran, its wall time) for [`bls_take_profile`].
#[wasm_bindgen]
pub fn bls_set_profile(on: bool) {
    crate::bls12_381::backend::browser_profile::ON.with(|o| o.set(on));
}

/// The browser's `G16_BLS_PROFILE=2`: while on (with [`bls_set_profile`]), every dispatch of
/// an MSM submission is submitted and waited for on its own and a line gives each kind's
/// wall time. For splitting a submission's time, not for timing a proof.
#[wasm_bindgen]
pub fn bls_set_profile_steps(on: bool) {
    crate::bls12_381::backend::browser_profile::STEPS.with(|o| o.set(on));
}

/// The browser's `G16_BLS_SUBMIT`: the work one MSM submission may hold, in millions of
/// mixed G1 additions (default `msm::SUBMIT_MADDS`, `msm::SUBMIT_MADDS_IOS` on iOS), 0 for
/// one submission a piece. For
/// measuring what the cut costs and for tuning it on another GPU; a submission Chrome
/// kills loses the device.
#[wasm_bindgen]
pub fn bls_set_submit(millions: f64) {
    crate::bls12_381::backend::browser_profile::SUBMIT.with(|b| b.set(millions.max(0.0) * 1e6));
}

/// The profile lines since the last call, one per line.
#[wasm_bindgen]
pub fn bls_take_profile() -> String {
    crate::bls12_381::backend::browser_profile::LINES
        .with(|l| std::mem::take(&mut *l.borrow_mut()))
        .join("\n")
}

/// `crypto.getRandomValues` as an `ark_std` RNG, as [`crate::wasm`] has it.
struct BrowserRng {
    crypto: web_sys::Crypto,
}

impl BrowserRng {
    fn fill(&self, dest: &mut [u8]) -> Result<(), JsValue> {
        for chunk in dest.chunks_mut(65_536) {
            self.crypto.get_random_values_with_u8_array(chunk)?;
        }
        Ok(())
    }
}

impl ark_std::rand::RngCore for BrowserRng {
    fn next_u32(&mut self) -> u32 {
        let mut b = [0u8; 4];
        self.fill_bytes(&mut b);
        u32::from_le_bytes(b)
    }

    fn next_u64(&mut self) -> u64 {
        let mut b = [0u8; 8];
        self.fill_bytes(&mut b);
        u64::from_le_bytes(b)
    }

    fn fill_bytes(&mut self, dest: &mut [u8]) {
        self.fill(dest)
            .expect("crypto.getRandomValues failed; refusing to blind with anything else");
    }

    fn try_fill_bytes(&mut self, dest: &mut [u8]) -> Result<(), ark_std::rand::Error> {
        self.fill(dest).map_err(|_| {
            ark_std::rand::Error::from(
                core::num::NonZeroU32::new(ark_std::rand::Error::CUSTOM_START)
                    .expect("CUSTOM_START is nonzero"),
            )
        })
    }
}

impl ark_std::rand::CryptoRng for BrowserRng {}
