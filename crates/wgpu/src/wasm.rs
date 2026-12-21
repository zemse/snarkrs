//! The browser entry point: this prover, as an ES module, driven from a dedicated Web Worker.
//!
//! Everything here is boundary work. The proof
//! itself is [`crate::backend::WgpuCircuit`], which compiles for both targets; what this
//! module adds is the four things a browser needs and a `cargo test` never exercises: a way
//! to get a 94 MB zkey into linear memory without peaking at twice its size, a CSPRNG that is
//! the browser's and not a stub, an async `prove` that yields to the event loop instead of
//! blocking the only thread there is, and a proof encoded exactly the way
//! `snarkjs.groth16.verify` reads it.
//!
//! # Free functions over one worker-local state, not an exported object
//!
//! Design §6 lists this surface as free functions and that is what it is. The reason is not
//! style: `#[wasm_bindgen]` async methods that borrow `&self` across an `.await` are a
//! standing source of trouble, and the object would be a singleton anyway. Design §6 puts the
//! whole prover in **one dedicated Web Worker** because `wgpu`'s
//! `fragile-send-sync-non-atomic-wasm` is what makes `wgpu::Device` satisfy
//! `Backend: Send + Sync` and it is sound only without `+atomics`, which rules out
//! wasm-bindgen-rayon. One worker, one device, one state.
//!
//! [`prove`] refuses to run twice at once rather than serialising on
//! [`crate::device::WgpuBackend::exclusive`]. That guard is a `std::sync::Mutex`, and held
//! across an `.await` on a browser's single thread a second caller would not queue behind the
//! first, it would deadlock the worker with no error anywhere.
//!
//! # The zkey path, and why it is not a `&[u8]` parameter
//!
//! `wasm-bindgen`'s `passArray8ToWasm0` copies the whole array into linear memory, so
//! `prove(zkey: &[u8])` peaks at the JS copy plus the wasm copy: 189 MB for the 94.4 MB
//! `js_16x16_d32` key, before anything is parsed. Instead [`zkey_alloc`] returns a pointer
//! into wasm memory and the page streams `fetch` chunks straight into it, then [`zkey_take`]
//! reconstitutes the `Vec` and parses it. One allocation, no JS-side copy.
//!
//! The rule the page must follow, and the reason `worker.js` re-derives its view on every
//! chunk: **any** wasm allocation can grow the memory, and growing detaches the old
//! `ArrayBuffer`. Writes through a detached view are not an error in JavaScript, they are
//! silently discarded, and the failure surfaces as a zkey that fails to parse somewhere in
//! the middle. [`wasm_memory_bytes`] is exported so the page can show that the peak is one
//! copy and not two.
//!
//! # Randomness
//!
//! `crypto.getRandomValues`, resolved from the global scope at [`create_prover`] so that a
//! context without it fails at start-up rather than at the first proof. This is the blinder
//! sampling of stage 10, `snarkrs_groth16::prove`'s bound is `CryptoRng` for that reason, and there
//! is deliberately no fallback: a "temporary" stub here silently removes the zero-knowledge
//! property while every test still passes.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

use snarkrs_field::Fr;
use snarkrs_formats::{wtns::Witness, ProvingKey, VerifyingKey};
use snarkrs_groth16::cpu::CpuCircuit;
use snarkrs_groth16::verify::{verify as verify_proof, verify_cached};
use snarkrs_groth16::{json, prove::prove as cpu_prove_all};
use snarkrs_groth16::{PreparedCircuit, Proof, ProveError, StageTimings};
use wasm_bindgen::prelude::*;
use web_time::Instant;

use crate::backend::WgpuCircuit;
use crate::batch::MsmBatch;
use crate::device::{LimitsProfile, WgpuBackend};
use crate::msm::Work;
use crate::selftest::json_string;

/// Everything one worker holds. There is exactly one, in a `thread_local`, because there is
/// exactly one device and wasm32 without `+atomics` has exactly one thread.
struct State {
    device: Arc<WgpuBackend>,
    msm: Arc<MsmBatch>,
    /// Resolved once at start-up. See the module docs on why there is no fallback.
    crypto: web_sys::Crypto,
    /// Parsed but not yet uploaded. Taken by [`prepare`] or [`cpu_prepare`], which consume it.
    pk: Option<ProvingKey>,
    /// The zkey bytes, kept whole, for the cold loop only. A cold rep re-parses them, so it
    /// has to have them; the warm path never sets this and never pays for it. See
    /// [`zkey_retain`] on why a cold rep costs one extra copy of the key and what that costs.
    zkey_raw: Option<Vec<u8>>,
    /// The witness bytes, same reason. snarkjs re-parses its `.wtns` inside every `prove()`
    /// because the argument is a byte array, so a cold rep of ours that did not would be
    /// comparing against a snarkjs that does.
    /// Zeroed on drop, like `witness`: these bytes are the witness.
    wtns_raw: Option<zeroize::Zeroizing<Vec<u8>>>,
    /// `Rc` so [`prove`] can clone a handle out of the `RefCell` and drop the borrow before
    /// it awaits. Holding a `Ref` across an `.await` is how a re-entrant call panics.
    circuit: Option<Rc<WgpuCircuit>>,
    /// The same prover's `cpu` backend, compiled to wasm and single-threaded. Not a
    /// competitor, a control: it is the only row in the page that isolates what the GPU
    /// contributes, because it shares every line of stage 0 to 11 with the wgpu row and
    /// differs only in where the arithmetic runs.
    cpu: Option<Rc<CpuCircuit>>,
    /// Zeroed when the last handle goes, so an unloaded or replaced witness does not stay in
    /// the tab's heap for whatever allocates there next.
    witness: Option<Rc<zeroize::Zeroizing<Vec<Fr>>>>,
    /// Set for the duration of a proof. See the module docs: the alternative is a deadlock.
    busy: bool,
}

thread_local! {
    static STATE: RefCell<Option<State>> = const { RefCell::new(None) };
    /// Live allocations handed out by [`zkey_alloc`] / [`wtns_alloc`], keyed by pointer.
    ///
    /// The length is kept here rather than trusted from JS. `Vec::from_raw_parts` with a
    /// length that is not the one that was allocated is undefined behaviour, and the caller
    /// supplying it is a JavaScript file.
    static ALLOCS: RefCell<Vec<(usize, usize)>> = const { RefCell::new(Vec::new()) };
}

fn js(e: impl std::fmt::Display) -> JsError {
    JsError::new(&e.to_string())
}

fn with_state<T>(f: impl FnOnce(&mut State) -> Result<T, JsError>) -> Result<T, JsError> {
    STATE.with(|s| match s.borrow_mut().as_mut() {
        Some(state) => f(state),
        None => Err(JsError::new(
            "create_prover() has not run, or it failed; there is no device",
        )),
    })
}

/// Installs the panic hook. Call once, before anything else.
///
/// Without it a Rust panic in a worker is `unreachable executed` with no message and no
/// stack, which during U13 cost more time than any other single thing.
#[wasm_bindgen]
pub fn start() {
    console_error_panic_hook::set_once();
}

/// Bytes of wasm linear memory, right now.
///
/// Exported so the page can show that streaming the zkey peaks at one copy of it and not two.
/// `performance.memory` is the wrong instrument: it reports the JS heap, and the whole point
/// of [`zkey_alloc`] is that the key never lands there.
#[wasm_bindgen]
pub fn wasm_memory_bytes() -> f64 {
    // `memory_size` counts 64 KiB pages. f64 rather than u32 because a 4 GiB wasm32 memory
    // does not fit in a u32 and JS has no u64 anyway.
    (core::arch::wasm32::memory_size(0) as f64) * 65536.0
}

/// This module's `WebAssembly.Memory`, so the page can build a view over linear memory.
///
/// `wasm-pack --target web` keeps the exports object private to its glue, and the returned
/// value of the default `init()` is the only other way to it. Exporting it explicitly means
/// `worker.js` does not depend on that being true of a future wasm-bindgen.
///
/// **Every view built from `.buffer` is invalidated by any wasm allocation**, because growing
/// the memory detaches the old `ArrayBuffer`, and a write through a detached view is silently
/// discarded rather than an error. Re-derive after every chunk. See the module docs.
#[wasm_bindgen]
pub fn wasm_memory() -> JsValue {
    wasm_bindgen::memory()
}

// ---------------------------------------------------------------------------------------
// The streaming byte path.
// ---------------------------------------------------------------------------------------

/// Zeroed bytes for the page to stream into, or a null pointer if they could not be reserved.
///
/// Fallible on purpose. `vec![0u8; len]` on a memory wasm cannot grow calls
/// `handle_alloc_error`, which aborts, and `console_error_panic_hook` covers panics and not
/// the allocation error handler: the worker dies with a bare `RuntimeError: unreachable`, no
/// message and no stack, which is indistinguishable from the device-loss and miscompilation
/// deaths U13 spent its time narrowing down. Running out of memory is a *normal* condition on
/// the target this crate is built for, since the 94.4 MB `js_16x16_d32` key plus 62 MB of
/// resident bases on a phone is the headline case, so it is reported and not fatal.
fn alloc(len: usize) -> *mut u8 {
    // `try_reserve_exact` and not `try_reserve`: the capacity has to be exactly `len` when
    // the box is reconstituted, and the inexact form is allowed to give more. The zeroing
    // pass is about 10 ms on the 94 MB key and buys a `Vec` that is sound to rebuild.
    let mut v: Vec<u8> = Vec::new();
    if v.try_reserve_exact(len).is_err() {
        return std::ptr::null_mut();
    }
    v.resize(len, 0);
    let b = v.into_boxed_slice();
    let ptr = Box::into_raw(b) as *mut u8;
    ALLOCS.with(|a| a.borrow_mut().push((ptr as usize, len)));
    ptr
}

/// Reclaims an allocation, checking it against the ones actually handed out.
///
/// # The invariant, and why it is checked rather than trusted
///
/// `ptr` must be one [`alloc`] returned and not yet taken. That is checked against `ALLOCS`
/// rather than trusted, because the caller is a JavaScript file and the alternative is
/// `Vec::from_raw_parts` on an arbitrary number.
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
            "that pointer and length are not a live allocation from zkey_alloc or wtns_alloc",
        ));
    }
    // SAFETY: checked above to be exactly what `alloc` returned, and removed from the table
    // so it cannot be taken twice.
    let b = unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, len)) };
    Ok(b.into_vec())
}

/// Reserves `len` bytes of wasm memory for a zkey and returns a pointer into it.
///
/// The page writes the `fetch` stream into `new Uint8Array(memory.buffer, ptr, len)` and must
/// re-derive that view after every chunk. See the module docs.
///
/// **Returns 0 when the bytes could not be reserved**, and the page has to check it. See
/// [`alloc`] for why that is a returned value here and not an abort.
#[wasm_bindgen]
pub fn zkey_alloc(len: usize) -> *mut u8 {
    alloc(len)
}

/// Reserves `len` bytes for a witness. Identical to [`zkey_alloc`]; both names exist because
/// design §6 names both and a page reading the design should find them.
#[wasm_bindgen]
pub fn wtns_alloc(len: usize) -> *mut u8 {
    alloc(len)
}

/// Releases an allocation the page decided not to fill, after an aborted fetch.
#[wasm_bindgen]
pub fn bytes_free(ptr: *mut u8, len: usize) -> Result<(), JsError> {
    take(ptr, len).map(drop)
}

/// Parses the zkey the page streamed in. The bytes are consumed; the pointer is dead after.
#[wasm_bindgen]
pub fn zkey_take(ptr: *mut u8, len: usize) -> Result<(), JsError> {
    let bytes = take(ptr, len)?;
    let pk = ProvingKey::from_bytes(bytes).map_err(js)?;
    with_state(|s| {
        s.pk = Some(pk);
        // A new key invalidates the uploaded one. Silently keeping the old circuit is how a
        // benchmark reports the wrong artifact's time.
        s.circuit = None;
        s.cpu = None;
        // And it invalidates the cold loop's copy, which would otherwise sit there whole for
        // the length of a warm run: 94 MB of the largest key, held for nothing, because the
        // page ran cold before warm on the same artifact.
        s.zkey_raw = None;
        Ok(())
    })
}

/// Keeps the zkey bytes whole, unparsed, for the cold loop.
///
/// [`zkey_take`] parses once and the raw bytes are gone; a cold rep has to parse inside its
/// own timed region, every rep, so it needs the bytes to still be there. Only the cold path
/// calls this and only the cold path pays for it.
///
/// **A cold rep therefore costs one extra copy of the key**, because
/// [`ProvingKey::from_bytes`] takes the `Vec` by value and keeps it (the point sections are
/// views into it), so the rep clones this buffer rather than consuming it. That copy is
/// measured and reported on its own as `zkey_copy_us`, because it is an artifact of this
/// API and not of proving: snarkjs reads its sections straight out of the `Uint8Array` the
/// caller already owns and never copies the whole thing. Subtract it before quoting a
/// cold-against-cold ratio if you want to be generous to us; the published ratio does not.
#[wasm_bindgen]
pub fn zkey_retain(ptr: *mut u8, len: usize) -> Result<(), JsError> {
    let bytes = take(ptr, len)?;
    with_state(|s| {
        s.zkey_raw = Some(bytes);
        s.circuit = None;
        s.cpu = None;
        s.pk = None;
        Ok(())
    })
}

/// Keeps the witness bytes whole, unparsed, for the cold loop. See [`zkey_retain`].
#[wasm_bindgen]
pub fn wtns_retain(ptr: *mut u8, len: usize) -> Result<(), JsError> {
    let bytes = take(ptr, len)?;
    with_state(|s| {
        s.wtns_raw = Some(zeroize::Zeroizing::new(bytes));
        s.witness = None;
        Ok(())
    })
}

/// Drops everything an artifact left behind, so the next one starts from nothing.
///
/// The page calls this between artifacts. Without it a 94 MB zkey, its parsed copy and its
/// uploaded bases stay live while the next artifact's are allocated, and the peak is the sum
/// of two artifacts rather than the largest one.
#[wasm_bindgen]
pub fn unload() -> Result<(), JsError> {
    with_state(|s| {
        s.pk = None;
        s.zkey_raw = None;
        s.wtns_raw = None;
        s.circuit = None;
        s.cpu = None;
        s.witness = None;
        Ok(())
    })
}

/// Parses the witness the page streamed in.
#[wasm_bindgen]
pub fn wtns_take(ptr: *mut u8, len: usize) -> Result<(), JsError> {
    let bytes = take(ptr, len)?;
    let w = Witness::from_bytes(bytes).map_err(js)?;
    with_state(|s| {
        s.witness = Some(Rc::new(zeroize::Zeroizing::new(w.0)));
        s.wtns_raw = None;
        Ok(())
    })
}

// ---------------------------------------------------------------------------------------
// Device, preparation, proving.
// ---------------------------------------------------------------------------------------

/// Opens an adapter and a device and compiles the three MSM shader modules.
///
/// `profile` is `"auto"`, `"floor"` or `"raised"`, and it is a parameter rather than an
/// environment variable because a browser has no environment. **`auto` is the default.**
///
/// # Why the default is `auto` and why that is still honest
///
/// `floor` requests the WebGPU specification's own defaults, so a number taken under it is
/// one a stock browser on other hardware could reproduce. That is the right default for a
/// benchmark and it was the default here. It is the wrong default for a page whose question
/// is "what can *this* device do", because it makes a 1.1M-constraint circuit unprovable on
/// a GPU with 4 GiB of binding headroom purely because the specification only promises
/// 128 MiB.
///
/// `auto` keeps every limit at the floor except `max_buffer_size` and
/// `max_storage_buffer_binding_size`. Those two are capacity, not geometry: no kernel is
/// shaped by them, they are bounds each stage checks before allocating. The two limits that
/// *do* shape kernels stay pinned, and were already clamped to the floor in code regardless
/// of what the device granted. So `auto` runs the identical kernels over more data, and the
/// only thing it can change about a result is whether it exists.
///
/// It is still reportable: [`caps`] names the profile that actually ran, gives requested
/// against granted for all five limits, and gives `auto_fallback` when a device refused the
/// request. A row that needed above-floor capacity is a row the caller can label as such.
#[wasm_bindgen]
pub async fn create_prover(profile: Option<String>) -> Result<(), JsError> {
    let profile = LimitsProfile::parse(profile.as_deref().unwrap_or("auto")).map_err(js)?;

    // Before the device, because a context with no CSPRNG must fail at start-up and not at
    // stage 10 of the first proof. `js_sys::global()` covers Window and WorkerGlobalScope
    // with no cfg; `web_sys::window()` would be `None` in the worker this runs in.
    let global = js_sys::global();
    let crypto: web_sys::Crypto = js_sys::Reflect::get(&global, &JsValue::from_str("crypto"))
        .map_err(|_| JsError::new("this context has no `crypto`"))?
        .dyn_into()
        .map_err(|_| JsError::new("`crypto` is not a Crypto object"))?;

    let device = Arc::new(WgpuBackend::with_profile(profile).await.map_err(js)?);

    // Before a single kernel is compiled, and not optional. `crate::selftest::guard` runs two
    // known-answer round trips: one trivial dispatch, and the whole field prelude that every
    // kernel in this prover puts in front of its own entry points. It is here because the
    // failure it catches is invisible through every other channel. Safari 26.6 could not
    // translate the prelude to Metal, so every pipeline was invalid, every submit was a no-op
    // and the prover read back the buffers it had never written: a 3 ms proof that snarkjs
    // rejected, with `on_uncaptured_error` silent and `getCompilationInfo()` empty. About
    // 350 ms on Safari and 40 ms on Chrome, once per page, and it is not inside any number
    // this page publishes.
    crate::selftest::guard(&device).await.map_err(js)?;

    // The MSM modules under a validation error scope, which is the channel that reports a
    // pipeline the browser could not build. See `WgpuBackend::scoped`.
    let msm = Arc::new(
        device
            .scoped("building the MSM shader modules", || MsmBatch::new(&device))
            .await
            .map_err(js)?,
    );

    STATE.with(|s| {
        *s.borrow_mut() = Some(State {
            device,
            msm,
            crypto,
            pk: None,
            zkey_raw: None,
            wtns_raw: None,
            circuit: None,
            cpu: None,
            witness: None,
            busy: false,
        });
    });
    Ok(())
}

/// Adapter identity, the profile that was requested, and requested against granted limits.
///
/// Returned as a JSON string rather than an object, so this crate needs no
/// `serde-wasm-bindgen` and the page can put the text in a CSV cell unchanged. Design §7 rule
/// 5 requires every row to carry these; without them a ratio is not falsifiable.
#[wasm_bindgen]
pub fn caps() -> Result<String, JsError> {
    with_state(|s| {
        let d = &s.device;
        let info = d.adapter_info();
        let (r, g) = (d.requested_limits().clone(), d.granted_limits());
        let compile = d.prepare_cost();
        Ok(format!(
            concat!(
                r#"{{"profile":"{}","adapter":{{"name":{},"vendor":"{}","device":"{}","#,
                r#""backend":"{:?}","device_type":"{:?}","driver":{}}},"#,
                r#""limits":{{"#,
                r#""max_buffer_size":[{},{}],"#,
                r#""max_storage_buffer_binding_size":[{},{}],"#,
                r#""max_compute_workgroup_storage_size":[{},{}],"#,
                r#""max_compute_invocations_per_workgroup":[{},{}],"#,
                r#""max_storage_buffers_per_shader_stage":[{},{}]}},"#,
                r#""auto_fallback":{},"#,
                r#""msm_modules":{},"msm_pipelines":{},"msm_compile_us":{}}}"#,
            ),
            d.profile().as_str(),
            json_string(&info.name),
            info.vendor,
            info.device,
            info.backend,
            info.device_type,
            json_string(&info.driver),
            r.max_buffer_size,
            g.max_buffer_size,
            r.max_storage_buffer_binding_size,
            g.max_storage_buffer_binding_size,
            r.max_compute_workgroup_storage_size,
            g.max_compute_workgroup_storage_size,
            r.max_compute_invocations_per_workgroup,
            g.max_compute_invocations_per_workgroup,
            r.max_storage_buffers_per_shader_stage,
            g.max_storage_buffers_per_shader_stage,
            d.auto_fallback().map_or("null".to_string(), json_string),
            compile.modules,
            compile.pipelines,
            compile.module_us,
        ))
    })
}

/// Runs the GPU known-answer battery in [`crate::selftest`] and returns it as JSON.
///
/// Exported separately from [`create_prover`] rather than folded into it because the two
/// answer different questions. `create_prover` has to refuse a device that cannot compute,
/// and it does (see the call there). This one exists so the page can show *which* check
/// failed and how long each took, on a browser whose console cannot be read from a terminal.
///
/// Compiles seven throwaway shader modules and submits seven times, so it costs tens of
/// milliseconds. It is not on the proving path.
#[wasm_bindgen]
pub async fn selftest() -> Result<String, JsError> {
    let device = with_state(|s| Ok(Arc::clone(&s.device)))?;
    Ok(crate::selftest::run_json(&device, crate::selftest::Battery::Full).await)
}

/// Every complaint the browser's own WGSL compiler made about the modules already built.
///
/// On the web `createShaderModule` is not required to fail on a bad shader; the errors come
/// out of `getCompilationInfo()`, which nothing else in this crate asks for. An empty array
/// here means the browser accepted every module.
#[wasm_bindgen]
pub async fn shader_diagnostics() -> Result<String, JsError> {
    let (msm, circuit) = with_state(|s| Ok((Arc::clone(&s.msm), s.circuit.clone())))?;
    let mut mods: Vec<&crate::pipelines::Kernels> = msm.digits().modules().iter().collect();
    mods.push(msm.g1().kernels());
    mods.push(msm.g2().kernels());
    if let Some(c) = circuit.as_deref() {
        mods.push(c.stages().gather().kernels());
        mods.push(c.stages().ntt().kernels());
        mods.push(c.stages().h_join().kernels());
    }
    Ok(crate::selftest::module_diagnostics(&mods).await)
}

/// Uploads everything witness independent: the CSR, both twiddle tables, the coset powers and
/// all five base vectors. This is the "warm" half of every number this repo publishes.
///
/// Consumes the parsed zkey, so the page must call [`zkey_take`] again to prepare a different
/// key. Returns its own cost as JSON.
#[wasm_bindgen]
pub async fn prepare() -> Result<String, JsError> {
    let (device, msm, pk) = with_state(|s| {
        let pk =
            s.pk.take()
                .ok_or_else(|| JsError::new("no zkey; call zkey_alloc and zkey_take first"))?;
        Ok((Arc::clone(&s.device), Arc::clone(&s.msm), pk))
    })?;

    let t0 = Instant::now();
    // Synchronous: every upload is `Queue::write_buffer`, which copies into a staging belt
    // and needs no readback. Nothing here awaits, and that is a property of `WgpuCircuit`
    // rather than an accident, so the browser and the native path prepare identically.
    // Same scope discipline as `create_prover`: this builds the gather, NTT and h_join
    // modules, and a pipeline the browser rejects is only reported inside a scope.
    let mut circuit = device
        .scoped("building the stage 0 to 4 shader modules", || {
            WgpuCircuit::new(Arc::clone(&device), Arc::clone(&msm), pk)
        })
        .await
        .map_err(js)?;
    // The key's uploads land under their own seal, so a refusal is the key's and not the
    // first proof's. One attempt: the browser has no thread to back off on.
    circuit.key_landed().await.map_err(js)?;
    circuit.release_host_key();
    let total_us = t0.elapsed().as_micros() as u64;
    let cost = circuit.prepare_cost();
    let base_bytes = circuit.base_bytes();
    let (n_vars, n_public, domain) = (
        circuit.key().n_vars,
        circuit.key().n_public,
        circuit.key().domain_size,
    );

    with_state(|s| {
        s.circuit = Some(Rc::new(circuit));
        Ok(())
    })?;

    Ok(format!(
        r#"{{"stages_us":{},"bases_us":{},"total_us":{},"base_bytes":{},"n_vars":{},"n_public":{},"domain_size":{},"wasm_memory_bytes":{}}}"#,
        cost.stages_us,
        cost.bases_us,
        total_us,
        base_bytes,
        n_vars,
        n_public,
        domain,
        wasm_memory_bytes(),
    ))
}

/// One proof. Stages 0 to 11, on the device except for the blinding.
///
/// Returns JSON: `proof` in snarkjs' `proof.json` shape, `publicSignals` in `public.json`
/// shape, and the [`StageTimings`] the native harness records, so a browser row and a native
/// row have the same columns.
///
/// `constant_work` is the browser's `snarkrs groth16 prove --constant-work`: MSMs whose
/// cost follows the key and not the witness ([`Work::Constant`]). Absent or false is the
/// variable path.
#[wasm_bindgen]
pub async fn prove(constant_work: Option<bool>) -> Result<String, JsError> {
    // Everything needed is cloned out under a short borrow, and the borrow is dropped before
    // the first `.await`. A `RefCell` borrow held across an await panics the moment the page
    // calls anything else on this module.
    let (circuit, witness) = claim("prove")?;

    let out = prove_inner(&circuit, &witness, work_of(constant_work)).await;
    with_state(|s| {
        s.busy = false;
        Ok(())
    })?;
    out
}

/// The page's flag as a [`Work`]. Absent means variable, which is the native default too.
fn work_of(constant_work: Option<bool>) -> Work {
    if constant_work.unwrap_or(false) {
        Work::Constant
    } else {
        Work::Variable
    }
}

/// Stages 0 to 4 alone, and then stop.
///
/// A bisection tool, not a benchmark. A device that survives every known-answer check in
/// [`selftest`] and every pipeline build in [`prepare`], and is then lost part way through a
/// proof, has told us nothing about *which* half of the proof killed it: the device-lost
/// callback is asynchronous and sticky, so the site that reports it is only the first place
/// anybody looked afterwards, not the place it happened. Running the front half on its own
/// splits the proof in two. If this returns, the fault is in stages 5 to 9; if it loses the
/// device, the fault is in stages 0 to 4.
///
/// Written for an iPhone on iOS 18.7 and Safari 26.6 that loses its device on the smallest
/// circuit in the ladder, at both the `auto` and `floor` limit profiles, with all seven
/// known-answer checks passing and all shader modules compiling clean.
#[wasm_bindgen]
pub async fn prove_h_only() -> Result<String, JsError> {
    let (circuit, witness) = claim("prove_h_only")?;

    let t0 = Instant::now();
    let mut t = StageTimings::default();
    let out = circuit.compute_h_async(&witness, &mut t).await;
    with_state(|s| {
        s.busy = false;
        Ok(())
    })?;
    let h = out.map_err(js)?;

    Ok(format!(
        r#"{{"h_len":{},"gather_us":{},"ntt_us":{},"pointwise_us":{},"total_us":{}}}"#,
        h.len(),
        t.gather_us,
        t.ntt_us,
        t.pointwise_us,
        t0.elapsed().as_micros() as u64,
    ))
}

/// A deterministic execution trace of one GPU proof, for diffing against another machine.
///
/// **Debugging only.** Stage 10's blinders are the fixed constants in [`snarkrs_groth16::trace`], so
/// what this computes is not a proof anybody may publish, and it returns a trace rather than
/// one for exactly that reason.
///
/// This is the tool for the iPhone that runs the whole pipeline, loses no device, agrees on
/// every public signal and still produces a proof snarkjs rejects. Public signals matching
/// says the witness arrived intact; the rejection says something between there and the five
/// MSM outputs is wrong. Diff this against `snarkrs trace --backend cpu` on a laptop and
/// the first row that differs names the stage.
///
/// `H` is copied down after the MSMs have run, which costs `domain_size * 32` bytes of
/// readback and is why this is not the proving path. After, not before: the sequence of
/// submits is itself one of the things under suspicion, and an extra one inserted in the
/// middle of it changes the experiment.
///
/// Behind the `debug-trace` feature, off in the shipped package: the trace is a function of
/// the witness with public blinders, so its MSM rows confirm a guessed witness offline.
#[cfg(feature = "debug-trace")]
#[wasm_bindgen]
pub async fn prove_trace() -> Result<String, JsError> {
    let (circuit, witness) = claim("prove_trace")?;
    let out = trace_inner(&circuit, &witness).await;
    with_state(|s| {
        s.busy = false;
        Ok(())
    })?;
    out
}

#[cfg(feature = "debug-trace")]
async fn trace_inner(circuit: &WgpuCircuit, witness: &[Fr]) -> Result<String, JsError> {
    let mut t = StageTimings::default();
    let t0 = Instant::now();

    // Drained before the run, so a previous run's window lines cannot land in this text.
    let _ = crate::points::window_log_take();
    let h = circuit.compute_h_async(witness, &mut t).await.map_err(js)?;
    let m = circuit.msms_async(witness, &h, &mut t).await.map_err(js)?;
    let windows = crate::points::window_log_take();
    let proof = snarkrs_groth16::prove::assemble_trace(circuit.key(), &m, &mut t);
    let host_h = circuit.h_to_host_async(&h).await;

    Ok(trace_json(
        snarkrs_groth16::trace::Trace::build(
            "wgpu",
            circuit.n_vars(),
            circuit.n_public(),
            circuit.domain_size(),
            witness,
            host_h.as_deref(),
            &m,
            &proof,
        ),
        t0,
        &windows,
    ))
}

/// The same trace from the CPU backend, in the same worker.
///
/// The cheapest way to halve the search space, and it needs no second machine: if the phone's
/// CPU trace also disagrees with the laptop's, the fault is in the wasm field arithmetic on
/// iOS and the GPU is a bystander. Every browser on iOS is WebKit, so there is no second
/// engine there to ask instead.
///
/// Behind `debug-trace`, as [`prove_trace`] is.
#[cfg(feature = "debug-trace")]
#[wasm_bindgen]
pub fn cpu_prove_trace() -> Result<String, JsError> {
    let (circuit, witness) = with_state(|s| {
        let c = s
            .cpu
            .clone()
            .ok_or_else(|| JsError::new("not prepared; call cpu_prepare() first"))?;
        let w = s
            .witness
            .clone()
            .ok_or_else(|| JsError::new("no witness; call wtns_alloc and wtns_take first"))?;
        Ok((c, w))
    })?;
    let t0 = Instant::now();
    let mut t = StageTimings::default();
    let trace = snarkrs_groth16::prove::prove_trace(
        circuit.as_ref() as &dyn PreparedCircuit,
        &witness,
        &mut t,
    )
    .map_err(js)?;
    Ok(trace_json(trace, t0, ""))
}

/// A trace plus how long it took, as one JSON object. The page prints `text` verbatim, so
/// what lands in a report is diffable against the CLI's output with no reformatting.
///
/// `extra` is the window-sum log, appended after a blank line like the `h_chunk` block, or
/// empty when the knob is off. Text only: the diff tools read the text, and the posted JSON
/// rows stay the rows two backends share.
#[cfg(feature = "debug-trace")]
fn trace_json(trace: snarkrs_groth16::trace::Trace, started: Instant, extra: &str) -> String {
    let text = if extra.is_empty() {
        trace.to_text()
    } else {
        format!("{}\n{}", trace.to_text(), extra)
    };
    format!(
        r#"{{"backend":"{}","total_us":{},"text":{},"trace":{}}}"#,
        trace.backend(),
        started.elapsed().as_micros() as u64,
        serde_json::Value::String(text),
        trace.to_json(),
    )
}

/// The `busy` handshake every non-reentrant entry point does. `what` is the caller's own
/// name, because "a proof is already running" with no name is the least useful thing a
/// worker with five entry points can say.
#[allow(clippy::type_complexity)]
fn claim(what: &str) -> Result<(Rc<WgpuCircuit>, Rc<zeroize::Zeroizing<Vec<Fr>>>), JsError> {
    with_state(|s| {
        if s.busy {
            // Not a queue. See the module docs: `exclusive()` is a std Mutex and on one
            // browser thread a second caller would deadlock rather than wait.
            return Err(JsError::new(&format!(
                "a proof is already running in this worker; {what}() is not re-entrant"
            )));
        }
        let circuit = s
            .circuit
            .clone()
            .ok_or_else(|| JsError::new("not prepared; call prepare() first"))?;
        let witness = s
            .witness
            .clone()
            .ok_or_else(|| JsError::new("no witness; call wtns_alloc and wtns_take first"))?;
        s.busy = true;
        Ok((circuit, witness))
    })
}

/// Forces the MSM reduction width, or 0 to use each curve's measured one.
///
/// Must be called before `create_prover`, because that is when the pipelines are compiled.
/// See [`crate::points::REDUCE_TG_OVERRIDE`] for why this is a knob: the shipped widths
/// are a measurement from one class of GPU, and the G2 one lands exactly on the workgroup
/// storage an iPhone grants.
#[wasm_bindgen]
pub fn set_reduce_tg(tg: u32) {
    crate::points::REDUCE_TG_OVERRIDE.store(tg, std::sync::atomic::Ordering::Relaxed);
}

/// Replaces the merge kernel's body, or 0 to keep it. A bisection gate; every level but 0
/// is wrong on purpose. Must be called before `create_prover`, because the shader text is
/// generated when the pipelines are built.
///
/// 1 returns immediately, so the dispatch still happens and none of the code runs. 2 keeps
/// the loop and drops every point operation, 3 keeps the point operation and drops the loop,
/// and 5 is the two-call-site shape that loses an iPhone 15 Pro's device. There is no 4. See
/// [`crate::gen::points::MERGE_BODY`].
#[wasm_bindgen]
pub fn set_merge_body(level: u32) {
    crate::gen::points::MERGE_BODY.set(level);
}

/// Restores the reduce kernel's pre-fix per-thread body at level 1, or 0 for the one that
/// ships. See [`crate::gen::points::REDUCE_BODY`]: the pre-fix spelling computes the same
/// window sum and gets it wrong on an iPhone, so this is how to ask a future Safari whether
/// that is still true. Before `create_prover`, like `set_merge_body`.
#[wasm_bindgen]
pub fn set_reduce_body(level: u32) {
    crate::gen::points::REDUCE_BODY.set(level);
}

/// Restores the two-call-site `pt_mul_small_*`, or 0 for the folded spelling that ships.
/// See [`crate::gen::points::MUL_SMALL_BODY`]. Before `create_prover`, like
/// `set_merge_body`.
#[wasm_bindgen]
pub fn set_mul_small_body(level: u32) {
    crate::gen::points::MUL_SMALL_BODY.set(level);
}

/// Stops a point MSM after the nth kernel, or 0 to run all five: 1 clear, 2 segmented,
/// 3 merge, 4 reduce, 5 ones. A bisection gate; the result is wrong on purpose.
#[wasm_bindgen]
pub fn set_msm_stop_after(n: u32) {
    crate::points::STOP_AFTER.store(n, std::sync::atomic::Ordering::Relaxed);
}

/// Forces the MSM window width, or 0 to compute it. Before `create_prover`, like
/// `set_reduce_tg`. The browser's way in to what `G16_WGPU_MSM_C` does natively; a page
/// cannot use that variable, because `std::env::var` on wasm always fails.
#[wasm_bindgen]
pub fn set_msm_c(c: u32) {
    crate::msm::WINDOW_OVERRIDE.store(c, std::sync::atomic::Ordering::Relaxed);
}

/// Stages 0 to 4 and then exactly **one** MSM, named by `which`, for bisecting a device loss.
///
/// `prove_h_only` splits a proof in half and said the MSM half is the guilty one. This splits
/// that half five ways. `which` is one of `a-g1`, `b-g2`, `b-g1`, `l-g1`, `h-g1`. `b-g2` is
/// the interesting one: G2 points are 128 bytes and its accumulators 256, so it puts more
/// register and memory pressure on a kernel than anything else in the pipeline.
///
/// Returns no proof. One MSM is not a proof, and the question this answers is only whether
/// the GPU is still alive afterwards.
#[wasm_bindgen]
pub async fn prove_msm_probe(which: String) -> Result<String, JsError> {
    let (circuit, witness) = claim("prove_msm_probe")?;

    let t0 = Instant::now();
    let mut t = StageTimings::default();
    // Stages 0 to 4 first, because the MSM reads the H buffer they write, and because they
    // are already known to survive: anything that dies here is a change of behaviour, not
    // the fault being hunted.
    let h = circuit.compute_h_async(&witness, &mut t).await;
    let out = match h {
        Ok(h) => circuit.msm_probe_async(&witness, &h, &which).await,
        Err(e) => Err(e),
    };
    with_state(|s| {
        s.busy = false;
        Ok(())
    })?;
    let msm_us = out.map_err(js)?;

    Ok(format!(
        r#"{{"which":"{}","gather_us":{},"ntt_us":{},"pointwise_us":{},"msm_us":{},"total_us":{}}}"#,
        which,
        t.gather_us,
        t.ntt_us,
        t.pointwise_us,
        msm_us,
        t0.elapsed().as_micros() as u64,
    ))
}

async fn prove_inner(circuit: &WgpuCircuit, witness: &[Fr], work: Work) -> Result<String, JsError> {
    let mut t = StageTimings::default();
    let t0 = Instant::now();

    let h = circuit.compute_h_async(witness, &mut t).await.map_err(js)?;
    let m = circuit
        .msms_async_with(witness, &h, work, &mut t)
        .await
        .map_err(js)?;

    let proof = seal(circuit.key(), witness, &m, &mut t)?;
    let total_us = t0.elapsed().as_micros() as u64;

    result_json(circuit.key(), witness, &proof, &t, total_us, "")
}

/// Stages 10 and 11, then the check of the result: the part of `snarkrs_groth16::prove::prove`
/// this module cannot call, because every readback before it is asynchronous.
///
/// Stage 10 is the trust boundary: the blinders come from `crypto.getRandomValues` through
/// [`BrowserRng`], see the module docs. The check matters more here than anywhere: the key
/// came over `fetch` from someone else, and WebKit has miscompiled this prover's shaders into
/// wrong proofs twice. See `prove`'s docs for what else it guards.
fn seal(
    pk: &ProvingKey,
    witness: &[Fr],
    m: &snarkrs_groth16::MsmOutputs,
    t: &mut StageTimings,
) -> Result<Proof, JsError> {
    let mut rng = with_state(|st| {
        Ok(BrowserRng {
            crypto: st.crypto.clone(),
        })
    })?;
    // Stage 11, from `snarkrs-groth16`, so the browser and the CLI blind identically.
    let proof = snarkrs_groth16::prove::assemble(pk, m, &mut rng, t).map_err(js)?;
    let checked_at = Instant::now();
    let public = witness
        .get(1..=pk.n_public)
        .ok_or_else(|| JsError::new("witness is shorter than the key's public inputs"))?;
    // Cached: the key's e(alpha, beta) and its gamma and delta lines are built on the
    // first proof and reused, which on this one thread is a quarter of the check.
    verify_cached(&pk.vk, public, &proof).map_err(|e| js(ProveError::SelfVerify(e)))?;
    t.verify_us += checked_at.elapsed().as_micros() as u64;
    Ok(proof)
}

/// The one shape every prove entry point in this module returns, so a warm row, a cold row and
/// a CPU row cannot disagree about what a column means. `extra` is spliced in as raw JSON
/// members and is `""` for a warm rep, which has nothing extra to say.
fn result_json(
    pk: &ProvingKey,
    witness: &[Fr],
    proof: &Proof,
    t: &StageTimings,
    total_us: u64,
    extra: &str,
) -> Result<String, JsError> {
    let n_public = pk.n_public;
    if witness.len() < n_public + 1 {
        return Err(js(ProveError::WitnessLength {
            got: witness.len(),
            want: n_public + 1,
        }));
    }
    let public = &witness[1..=n_public];

    Ok(format!(
        r#"{{"proof":{},"publicSignals":{},"timings":{{"gather_us":{},"ntt_us":{},"pointwise_us":{},"msm_us":{},"assemble_us":{},"verify_us":{},"total_us":{}{}}}}}"#,
        json::proof_to_string(proof).trim_end(),
        json::public_to_string(public).trim_end(),
        t.gather_us,
        t.ntt_us,
        t.pointwise_us,
        t.msm_us,
        t.assemble_us,
        t.verify_us,
        total_us,
        extra,
    ))
}

/// Re-parses the retained bytes, exactly as a cold rep must. The witness is zeroed when
/// the rep drops it, as the retained one is.
///
/// Both `from_bytes` calls take their `Vec` by value and keep it, so this clones rather than
/// consuming: the retained copy has to survive for the next rep. The clone is timed on its own
/// and reported as `zkey_copy_us` / `wtns_copy_us`, because it is a cost of this API rather
/// than a cost of proving. See [`zkey_retain`].
fn reparse() -> Result<(ProvingKey, zeroize::Zeroizing<Vec<Fr>>, String), JsError> {
    let (zbytes, wbytes, copy_us) = with_state(|s| {
        let t0 = Instant::now();
        let z = s
            .zkey_raw
            .as_ref()
            .ok_or_else(|| JsError::new("no retained zkey; call zkey_alloc and zkey_retain"))?
            .clone();
        let zc = t0.elapsed().as_micros() as u64;
        let t1 = Instant::now();
        let w = s
            .wtns_raw
            .as_ref()
            .ok_or_else(|| JsError::new("no retained witness; call wtns_alloc and wtns_retain"))?
            .clone();
        Ok((z, w, (zc, t1.elapsed().as_micros() as u64)))
    })?;

    let t0 = Instant::now();
    let pk = ProvingKey::from_bytes(zbytes).map_err(js)?;
    let zkey_parse_us = t0.elapsed().as_micros() as u64;
    let t0 = Instant::now();
    // Out of the `Zeroizing` and into the parser, which scrubs the buffer once it has
    // decoded it.
    let mut wbytes = wbytes;
    let witness = zeroize::Zeroizing::new(
        Witness::from_bytes(std::mem::take(&mut *wbytes))
            .map_err(js)?
            .0,
    );
    let wtns_parse_us = t0.elapsed().as_micros() as u64;

    Ok((
        pk,
        witness,
        format!(
            r#","zkey_copy_us":{},"zkey_parse_us":{},"wtns_copy_us":{},"wtns_parse_us":{}"#,
            copy_us.0, zkey_parse_us, copy_us.1, wtns_parse_us
        ),
    ))
}

/// One **cold** proof: everything a rep can pay for, it pays for, and nothing survives it.
///
/// This is `bin/snarkrs/src/bench.rs`'s cold mode, minus the one thing a browser cannot
/// repeat: opening the adapter and compiling the shader modules. Those are page-lifetime costs
/// and they are excluded on purpose, because snarkjs' equivalent (building its BN254 wasm
/// module and spawning `hardwareConcurrency` workers) is amortised by the three warm-ups and
/// is not in snarkjs' number either. The page reports them separately as `moduleMs` and
/// `deviceMs` and they belong to neither prover's per-rep figure.
///
/// What is inside the timed region: re-parsing the zkey, re-parsing the witness, building the
/// circuit (which on this backend means uploading every base vector and both twiddle tables),
/// stages 0 to 11, and dropping all of it. That is the row to compare against snarkjs, because
/// snarkjs re-reads zkey sections 4 through 9 inside every `prove()` and has no `prepare()`.
/// `constant_work` is as on [`prove`].
#[wasm_bindgen]
pub async fn prove_cold(constant_work: Option<bool>) -> Result<String, JsError> {
    let (device, msm) = with_state(|s| {
        if s.busy {
            return Err(JsError::new(
                "a proof is already running in this worker; prove_cold() is not re-entrant",
            ));
        }
        s.busy = true;
        Ok((Arc::clone(&s.device), Arc::clone(&s.msm)))
    })?;

    let out = prove_cold_inner(device, msm, work_of(constant_work)).await;
    with_state(|s| {
        s.busy = false;
        Ok(())
    })?;
    out
}

async fn prove_cold_inner(
    device: Arc<WgpuBackend>,
    msm: Arc<MsmBatch>,
    work: Work,
) -> Result<String, JsError> {
    let mut t = StageTimings::default();
    let t_all = Instant::now();

    let (pk, witness, mut extra) = reparse()?;

    let t0 = Instant::now();
    // The same scope discipline as `prepare`, and for the same reason: this builds the
    // gather, NTT and h_join modules, and on Safari a pipeline the browser rejects is
    // reported through no other channel, which is how a 3 ms cold row that snarkjs rejects
    // gets published as a measurement. `scoped` wants the device held exclusively for the
    // whole of `f`, which the `busy` handshake in `prove_cold` above is.
    let mut circuit = device
        .scoped("building the stage 0 to 4 shader modules", || {
            WgpuCircuit::new(Arc::clone(&device), Arc::clone(&msm), pk)
        })
        .await
        .map_err(js)?;
    circuit.key_landed().await.map_err(js)?;
    circuit.release_host_key();
    extra.push_str(&format!(
        r#","prepare_us":{}"#,
        t0.elapsed().as_micros() as u64
    ));

    let h = circuit
        .compute_h_async(&witness, &mut t)
        .await
        .map_err(js)?;
    let m = circuit
        .msms_async_with(&witness, &h, work, &mut t)
        .await
        .map_err(js)?;
    let proof = seal(circuit.key(), &witness, &m, &mut t)?;
    let total_us = t_all.elapsed().as_micros() as u64;

    let out = result_json(circuit.key(), &witness, &proof, &t, total_us, &extra);
    // Explicit, because the whole meaning of "cold" is that nothing survives a rep. Dropping
    // the circuit releases every device buffer it uploaded.
    drop(circuit);
    out
}

// ---------------------------------------------------------------------------------------
// The CPU control.
// ---------------------------------------------------------------------------------------

/// How many threads the `cpu` backend actually has here. Expect 1.
///
/// rayon-core's `default_global_registry` cannot spawn a thread on
/// `wasm32-unknown-unknown` and falls back to a one-thread pool that runs on the calling
/// thread, so `rayon::join` becomes "do the first, then the second" and every `par_iter`
/// becomes a serial iterator. Nothing panics and nothing warns, which is exactly why this is
/// exported and printed on the row: a CPU row that silently ran on 1 thread when the reader
/// assumed 12 is worse than no CPU row.
#[wasm_bindgen]
pub fn cpu_threads() -> usize {
    rayon::current_num_threads()
}

/// Builds the `cpu` backend's circuit from the parsed key: the CSR sort and the twiddles, and
/// no upload, because there is nowhere to upload to. Consumes the key, like [`prepare`].
#[wasm_bindgen]
pub fn cpu_prepare() -> Result<String, JsError> {
    let pk = with_state(|s| {
        s.pk.take()
            .ok_or_else(|| JsError::new("no zkey; call zkey_alloc and zkey_take first"))
    })?;
    let t0 = Instant::now();
    let (n_vars, n_public, domain) = (pk.n_vars, pk.n_public, pk.domain_size);
    let circuit = CpuCircuit::new(pk).map_err(js)?;
    let total_us = t0.elapsed().as_micros() as u64;
    with_state(|s| {
        s.cpu = Some(Rc::new(circuit));
        Ok(())
    })?;
    Ok(format!(
        r#"{{"stages_us":{},"bases_us":0,"total_us":{},"base_bytes":0,"n_vars":{},"n_public":{},"domain_size":{},"threads":{},"wasm_memory_bytes":{}}}"#,
        total_us,
        total_us,
        n_vars,
        n_public,
        domain,
        rayon::current_num_threads(),
        wasm_memory_bytes(),
    ))
}

/// One **warm** CPU proof. Synchronous from start to finish, which is the point: this is the
/// same `snarkrs_groth16::prove` the CLI runs, with nothing awaited and no device involved.
#[wasm_bindgen]
pub fn cpu_prove() -> Result<String, JsError> {
    let (circuit, witness) = with_state(|s| {
        let c = s
            .cpu
            .clone()
            .ok_or_else(|| JsError::new("not prepared; call cpu_prepare() first"))?;
        let w = s
            .witness
            .clone()
            .ok_or_else(|| JsError::new("no witness; call wtns_alloc and wtns_take first"))?;
        Ok((c, w))
    })?;
    cpu_run(circuit.as_ref(), &witness, Instant::now(), String::new())
}

/// One **cold** CPU proof, under the same rules as [`prove_cold`].
#[wasm_bindgen]
pub fn cpu_prove_cold() -> Result<String, JsError> {
    let t_all = Instant::now();
    let (pk, witness, mut extra) = reparse()?;
    let t0 = Instant::now();
    let circuit = CpuCircuit::new(pk).map_err(js)?;
    extra.push_str(&format!(
        r#","prepare_us":{}"#,
        t0.elapsed().as_micros() as u64
    ));
    let out = cpu_run(&circuit, &witness, t_all, extra);
    drop(circuit);
    out
}

fn cpu_run(
    circuit: &CpuCircuit,
    witness: &[Fr],
    started: Instant,
    extra: String,
) -> Result<String, JsError> {
    let mut t = StageTimings::default();
    let mut rng = BrowserRng {
        crypto: with_state(|s| Ok(s.crypto.clone()))?,
    };
    let proof =
        cpu_prove_all(circuit as &dyn PreparedCircuit, witness, &mut rng, &mut t).map_err(js)?;
    let total_us = started.elapsed().as_micros() as u64;
    result_json(circuit.key(), witness, &proof, &t, total_us, &extra)
}

/// Our own verifier, over snarkjs' own JSON. Returns `true` only if the pairing check holds.
///
/// Design §7 rule 8: the page cross-verifies both ways before recording a timing, ours
/// through `snarkjs.groth16.verify` and snarkjs' through this. A verifier that shares no code
/// with the prover is the only oracle that catches the two of them being wrong together.
#[wasm_bindgen]
pub fn verify(vkey_json: &str, public_json: &str, proof_json: &str) -> Result<bool, JsError> {
    let vk = VerifyingKey::from_json_str(vkey_json).map_err(js)?;
    let public = json::public_from_str(public_json).map_err(js)?;
    let proof = json::proof_from_str(proof_json).map_err(js)?;
    // Only a failed pairing is `false`. The wrong number of public signals, or a key with no
    // IC, is the caller handing over mismatched arguments and it throws, because `false`
    // there reads as "the proof is bad" and sends the reader after the prover. Written this
    // way after the page reported a rejected proof that was in fact a mismatched envelope
    // field in `worker.js`, and a `bool` return gave nothing to go on.
    match verify_proof(&vk, &public, &proof) {
        Ok(()) => Ok(true),
        Err(snarkrs_groth16::verify::VerifyError::PairingFailed) => Ok(false),
        Err(e) => Err(js(e)),
    }
}

// ---------------------------------------------------------------------------------------
// Stage 10's CSPRNG.
// ---------------------------------------------------------------------------------------

/// `crypto.getRandomValues`, as an `ark_std` `RngCore`.
///
/// `getrandom` is deliberately not linked: `cargo tree --target wasm32-unknown-unknown -p
/// snarkrs-groth16 -i getrandom` matches nothing, and keeping it that way means no crate in this
/// graph can quietly acquire a wasm entropy source we did not choose.
struct BrowserRng {
    crypto: web_sys::Crypto,
}

impl BrowserRng {
    /// `getRandomValues` throws on a request over 65,536 bytes, so this chunks. Stage 10 asks
    /// for 64, but a silent truncation here would be a silent loss of zero knowledge.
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

    /// Panics rather than degrading. This is the blinder sampling; the caller has no
    /// meaningful recovery and a zeroed buffer would produce a proof that verifies and leaks.
    fn fill_bytes(&mut self, dest: &mut [u8]) {
        self.fill(dest)
            .expect("crypto.getRandomValues failed; refusing to blind with anything else");
    }

    fn try_fill_bytes(&mut self, dest: &mut [u8]) -> Result<(), ark_std::rand::Error> {
        match self.fill(dest) {
            Ok(()) => Ok(()),
            // `Error::new` would be the obvious call and it does not exist here:
            // `ark-std` is `default-features = false`, so `rand_core`'s `std` is off and the
            // boxed-payload constructor is compiled out. The numeric form is the one that
            // survives, and `CUSTOM_START` is the range rand_core reserves for callers.
            Err(_) => Err(ark_std::rand::Error::from(
                core::num::NonZeroU32::new(ark_std::rand::Error::CUSTOM_START)
                    .expect("CUSTOM_START is 0x8000_0000 and therefore nonzero"),
            )),
        }
    }
}

/// The bound `snarkrs_groth16::prove` requires, and the claim it encodes: these bytes come from the
/// platform CSPRNG.
impl ark_std::rand::CryptoRng for BrowserRng {}
