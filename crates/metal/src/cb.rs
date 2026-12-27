//! Committing a command buffer and finding out whether it worked.
//!
//! `waitUntilCompleted` blocks until the GPU is done, and returns exactly the same way
//! whether the work succeeded or the command buffer faulted. Every commit site in this
//! crate used to call it and then read the output buffers regardless. Those buffers come
//! from a pool ([`crate::backend`]'s scratch reuse), so on a fault the next statement reads
//! whatever the *previous* proof left there: not garbage, not a crash, but a plausible set
//! of window sums belonging to a different witness. `msm_batch` then returned `Ok`.
//!
//! That is the failure icicle-snark shipped as issue #18, where large circuits produced
//! mathematically invalid proofs. It is invisible on this side of the boundary and only
//! surfaces when somebody else's verifier says no, which is why `snarkrs groth16 prove` now
//! self-verifies as well: the two guards are for the same fault, one at the source and one
//! at the exit.
//!
//! The status is one guard; [`Seal`] is the second. A proving command buffer ends with a
//! one-thread dispatch that writes the submission's epoch to a slot, as the last dispatch
//! of its last compute encoder, and the host refuses the buffer's output unless the epoch
//! is there. That catches a buffer whose work was cut short but whose status still says
//! `Completed`, which wgpu's Metal path met on this machine (`snarkrs-wgpu`'s `readback::Seal`,
//! where an abort was measured to end the current compute encoder only, so a token written
//! by a later encoder or a blit passes). `examples/cb_seal_probe.rs` measures the same
//! question against this crate's own submissions; its numbers are in the commit that added
//! the seal. A matching token is a completion check, not arithmetic verification.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Mutex;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSArray, NSString};
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandBufferDescriptor, MTLCommandBufferEncoderInfo,
    MTLCommandBufferEncoderInfoErrorKey, MTLCommandBufferErrorOption, MTLCommandBufferStatus,
    MTLCommandEncoderErrorState, MTLCommandQueue, MTLComputeCommandEncoder, MTLSize,
};
use snarkrs_groth16::{FaultKind, ProveError};

use crate::mtl::{
    Buffer, CommandBuffer, CommandBufferRef, CommandQueue, CommandQueueRef,
    ComputeCommandEncoderRef, ComputePipelineState, Device, DeviceRef, Library,
};

/// A command buffer whose NSError, should it fail, names the execution state of every
/// encoder in it (`MTLCommandBufferErrorOptionEncoderExecutionStatus`). Every proving
/// submission is made here rather than with `commandBuffer`, so that a fault says which
/// encoder faulted and which ones never ran. Priced at nothing measurable: see the
/// commit that added it.
pub(crate) fn command_buffer(queue: &CommandQueueRef) -> CommandBuffer {
    let desc = MTLCommandBufferDescriptor::new();
    desc.setErrorOptions(MTLCommandBufferErrorOption::EncoderExecutionStatus);
    queue
        .commandBufferWithDescriptor(&desc)
        .expect("a command queue gives a command buffer")
}

/// Every dispatch on the proving path goes through this pair rather than the encoder's
/// own, so a test can stop an attempt at any one of them the way a kill does (see
/// [`inject::arm_cut`]). Outside tests and the `fault-inject` feature they forward and
/// nothing else.
pub(crate) fn dispatch_threads(enc: &ComputeCommandEncoderRef, grid: MTLSize, tg: MTLSize) {
    #[cfg(any(test, feature = "fault-inject"))]
    let grid = match inject::cut_dispatch(grid.width) {
        Some(width) => MTLSize { width, ..grid },
        None => return,
    };
    enc.dispatchThreads_threadsPerThreadgroup(grid, tg);
}

pub(crate) fn dispatch_thread_groups(enc: &ComputeCommandEncoderRef, groups: MTLSize, tg: MTLSize) {
    #[cfg(any(test, feature = "fault-inject"))]
    let groups = match inject::cut_dispatch(groups.width) {
        Some(width) => MTLSize { width, ..groups },
        None => return,
    };
    enc.dispatchThreadgroups_threadsPerThreadgroup(groups, tg);
}

/// Every host readback of a submission's output follows its wait with this, naming the
/// buffer about to be read, so a test can corrupt one store the completion token did not
/// see ([`inject::Fault::WrongStore`]). Outside tests and the `fault-inject` feature it
/// is nothing.
pub(crate) fn stored(buf: &Buffer) {
    stored_at(buf, 0);
}

/// [`stored`] with the corrupted byte at `offset` rather than the first, for a reader
/// that ignores some words of what it reads back: a flip there would be no fault at all.
pub(crate) fn stored_at(buf: &Buffer, offset: usize) {
    stored_xor(buf, offset, 1);
}

/// [`stored_at`] with the byte at `offset` xored with `mask` rather than 1, for a byte
/// whose low bit the reader's checks would not see.
pub(crate) fn stored_xor(buf: &Buffer, offset: usize, mask: u8) {
    #[cfg(any(test, feature = "fault-inject"))]
    if inject::wrong_store_fires() {
        assert!(
            offset < buf.length(),
            "stored_at: offset {offset} past the buffer"
        );
        // SAFETY: a shared buffer longer than `offset`, and the command buffer that wrote
        // it has completed.
        unsafe { *buf.contents().cast::<u8>().as_ptr().add(offset) ^= mask };
    }
    #[cfg(not(any(test, feature = "fault-inject")))]
    let _ = (buf, offset, mask);
}

/// A readback of products names with this, after [`stored`], the `len` bytes of one
/// product that no spot check reads, so a test can leave them as scratch the kernel never
/// stored into: all zero ([`inject::Fault::ZeroStore`]). Outside tests and the
/// `fault-inject` feature it is nothing.
pub(crate) fn stored_zero(buf: &Buffer, offset: usize, len: usize) {
    #[cfg(any(test, feature = "fault-inject"))]
    if inject::zero_store_fires() {
        assert!(
            offset + len <= buf.length(),
            "stored_zero: {len} bytes at {offset} past the buffer"
        );
        // SAFETY: a shared buffer of at least `offset + len` bytes, and the command
        // buffer that wrote it has completed.
        unsafe { core::ptr::write_bytes(buf.contents().cast::<u8>().as_ptr().add(offset), 0, len) };
    }
    #[cfg(not(any(test, feature = "fault-inject")))]
    let _ = (buf, offset, len);
}

/// A readback of products by secret scalars names itself with this, after [`stored`]: its
/// products are `len` bytes each, three coordinates, and a test can put one of them, not the
/// identity, in place of all the others ([`inject::Fault::OtherProduct`]). Outside tests and
/// the `fault-inject` feature it is nothing.
pub(crate) fn stored_other(buf: &Buffer, len: usize) {
    #[cfg(any(test, feature = "fault-inject"))]
    if inject::other_product_fires() {
        // SAFETY: a shared buffer `length` bytes long, and the command buffer that wrote it
        // has completed.
        let all = unsafe {
            core::slice::from_raw_parts_mut(
                buf.contents().cast::<u8>().as_ptr(),
                buf.length() / len * len,
            )
        };
        let finite = |p: &&[u8]| p[len / 3 * 2..].iter().any(|b| *b != 0);
        if let Some(one) = all.chunks(len).find(finite).map(<[u8]>::to_vec) {
            all.chunks_mut(len).for_each(|p| p.copy_from_slice(&one));
        }
    }
    #[cfg(not(any(test, feature = "fault-inject")))]
    let _ = (buf, len);
}

/// The NSError text hanging off a failed command buffer, empty when there is none, with
/// the per-encoder execution states after it when the buffer was made with
/// [`command_buffer`] and Metal filed them.
fn error_text(cb: &CommandBufferRef) -> String {
    let Some(err) = cb.error() else {
        return String::new();
    };
    let mut text = format!(": {}", err.localizedDescription());
    // SAFETY: a constant NSString Metal exports.
    let key = unsafe { MTLCommandBufferEncoderInfoErrorKey };
    let Some(infos) = err.userInfo().objectForKey(key) else {
        return text;
    };
    let Ok(infos) = infos.downcast::<NSArray>() else {
        return text;
    };
    let n = infos.count();
    for i in 0..n {
        // SAFETY: the array under this key holds one MTLCommandBufferEncoderInfo per
        // encoder.
        let e: Retained<ProtocolObject<dyn MTLCommandBufferEncoderInfo>> =
            unsafe { Retained::cast_unchecked(infos.objectAtIndex(i)) };
        let state = match e.errorState() {
            MTLCommandEncoderErrorState::Unknown => "unknown",
            MTLCommandEncoderErrorState::Completed => "completed",
            MTLCommandEncoderErrorState::Affected => "affected",
            MTLCommandEncoderErrorState::Pending => "pending",
            MTLCommandEncoderErrorState::Faulted => "faulted",
            _ => "?",
        };
        text.push_str(if i == 0 { " (encoders: " } else { ", " });
        // `label` is bound as never null and comes back nil for an encoder nobody
        // labelled, which is every ceremony and FFT encoder; the binding would panic on
        // it, turning a refused buffer into a crash (seen once, in a power-16 prepare
        // under the timing harness), so the message is sent by hand.
        // SAFETY: `label` on an encoder info returns an autoreleased NSString or nil.
        let label: Option<Retained<NSString>> = unsafe { objc2::msg_send![&*e, label] };
        match label {
            Some(label) => text.push_str(&label.to_string()),
            None => text.push_str(&format!("encoder {i}")),
        }
        text.push_str(": ");
        text.push_str(state);
    }
    if n > 0 {
        text.push(')');
    }
    text
}

/// Commit already done by the caller: wait, then refuse to continue unless the GPU actually
/// completed the work. `context` names the dispatch, so a fault says which one died.
pub(crate) fn wait_ok(cb: &CommandBufferRef, context: &str) -> Result<(), ProveError> {
    let submitted = std::time::Instant::now();
    cb.waitUntilCompleted();
    // `G16_METAL_CB_TIMES=1` prints the driver's own GPU-busy window next to the wall
    // time the host waited. The gap between them is submission latency and host work,
    // which no amount of kernel tuning will remove, so the two numbers have to be read
    // together before anything is attributed to the kernels.
    if std::env::var_os("G16_METAL_CB_TIMES").is_some() {
        // All four are valid once the buffer has completed, which `waitUntilCompleted`
        // has just ensured.
        let gpu = (cb.GPUEndTime() - cb.GPUStartTime()) * 1e3;
        let kern = (cb.kernelEndTime() - cb.kernelStartTime()) * 1e3;
        // The window itself, on the driver's clock, places a buffer among the others:
        // two that overlap, or the idle time between two.
        eprintln!(
            "[cb] {context}: wall {:.2} ms  gpu {:.2} ms  kernel {:.2} ms  from {:.3} to {:.3} ms",
            submitted.elapsed().as_secs_f64() * 1e3,
            gpu,
            kern,
            cb.GPUStartTime() * 1e3,
            cb.GPUEndTime() * 1e3
        );
    }
    let status = cb.status();
    #[cfg(any(test, feature = "fault-inject"))]
    if inject::fires() {
        return Err(ProveError::device(
            "metal",
            FaultKind::Other,
            format!(
                "{context}: injected fault (status {})",
                crate::mtl::status_name(status)
            ),
        ));
    }
    #[cfg(any(test, feature = "fault-inject"))]
    if inject::ignored_fires() {
        return Err(ProveError::device(
            "metal",
            FaultKind::QueueRefused,
            format!("{context}: injected ErrorSubmissionsIgnored"),
        ));
    }
    if status == MTLCommandBufferStatus::Completed {
        return Ok(());
    }
    let text = error_text(cb);
    Err(ProveError::device(
        "metal",
        fault_kind(&text),
        format!(
            "{context}: command buffer did not complete (status {}){text}",
            crate::mtl::status_name(status),
        ),
    ))
}

/// Attempts at one submission before giving up, counting the first. The ceremony FFT's
/// contract: a macOS interactivity kill is a scheduling event, not an arithmetic one.
/// Eight, as `snarkrs-wgpu`'s sealed submissions: under two 2^22 proof loops beside two wgpu
/// ones and a probe, about one compute_h attempt in two was killed, and four attempts gave
/// up 13 of 161 proofs; eight gave up none of 320 in two such runs.
pub(crate) const RETRIES: u32 = 8;

/// Backoff before attempt `attempt` (from 1): 400, 800, then 1600 ms, so eight attempts
/// wait 9.2 s in all. The group FFT's whole-transform re-run (`fft.rs`) waits the same.
pub(crate) fn backoff(attempt: u32) -> std::time::Duration {
    std::time::Duration::from_millis(200 << attempt.min(3))
}

/// What the driver said about a refused submission, read from the `kIOGPU...` name in
/// its NSError text ([`error_text`]). The NSError code does not tell them apart (1 for a
/// kill and for a victim alike), and the text is not an API, so anything unrecognised is
/// [`FaultKind::Other`] and takes the blind retry.
///
/// `ImpactingInteractivity` (stopped so the display could have the GPU) and
/// `InnocentVictim` (discarded by the recovery from another buffer's hang) are
/// [`FaultKind::Interrupted`], `Hang` (this buffer was running when the GPU hung) is
/// [`FaultKind::Hang`], and `SubmissionsIgnored` (never run, because its queue had caused GPU
/// errors before) is [`FaultKind::QueueRefused`].
fn fault_kind(text: &str) -> FaultKind {
    if text.contains("ErrorSubmissionsIgnored") {
        FaultKind::QueueRefused
    } else if text.contains("ErrorImpactingInteractivity") || text.contains("ErrorInnocentVictim") {
        FaultKind::Interrupted
    } else if text.contains("ErrorHang") {
        FaultKind::Hang
    } else {
        FaultKind::Other
    }
}

/// A command queue that can be swapped for a fresh one.
///
/// After its buffers hang the GPU twice in a few seconds, macOS stops running a queue's
/// buffers at all: every one comes back `SubmissionsIgnored` at once, and waiting does
/// not end it (388 s and 16,412 refusals in the BUG-28 lane's h_probe, until it was
/// killed). The refusal sticks to the queue, not the process: a `snarkrs groth16 prove`
/// whose stages queue was ignored had its MSM queue's buffers run in the same second, and
/// an h_probe that swapped both refused queues had its next buffers run and every result
/// after it come back. A one-shot CLI gets fresh queues with its next process; a caller
/// holding a backend for its life did not, and every proof after the refusal failed. So
/// [`with_retry`] swaps the queue on that refusal and runs the attempt on the new one.
pub(crate) struct Queue {
    device: Device,
    current: Mutex<CommandQueue>,
}

/// A fresh queue on `device`.
fn new_queue(device: &DeviceRef) -> CommandQueue {
    crate::mtl::command_queue(device).expect("a Metal device gives a command queue")
}

impl Queue {
    pub(crate) fn new(device: &Device) -> Self {
        Self {
            device: device.clone(),
            current: Mutex::new(new_queue(device)),
        }
    }

    /// The queue to submit on now. A clone is a retain, so a swap does not pull it out
    /// from under an attempt still waiting on it.
    pub(crate) fn get(&self) -> CommandQueue {
        self.current
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    /// Replaces `refused` with a fresh queue, unless another thread already has.
    fn renew(&self, refused: &CommandQueueRef) {
        let mut current = self.current.lock().unwrap_or_else(|p| p.into_inner());
        if std::ptr::eq::<CommandQueueRef>(&**current, refused) {
            *current = new_queue(&self.device);
        }
    }
}

/// Runs `submit` on `queue` until it succeeds or [`RETRIES`] attempts have failed, and
/// returns the last error.
///
/// `submit` must be re-runnable from whatever a killed attempt left behind: it encodes
/// from inputs it does not write, and it has waited on every command buffer it committed
/// before it returns, so no dispatch of a failed attempt is still writing the scratch the
/// next one encodes against. It must commit only on the queue it is handed.
///
/// A kill, a victim, a hang and anything unrecognised are retried after [`backoff`]:
/// the failure means something else wants the GPU, and a genuine kernel fault fails
/// every attempt instead. A `SubmissionsIgnored` refusal is retried at once on a fresh
/// queue (see [`Queue`]); waiting would not help, since the old queue is never run
/// again.
///
/// Every failed attempt is reported on stderr with the thread that made it. A kill is rare
/// on a quiet machine (none in 100 runs of the concurrency test), so the line costs
/// nothing there, and on a busy one the retry rate is what an operator needs to see. It is
/// also what says whether a proof that later fails to verify went through a retry.
///
/// The proving path needs this as much as the ceremony. Four proofs sharing the device
/// had one of them killed in 10 of 20 runs of
/// `backend::tests::one_metal_circuit_proves_concurrently`, on circuits as small as
/// railgun-13x01, and on the gather, the transforms and the MSM batch alike.
pub(crate) fn with_retry<T>(
    queue: &Queue,
    mut submit: impl FnMut(&CommandQueueRef) -> Result<T, ProveError>,
) -> Result<T, ProveError> {
    let mut err = None;
    let mut wait = false;
    #[cfg(any(test, feature = "fault-inject"))]
    let quick = inject::quick();
    #[cfg(not(any(test, feature = "fault-inject")))]
    let quick = false;
    for attempt in 0..RETRIES {
        if wait && !quick {
            std::thread::sleep(backoff(attempt));
        }
        let q = queue.get();
        match submit(&q) {
            Ok(v) => return Ok(v),
            Err(e) => {
                #[cfg(any(test, feature = "fault-inject"))]
                inject::attempt_failed();
                let ignored = e.fault_kind() == Some(FaultKind::QueueRefused);
                let thread = std::thread::current();
                eprintln!(
                    "metal: attempt {} of {RETRIES} failed on thread {}: {e}{}",
                    attempt + 1,
                    thread.name().unwrap_or("unnamed"),
                    if ignored {
                        "; retrying on a new command queue"
                    } else {
                        ""
                    }
                );
                wait = !ignored;
                if !wait {
                    queue.renew(&q);
                }
                err = Some(e);
            }
        }
    }
    Err(err.expect("RETRIES is at least 1"))
}

/// Slots in a [`Seal`]'s word buffer. A slot is reused after this many submissions on
/// the same seal, and every submission is waited on inside the call that made it, so
/// the previous user of a slot is long finished; the epoch, not the slot, is what the
/// check compares, so a stale value in a reused slot is still a mismatch.
const SEAL_SLOTS: u32 = 1024;

/// The completion token of a submission: the slot its epoch was written to.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Token {
    slot: u32,
    epoch: u32,
}

/// One pipeline and one page of slots per kernel module, shared by every proof on it.
///
/// [`Self::encode`] takes the next epoch and encodes the one-thread dispatch that lands
/// it; [`Self::wait`] waits on the buffer and refuses it unless the slot holds the
/// epoch. The epoch is never 0, which is what a fresh slot holds, and it advances on
/// every submission from every thread, so two proofs in flight cannot share a token.
pub(crate) struct Seal {
    pipeline: ComputePipelineState,
    slots: Buffer,
    epoch: AtomicU32,
}

impl Seal {
    /// From a library that has `seal.metal` in it.
    pub(crate) fn new(device: &DeviceRef, library: &Library) -> Result<Self, ProveError> {
        let f = crate::mtl::function(library, "g16_seal").map_err(|e| ProveError::Backend {
            backend: "metal",
            reason: format!("kernel g16_seal missing: {e}"),
        })?;
        let pipeline = crate::mtl::pipeline(device, &f).map_err(|e| ProveError::Backend {
            backend: "metal",
            reason: format!("pipeline g16_seal: {e}"),
        })?;
        let slots = crate::alloc::shared(device, SEAL_SLOTS as usize * 4)?;
        Ok(Self {
            pipeline,
            slots,
            epoch: AtomicU32::new(0),
        })
    }

    /// The next submission's token.
    pub(crate) fn next(&self) -> Token {
        let mut epoch = self.epoch.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
        if epoch == 0 {
            epoch = self.epoch.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
        }
        Token {
            slot: epoch % SEAL_SLOTS,
            epoch,
        }
    }

    /// Encodes the token write. **Must be the last dispatch of the buffer's last compute
    /// encoder**, behind a memory barrier if the encoder is concurrent: a dispatch after
    /// it could be abandoned with the token already in place, and a concurrent one could
    /// still be running.
    pub(crate) fn encode_token(&self, enc: &ComputeCommandEncoderRef, token: Token) {
        #[cfg(any(test, feature = "fault-inject"))]
        if inject::cut_token() || inject::missing_token_fires() {
            return;
        }
        enc.setComputePipelineState(&self.pipeline);
        crate::mtl::set_buffer(enc, 0, &self.slots, 0);
        let words = [token.slot, token.epoch];
        crate::enc::set_params(enc, 1, &words);
        enc.dispatchThreads_threadsPerThreadgroup(crate::mtl::size(1), crate::mtl::size(1));
    }

    /// [`stored`] for an output the device reads on before the host has waited on it:
    /// `buf` is written by the dispatch just encoded, in a submission of `waits` command
    /// buffers, and work committed behind it reads `buf` first. A flip on the host
    /// after the wait would land behind that read, so an armed
    /// [`inject::Fault::WrongStore`] is encoded here instead, as a dispatch that
    /// overwrites the first word of `buf`. Outside tests and the `fault-inject` feature
    /// it is nothing.
    pub(crate) fn stored_ahead(&self, enc: &ComputeCommandEncoderRef, buf: &Buffer, waits: u32) {
        #[cfg(any(test, feature = "fault-inject"))]
        if inject::wrong_store_ahead_fires(waits) {
            enc.setComputePipelineState(&self.pipeline);
            crate::mtl::set_buffer(enc, 0, buf, 0);
            let words = [0u32, 0x9e37_79b9];
            crate::enc::set_params(enc, 1, &words);
            enc.dispatchThreads_threadsPerThreadgroup(crate::mtl::size(1), crate::mtl::size(1));
        }
        #[cfg(not(any(test, feature = "fault-inject")))]
        let _ = (enc, buf, waits);
    }

    /// [`Self::next`] and [`Self::encode_token`] in one.
    pub(crate) fn encode(&self, enc: &ComputeCommandEncoderRef) -> Token {
        let token = self.next();
        self.encode_token(enc, token);
        token
    }

    /// [`wait_ok`], then the token. A buffer that says `Completed` without its token is
    /// the same [`ProveError::Device`] a killed one is, so `with_retry` re-runs it.
    pub(crate) fn wait(
        &self,
        cb: &CommandBufferRef,
        token: Token,
        context: &str,
    ) -> Result<(), ProveError> {
        wait_ok(cb, context)?;
        // SAFETY: `slots` is a shared buffer of `SEAL_SLOTS` u32s and `slot` is below
        // that; the buffer that wrote it has completed.
        let got = unsafe {
            *self
                .slots
                .contents()
                .cast::<u32>()
                .as_ptr()
                .add(token.slot as usize)
        };
        #[cfg(any(test, feature = "fault-inject"))]
        let got = if inject::stale_fires() { !got } else { got };
        if got == token.epoch {
            return Ok(());
        }
        Err(ProveError::device(
            "metal",
            FaultKind::Aborted,
            format!(
                "{context}: command buffer completed (status {}) but its completion \
                 token is {got:#x}, this submission's is {:#x}: the GPU did not run it to \
                 its end{}",
                crate::mtl::status_name(cb.status()),
                token.epoch,
                error_text(cb)
            ),
        ))
    }
}

/// Fails chosen [`wait_ok`] calls on the current thread after the buffer has completed,
/// so a test can put a retry behind every submission of a proof and check the result is
/// unchanged. After a completed buffer every in-place dispatch has already run once, which
/// is the state a retry that skipped any re-initialisation would trip on.
///
/// A [`Fault::Stale`] leaves the status alone and corrupts the token [`Seal::wait`] reads
/// instead, at the same call index, so the check behind the status is exercised the same
/// way.
///
/// Neither of those runs a buffer partway. A cut ([`arm_cut`]) does: the chosen dispatch
/// is encoded at half its width, nothing after it in its command buffer is encoded, the
/// token included, so the wait refuses the buffer exactly as one the GPU stopped there,
/// and the retry then runs over whatever the half-run attempt left in the scratch. What
/// else is dropped is the [`Rest`]: the rest of that command buffer only, as an
/// interactivity kill of one buffer among several committed back to back, or the rest of
/// the attempt, as a GPU recovery that voids every buffer in flight.
///
/// A [`Fault::WrongStore`] is the one no token can see: status and token are left alone
/// and one byte of the output the host reads next is flipped (see [`super::stored`] and
/// [`super::stored_at`]), as a buffer the GPU reported complete with a value it did not
/// store. A [`Fault::ZeroStore`] is its twin for a readback of products: one product the
/// spot checks do not read is left all zero (see [`super::stored_zero`]), the identity a
/// buffer never stored into reads back as. Nothing here retries either; whether anything
/// downstream notices is the question they exist to ask.
///
/// The state is per thread: a fault armed here is reached by this thread's submissions
/// only, and a caller whose work goes to a pool must arm on the thread that submits.
/// The one second thread of a proof, the overlapped witness batch, is reached through
/// [`arm_handoff`] and [`arm_handoff_cut`] instead.
/// Exported as `snarkrs_metal::inject` under the `fault-inject` feature.
#[cfg(any(test, feature = "fault-inject"))]
pub mod inject {
    use std::cell::{Cell, RefCell};
    use std::sync::{Arc, Mutex};

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub enum Fault {
        /// `wait_ok` reports the buffer as not completed.
        Status,
        /// `wait_ok` reports a queue refusal that requires renewal.
        Ignored,
        /// The token `Seal::wait` reads does not match.
        Stale,
        /// The data dispatches run, but the completion token is not encoded.
        MissingToken,
        /// Status and token are good; one byte of the output read back next is not.
        WrongStore,
        /// Status and token are good; one product of the output read back next is all
        /// zero, as a store the kernel never made into zeroed scratch.
        ZeroStore,
        /// Status and token are good; every product of a secret scale but one is another
        /// point's, on the curve and wrong.
        OtherProduct,
    }

    /// What a cut drops after the dispatch it lands on.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub enum Rest {
        /// The rest of that command buffer; later buffers of the attempt run whole.
        Buffer,
        /// Every dispatch and token until `with_retry` sees the failure.
        Attempt,
    }

    thread_local! {
        static CALLS: Cell<u32> = const { Cell::new(0) };
        static FAIL: Cell<Option<(u32, Fault)>> = const { Cell::new(None) };
        /// Every call from `FAIL`'s index on, not just the one.
        static STICKY: Cell<bool> = const { Cell::new(false) };
        static FIRED: Cell<bool> = const { Cell::new(false) };
        /// Dispatches through `cb::dispatch_*` on this thread since the last arm.
        static DISPATCHES: Cell<u32> = const { Cell::new(0) };
        static CUT: Cell<Option<(u32, Rest)>> = const { Cell::new(None) };
        /// A cut has landed and not yet run its course: dispatches and tokens are dropped.
        static CUTTING: Cell<Option<Rest>> = const { Cell::new(None) };
        /// What [`arm_handoff`] armed for the next thread this one hands work to, and
        /// where that thread leaves its count.
        static HANDOFF: RefCell<Option<Handoff>> = const { RefCell::new(None) };
        static HANDED: RefCell<Option<Seen>> = const { RefCell::new(None) };
        /// `with_retry` skips its backoff, see [`quick_retries`].
        static QUICK: Cell<bool> = const { Cell::new(false) };
    }

    /// Retries on this thread, and on a thread it hands a fault to, without the
    /// backoff: an injected fault is no scheduling event, and a test that faults every
    /// submission of a constant-work proof in turn slept 0.4 s a retry.
    pub fn quick_retries(on: bool) {
        QUICK.set(on);
    }

    pub(super) fn quick() -> bool {
        QUICK.get()
    }

    /// A fault or a cut for the thread that adopts it, and the slot its calls and
    /// whether it fired go back through.
    pub struct Handoff {
        at: Option<(u32, Fault)>,
        sticky: bool,
        cut: Option<(u32, Rest)>,
        quick: bool,
        seen: Seen,
    }

    /// Where an adopting thread leaves its `wait_ok` calls, whether its fault fired and
    /// its dispatches.
    type Seen = Arc<Mutex<(u32, bool, u32)>>;

    /// The adopting thread's injector, armed as [`arm_handoff`] asked until this drops.
    pub struct Adopted(Option<Seen>);

    impl Drop for Adopted {
        fn drop(&mut self) {
            if let Some(seen) = self.0.take() {
                *seen.lock().unwrap_or_else(|e| e.into_inner()) = (calls(), fired(), dispatches());
                arm(None);
                quick_retries(false);
            }
        }
    }

    /// Arms `at` as [`arm_with`] does, on the next thread this one hands work to through
    /// [`handoff`] rather than on this one: the witness batch a proof from
    /// `OVERLAP_MIN_DOMAIN` up submits from a thread of its own. [`handed`] reads back
    /// what that thread saw. After [`arm`], which drops it.
    pub fn arm_handoff(at: Option<(u32, Fault)>, sticky: bool) {
        hand_off(at, sticky, None);
    }

    /// [`arm_cut`] on the next thread this one hands work to, as [`arm_handoff`].
    pub fn arm_handoff_cut(at: u32, rest: Rest) {
        hand_off(None, false, Some((at, rest)));
    }

    fn hand_off(at: Option<(u32, Fault)>, sticky: bool, cut: Option<(u32, Rest)>) {
        let seen = Arc::new(Mutex::new((0, false, 0)));
        HANDED.set(Some(Arc::clone(&seen)));
        HANDOFF.set(Some(Handoff {
            at,
            sticky,
            cut,
            quick: quick(),
            seen,
        }));
    }

    /// Taken by the thread that spawns the worker, for the worker to [`Handoff::adopt`], or by
    /// one that has another thread do the spawning, for that to [`pass_on`].
    pub fn handoff() -> Option<Handoff> {
        HANDOFF.take()
    }

    /// What [`arm_handoff`] armed on another thread, for the next worker of this one.
    pub fn pass_on(armed: Option<Handoff>) {
        HANDOFF.set(armed);
    }

    impl Handoff {
        pub(crate) fn adopt(this: Option<Self>) -> Adopted {
            Adopted(this.map(|h| {
                match h.cut {
                    Some((at, rest)) => arm_cut(at, rest),
                    None => arm_with(h.at, h.sticky),
                }
                quick_retries(h.quick);
                h.seen
            }))
        }
    }

    /// The `wait_ok` calls of the thread that adopted the last [`arm_handoff`], and
    /// whether its fault fired; zeros until that thread is done.
    pub fn handed() -> (u32, bool) {
        let (calls, fired, _) = handed_all();
        (calls, fired)
    }

    /// The dispatches of the thread that adopted the last [`arm_handoff`] or
    /// [`arm_handoff_cut`]; zero until that thread is done.
    pub fn handed_dispatches() -> u32 {
        handed_all().2
    }

    fn handed_all() -> (u32, bool, u32) {
        HANDED.with_borrow(|h| {
            h.as_ref().map_or((0, false, 0), |s| {
                *s.lock().unwrap_or_else(|e| e.into_inner())
            })
        })
    }

    #[cfg(test)]
    struct Reset;

    #[cfg(test)]
    impl Drop for Reset {
        fn drop(&mut self) {
            arm(None);
        }
    }

    #[test]
    fn faults_are_thread_local_and_reset_on_unwind() {
        arm(None);
        let failed = std::panic::catch_unwind(|| {
            let _reset = Reset;
            arm_with(Some((0, Fault::MissingToken)), true);
            assert!(missing_token_fires());
            std::thread::spawn(|| {
                assert!(!missing_token_fires());
                assert!(!fired());
            })
            .join()
            .unwrap();
            panic!("injected test failure");
        });
        assert!(failed.is_err());
        assert!(!missing_token_fires());
        assert!(!fired());
        assert_eq!(calls(), 0);
        assert_eq!(dispatches(), 0);
        assert_eq!(cut_dispatch(8), Some(8));
        arm(None);
    }

    /// Exercise every submission and dispatch, then exhaustion and reuse, against a CPU result.
    #[cfg(test)]
    pub(crate) fn check_replay<T: PartialEq + std::fmt::Debug>(
        queue: &super::Queue,
        mut run: impl FnMut() -> Result<T, snarkrs_groth16::ProveError>,
        want: &T,
    ) {
        let _reset = Reset;
        arm(None);
        assert_eq!(&run().unwrap(), want);
        let submissions = calls();
        let launches = dispatches();
        assert!(submissions > 0 && launches > 0);
        for fault in [
            Fault::Status,
            Fault::Ignored,
            Fault::Stale,
            Fault::MissingToken,
        ] {
            for at in 0..submissions {
                let before = queue.get();
                arm_with(Some((at, fault)), false);
                assert_eq!(&run().unwrap(), want, "submission {at}, {fault:?}");
                assert!(fired());
                assert_eq!(calls(), submissions + 1);
                assert_eq!(
                    !std::ptr::eq(&*before, &*queue.get()),
                    fault == Fault::Ignored
                );
            }
        }
        for rest in [Rest::Buffer, Rest::Attempt] {
            for at in 0..launches {
                arm_cut(at, rest);
                assert_eq!(&run().unwrap(), want, "dispatch {at}, {rest:?}");
                assert!(fired());
                assert_eq!(calls(), submissions + 1);
            }
        }
        for fault in [Fault::Ignored, Fault::MissingToken] {
            arm_with(Some((submissions - 1, fault)), true);
            assert!(matches!(
                run(),
                Err(snarkrs_groth16::ProveError::Device { .. })
            ));
            assert!(fired());
            assert_eq!(calls(), submissions - 1 + super::RETRIES);
            arm(None);
            assert_eq!(&run().unwrap(), want, "reuse after {fault:?} exhaustion");
        }
        arm(None);
    }

    /// Counts calls from zero again, and fails call `at` with a status fault if given.
    pub fn arm(at: Option<u32>) {
        arm_with(at.map(|n| (n, Fault::Status)), false);
    }

    /// Counts calls from zero again, and fails call `at` with `fault` if given; with
    /// `sticky`, every call from `at` on, so no retry can succeed. Drops a handoff and
    /// what it saw.
    pub fn arm_with(at: Option<(u32, Fault)>, sticky: bool) {
        HANDOFF.set(None);
        HANDED.set(None);
        CALLS.set(0);
        FAIL.set(at);
        STICKY.set(sticky);
        FIRED.set(false);
        DISPATCHES.set(0);
        CUT.set(None);
        CUTTING.set(None);
    }

    /// Counts from zero again and cuts the attempt at dispatch `at`, dropping `rest`.
    pub fn arm_cut(at: u32, rest: Rest) {
        arm(None);
        CUT.set(Some((at, rest)));
    }

    /// `wait_ok` calls on this thread since [`arm`].
    pub fn calls() -> u32 {
        CALLS.get()
    }

    /// Dispatches on this thread since [`arm`].
    pub fn dispatches() -> u32 {
        DISPATCHES.get()
    }

    /// Whether the armed call or cut was reached.
    pub fn fired() -> bool {
        FIRED.get()
    }

    /// The width a dispatch of `width` threads or groups is encoded at, or `None` for
    /// not at all.
    pub(super) fn cut_dispatch(width: usize) -> Option<usize> {
        let n = DISPATCHES.get();
        DISPATCHES.set(n + 1);
        if CUTTING.get().is_some() {
            return None;
        }
        match CUT.get() {
            Some((at, rest)) if n == at => {
                CUT.set(None);
                CUTTING.set(Some(rest));
                FIRED.set(true);
                Some(width / 2).filter(|w| *w > 0)
            }
            _ => Some(width),
        }
    }

    /// Whether the token of the buffer being sealed is dropped. A `Rest::Buffer` cut
    /// ends here; a `Rest::Attempt` one in [`attempt_failed`].
    pub(super) fn cut_token() -> bool {
        match CUTTING.get() {
            Some(Rest::Buffer) => {
                CUTTING.set(None);
                true
            }
            Some(Rest::Attempt) => true,
            None => false,
        }
    }

    /// `with_retry` saw an attempt fail: whatever a cut was still dropping, the retry
    /// runs whole.
    pub(super) fn attempt_failed() {
        CUTTING.set(None);
    }

    fn hits(n: u32, fault: Fault) -> bool {
        let hit = match FAIL.get() {
            Some((at, f)) if f == fault => n == at || (STICKY.get() && n > at),
            _ => false,
        };
        if hit {
            FIRED.set(true);
        }
        hit
    }

    pub(super) fn fires() -> bool {
        let n = CALLS.get();
        CALLS.set(n + 1);
        hits(n, Fault::Status)
    }

    pub(super) fn ignored_fires() -> bool {
        hits(CALLS.get().wrapping_sub(1), Fault::Ignored)
    }

    /// Encoding precedes the submission's `wait_ok` call.
    pub(super) fn missing_token_fires() -> bool {
        hits(CALLS.get(), Fault::MissingToken)
    }

    /// For the `wait_ok` call just made, which `Seal::wait` follows at once.
    pub(super) fn stale_fires() -> bool {
        hits(CALLS.get().wrapping_sub(1), Fault::Stale)
    }

    /// For the readback after the armed wait: the first one once that wait has been
    /// made, so a submission that waits on several buffers before it reads any of them
    /// (the H stages) is hit as a whole. Once unless sticky, so a retry that follows a
    /// downstream rejection reads clean output.
    pub(super) fn wrong_store_fires() -> bool {
        let hit = match FAIL.get() {
            Some((at, Fault::WrongStore)) => CALLS.get() > at && (STICKY.get() || !FIRED.get()),
            _ => false,
        };
        if hit {
            FIRED.set(true);
        }
        hit
    }

    /// [`wrong_store_fires`] for a [`Fault::ZeroStore`].
    pub(super) fn zero_store_fires() -> bool {
        let hit = match FAIL.get() {
            Some((at, Fault::ZeroStore)) => CALLS.get() > at && (STICKY.get() || !FIRED.get()),
            _ => false,
        };
        if hit {
            FIRED.set(true);
        }
        hit
    }

    /// [`wrong_store_fires`] for a [`Fault::OtherProduct`].
    pub(super) fn other_product_fires() -> bool {
        let hit = match FAIL.get() {
            Some((at, Fault::OtherProduct)) => CALLS.get() > at && (STICKY.get() || !FIRED.get()),
            _ => false,
        };
        if hit {
            FIRED.set(true);
        }
        hit
    }

    /// [`wrong_store_fires`] asked at encode time, for the output of a submission whose
    /// `waits` waits are all still to come: whether the readback after them would fire.
    pub(super) fn wrong_store_ahead_fires(waits: u32) -> bool {
        let hit = match FAIL.get() {
            Some((at, Fault::WrongStore)) => {
                CALLS.get() + waits > at && (STICKY.get() || !FIRED.get())
            }
            _ => false,
        };
        if hit {
            FIRED.set(true);
        }
        hit
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use objc2_metal::MTLCommandEncoder;

    /// The check on the real device, without the injector: a sealed buffer passes, and a
    /// token whose dispatch never ran is refused as a device fault.
    #[test]
    fn a_token_that_was_never_written_is_refused() {
        let device = crate::mtl::system_default().expect("no Metal device");
        let library = crate::mtl::library(&device, crate::kernels::SEAL_MSL)
            .unwrap_or_else(|e| panic!("MSL compile failed:\n{e}"));
        let seal = Seal::new(&device, &library).unwrap();
        let queue = new_queue(&device);
        objc2::rc::autoreleasepool(|_| {
            let cb = command_buffer(&queue);
            let enc = crate::mtl::encoder(&cb);
            let written = seal.encode(&enc);
            enc.endEncoding();
            cb.commit();
            seal.wait(&cb, written, "sealed").unwrap();
            // The next epoch, which no dispatch has written.
            let skipped = Token {
                slot: (written.epoch + 1) % SEAL_SLOTS,
                epoch: written.epoch + 1,
            };
            let err = seal.wait(&cb, skipped, "unsealed").unwrap_err();
            assert!(err.is_device_fault(), "{err}");
            assert!(err.to_string().contains("completion token"), "{err}");
        });
    }

    fn refused(status: &str) -> ProveError {
        ProveError::device(
            "metal",
            fault_kind(status),
            format!(
                "stages 0-1 (gather): command buffer did not complete (status Error): {status}"
            ),
        )
    }

    /// The four statuses as the driver words them, from the BUG-28 and BUG-29 burst logs.
    #[test]
    fn the_driver_statuses_are_told_apart() {
        for (status, want) in [
            (
                "Impacting Interactivity (0000000e:kIOGPUCommandBufferCallbackErrorImpactingInteractivity)",
                FaultKind::Interrupted,
            ),
            (
                "Discarded (victim of GPU error/recovery) (00000005:kIOGPUCommandBufferCallbackErrorInnocentVictim)",
                FaultKind::Interrupted,
            ),
            (
                "Caused GPU Hang Error (00000003:kIOGPUCommandBufferCallbackErrorHang)",
                FaultKind::Hang,
            ),
            (
                "Ignored (for causing prior/excessive GPU errors) (00000004:kIOGPUCommandBufferCallbackErrorSubmissionsIgnored)",
                FaultKind::QueueRefused,
            ),
            ("injected fault (status Completed)", FaultKind::Other),
        ] {
            assert_eq!(refused(status).fault_kind(), Some(want), "{status}");
        }
    }

    /// An ignored submission is retried at once on a new queue; a kill keeps the queue
    /// and backs off.
    #[test]
    fn an_ignored_submission_is_retried_on_a_new_queue() {
        let device = crate::mtl::system_default().expect("no Metal device");
        let queue = Queue::new(&device);
        for (status, renews) in [
            (
                "Ignored (for causing prior/excessive GPU errors) (00000004:kIOGPUCommandBufferCallbackErrorSubmissionsIgnored)",
                true,
            ),
            (
                "Impacting Interactivity (0000000e:kIOGPUCommandBufferCallbackErrorImpactingInteractivity)",
                false,
            ),
        ] {
            let mut seen: Vec<*const CommandQueueRef> = Vec::new();
            let start = std::time::Instant::now();
            with_retry(&queue, |q| {
                seen.push(q);
                if seen.len() == 1 {
                    Err(refused(status))
                } else {
                    Ok(())
                }
            })
            .unwrap();
            assert_eq!(seen.len(), 2);
            assert_eq!(seen[0] != seen[1], renews, "{status}");
            assert_eq!(start.elapsed() < backoff(1), renews, "{status}");
        }
    }
}
