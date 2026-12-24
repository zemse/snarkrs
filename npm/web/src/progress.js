// The `onProgress` events of `Prover.load` and `Prover.prove`.

/// Refuses an `onProgress` that is not a function, before any work starts.
export function listener(onProgress) {
  if (onProgress != null && typeof onProgress !== 'function') {
    throw new TypeError('onProgress must be a function');
  }
}

/// Calls the listener. What it throws is logged and dropped, so it cannot fail a proof.
export function emit(onProgress, event) {
  try {
    onProgress?.(event);
  } catch (e) {
    console.error('onProgress threw:', e);
  }
}

/// `report(stage)` for one call: an event as each stage starts, with the time since the call.
export function reporter(phase, onProgress) {
  listener(onProgress);
  const t0 = performance.now();
  const report = (stage) => emit(onProgress, { phase, stage, elapsedMs: performance.now() - t0 });
  report.on = onProgress != null;
  return report;
}
