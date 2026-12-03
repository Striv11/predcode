//! Raw C-ABI exports for the WebAssembly build (no wasm-bindgen).
//!
//! Models live on the Rust heap and are addressed by an opaque pointer handed to JS.
//! Every function validates its arguments and returns an error value instead of panicking,
//! because a panic across the C boundary would abort the whole WASM instance.
//!
//! Lifecycle: `pc_new` → (`pc_observe` | `pc_predict` | `pc_reset`)* → `pc_free`.
//! Probability buffers are allocated by JS via `pc_alloc_f32` and released with `pc_free_f32`.

use crate::model::{Config, Model};

/// Create a model. Returns null for invalid arguments (`vocab < 2`, `hidden < 1`, or too large).
#[no_mangle]
pub extern "C" fn pc_new(vocab: u32, hidden: u32, seed: u32, lr: f32) -> *mut Model {
    if vocab < 2 || hidden < 1 || vocab > 4096 || hidden > 4096 || !lr.is_finite() || lr <= 0.0 {
        return std::ptr::null_mut();
    }
    let mut cfg = Config::new(vocab as usize, hidden as usize);
    cfg.seed = seed as u64;
    cfg.lr = lr;
    Box::into_raw(Box::new(Model::new(cfg)))
}

/// Free a model created by `pc_new`. Null is ignored.
///
/// # Safety
/// `m` must be null or a pointer from `pc_new` that has not been freed already.
#[no_mangle]
pub unsafe extern "C" fn pc_free(m: *mut Model) {
    if !m.is_null() {
        drop(Box::from_raw(m));
    }
}

/// Observe one symbol; returns its surprisal in bits, or -1.0 on a null handle / bad symbol.
///
/// # Safety
/// `m` must be null or a live pointer from `pc_new`.
#[no_mangle]
pub unsafe extern "C" fn pc_observe(m: *mut Model, sym: u32, learn: u32) -> f32 {
    match m.as_mut() {
        Some(model) if (sym as usize) < model.config().vocab => {
            model.observe(sym as usize, learn != 0).surprisal
        }
        _ => -1.0,
    }
}

/// Write the next-symbol distribution (`vocab` floats) to `out`. Returns the count, or 0 on error.
///
/// # Safety
/// `m` must be null or live; `out` must be null or valid for `vocab` f32 writes.
#[no_mangle]
pub unsafe extern "C" fn pc_predict(m: *const Model, out: *mut f32) -> u32 {
    match (m.as_ref(), out.is_null()) {
        (Some(model), false) => {
            let p = model.predict();
            std::ptr::copy_nonoverlapping(p.as_ptr(), out, p.len());
            p.len() as u32
        }
        _ => 0,
    }
}

/// Write the hidden state (`which == 0`) or the latest per-unit state error (`which == 1`)
/// to `out` (`hidden` floats). Returns the count, or 0 on a bad handle, null `out` or `which`.
///
/// # Safety
/// `m` must be null or live; `out` must be null or valid for `hidden` f32 writes.
#[no_mangle]
pub unsafe extern "C" fn pc_internals(m: *const Model, which: u32, out: *mut f32) -> u32 {
    let (Some(model), false) = (m.as_ref(), out.is_null()) else {
        return 0;
    };
    let src = match which {
        0 => model.state(),
        1 => model.state_errors(),
        _ => return 0,
    };
    std::ptr::copy_nonoverlapping(src.as_ptr(), out, src.len());
    src.len() as u32
}

/// Forget the running state but keep the learned weights.
///
/// # Safety
/// `m` must be null or a live pointer from `pc_new`.
#[no_mangle]
pub unsafe extern "C" fn pc_reset(m: *mut Model) {
    if let Some(model) = m.as_mut() {
        model.reset_state();
    }
}

/// Allocate room for `n` f32 values in WASM memory (for `pc_predict` output). Null if `n == 0`.
#[no_mangle]
pub extern "C" fn pc_alloc_f32(n: u32) -> *mut f32 {
    if n == 0 || n > 1 << 20 {
        return std::ptr::null_mut();
    }
    let mut v = vec![0.0f32; n as usize].into_boxed_slice();
    let p = v.as_mut_ptr();
    std::mem::forget(v);
    p
}

/// Release a buffer from `pc_alloc_f32`; `n` must be the same count.
///
/// # Safety
/// `p` must be null or come from `pc_alloc_f32(n)` and not be freed twice.
#[no_mangle]
pub unsafe extern "C" fn pc_free_f32(p: *mut f32, n: u32) {
    if !p.is_null() {
        drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(
            p, n as usize,
        )));
    }
}
