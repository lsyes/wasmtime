//! Cache maintenance on LoongArch64 Linux.
//!
//! LoongArch does not require a syscall to synchronize the instruction cache:
//! the `ibar` instruction invalidates the local core's instruction cache and
//! pipeline.

use std::ffi::c_void;
use wasmtime_core::error::Result;

pub(crate) fn clear_cache(_ptr: *const c_void, _len: usize) -> Result<()> {
    unsafe {
        core::arch::asm!("ibar 0", options(nostack, nomem));
    }
    Ok(())
}
