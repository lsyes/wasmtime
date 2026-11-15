//! LoongArch64-specific definitions of architecture-specific functions in Wasmtime.

#[inline]
pub fn get_stack_pointer() -> usize {
    let stack_pointer: usize;
    unsafe {
        core::arch::asm!(
            "addi.d {}, $sp, 0",
            out(reg) stack_pointer,
            options(nostack, nomem),
        );
    }
    stack_pointer
}

pub unsafe fn get_next_older_pc_from_fp(fp: usize) -> usize {
    // The return address is saved just above the saved frame pointer.
    unsafe { *(fp as *mut usize).offset(1) }
}

pub unsafe fn resume_to_exception_handler(
    pc: usize,
    sp: usize,
    fp: usize,
    payload1: usize,
    payload2: usize,
) -> ! {
    unsafe {
        core::arch::asm!(
            "addi.d $sp, {}, 0",
            "addi.d $fp, {}, 0",
            "jirl $zero, {}, 0",
            in(reg) sp,
            in(reg) fp,
            in(reg) pc,
            in("$r4") payload1,
            in("$r5") payload2,
            options(nostack, nomem, noreturn),
        );
    }
}

// The current frame pointer points to the next older frame pointer.
pub const NEXT_OLDER_FP_FROM_FP_OFFSET: usize = 0;

// SP of the caller is FP in the callee plus the size of the FP/RA pair.
pub const NEXT_OLDER_SP_FROM_FP_OFFSET: usize = 16;

pub fn assert_fp_is_aligned(fp: usize) {
    assert_eq!(fp % 16, 0, "stack should always be aligned to 16");
}
