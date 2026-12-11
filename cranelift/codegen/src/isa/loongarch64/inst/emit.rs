//! LoongArch64 ISA: binary code emission.

use crate::binemit::CodeOffset;
use crate::ir::{AtomicRmwOp, MemFlags, TrapCode};
use crate::isa::loongarch64::inst::*;
use crate::machinst::{MachBuffers, StackMapEmitter};
use cranelift_control::ControlPlane;

pub struct EmitInfo {
    #[allow(dead_code)]
    shared_flag: settings::Flags,
    #[allow(dead_code)]
    isa_flags: crate::isa::loongarch64::settings::Flags,
}

impl EmitInfo {
    pub(crate) fn new(
        shared_flag: settings::Flags,
        isa_flags: crate::isa::loongarch64::settings::Flags,
    ) -> Self {
        Self {
            shared_flag,
            isa_flags,
        }
    }
}

/// State carried between emissions of a sequence of instructions.
#[derive(Default, Clone, Debug)]
pub struct EmitState {
    /// Tracks user stack maps for safepoint instructions.
    stack_maps: StackMapEmitter<Inst>,

    /// Only used during fuzz-testing.
    ctrl_plane: ControlPlane,

    frame_layout: FrameLayout,

    /// Offset of the return address of the call currently being emitted, for
    /// post-call debug tags.
    post_call_debug_tag_offset: Option<CodeOffset>,
}

impl MachInstEmitState<Inst> for EmitState {
    fn new(
        abi: &Callee<crate::isa::loongarch64::abi::LoongArch64MachineDeps>,
        ctrl_plane: ControlPlane,
    ) -> Self {
        EmitState {
            stack_maps: StackMapEmitter::default(),
            ctrl_plane,
            frame_layout: abi.frame_layout().clone(),
            post_call_debug_tag_offset: None,
        }
    }

    fn stack_map_emitter(&mut self) -> &mut StackMapEmitter<Inst> {
        &mut self.stack_maps
    }

    fn ctrl_plane_mut(&mut self) -> &mut ControlPlane {
        &mut self.ctrl_plane
    }

    fn take_ctrl_plane(self) -> ControlPlane {
        self.ctrl_plane
    }

    fn frame_layout(&self) -> &FrameLayout {
        &self.frame_layout
    }

    fn post_call_debug_tag_offset_mut(&mut self) -> &mut Option<CodeOffset> {
        &mut self.post_call_debug_tag_offset
    }
}

/// Emit a `lu12i.w`/`ori`/`lu32i.d`/`lu52i.d` sequence materializing `value` in
/// `rd`.  This is the shortest sequence for the value.
pub(crate) fn emit_load_imm(sink: &mut MachBuffers<Inst>, rd: Writable<Reg>, value: u64) {
    let rd = rd.to_reg();
    if value == 0 {
        sink.put4(enc_rri12(
            alu_rri12_base(AluOPRRI::AddiD),
            rd,
            zero_reg(),
            0,
        ));
        return;
    }
    if let Some(imm) = Imm12::maybe_from_i64(value as i64) {
        sink.put4(enc_rri12(
            alu_rri12_base(AluOPRRI::AddiD),
            rd,
            zero_reg(),
            imm.bits(),
        ));
        return;
    }

    let sext32 = (value as u32 as i32) as i64 as u64;
    let lo = (value & 0xfff) as u32;
    let hi20 = ((value >> 12) & 0xf_ffff) as u32;
    sink.put4(enc_ri20(alu_imm20_base(AluOPRRImm20::Lu12iW), rd, hi20));
    if lo != 0 {
        sink.put4(enc_rri12(alu_rri12_base(AluOPRRI::Ori), rd, rd, lo));
    }
    if sext32 != value {
        let lo20 = ((value >> 32) & 0xf_ffff) as u32;
        sink.put4(enc_ri20(alu_imm20_base(AluOPRRImm20::Lu32iD), rd, lo20));
        let top = ((value >> 52) & 0xfff) as u32;
        let sign = ((value >> 51) & 1) as u32;
        let top_sign_ext = if sign != 0 { 0xfff } else { 0 };
        if top != top_sign_ext {
            sink.put4(enc_rri12(alu_rri12_base(AluOPRRI::Lu52iD), rd, rd, top));
        }
    }
}

/// Emit the code to materialize `mem`'s address in `rd`.
fn emit_materialize_addr(
    sink: &mut MachBuffers<Inst>,
    state: &mut EmitState,
    rd: Writable<Reg>,
    mem: &AMode,
) {
    let base = mem.get_base_register();
    let offset = mem.get_offset_with_state(state);
    if let Some(base) = base {
        if let Some(imm) = Imm12::maybe_from_i64(offset) {
            sink.put4(enc_rri12(
                alu_rri12_base(AluOPRRI::AddiD),
                rd.to_reg(),
                base,
                imm.bits(),
            ));
        } else {
            emit_load_imm(sink, rd, offset as u64);
            sink.put4(enc_rrr(
                alu_rrr_base(AluOPRRR::AddD),
                rd.to_reg(),
                base,
                rd.to_reg(),
            ));
        }
        return;
    }

    // No base register: this must be a label / constant.
    let off = sink.cur_offset();
    let rd = rd.to_reg();
    match mem {
        AMode::Const(constant) => {
            // Emit the two halves of the PC-relative address materialization
            // as separate constant references.  This lets `MachBuffers` place
            // the constant either inline (a label use in the text buffer) or
            // in a separate constant pool (a relocation against the read-only
            // data buffer).
            sink.use_constant(off, *constant, Reloc::LArchPcalaHi20, 0);
            sink.use_constant(off + 4, *constant, Reloc::LArchPcalaLo12, 0);
        }
        AMode::Label(label) => {
            sink.use_label_at_offset(off, *label, LabelUse::Pcala32);
        }
        _ => panic!("AMode without base or label"),
    }
    sink.put4(enc_ri20(alu_imm20_base(AluOPRRImm20::Pcaddu12i), rd, 0));
    sink.put4(enc_rri12(alu_rri12_base(AluOPRRI::AddiD), rd, rd, 0));
}

/// Emit a load, handling out-of-range offsets and PC-relative addresses.
fn emit_load(sink: &mut MachBuffers<Inst>, state: &mut EmitState, inst: &Inst) {
    let Inst::Load {
        rd,
        op,
        from,
        flags,
    } = inst
    else {
        unreachable!()
    };
    let base = from.get_base_register();
    let offset = from.get_offset_with_state(state);
    match (base, Imm12::maybe_from_i64(offset)) {
        (Some(base), Some(imm)) => {
            if let Some(tc) = flags.trap_code() {
                sink.add_trap(tc);
            }
            sink.put4(enc_load_store(
                load_base(*op),
                rd.to_reg(),
                base,
                imm.bits(),
            ));
        }
        (Some(base), None) => {
            let tmp = writable_spilltmp_reg();
            emit_load_imm(sink, tmp, offset as u64);
            sink.put4(enc_rrr(
                alu_rrr_base(AluOPRRR::AddD),
                tmp.to_reg(),
                base,
                tmp.to_reg(),
            ));
            if let Some(tc) = flags.trap_code() {
                sink.add_trap(tc);
            }
            sink.put4(enc_load_store(load_base(*op), rd.to_reg(), tmp.to_reg(), 0));
        }
        (None, _) => {
            let tmp = writable_spilltmp_reg();
            emit_materialize_addr(sink, state, tmp, from);
            if let Some(tc) = flags.trap_code() {
                sink.add_trap(tc);
            }
            sink.put4(enc_load_store(load_base(*op), rd.to_reg(), tmp.to_reg(), 0));
        }
    }
}

fn emit_store(sink: &mut MachBuffers<Inst>, state: &mut EmitState, inst: &Inst) {
    let Inst::Store { to, op, flags, src } = inst else {
        unreachable!()
    };
    let base = to.get_base_register();
    let offset = to.get_offset_with_state(state);
    match (base, Imm12::maybe_from_i64(offset)) {
        (Some(base), Some(imm)) => {
            if let Some(tc) = flags.trap_code() {
                sink.add_trap(tc);
            }
            sink.put4(enc_load_store(store_base(*op), *src, base, imm.bits()));
        }
        (Some(base), None) => {
            let tmp = writable_spilltmp_reg();
            emit_load_imm(sink, tmp, offset as u64);
            sink.put4(enc_rrr(
                alu_rrr_base(AluOPRRR::AddD),
                tmp.to_reg(),
                base,
                tmp.to_reg(),
            ));
            if let Some(tc) = flags.trap_code() {
                sink.add_trap(tc);
            }
            sink.put4(enc_load_store(store_base(*op), *src, tmp.to_reg(), 0));
        }
        (None, _) => {
            let tmp = writable_spilltmp_reg();
            emit_materialize_addr(sink, state, tmp, to);
            if let Some(tc) = flags.trap_code() {
                sink.add_trap(tc);
            }
            sink.put4(enc_load_store(store_base(*op), *src, tmp.to_reg(), 0));
        }
    }
}

/// Emit a vector load (`vld`) or store (`vst`) of `op`, handling out-of-range
/// offsets and PC-relative addresses.
fn emit_vec_load(
    sink: &mut MachBuffers<Inst>,
    state: &mut EmitState,
    rd: Writable<Reg>,
    flags: MemFlagsData,
    from: &AMode,
    op: u32,
) {
    let (base, offset) = emit_vec_mem_base(sink, state, from);
    if let Some(tc) = flags.trap_code() {
        sink.add_trap(tc);
    }
    debug_assert!(Imm12::maybe_from_i64(offset).is_some());
    sink.put4(enc_vld_st(op, reg_enc(rd.to_reg()), reg_enc(base), offset as u32));
}

fn emit_vec_store(
    sink: &mut MachBuffers<Inst>,
    state: &mut EmitState,
    flags: MemFlagsData,
    src: Reg,
    to: &AMode,
    op: u32,
) {
    let (base, offset) = emit_vec_mem_base(sink, state, to);
    if let Some(tc) = flags.trap_code() {
        sink.add_trap(tc);
    }
    debug_assert!(Imm12::maybe_from_i64(offset).is_some());
    sink.put4(enc_vld_st(op, reg_enc(src), reg_enc(base), offset as u32));
}

/// Compute a base register and a 12-bit-encodable offset for a vector
/// load/store.  Out-of-range offsets are materialized into the scratch
/// register with a 64-bit constant load and an add.
fn emit_vec_mem_base(
    sink: &mut MachBuffers<Inst>,
    state: &mut EmitState,
    mem: &AMode,
) -> (Reg, i64) {
    let base = mem.get_base_register();
    let offset = mem.get_offset_with_state(state);
    match (base, Imm12::maybe_from_i64(offset)) {
        (Some(base), Some(imm)) => (base, i64::from(imm.bits())),
        (Some(base), None) => {
            let tmp = writable_spilltmp_reg();
            emit_load_imm(sink, tmp, offset as u64);
            sink.put4(enc_rrr(
                alu_rrr_base(AluOPRRR::AddD),
                tmp.to_reg(),
                base,
                tmp.to_reg(),
            ));
            (tmp.to_reg(), 0)
        }
        (None, _) => {
            let tmp = writable_spilltmp_reg();
            emit_materialize_addr(sink, state, tmp, mem);
            (tmp.to_reg(), 0)
        }
    }
}

impl MachInstEmit for Inst {
    type State = EmitState;
    type Info = EmitInfo;

    fn emit(&self, sink: &mut MachBuffers<Inst>, emit_info: &Self::Info, state: &mut EmitState) {
        let _ = emit_info;
        let start_off = sink.cur_offset();
        self.emit_impl(sink, emit_info, state);
        // `br_table`, calls, and tail calls emit their own islands and can
        // legitimately exceed the fixed worst-case bound.
        let own_island = matches!(
            self,
            Inst::BrTable { .. }
                | Inst::Call { .. }
                | Inst::CallInd { .. }
                | Inst::ReturnCall { .. }
                | Inst::ReturnCallInd { .. }
                | Inst::EmitIsland { .. }
        );
        if !own_island {
            let end = sink.cur_offset();
            debug_assert!(
                end - start_off <= Inst::worst_case_size(),
                "{self:?}: emitted {} bytes, worst case {}",
                end - start_off,
                Inst::worst_case_size()
            );
        }
    }

    fn pretty_print_inst(&self, _state: &mut Self::State) -> String {
        self.to_string()
    }
}

impl Inst {
    fn emit_impl(&self, sink: &mut MachBuffers<Inst>, emit_info: &EmitInfo, state: &mut EmitState) {
        let _ = emit_info;
        match self {
            Inst::Nop => sink.put4(0x0340_0000),
            Inst::LoadInlineConst { rd, ty, imm } => {
                if ty.is_float() {
                    emit_load_imm(sink, writable_spilltmp_reg(), *imm);
                    let base = match *ty {
                        F32 => 0x0114_a400, // movgr2fr.w
                        F64 => 0x0114_a800, // movgr2fr.d
                        _ => panic!("unsupported float constant type {ty}"),
                    };
                    sink.put4(enc_rr(base, rd.to_reg(), spilltmp_reg()));
                } else {
                    let bits = ty.bits();
                    let mut value = *imm;
                    if bits < 64 {
                        // Canonicalize small integer constants to their
                        // sign-extended 64-bit representation.
                        let shift = 64 - bits;
                        value = (((value << shift) as i64) >> shift) as u64;
                    }
                    emit_load_imm(sink, *rd, value);
                }
            }
            Inst::AluRRR {
                alu_op,
                rd,
                rs1,
                rs2,
            } => {
                sink.put4(enc_rrr(alu_rrr_base(*alu_op), rd.to_reg(), *rs1, *rs2));
            }
            Inst::AluRRImm12 {
                alu_op,
                rd,
                rs,
                imm,
            } => {
                sink.put4(enc_rri12(
                    alu_rri12_base(*alu_op),
                    rd.to_reg(),
                    *rs,
                    imm.bits(),
                ));
            }
            Inst::AluRRShift {
                alu_op,
                rd,
                rs,
                imm,
            } => {
                let mask = match alu_op {
                    AluOPRRShift::SlliW
                    | AluOPRRShift::SrliW
                    | AluOPRRShift::SraiW
                    | AluOPRRShift::RotriW => 0x1f,
                    _ => 0x3f,
                };
                sink.put4(enc_rr_imm(
                    alu_rrshift_base(*alu_op),
                    rd.to_reg(),
                    *rs,
                    u32::from(*imm) & mask,
                ));
            }
            Inst::AluRRImm20 { alu_op, rd, imm } => {
                sink.put4(enc_ri20(alu_imm20_base(*alu_op), rd.to_reg(), imm.bits()));
            }
            Inst::AluBitfield {
                alu_op,
                rd,
                rs,
                msb,
                lsb,
            } => {
                let (msb, lsb) = (u32::from(*msb), u32::from(*lsb));
                assert!(msb < 64 && lsb < 64 && msb >= lsb);
                if matches!(alu_op, AluBitfieldOP::BstrinsW | AluBitfieldOP::BstrpickW) {
                    assert!(msb < 32 && lsb < 32);
                }
                sink.put4(enc_bitfield(
                    bitfield_base(*alu_op),
                    rd.to_reg(),
                    *rs,
                    msb,
                    lsb,
                ));
            }
            Inst::AluRRRShift {
                alu_op,
                rd,
                rs1,
                rs2,
                shift,
            } => {
                assert!((1..=4).contains(shift), "alsl shift {shift} out of range");
                sink.put4(enc_alsl(
                    alu_rrrshift_base(*alu_op),
                    rd.to_reg(),
                    *rs1,
                    *rs2,
                    u32::from(*shift),
                ));
            }
            Inst::UnaryRR { alu_op, rd, rs } => {
                sink.put4(enc_rr(unary_base(*alu_op), rd.to_reg(), *rs));
            }
            Inst::FpuRRR {
                alu_op,
                ty,
                rd,
                rs1,
                rs2,
            } => {
                sink.put4(enc_rrr(fpu_rrr_base(*alu_op, *ty), rd.to_reg(), *rs1, *rs2));
            }
            Inst::FpuRR { alu_op, ty, rd, rs } => {
                sink.put4(enc_rr(fpu_rr_base(*alu_op, *ty), rd.to_reg(), *rs));
            }
            Inst::FpuRRRR {
                alu_op,
                ty,
                rd,
                rs1,
                rs2,
                rs3,
            } => {
                let base = fpu_rrrr_base(*alu_op, *ty);
                let enc = base
                    | reg_enc(rd.to_reg())
                    | (reg_enc(*rs1) << 5)
                    | (reg_enc(*rs2) << 10)
                    | (reg_enc(*rs3) << 15);
                sink.put4(enc);
            }
            Inst::Fcmp {
                cond,
                ty,
                rd,
                rs1,
                rs2,
            } => {
                let (rs1, rs2) = match cond {
                    FpuCond::Cugt => (*rs2, *rs1),
                    FpuCond::Cuge => (*rs2, *rs1),
                    _ => (*rs1, *rs2),
                };
                let base = fpucond_base(*cond, *ty);
                let enc = base | (reg_enc(rs1) << 5) | (reg_enc(rs2) << 10);
                sink.put4(enc);
                // Materialize fcc0 into the destination GPR.
                sink.put4(0x0114_dc00 | reg_enc(rd.to_reg()));
            }
            Inst::Bitcast { rd, rs, from, to } => {
                let base = match (*from, *to) {
                    (I32, F32) => 0x0114_a400, // movgr2fr.w
                    (I64, F64) => 0x0114_a800, // movgr2fr.d
                    (F32, I32) => 0x0114_b400, // movfr2gr.s
                    (F64, I64) => 0x0114_b800, // movfr2gr.d
                    _ => panic!("unsupported bitcast {from} -> {to}"),
                };
                sink.put4(enc_rr(base, rd.to_reg(), *rs));
            }
            Inst::Select { rd, cond, rs1, rs2 } => {
                let tmp = spilltmp_reg();
                // `maskeqz rd, rj, rk` keeps `rj` when `rk` is nonzero;
                // `masknez rd, rj, rk` keeps `rj` when `rk` is zero.
                // tmp = cond != 0 ? rs1 : 0
                sink.put4(enc_rrr(alu_rrr_base(AluOPRRR::MaskEqz), tmp, *rs1, *cond));
                // rd = cond == 0 ? rs2 : 0
                sink.put4(enc_rrr(
                    alu_rrr_base(AluOPRRR::MaskNez),
                    rd.to_reg(),
                    *rs2,
                    *cond,
                ));
                sink.put4(enc_rrr(
                    alu_rrr_base(AluOPRRR::Or),
                    rd.to_reg(),
                    rd.to_reg(),
                    tmp,
                ));
            }
            Inst::FminMax {
                ty,
                is_min,
                rd,
                rs1,
                rs2,
            } => {
                // CLIF's `fmin`/`fmax` propagate NaNs, while the base ISA's
                // FMIN/FMAX return the non-NaN operand when one input is NaN.
                // Check both inputs and substitute a canonical NaN if either
                // one is NaN; FMIN/FMAX already implement the signed-zero and
                // ordering rules for non-NaN inputs.
                let label_nan = sink.get_label();
                let label_done = sink.get_label();
                emit_fcmp(sink, *ty, FpuCond::Cun, *rs1, *rs1);
                emit_branch_fcc(sink, label_nan, true);
                emit_fcmp(sink, *ty, FpuCond::Cun, *rs2, *rs2);
                emit_branch_fcc(sink, label_nan, true);
                let op = if *is_min {
                    FpuOPRRR::Fmin
                } else {
                    FpuOPRRR::Fmax
                };
                sink.put4(enc_rrr(fpu_rrr_base(op, *ty), rd.to_reg(), *rs1, *rs2));
                emit_b(sink, label_done);
                sink.bind_label(label_nan, &mut state.ctrl_plane);
                let (bits, mov) = match *ty {
                    F32 => (0x7fc0_0000u64, 0x0114_9400u32), // canonical f32 NaN
                    F64 => (0x7ff8_0000_0000_0000u64, 0x0114_9800u32),
                    _ => panic!("unsupported fmin/fmax type {ty}"),
                };
                emit_fconst(sink, *ty, bits, fscratch());
                sink.put4(enc_rr(mov, rd.to_reg(), fscratch()));
                sink.bind_label(label_done, &mut state.ctrl_plane);
            }
            Inst::FpuSelect {
                ty,
                rd,
                cond,
                rs1,
                rs2,
            } => {
                let tmp = spilltmp_reg();
                // Normalize cond to 0/1 for movgr2cf.
                sink.put4(enc_rrr(
                    alu_rrr_base(AluOPRRR::Sltu),
                    tmp,
                    zero_reg(),
                    *cond,
                ));
                // movgr2cf $fcc0, tmp
                sink.put4(0x0114_d800 | (reg_enc(tmp) << 5));
                // fsel.<ty> rd, rs1, rs2, fcc0
                let base = match *ty {
                    F32 => 0x0d00_0000,
                    F64 => 0x0d00_0000,
                    _ => panic!("unsupported fsel type {ty}"),
                };
                // `fsel rd, rj, rk, fcc` selects `rj` when `fcc` is clear and
                // `rk` when it is set, so the operands are swapped relative to
                // the (cond ? rs1 : rs2) convention.
                sink.put4(
                    base | reg_enc(rd.to_reg()) | (reg_enc(*rs2) << 5) | (reg_enc(*rs1) << 10),
                );
            }
            inst @ Inst::Load { .. } => emit_load(sink, state, inst),
            inst @ Inst::Store { .. } => emit_store(sink, state, inst),
            Inst::Args { .. } | Inst::Rets { .. } => {}
            Inst::Ret => {
                sink.put4(enc_jirl(zero_reg(), link_reg(), 0));
            }
            Inst::Extend {
                rd,
                rn,
                signed,
                from_bits,
                to_bits,
            } => {
                let rd = rd.to_reg();
                let (from_bits, to_bits) = (u32::from(*from_bits), u32::from(*to_bits));
                assert!(from_bits < to_bits && to_bits <= 64);
                if *signed {
                    match from_bits {
                        8 => sink.put4(enc_rr(unary_base(UnaryOP::ExtWB), rd, *rn)),
                        16 => sink.put4(enc_rr(unary_base(UnaryOP::ExtWH), rd, *rn)),
                        32 if to_bits == 64 => {
                            // slli.w rd, rn, 0 sign-extends the low 32 bits.
                            sink.put4(enc_rr_imm(
                                alu_rrshift_base(AluOPRRShift::SlliW),
                                rd,
                                *rn,
                                0,
                            ));
                        }
                        32 => sink.put4(enc_rrr(alu_rrr_base(AluOPRRR::Or), rd, *rn, zero_reg())),
                        _ => panic!("unsupported sign extension {from_bits}->{to_bits}"),
                    }
                } else {
                    match from_bits {
                        8 => sink.put4(enc_rri12(alu_rri12_base(AluOPRRI::Andi), rd, *rn, 0xff)),
                        16 => sink.put4(enc_bitfield(
                            bitfield_base(AluBitfieldOP::BstrpickD),
                            rd,
                            *rn,
                            15,
                            0,
                        )),
                        32 => sink.put4(enc_bitfield(
                            bitfield_base(AluBitfieldOP::BstrpickD),
                            rd,
                            *rn,
                            31,
                            0,
                        )),
                        _ => panic!("unsupported zero extension {from_bits}->{to_bits}"),
                    }
                }
            }
            Inst::Call { info } => {
                sink.add_reloc(Reloc::LArchBranch26, &info.dest, 0);
                let start = sink.cur_offset();
                sink.put4(enc_b(OP_BL, 0));
                let _ = start;

                if let Some(s) = state.stack_maps.take(sink) {
                    let offset = sink.cur_offset();
                    state.stack_maps.push(sink, &state.frame_layout, offset, s);
                }

                if let Some(try_call) = info.try_call_info.as_ref() {
                    sink.add_try_call_site(
                        Some(state.frame_layout.sp_to_fp()),
                        try_call.exception_handlers(&state.frame_layout),
                    );
                } else {
                    sink.add_call_site();
                }
                state.post_call_debug_tag_offset = Some(sink.cur_offset());

                let callee_pop_size = i32::try_from(info.callee_pop_size).unwrap();
                if callee_pop_size > 0 {
                    for inst in LoongArch64MachineDeps::gen_sp_reg_adjust(-callee_pop_size) {
                        inst.emit(sink, emit_info, state);
                    }
                }

                if info.patchable {
                    sink.add_patchable_call_site(4);
                } else {
                    info.emit_retval_loads::<LoongArch64MachineDeps, _, _>(
                        state.frame_layout().stackslots_size,
                        |inst| inst.emit(sink, emit_info, state),
                        |needed_space| Some(Inst::EmitIsland { needed_space }),
                    );
                }

                if let Some(try_call) = info.try_call_info.as_ref() {
                    Inst::Jal {
                        label: try_call.continuation,
                    }
                    .emit(sink, emit_info, state);
                }
            }
            Inst::CallInd { info } => {
                sink.put4(enc_jirl(link_reg(), info.dest, 0));

                if let Some(s) = state.stack_maps.take(sink) {
                    let offset = sink.cur_offset();
                    state.stack_maps.push(sink, &state.frame_layout, offset, s);
                }

                if let Some(try_call) = info.try_call_info.as_ref() {
                    sink.add_try_call_site(
                        Some(state.frame_layout.sp_to_fp()),
                        try_call.exception_handlers(&state.frame_layout),
                    );
                } else {
                    sink.add_call_site();
                }
                state.post_call_debug_tag_offset = Some(sink.cur_offset());

                let callee_pop_size = i32::try_from(info.callee_pop_size).unwrap();
                if callee_pop_size > 0 {
                    for inst in LoongArch64MachineDeps::gen_sp_reg_adjust(-callee_pop_size) {
                        inst.emit(sink, emit_info, state);
                    }
                }

                info.emit_retval_loads::<LoongArch64MachineDeps, _, _>(
                    state.frame_layout().stackslots_size,
                    |inst| inst.emit(sink, emit_info, state),
                    |needed_space| Some(Inst::EmitIsland { needed_space }),
                );

                if let Some(try_call) = info.try_call_info.as_ref() {
                    Inst::Jal {
                        label: try_call.continuation,
                    }
                    .emit(sink, emit_info, state);
                }
            }
            Inst::ReturnCall { info } => {
                emit_return_call_common_sequence(sink, emit_info, state, info);
                sink.add_call_site();
                sink.add_reloc(Reloc::LArchBranch26, &info.dest, 0);
                sink.put4(enc_b(OP_B, 0));
            }
            Inst::ReturnCallInd { info } => {
                emit_return_call_common_sequence(sink, emit_info, state, info);
                sink.add_call_site();
                sink.put4(enc_jirl(zero_reg(), info.dest, 0));
            }
            Inst::TrapIf { cmp, trap_code } => {
                let label_end = sink.get_label();
                Inst::CondBr {
                    taken: CondBrTarget::Label(label_end),
                    not_taken: CondBrTarget::Fallthrough,
                    kind: cmp.inverse(),
                }
                .emit(sink, emit_info, state);
                Inst::Udf {
                    trap_code: *trap_code,
                }
                .emit(sink, emit_info, state);
                sink.bind_label(label_end, &mut state.ctrl_plane);
            }
            Inst::Jal { label } => {
                let start = sink.cur_offset();
                sink.use_label_at_offset(start, *label, LabelUse::Branch26);
                sink.add_uncond_branch(start, start + 4, *label);
                sink.put4(enc_b(OP_B, 0));
            }
            Inst::CondBr {
                taken,
                not_taken,
                kind,
            } => match (taken, not_taken) {
                (CondBrTarget::Label(l), CondBrTarget::Fallthrough) => {
                    emit_cond_branch(sink, state, *kind, *l);
                }
                (CondBrTarget::Fallthrough, CondBrTarget::Label(l)) => {
                    emit_cond_branch(sink, state, kind.inverse(), *l);
                }
                (CondBrTarget::Label(l1), CondBrTarget::Label(l2)) => {
                    emit_cond_branch(sink, state, *kind, *l1);
                    let start = sink.cur_offset();
                    sink.use_label_at_offset(start, *l2, LabelUse::Branch26);
                    sink.add_uncond_branch(start, start + 4, *l2);
                    sink.put4(enc_b(OP_B, 0));
                }
                (CondBrTarget::Fallthrough, CondBrTarget::Fallthrough) => {}
            },
            Inst::LoadExtName { rd, name, offset } => {
                // Materialize the symbol address using a PC-relative
                // pcaddu12i/addi.d pair.
                let start = sink.cur_offset();
                sink.add_reloc(Reloc::LArchPcalaHi20, &**name, *offset);
                sink.put4(enc_ri20(
                    alu_imm20_base(AluOPRRImm20::Pcaddu12i),
                    rd.to_reg(),
                    0,
                ));
                sink.add_reloc(Reloc::LArchPcalaLo12, &**name, *offset);
                sink.put4(enc_rri12(
                    alu_rri12_base(AluOPRRI::AddiD),
                    rd.to_reg(),
                    rd.to_reg(),
                    0,
                ));
                let _ = start;
            }
            Inst::LoadAddr { rd, mem } => {
                emit_materialize_addr(sink, state, *rd, mem);
            }
            Inst::Mov { rd, rm, ty } => {
                if ty.is_vector() {
                    // `vor.v vd, vj, vj`
                    sink.put4(enc_vvv(
                        vec_alu_rrr_base(VecALUOp::Or, VecLane::B),
                        reg_enc(rd.to_reg()),
                        reg_enc(*rm),
                        reg_enc(*rm),
                    ));
                } else if ty.is_float() {
                    let base = match *ty {
                        F32 => 0x0114_9400,
                        F64 => 0x0114_9800,
                        _ => panic!("unsupported mov type {ty}"),
                    };
                    sink.put4(enc_rr(base, rd.to_reg(), *rm));
                } else {
                    sink.put4(enc_rrr(
                        alu_rrr_base(AluOPRRR::Or),
                        rd.to_reg(),
                        *rm,
                        zero_reg(),
                    ));
                }
            }
            Inst::MovFromPReg { rd, rm } => {
                let rm = Reg::from(*rm);
                sink.put4(enc_rrr(
                    alu_rrr_base(AluOPRRR::Or),
                    rd.to_reg(),
                    rm,
                    zero_reg(),
                ));
            }
            Inst::Fence { .. } => {
                // Full barrier.
                sink.put4(enc_dbar(0));
            }
            Inst::AtomicLoad { rd, ty, p } => {
                sink.put4(enc_dbar(0));
                Inst::gen_load(*rd, AMode::RegOffset(*p, 0), *ty, MemFlagsData::new())
                    .emit(sink, emit_info, state);
                sink.put4(enc_dbar(0));
            }
            Inst::AtomicStore { src, ty, p } => {
                sink.put4(enc_dbar(0));
                Inst::gen_store(AMode::RegOffset(*p, 0), *src, *ty, MemFlagsData::new())
                    .emit(sink, emit_info, state);
                sink.put4(enc_dbar(0));
            }
            Inst::AtomicRmwLoop {
                op,
                dst,
                t0,
                t1,
                ty,
                p,
                x,
            } => {
                emit_atomic_rmw_loop(sink, emit_info, state, *op, *dst, *t0, *t1, *ty, *p, *x);
            }
            Inst::AtomicCas {
                dst,
                t0,
                t1,
                ty,
                p,
                expected,
                new,
            } => {
                emit_atomic_cas(sink, state, *dst, *t0, *t1, *ty, *p, *expected, *new);
            }
            Inst::AtomicRmwAm { op, dst, ty, p, x } => {
                let base = match (*ty, *op) {
                    (I8, AtomicRmwOp::Xchg) => OP_AMSWAP_B,
                    (I16, AtomicRmwOp::Xchg) => OP_AMSWAP_H,
                    (I8, AtomicRmwOp::Add | AtomicRmwOp::Sub) => OP_AMADD_B,
                    (I16, AtomicRmwOp::Add | AtomicRmwOp::Sub) => OP_AMADD_H,
                    _ => unreachable!("AtomicRmwAm with {ty:?} {op:?}"),
                };
                sink.put4(enc_dbar(0));
                let value = if *op == AtomicRmwOp::Sub {
                    sink.put4(enc_rrr(
                        alu_rrr_base(AluOPRRR::SubW),
                        spilltmp_reg(),
                        zero_reg(),
                        *x,
                    ));
                    spilltmp_reg()
                } else {
                    *x
                };
                sink.put4(enc_rrr(base, dst.to_reg(), *p, value));
                sink.put4(enc_dbar(0));
                emit_atomic_zext(sink, *dst, dst.to_reg(), *ty);
            }
            Inst::AtomicCasAm {
                dst,
                ty,
                p,
                expected,
                new,
            } => {
                let base = match *ty {
                    I8 => OP_AMCAS_B,
                    I16 => OP_AMCAS_H,
                    I32 => OP_AMCAS_W,
                    I64 => OP_AMCAS_D,
                    _ => unreachable!("AtomicCasAm with {ty:?}"),
                };
                // `amcas rd, rk, rj`: rd is the expected value on entry and
                // the old value on exit, rk is the replacement, rj the address.
                sink.put4(enc_dbar(0));
                sink.put4(enc_rrr(
                    alu_rrr_base(AluOPRRR::Or),
                    dst.to_reg(),
                    *expected,
                    zero_reg(),
                ));
                sink.put4(enc_rrr(base, dst.to_reg(), *p, *new));
                sink.put4(enc_dbar(0));
            }
            Inst::Ebreak => {
                sink.put4(enc_break(0));
            }
            Inst::Udf { trap_code } => {
                sink.add_trap(*trap_code);
                sink.put_data(Inst::TRAP_OPCODE);
            }
            Inst::StackLimitJump { limit, handler } => {
                // bgeu $sp, limit, .ok ; b handler ; .ok:
                let ok = sink.get_label();
                Inst::CondBr {
                    taken: CondBrTarget::Label(ok),
                    not_taken: CondBrTarget::Fallthrough,
                    kind: IntegerCompare {
                        kind: IntCC::UnsignedGreaterThanOrEqual,
                        rs1: stack_reg(),
                        rs2: *limit,
                    },
                }
                .emit(sink, emit_info, state);
                sink.add_reloc(Reloc::LArchBranch26, &**handler, 0);
                sink.put4(enc_b(OP_B, 0));
                sink.bind_label(ok, &mut state.ctrl_plane);
            }
            Inst::Jirl { rd, base, offset } => {
                sink.put4(enc_jirl(rd.to_reg(), *base, *offset));
            }
            Inst::BrTable {
                index,
                tmp1,
                tmp2,
                default,
                targets,
            } => {
                let n = targets.len() as u64;
                // Zero-extend the index to 64 bits.
                sink.put4(enc_bitfield(
                    bitfield_base(AluBitfieldOP::BstrpickD),
                    tmp1.to_reg(),
                    *index,
                    31,
                    0,
                ));
                // Bounds check.
                emit_load_imm(sink, *tmp2, n);
                Inst::CondBr {
                    taken: CondBrTarget::Label(*default),
                    not_taken: CondBrTarget::Fallthrough,
                    kind: IntegerCompare {
                        kind: IntCC::UnsignedGreaterThanOrEqual,
                        rs1: tmp1.to_reg(),
                        rs2: tmp2.to_reg(),
                    },
                }
                .emit(sink, emit_info, state);

                // Compute the address of the table entry:
                //   tmp2 = pc + (index << 2)
                let pc = sink.cur_offset();
                sink.put4(enc_ri20(
                    alu_imm20_base(AluOPRRImm20::Pcaddu12i),
                    tmp2.to_reg(),
                    0,
                ));
                sink.put4(enc_rr_imm(
                    alu_rrshift_base(AluOPRRShift::SlliD),
                    tmp1.to_reg(),
                    tmp1.to_reg(),
                    2,
                ));
                sink.put4(enc_rrr(
                    alu_rrr_base(AluOPRRR::AddD),
                    tmp2.to_reg(),
                    tmp2.to_reg(),
                    tmp1.to_reg(),
                ));
                // Jump to the table entry.  `tmp2` currently holds
                // `pc + 4*index`, where `pc` is the address of the
                // `pcaddu12i`; the jump table starts 16 bytes after it (three
                // more instructions, including this `jirl`).
                sink.put4(enc_jirl(zero_reg(), tmp2.to_reg(), 16));
                let _ = pc;

                // Emit the jump table: one 4-byte `b` per target.
                for target in targets.iter() {
                    let start = sink.cur_offset();
                    sink.use_label_at_offset(start, *target, LabelUse::Branch26);
                    sink.put4(enc_b(OP_B, 0));
                }
            }
            Inst::RawData { data } => {
                sink.put_data(data);
            }
            Inst::LabelAddress { dst, label } => {
                let off = sink.cur_offset();
                sink.use_label_at_offset(off, *label, LabelUse::Pcala32);
                sink.put4(enc_ri20(
                    alu_imm20_base(AluOPRRImm20::Pcaddu12i),
                    dst.to_reg(),
                    0,
                ));
                sink.put4(enc_rri12(
                    alu_rri12_base(AluOPRRI::AddiD),
                    dst.to_reg(),
                    dst.to_reg(),
                    0,
                ));
            }
            Inst::Popcnt { rd, rs, ty } => emit_popcnt(sink, rd.to_reg(), *rs, *ty),
            Inst::StackProbeLoop {
                guard_size,
                probe_count,
                tmp,
            } => {
                let step = writable_spilltmp_reg();
                emit_load_imm(
                    sink,
                    step,
                    (u64::from(*guard_size)) * (u64::from(*probe_count)),
                );
                emit_load_imm(sink, *tmp, u64::from(*guard_size));

                let loop_start = sink.get_label();
                let done = sink.get_label();
                sink.bind_label(loop_start, &mut state.ctrl_plane);
                Inst::CondBr {
                    taken: CondBrTarget::Label(done),
                    not_taken: CondBrTarget::Fallthrough,
                    kind: IntegerCompare {
                        kind: IntCC::UnsignedLessThanOrEqual,
                        rs1: step.to_reg(),
                        rs2: tmp.to_reg(),
                    },
                }
                .emit(sink, emit_info, state);
                // addr = sp - step
                sink.put4(enc_rrr(
                    alu_rrr_base(AluOPRRR::SubD),
                    spilltmp_reg2(),
                    stack_reg(),
                    step.to_reg(),
                ));
                sink.put4(enc_load_store(
                    store_base(StoreOP::StB),
                    zero_reg(),
                    spilltmp_reg2(),
                    0,
                ));
                sink.put4(enc_rrr(
                    alu_rrr_base(AluOPRRR::SubD),
                    step.to_reg(),
                    step.to_reg(),
                    tmp.to_reg(),
                ));
                let start = sink.cur_offset();
                sink.use_label_at_offset(start, loop_start, LabelUse::Branch26);
                sink.put4(enc_b(OP_B, 0));
                sink.bind_label(done, &mut state.ctrl_plane);
            }
            Inst::SequencePoint => {}
            Inst::Unwind { inst } => {
                sink.add_unwind(inst.clone());
            }
            Inst::DummyUse { .. } => {}
            Inst::CvtFloatToInt {
                rd,
                rs,
                from,
                to,
                signed,
                saturating,
                trap,
            } => emit_cvt_float_to_int(
                sink,
                state,
                rd.to_reg(),
                *rs,
                *from,
                *to,
                *signed,
                *saturating,
                *trap,
            ),
            Inst::CvtIntToFloat {
                rd,
                rs,
                from,
                to,
                signed,
            } => emit_cvt_int_to_float(sink, state, rd.to_reg(), *rs, *from, *to, *signed),
            Inst::EmitIsland { needed_space } => {
                // Emit a jump around the island so that constants and traps
                // placed here are never executed as instructions.  This
                // mirrors the AArch64 and RISC-V backends.
                if sink.island_needed(*needed_space) {
                    let jump_around = sink.get_label();
                    Inst::Jal { label: jump_around }.emit(sink, emit_info, state);
                    sink.emit_island(*needed_space + 4, &mut state.ctrl_plane);
                    sink.bind_label(jump_around, &mut state.ctrl_plane);
                }
            }
            Inst::VecAluRRR {
                op,
                lane,
                rd,
                rs1,
                rs2,
            } => {
                sink.put4(enc_vvv(
                    vec_alu_rrr_base(*op, *lane),
                    reg_enc(rd.to_reg()),
                    reg_enc(*rs1),
                    reg_enc(*rs2),
                ));
            }
            Inst::VecAluRR { op, lane, rd, rs } => {
                sink.put4(enc_vv(
                    vec_alu_rr_base(*op, *lane),
                    reg_enc(rd.to_reg()),
                    reg_enc(*rs),
                ));
            }
            Inst::VecAluRRImm {
                op,
                lane,
                rd,
                rs,
                imm,
            } => {
                sink.put4(enc_vv_imm(
                    vec_alu_rri_base(*op, *lane),
                    reg_enc(rd.to_reg()),
                    reg_enc(*rs),
                    u32::from(*imm),
                ));
            }
            Inst::VecLaneImm {
                op,
                lane,
                rd,
                rs,
                imm,
            } => {
                sink.put4(enc_vv_imm(
                    vec_lane_imm_base(*op, *lane),
                    reg_enc(rd.to_reg()),
                    reg_enc(*rs),
                    u32::from(*imm),
                ));
            }
            Inst::VecShufB {
                rd, rs1, rs2, mask,
            } => {
                sink.put4(enc_vvvv(
                    OP_VSHUF_B,
                    reg_enc(rd.to_reg()),
                    reg_enc(*rs1),
                    reg_enc(*rs2),
                    reg_enc(*mask),
                ));
            }
            Inst::VecBitsel {
                rd, rs1, rs2, mask,
            } => {
                sink.put4(enc_vvvv(
                    OP_VBITSEL,
                    reg_enc(rd.to_reg()),
                    reg_enc(*rs1),
                    reg_enc(*rs2),
                    reg_enc(*mask),
                ));
            }
            Inst::VecDemoteLow { rd, rs, zero } => {
                // `vfcvt.s.d vd, vj, vk`: the low lanes come from `vk`, the
                // high lanes from `vj`.
                sink.put4(enc_vvv(
                    0x7146_8000,
                    reg_enc(rd.to_reg()),
                    reg_enc(*zero),
                    reg_enc(*rs),
                ));
            }
            Inst::VecPromoteLow { rd, rs } => {
                sink.put4(enc_vv(0x729d_f000, reg_enc(rd.to_reg()), reg_enc(*rs)));
            }
            Inst::VecHAddW {
                rd,
                rs,
                lane,
                signed,
            } => {
                // `vhaddw.<wide>.<narrow> vd, vj, vk` takes the even lanes from
                // `vj` and the odd lanes from `vk`; pass the source twice to
                // get the pairwise sum of one vector.
                sink.put4(enc_vvv(
                    vec_haddw_base(*lane, *signed),
                    reg_enc(rd.to_reg()),
                    reg_enc(*rs),
                    reg_enc(*rs),
                ));
            }
            Inst::VecCvtRZ {
                rd,
                rs,
                to,
                from,
                signed,
            } => {
                sink.put4(enc_vv(
                    vec_cvt_rz_base(*to, *from, *signed),
                    reg_enc(rd.to_reg()),
                    reg_enc(*rs),
                ));
            }
            Inst::VecCvtIntToFloat {
                rd,
                rs,
                to,
                from,
                signed,
            } => {
                sink.put4(enc_vv(
                    vec_cvt_int_to_float_base(*to, *from, *signed),
                    reg_enc(rd.to_reg()),
                    reg_enc(*rs),
                ));
            }
            Inst::VecWiden {
                rd,
                rs,
                lane,
                high,
                signed,
            } => {
                let base = vec_widen_base(*lane, *high, *signed);
                if *high {
                    sink.put4(enc_vv(base, reg_enc(rd.to_reg()), reg_enc(*rs)));
                } else {
                    // `vsllwil.<wide>.<narrow> vd, vj, 0`
                    sink.put4(enc_vv_imm(base, reg_enc(rd.to_reg()), reg_enc(*rs), 0));
                }
            }
            Inst::VecFAluRRR {
                op,
                lane,
                rd,
                rs1,
                rs2,
            } => {
                sink.put4(enc_vvv(
                    vec_falu_rrr_base(*op, *lane),
                    reg_enc(rd.to_reg()),
                    reg_enc(*rs1),
                    reg_enc(*rs2),
                ));
            }
            Inst::VecFAluRR { op, lane, rd, rs } => {
                sink.put4(enc_vv(
                    vec_falu_rr_base(*op, *lane),
                    reg_enc(rd.to_reg()),
                    reg_enc(*rs),
                ));
            }
            Inst::VecFma {
                lane,
                rd,
                rs1,
                rs2,
                rs3,
            } => {
                sink.put4(enc_vvvv(
                    vec_fma_base(*lane),
                    reg_enc(rd.to_reg()),
                    reg_enc(*rs1),
                    reg_enc(*rs2),
                    reg_enc(*rs3),
                ));
            }
            Inst::VecInsGpr {
                rd,
                vec,
                val,
                lane,
                idx,
            } => {
                debug_assert_eq!(val.class(), regalloc2::RegClass::Int);
                // `vinsgr2vr` modifies the destination in place, so first copy
                // the input vector.
                sink.put4(enc_vvv(
                    vec_alu_rrr_base(VecALUOp::Or, VecLane::B),
                    reg_enc(rd.to_reg()),
                    reg_enc(*vec),
                    reg_enc(*vec),
                ));
                sink.put4(enc_vv_imm(
                    vec_ins_gpr_base(*lane),
                    reg_enc(rd.to_reg()),
                    reg_enc(*val),
                    u32::from(*idx),
                ));
            }
            Inst::VecPickGpr {
                rd,
                rs,
                lane,
                signed,
                idx,
            } => {
                let base = vec_pick_gpr_base(*lane, *signed);
                sink.put4(enc_vv_imm(
                    base,
                    reg_enc(rd.to_reg()),
                    reg_enc(*rs),
                    u32::from(*idx),
                ));
            }
            Inst::VecReplGpr { rd, rs, lane } => {
                debug_assert_eq!(rs.class(), regalloc2::RegClass::Int);
                sink.put4(enc_vv(
                    vec_repl_gpr_base(*lane),
                    reg_enc(rd.to_reg()),
                    reg_enc(*rs),
                ));
            }
            Inst::VecReplLane { rd, rs, lane, idx } => {
                sink.put4(enc_vv_imm(
                    vec_lane_imm_base(VecLaneImmOp::Replvei, *lane),
                    reg_enc(rd.to_reg()),
                    reg_enc(*rs),
                    u32::from(*idx),
                ));
            }
            Inst::VecLoad { rd, flags, from } => {
                emit_vec_load(sink, state, *rd, *flags, from, OP_VLD);
            }
            Inst::VecStore { to, flags, src } => {
                emit_vec_store(sink, state, *flags, *src, to, OP_VST);
            }
            Inst::VecLoadX {
                rd,
                base,
                index,
                flags,
            } => {
                if let Some(tc) = flags.trap_code() {
                    sink.add_trap(tc);
                }
                sink.put4(enc_vldx_stx(
                    OP_VLDX,
                    reg_enc(rd.to_reg()),
                    reg_enc(*base),
                    reg_enc(*index),
                ));
            }
            Inst::VecStoreX {
                base,
                index,
                src,
                flags,
            } => {
                if let Some(tc) = flags.trap_code() {
                    sink.add_trap(tc);
                }
                sink.put4(enc_vldx_stx(
                    OP_VSTX,
                    reg_enc(*src),
                    reg_enc(*base),
                    reg_enc(*index),
                ));
            }
            Inst::VecLoadRepl {
                rd,
                lane,
                flags,
                from,
            } => {
                let (base, offset) = emit_vec_mem_base(sink, state, from);
                if let Some(tc) = flags.trap_code() {
                    sink.add_trap(tc);
                }
                let (op, shift) = vec_load_repl_base(*lane);
                let off = offset >> shift;
                sink.put4(enc_vld_st(
                    op,
                    reg_enc(rd.to_reg()),
                    reg_enc(base),
                    off as u32,
                ));
            }
            Inst::VecStoreLane {
                to,
                src,
                lane,
                idx,
                flags,
            } => {
                let (base, offset) = emit_vec_mem_base(sink, state, to);
                if let Some(tc) = flags.trap_code() {
                    sink.add_trap(tc);
                }
                let (op, shift) = vec_store_lane_base(*lane);
                let off = offset >> shift;
                sink.put4(enc_vstelm(
                    op,
                    reg_enc(*src),
                    reg_enc(base),
                    off as u32,
                    u32::from(*idx),
                ));
            }
            Inst::VecConst { rd, constant } => {
                let mem = AMode::Const(*constant);
                emit_materialize_addr(sink, state, writable_spilltmp_reg(), &mem);
                sink.put4(enc_vld_st(
                    OP_VLD,
                    reg_enc(rd.to_reg()),
                    reg_enc(spilltmp_reg()),
                    0,
                ));
            }
            Inst::VecFCmp {
                cond,
                lane,
                rd,
                rs1,
                rs2,
            } => {
                let swap = matches!(
                    cond,
                    VecFCmpCond::Gt
                        | VecFCmpCond::Ge
                        | VecFCmpCond::Ugt
                        | VecFCmpCond::Uge
                );
                let op = vec_fcmp_base(*cond, *lane);
                let (a, b) = if swap { (*rs2, *rs1) } else { (*rs1, *rs2) };
                sink.put4(enc_vvv(op, reg_enc(rd.to_reg()), reg_enc(a), reg_enc(b)));
            }
        }
    }
}

fn emit_cond_branch(
    sink: &mut MachBuffers<Inst>,
    state: &mut EmitState,
    kind: IntegerCompare,
    label: MachLabel,
) {
    let _ = state;
    // Prefer the compact zero-comparison forms (B21) when possible.
    if is_zero_reg(kind.rs2) {
        match kind.kind {
            IntCC::Equal => {
                let off = sink.cur_offset();
                sink.use_label_at_offset(off, label, LabelUse::Branch21);
                sink.put4(enc_cond21_zero(OP_BEQZ, kind.rs1, 0));
                return;
            }
            IntCC::NotEqual => {
                let off = sink.cur_offset();
                sink.use_label_at_offset(off, label, LabelUse::Branch21);
                sink.put4(enc_cond21_zero(OP_BNEZ, kind.rs1, 0));
                return;
            }
            _ => {}
        }
    }
    let base = match kind.kind {
        IntCC::Equal => OP_BEQ,
        IntCC::NotEqual => OP_BNE,
        IntCC::SignedLessThan => OP_BLT,
        IntCC::SignedGreaterThanOrEqual => OP_BGE,
        IntCC::UnsignedLessThan => OP_BLTU,
        IntCC::UnsignedGreaterThanOrEqual => OP_BGEU,
        // Normalize the remaining conditions by swapping the operands.
        IntCC::SignedGreaterThan => {
            let off = sink.cur_offset();
            sink.use_label_at_offset(off, label, LabelUse::Branch16);
            sink.put4(enc_cond16(OP_BLT, kind.rs2, kind.rs1, 0));
            return;
        }
        IntCC::SignedLessThanOrEqual => {
            let off = sink.cur_offset();
            sink.use_label_at_offset(off, label, LabelUse::Branch16);
            sink.put4(enc_cond16(OP_BGE, kind.rs2, kind.rs1, 0));
            return;
        }
        IntCC::UnsignedGreaterThan => {
            let off = sink.cur_offset();
            sink.use_label_at_offset(off, label, LabelUse::Branch16);
            sink.put4(enc_cond16(OP_BLTU, kind.rs2, kind.rs1, 0));
            return;
        }
        IntCC::UnsignedLessThanOrEqual => {
            let off = sink.cur_offset();
            sink.use_label_at_offset(off, label, LabelUse::Branch16);
            sink.put4(enc_cond16(OP_BGEU, kind.rs2, kind.rs1, 0));
            return;
        }
    };
    let off = sink.cur_offset();
    sink.use_label_at_offset(off, label, LabelUse::Branch16);
    sink.put4(enc_cond16(base, kind.rs1, kind.rs2, 0));
}

fn emit_popcnt(sink: &mut MachBuffers<Inst>, rd: Reg, rs: Reg, ty: Type) {
    if ty.bits() <= 32 {
        // Zero-extend just the bits of the value's type: the SWAR sequence
        // below then counts exactly the bits within the declared width.
        sink.put4(enc_bitfield(
            bitfield_base(AluBitfieldOP::BstrpickD),
            spilltmp_reg2(),
            rs,
            ty.bits() - 1,
            0,
        ));
    } else {
        sink.put4(enc_rrr(
            alu_rrr_base(AluOPRRR::Or),
            spilltmp_reg2(),
            rs,
            zero_reg(),
        ));
    }
    // x = x - ((x >> 1) & 0x5555...)
    emit_load_imm(sink, writable_spilltmp_reg(), 0x5555_5555_5555_5555);
    sink.put4(enc_rr_imm(
        alu_rrshift_base(AluOPRRShift::SrliD),
        rd,
        spilltmp_reg2(),
        1,
    ));
    sink.put4(enc_rrr(alu_rrr_base(AluOPRRR::And), rd, rd, spilltmp_reg()));
    sink.put4(enc_rrr(
        alu_rrr_base(AluOPRRR::SubD),
        rd,
        spilltmp_reg2(),
        rd,
    ));
    // x = (x & 0x3333...) + ((x >> 2) & 0x3333...)
    emit_load_imm(sink, writable_spilltmp_reg(), 0x3333_3333_3333_3333);
    sink.put4(enc_rr_imm(
        alu_rrshift_base(AluOPRRShift::SrliD),
        spilltmp_reg2(),
        rd,
        2,
    ));
    sink.put4(enc_rrr(
        alu_rrr_base(AluOPRRR::And),
        spilltmp_reg2(),
        spilltmp_reg2(),
        spilltmp_reg(),
    ));
    sink.put4(enc_rrr(alu_rrr_base(AluOPRRR::And), rd, rd, spilltmp_reg()));
    sink.put4(enc_rrr(
        alu_rrr_base(AluOPRRR::AddD),
        rd,
        rd,
        spilltmp_reg2(),
    ));
    // x = (x + (x >> 4)) & 0x0f0f...
    emit_load_imm(sink, writable_spilltmp_reg(), 0x0f0f_0f0f_0f0f_0f0f);
    sink.put4(enc_rr_imm(
        alu_rrshift_base(AluOPRRShift::SrliD),
        spilltmp_reg2(),
        rd,
        4,
    ));
    sink.put4(enc_rrr(
        alu_rrr_base(AluOPRRR::AddD),
        rd,
        rd,
        spilltmp_reg2(),
    ));
    sink.put4(enc_rrr(alu_rrr_base(AluOPRRR::And), rd, rd, spilltmp_reg()));
    // x = (x * 0x010101...) >> 56
    emit_load_imm(sink, writable_spilltmp_reg(), 0x0101_0101_0101_0101);
    sink.put4(enc_rrr(
        alu_rrr_base(AluOPRRR::MulD),
        rd,
        rd,
        spilltmp_reg(),
    ));
    sink.put4(enc_rr_imm(
        alu_rrshift_base(AluOPRRShift::SrliD),
        rd,
        rd,
        56,
    ));
}


//=============================================================================
// Atomics.
//
// Atomic operations are implemented on the LA64 v1.0 instruction set only:
// `ll.w`/`sc.w`/`ll.d`/`sc.d` plus `dbar`.  We deliberately avoid `amcas`,
// `sc.q`, and the byte/halfword `am*` instructions: those are LA64 v1.1
// additions that some implementations (e.g. Loongson 3A5000) do not
// implement, and executing them raises an illegal-instruction exception.

/// Zero-extend the low `ty.bits()` bits of `rs` into `rd`.
fn emit_atomic_zext(sink: &mut MachBuffers<Inst>, rd: Writable<Reg>, rs: Reg, ty: Type) {
    match ty {
        I8 => sink.put4(enc_rri12(
            alu_rri12_base(AluOPRRI::Andi),
            rd.to_reg(),
            rs,
            0xff,
        )),
        I16 => sink.put4(enc_bitfield(
            bitfield_base(AluBitfieldOP::BstrpickW),
            rd.to_reg(),
            rs,
            15,
            0,
        )),
        I32 => sink.put4(enc_bitfield(
            bitfield_base(AluBitfieldOP::BstrpickW),
            rd.to_reg(),
            rs,
            31,
            0,
        )),
        I64 => sink.put4(enc_rrr(
            alu_rrr_base(AluOPRRR::Or),
            rd.to_reg(),
            rs,
            zero_reg(),
        )),
        _ => panic!("unsupported atomic type {ty:?}"),
    }
}

/// Sign-extend the low `ty.bits()` bits of `rs` into `rd`.
fn emit_atomic_sext(sink: &mut MachBuffers<Inst>, rd: Writable<Reg>, rs: Reg, ty: Type) {
    match ty {
        I8 => sink.put4(enc_rr(unary_base(UnaryOP::ExtWB), rd.to_reg(), rs)),
        I16 => sink.put4(enc_rr(unary_base(UnaryOP::ExtWH), rd.to_reg(), rs)),
        I32 => sink.put4(enc_rr_imm(
            alu_rrshift_base(AluOPRRShift::SlliW),
            rd.to_reg(),
            rs,
            0,
        )),
        I64 => sink.put4(enc_rrr(
            alu_rrr_base(AluOPRRR::Or),
            rd.to_reg(),
            rs,
            zero_reg(),
        )),
        _ => panic!("unsupported atomic type {ty:?}"),
    }
}

/// Compute the aligned word address and the intra-word shift for `p`.
fn emit_atomic_word_addr(
    sink: &mut MachBuffers<Inst>,
    p: Reg,
    ty: Type,
    base: Writable<Reg>,
    shift: Writable<Reg>,
) {
    if ty.bits() < 32 {
        // base = p & !3.  `andi` only takes a zero-extended 12-bit immediate,
        // so clear the low two bits with a shift pair instead.
        sink.put4(enc_rr_imm(
            alu_rrshift_base(AluOPRRShift::SrliD),
            base.to_reg(),
            p,
            2,
        ));
        sink.put4(enc_rr_imm(
            alu_rrshift_base(AluOPRRShift::SlliD),
            base.to_reg(),
            base.to_reg(),
            2,
        ));
        // shift = (p & 3) << 3
        sink.put4(enc_rri12(
            alu_rri12_base(AluOPRRI::Andi),
            shift.to_reg(),
            p,
            3,
        ));
        sink.put4(enc_rr_imm(
            alu_rrshift_base(AluOPRRShift::SlliW),
            shift.to_reg(),
            shift.to_reg(),
            3,
        ));
    } else {
        sink.put4(enc_rrr(
            alu_rrr_base(AluOPRRR::Or),
            base.to_reg(),
            p,
            zero_reg(),
        ));
    }
}

/// Merge the sub-word value in `value` into the word in `old`, leaving the
/// resulting full word in `value`.  Only used for I8/I16 (32-bit words).
fn emit_atomic_merge(
    sink: &mut MachBuffers<Inst>,
    ty: Type,
    old: Reg,
    value: Writable<Reg>,
    shift: Reg,
) {
    debug_assert!(ty.bits() < 32);
    let mask = writable_spilltmp_reg2();
    let width_mask = match ty {
        I8 => 0xff,
        I16 => 0xffff,
        _ => unreachable!(),
    };
    // value = (value << shift) within the word
    sink.put4(enc_rrr(
        alu_rrr_base(AluOPRRR::SllW),
        value.to_reg(),
        value.to_reg(),
        shift,
    ));
    // mask = width_mask << shift
    emit_load_imm(sink, mask, width_mask);
    sink.put4(enc_rrr(
        alu_rrr_base(AluOPRRR::SllW),
        mask.to_reg(),
        mask.to_reg(),
        shift,
    ));
    // value = old ^ ((old ^ value) & mask)
    sink.put4(enc_rrr(
        alu_rrr_base(AluOPRRR::Xor),
        value.to_reg(),
        old,
        value.to_reg(),
    ));
    sink.put4(enc_rrr(
        alu_rrr_base(AluOPRRR::And),
        value.to_reg(),
        value.to_reg(),
        mask.to_reg(),
    ));
    sink.put4(enc_rrr(
        alu_rrr_base(AluOPRRR::Xor),
        value.to_reg(),
        old,
        value.to_reg(),
    ));
}

/// Compute `out = old OP arg` for an atomic RMW operation.  `arg` is already in
/// the representation expected by the operation (zero/sign extended to the
/// width for sub-word operations).
fn emit_atomic_binop(
    sink: &mut MachBuffers<Inst>,
    emit_info: &EmitInfo,
    state: &mut EmitState,
    op: AtomicRmwOp,
    out: Writable<Reg>,
    old: Reg,
    arg: Reg,
    ty: Type,
) {
    let w = ty.bits() <= 32;
    let alu = |base: AluOPRRR| {
        if w {
            match base {
                AluOPRRR::AddD => AluOPRRR::AddW,
                AluOPRRR::SubD => AluOPRRR::SubW,
                other => other,
            }
        } else {
            base
        }
    };
    let rrr = |sink: &mut MachBuffers<Inst>, op: AluOPRRR, rd: Writable<Reg>, rj: Reg, rk: Reg| {
        sink.put4(enc_rrr(alu_rrr_base(op), rd.to_reg(), rj, rk));
    };
    match op {
        AtomicRmwOp::Add => rrr(sink, alu(AluOPRRR::AddD), out, old, arg),
        AtomicRmwOp::Sub => rrr(sink, alu(AluOPRRR::SubD), out, old, arg),
        AtomicRmwOp::And => rrr(sink, AluOPRRR::And, out, old, arg),
        AtomicRmwOp::Or => rrr(sink, AluOPRRR::Or, out, old, arg),
        AtomicRmwOp::Xor => rrr(sink, AluOPRRR::Xor, out, old, arg),
        AtomicRmwOp::Xchg => rrr(sink, AluOPRRR::Or, out, arg, zero_reg()),
        AtomicRmwOp::Nand => {
            rrr(sink, AluOPRRR::And, out, old, arg);
            rrr(sink, AluOPRRR::Nor, out, out.to_reg(), zero_reg());
        }
        AtomicRmwOp::Umax | AtomicRmwOp::Umin | AtomicRmwOp::Smax | AtomicRmwOp::Smin => {
            let use_old = sink.get_label();
            let done = sink.get_label();
            let cc = match op {
                AtomicRmwOp::Umax => IntCC::UnsignedGreaterThanOrEqual,
                AtomicRmwOp::Umin => IntCC::UnsignedLessThanOrEqual,
                AtomicRmwOp::Smax => IntCC::SignedGreaterThanOrEqual,
                AtomicRmwOp::Smin => IntCC::SignedLessThanOrEqual,
                _ => unreachable!(),
            };
            Inst::CondBr {
                taken: CondBrTarget::Label(use_old),
                not_taken: CondBrTarget::Fallthrough,
                kind: IntegerCompare {
                    kind: cc,
                    rs1: old,
                    rs2: arg,
                },
            }
            .emit(sink, emit_info, state);
            rrr(sink, AluOPRRR::Or, out, arg, zero_reg());
            let off = sink.cur_offset();
            sink.use_label_at_offset(off, done, LabelUse::Branch26);
            sink.put4(enc_b(OP_B, 0));
            sink.bind_label(use_old, &mut state.ctrl_plane);
            rrr(sink, AluOPRRR::Or, out, old, zero_reg());
            sink.bind_label(done, &mut state.ctrl_plane);
        }
    }
}

fn emit_atomic_rmw_loop(
    sink: &mut MachBuffers<Inst>,
    emit_info: &EmitInfo,
    state: &mut EmitState,
    op: AtomicRmwOp,
    dst: Writable<Reg>,
    t0: Writable<Reg>,
    t1: Writable<Reg>,
    ty: Type,
    p: Reg,
    x: Reg,
) {
    let subword = ty.bits() < 32;
    let (ll, sc) = if ty.bits() <= 32 {
        (OP_LL_W, OP_SC_W)
    } else {
        (OP_LL_D, OP_SC_D)
    };
    let st = writable_spilltmp_reg();
    let st2 = writable_spilltmp_reg2();

    emit_atomic_word_addr(sink, p, ty, t0, t1);

    // SeqCst requires ordering on both sides of the operation.  A full `dbar 0`
    // is stronger than necessary but always correct, and this backend targets
    // LA64 v1.0 where finer-grained hints are not guaranteed.
    sink.put4(enc_dbar(0));

    let retry = sink.get_label();
    sink.bind_label(retry, &mut state.ctrl_plane);
    sink.put4(enc_ll_sc(ll, dst.to_reg(), t0.to_reg(), 0));

    if subword {
        let signed = matches!(op, AtomicRmwOp::Smin | AtomicRmwOp::Smax);
        // st2 = old field
        sink.put4(enc_rrr(
            alu_rrr_base(AluOPRRR::SrlW),
            st2.to_reg(),
            dst.to_reg(),
            t1.to_reg(),
        ));
        if signed {
            emit_atomic_sext(sink, st2, st2.to_reg(), ty);
        } else {
            emit_atomic_zext(sink, st2, st2.to_reg(), ty);
        }
        // st = x in the same representation
        emit_atomic_zext(sink, st, x, ty);
        if signed {
            emit_atomic_sext(sink, st, st.to_reg(), ty);
        }
        emit_atomic_binop(
            sink,
            emit_info,
            state,
            op,
            st,
            st2.to_reg(),
            st.to_reg(),
            ty,
        );
        emit_atomic_merge(sink, ty, dst.to_reg(), st, t1.to_reg());
    } else {
        emit_atomic_binop(sink, emit_info, state, op, st, dst.to_reg(), x, ty);
    }

    sink.put4(enc_ll_sc(sc, st.to_reg(), t0.to_reg(), 0));
    let off = sink.cur_offset();
    sink.use_label_at_offset(off, retry, LabelUse::Branch21);
    sink.put4(enc_cond21_zero(OP_BEQZ, st.to_reg(), 0));

    sink.put4(enc_dbar(0));

    if subword {
        sink.put4(enc_rrr(
            alu_rrr_base(AluOPRRR::SrlW),
            dst.to_reg(),
            dst.to_reg(),
            t1.to_reg(),
        ));
        emit_atomic_zext(sink, dst, dst.to_reg(), ty);
    }
}

fn emit_atomic_cas(
    sink: &mut MachBuffers<Inst>,
    state: &mut EmitState,
    dst: Writable<Reg>,
    t0: Writable<Reg>,
    t1: Writable<Reg>,
    ty: Type,
    p: Reg,
    expected: Reg,
    new: Reg,
) {
    let subword = ty.bits() < 32;
    let (ll, sc) = if ty.bits() <= 32 {
        (OP_LL_W, OP_SC_W)
    } else {
        (OP_LL_D, OP_SC_D)
    };
    let st = writable_spilltmp_reg();
    let st2 = writable_spilltmp_reg2();

    emit_atomic_word_addr(sink, p, ty, t0, t1);
    sink.put4(enc_dbar(0));

    let retry = sink.get_label();
    let done = sink.get_label();
    sink.bind_label(retry, &mut state.ctrl_plane);
    sink.put4(enc_ll_sc(ll, dst.to_reg(), t0.to_reg(), 0));

    if subword {
        // st = old field, st2 = expected masked to the field width
        sink.put4(enc_rrr(
            alu_rrr_base(AluOPRRR::SrlW),
            st.to_reg(),
            dst.to_reg(),
            t1.to_reg(),
        ));
        emit_atomic_zext(sink, st, st.to_reg(), ty);
        emit_atomic_zext(sink, st2, expected, ty);
        let off = sink.cur_offset();
        sink.use_label_at_offset(off, done, LabelUse::Branch16);
        sink.put4(enc_cond16(OP_BNE, st.to_reg(), st2.to_reg(), 0));

        emit_atomic_zext(sink, st, new, ty);
        emit_atomic_merge(sink, ty, dst.to_reg(), st, t1.to_reg());
    } else if ty == I32 {
        // Compare the low 32 bits only; the upper bits of the input are
        // unspecified.
        sink.put4(enc_rrr(
            alu_rrr_base(AluOPRRR::Xor),
            st.to_reg(),
            dst.to_reg(),
            expected,
        ));
        sink.put4(enc_rr_imm(
            alu_rrshift_base(AluOPRRShift::SlliW),
            st.to_reg(),
            st.to_reg(),
            0,
        ));
        let off = sink.cur_offset();
        sink.use_label_at_offset(off, done, LabelUse::Branch21);
        sink.put4(enc_cond21_zero(OP_BNEZ, st.to_reg(), 0));
        sink.put4(enc_rrr(
            alu_rrr_base(AluOPRRR::Or),
            st.to_reg(),
            new,
            zero_reg(),
        ));
    } else {
        let off = sink.cur_offset();
        sink.use_label_at_offset(off, done, LabelUse::Branch16);
        sink.put4(enc_cond16(OP_BNE, dst.to_reg(), expected, 0));
        sink.put4(enc_rrr(
            alu_rrr_base(AluOPRRR::Or),
            st.to_reg(),
            new,
            zero_reg(),
        ));
    }

    sink.put4(enc_ll_sc(sc, st.to_reg(), t0.to_reg(), 0));
    let off = sink.cur_offset();
    sink.use_label_at_offset(off, retry, LabelUse::Branch21);
    sink.put4(enc_cond21_zero(OP_BEQZ, st.to_reg(), 0));

    sink.bind_label(done, &mut state.ctrl_plane);
    sink.put4(enc_dbar(0));

    if subword {
        sink.put4(enc_rrr(
            alu_rrr_base(AluOPRRR::SrlW),
            dst.to_reg(),
            dst.to_reg(),
            t1.to_reg(),
        ));
        emit_atomic_zext(sink, dst, dst.to_reg(), ty);
    }
}

fn emit_return_call_common_sequence<T>(
    sink: &mut MachBuffers<Inst>,
    emit_info: &EmitInfo,
    state: &mut EmitState,
    info: &ReturnCallInfo<T>,
) {
    // Emit a conservative island if the tail-call sequence is large.
    let mut buffer = MachBuffer::new();
    let mut fake_state = state.clone();
    {
        let mut buffers = MachBuffers::text_only(&mut buffer);
        return_call_emit_impl(&mut buffers, emit_info, &mut fake_state, info);
    }
    let buffer = buffer.finish(&Default::default(), &mut Default::default());
    let length = buffer.data().len() as u32;
    if sink.island_needed(length) {
        let jump_around_label = sink.get_label();
        Inst::gen_jump(jump_around_label).emit(sink, emit_info, state);
        sink.emit_island(length + 4, &mut state.ctrl_plane);
        sink.bind_label(jump_around_label, &mut state.ctrl_plane);
    }
    return_call_emit_impl(sink, emit_info, state, info);
}

fn return_call_emit_impl<T>(
    sink: &mut MachBuffers<Inst>,
    emit_info: &EmitInfo,
    state: &mut EmitState,
    info: &ReturnCallInfo<T>,
) {
    let sp_to_fp_offset = {
        let frame_layout = state.frame_layout();
        i64::from(
            frame_layout.clobber_size
                + frame_layout.fixed_frame_storage_size
                + frame_layout.outgoing_args_size,
        )
    };

    // Restore the callee-saved registers, mirroring `gen_clobber_restore`.
    let mut cur_offset: u32 = 0;
    for reg in state.frame_layout().clobbered_callee_saves.clone() {
        let rreg = reg.to_reg();
        let ty = match rreg.class() {
            regalloc2::RegClass::Int => I64,
            regalloc2::RegClass::Float => F64,
            regalloc2::RegClass::Vector => I8X16,
        };
        cur_offset = align_to(cur_offset, ty.bytes());
        let offset = sp_to_fp_offset - i64::from(cur_offset) - i64::from(ty.bytes());
        Inst::gen_load(
            reg.map(Reg::from),
            AMode::SPOffset(offset),
            ty,
            MemFlagsData::trusted(),
        )
        .emit(sink, emit_info, state);
        cur_offset += ty.bytes();
    }

    let setup_area_size = i64::from(state.frame_layout().setup_area_size);
    if setup_area_size > 0 {
        Inst::gen_load(
            writable_link_reg(),
            AMode::SPOffset(sp_to_fp_offset + 8),
            I64,
            MemFlagsData::trusted(),
        )
        .emit(sink, emit_info, state);
        Inst::gen_load(
            writable_fp_reg(),
            AMode::SPOffset(sp_to_fp_offset),
            I64,
            MemFlagsData::trusted(),
        )
        .emit(sink, emit_info, state);
    }

    let incoming_args_diff =
        i64::from(state.frame_layout().tail_args_size - info.new_stack_arg_size);
    let sp_increment = sp_to_fp_offset + setup_area_size + incoming_args_diff;
    if sp_increment > 0 {
        for inst in LoongArch64MachineDeps::gen_sp_reg_adjust(i32::try_from(sp_increment).unwrap())
        {
            inst.emit(sink, emit_info, state);
        }
    }
}

/// Silence unused-import warnings for types only used in debug builds.
#[allow(dead_code)]
fn _unused(_: MemFlags) {}

/// Scratch floating-point registers used by multi-instruction expansions.  They
/// are caller-saved (per the LP64D ABI) and are excluded from register
/// allocation.
fn fscratch() -> Reg {
    f_reg(22)
}

fn fscratch2() -> Reg {
    f_reg(23)
}

/// Load a floating-point constant (given by its bit pattern) into an FPR.
fn emit_fconst(sink: &mut MachBuffers<Inst>, ty: Type, bits: u64, dst: Reg) {
    emit_load_imm(sink, writable_spilltmp_reg(), bits);
    let base = match ty {
        F32 => 0x0114_a400, // movgr2fr.w
        F64 => 0x0114_a800, // movgr2fr.d
        _ => panic!("unsupported float type {ty}"),
    };
    sink.put4(enc_rr(base, dst, spilltmp_reg()));
}

fn emit_fcmp(sink: &mut MachBuffers<Inst>, ty: Type, cond: FpuCond, rs1: Reg, rs2: Reg) {
    let base = fpucond_base(cond, ty);
    sink.put4(base | (reg_enc(rs1) << 5) | (reg_enc(rs2) << 10));
}

fn emit_branch_fcc(sink: &mut MachBuffers<Inst>, label: MachLabel, if_nonzero: bool) {
    let base = if if_nonzero { OP_BCNEZ } else { OP_BCEQZ };
    let off = sink.cur_offset();
    sink.use_label_at_offset(off, label, LabelUse::Branch21Fcc);
    sink.put4(enc_cond21_fcc(base, 0, 0));
}

fn emit_b(sink: &mut MachBuffers<Inst>, label: MachLabel) {
    let start = sink.cur_offset();
    sink.use_label_at_offset(start, label, LabelUse::Branch26);
    sink.put4(enc_b(OP_B, 0));
}

fn emit_ftint(sink: &mut MachBuffers<Inst>, from: Type, to: Type, dst: Reg, src: Reg) {
    let (op, mov) = match (to, from) {
        (I32, F32) => (FpuOPRR::FtintRzWS, 0x0114_b400),
        (I32, F64) => (FpuOPRR::FtintRzWD, 0x0114_b400),
        (I64, F32) => (FpuOPRR::FtintRzLS, 0x0114_b800),
        (I64, F64) => (FpuOPRR::FtintRzLD, 0x0114_b800),
        _ => panic!("unsupported float->int conversion {from} -> {to}"),
    };
    sink.put4(enc_rr(fpu_rr_base(op, from), fscratch2(), src));
    sink.put4(enc_rr(mov, dst, fscratch2()));
}

fn emit_cvt_float_to_int(
    sink: &mut MachBuffers<Inst>,
    state: &mut EmitState,
    rd: Reg,
    rs: Reg,
    from: Type,
    to: Type,
    signed: bool,
    saturating: bool,
    trap: bool,
) {
    assert!(
        !(saturating && trap),
        "conversion cannot be both saturating and trapping"
    );
    let (upper_32, upper_64) = match from {
        F32 => (0x4f00_0000u64, 0x5f00_0000u64), // 2^31, 2^63
        F64 => (0x41e0_0000_0000_0000, 0x43e0_0000_0000_0000),
        _ => panic!(),
    };
    let (u32_max, u64_max) = (0x4f80_0000u64, 0x43f0_0000_0000_0000);
    let neg_one = match from {
        F32 => 0xbf80_0000u64,
        F64 => 0xbff0_0000_0000_0000,
        _ => panic!(),
    };

    let label_zero = sink.get_label();
    let label_bad = sink.get_label();
    let label_ovf = sink.get_label();
    let label_sat_min = sink.get_label();
    let label_sat_max = sink.get_label();
    let label_low = sink.get_label();
    let label_high = sink.get_label();
    let label_done = sink.get_label();

    // Reject NaN.
    emit_fcmp(sink, from, FpuCond::Cun, rs, rs);
    if saturating {
        emit_branch_fcc(sink, label_zero, true);
    } else {
        emit_branch_fcc(sink, label_bad, true);
    }

    if signed {
        // Trap (or saturate) for values at or below `INT_MIN - 1`, i.e. the
        // first representable float that truncates out of range.  Comparing
        // against `INT_MIN` itself is wrong for f64-to-i32, where e.g.
        // -2147483648.9 truncates to a valid -2147483648.
        let min_out_bits = match (to, from) {
            (I32, F32) => 0xcf00_0001,
            (I32, F64) => 0xc1e0_0000_0020_0000,
            (I64, F32) => 0xdf00_0001,
            (I64, F64) => 0xc3e0_0000_0000_0001,
            _ => panic!(),
        };
        emit_fconst(sink, from, min_out_bits, fscratch());
        // Condition: value <= (INT_MIN - 1) (or unordered).
        emit_fcmp(sink, from, FpuCond::Cule, rs, fscratch());
        if saturating {
            emit_branch_fcc(sink, label_sat_min, true);
        } else {
            emit_branch_fcc(sink, label_ovf, true);
        }
        let _ = (upper_32, upper_64);
    } else {
        // Values less than or equal to -1 cannot be represented.
        emit_fconst(sink, from, neg_one, fscratch());
        emit_fcmp(sink, from, FpuCond::Cule, rs, fscratch());
        if saturating {
            emit_branch_fcc(sink, label_zero, true);
        } else {
            emit_branch_fcc(sink, label_ovf, true);
        }
    }

    // Check the upper bound.
    let upper = if signed {
        match to {
            I32 => upper_32,
            I64 => upper_64,
            _ => panic!(),
        }
    } else {
        match (to, from) {
            (I32, F32) => u32_max,
            (I32, F64) => 0x41f0_0000_0000_0000,
            (I64, F32) => 0x5f80_0000,
            (I64, F64) => u64_max,
            _ => panic!(),
        }
    };
    emit_fconst(sink, from, upper, fscratch());
    // Condition: upper <= value (i.e. value >= upper).
    emit_fcmp(sink, from, FpuCond::Cule, fscratch(), rs);
    if saturating {
        emit_branch_fcc(sink, label_sat_max, true);
    } else {
        emit_branch_fcc(sink, label_ovf, true);
    }

    if signed {
        emit_ftint(sink, from, to, rd, rs);
        emit_b(sink, label_done);
    } else {
        let threshold = match (to, from) {
            (I32, F32) => 0x4f00_0000,
            (I32, F64) => 0x41e0_0000_0000_0000,
            (I64, F32) => 0x5f00_0000,
            (I64, F64) => 0x43e0_0000_0000_0000,
            _ => panic!(),
        };
        emit_fconst(sink, from, threshold, fscratch());
        // threshold <= value ?
        emit_fcmp(sink, from, FpuCond::Cule, fscratch(), rs);
        emit_branch_fcc(sink, label_high, true);
        // Low part: a direct conversion is sufficient.
        emit_ftint(sink, from, to, rd, rs);
        emit_b(sink, label_done);
        sink.bind_label(label_high, &mut state.ctrl_plane);
        // fsub f22, rs, threshold
        let (fsub, fmov, mov_high) = match from {
            F32 => (
                fpu_rrr_base(FpuOPRRR::Fsub, F32),
                0x0114_9400u32,
                0x1400_0000u32,
            ),
            F64 => (
                fpu_rrr_base(FpuOPRRR::Fsub, F64),
                0x0114_9800u32,
                0x1600_0000u32,
            ),
            _ => panic!(),
        };
        let _ = fmov;
        sink.put4(fsub | reg_enc(fscratch2()) | (reg_enc(rs) << 5) | (reg_enc(fscratch()) << 10));
        // Convert the remainder and set the high bit.
        emit_ftint(sink, from, to, rd, fscratch2());
        match to {
            I32 => {
                sink.put4(enc_ri20(
                    alu_imm20_base(AluOPRRImm20::Lu12iW),
                    spilltmp_reg(),
                    0x80000,
                ));
            }
            I64 => {
                sink.put4(enc_rrr(
                    alu_rrr_base(AluOPRRR::Or),
                    spilltmp_reg(),
                    zero_reg(),
                    zero_reg(),
                ));
                sink.put4(enc_rri12(
                    alu_rri12_base(AluOPRRI::Lu52iD),
                    spilltmp_reg(),
                    spilltmp_reg(),
                    0x800,
                ));
            }
            _ => panic!(),
        }
        sink.put4(enc_rrr(alu_rrr_base(AluOPRRR::Or), rd, rd, spilltmp_reg()));
        let _ = mov_high;
        emit_b(sink, label_done);
    }

    // Stubs.
    sink.bind_label(label_sat_min, &mut state.ctrl_plane);
    if signed {
        let bits = match to {
            I32 => 0xffff_ffff_8000_0000, // INT32_MIN, sign-extended
            I64 => 0x8000_0000_0000_0000, // INT64_MIN
            _ => panic!(),
        };
        emit_load_imm(sink, Writable::from_reg(rd), bits);
        emit_b(sink, label_done);
    }

    sink.bind_label(label_sat_max, &mut state.ctrl_plane);
    if signed {
        let bits = match to {
            I32 => 0x7fff_ffff,
            I64 => 0x7fff_ffff_ffff_ffff,
            _ => panic!(),
        };
        emit_load_imm(sink, Writable::from_reg(rd), bits);
    } else {
        emit_load_imm(sink, Writable::from_reg(rd), u64::MAX);
    }
    emit_b(sink, label_done);

    sink.bind_label(label_zero, &mut state.ctrl_plane);
    sink.put4(enc_rrr(
        alu_rrr_base(AluOPRRR::Or),
        rd,
        zero_reg(),
        zero_reg(),
    ));
    emit_b(sink, label_done);

    if trap {
        sink.bind_label(label_bad, &mut state.ctrl_plane);
        sink.add_trap(TrapCode::BAD_CONVERSION_TO_INTEGER);
        sink.put_data(Inst::TRAP_OPCODE);
        sink.bind_label(label_ovf, &mut state.ctrl_plane);
        sink.add_trap(TrapCode::INTEGER_OVERFLOW);
        sink.put_data(Inst::TRAP_OPCODE);
    } else {
        sink.bind_label(label_bad, &mut state.ctrl_plane);
        sink.bind_label(label_ovf, &mut state.ctrl_plane);
        let _ = label_low;
    }

    sink.bind_label(label_done, &mut state.ctrl_plane);
    let _ = label_low;
    let _ = label_bad;
    let _ = label_ovf;
}

fn emit_cvt_int_to_float(
    sink: &mut MachBuffers<Inst>,
    state: &mut EmitState,
    rd: Reg,
    rs: Reg,
    from: Type,
    to: Type,
    signed: bool,
) {
    let ffint = match (from, to) {
        (I8 | I16 | I32, F32) => FpuOPRR::FfintSW,
        (I8 | I16 | I32, F64) => FpuOPRR::FfintDW,
        (I64, F32) => FpuOPRR::FfintSL,
        (I64, F64) => FpuOPRR::FfintDL,
        _ => panic!("unsupported int->float conversion {from} -> {to}"),
    };
    if from.bits() < 64 {
        if signed {
            // Sign-extend the source to 64 bits, then convert as a signed
            // 64-bit integer.
            sink.put4(enc_rr_imm(
                alu_rrshift_base(AluOPRRShift::SlliW),
                spilltmp_reg(),
                rs,
                0,
            ));
        } else {
            // Zero-extend to 64 bits; the value is positive so a signed
            // 64-bit conversion is valid.
            sink.put4(enc_bitfield(
                bitfield_base(AluBitfieldOP::BstrpickD),
                spilltmp_reg(),
                rs,
                u32::from(from.bits()) - 1,
                0,
            ));
        }
        sink.put4(enc_rr(0x0114_a800, fscratch(), spilltmp_reg()));
        let ffint64 = match to {
            F32 => FpuOPRR::FfintSL,
            F64 => FpuOPRR::FfintDL,
            _ => panic!(),
        };
        sink.put4(enc_rr(fpu_rr_base(ffint64, to), rd, fscratch()));
        return;
    }

    if signed {
        sink.put4(enc_rr(0x0114_a800, fscratch(), rs));
        sink.put4(enc_rr(fpu_rr_base(ffint, to), rd, fscratch()));
        return;
    }

    // Unsigned 64-bit sources need a fixup for values with the top bit set.
    let label_high = sink.get_label();
    let label_done = sink.get_label();
    let off = sink.cur_offset();
    sink.use_label_at_offset(off, label_high, LabelUse::Branch16);
    sink.put4(enc_cond16(OP_BLT, rs, zero_reg(), 0));
    sink.put4(enc_rr(0x0114_a800, fscratch(), rs));
    sink.put4(enc_rr(fpu_rr_base(ffint, to), rd, fscratch()));
    emit_b(sink, label_done);
    sink.bind_label(label_high, &mut state.ctrl_plane);
    // x = (x >> 1) | (x & 1)
    sink.put4(enc_rri12(
        alu_rri12_base(AluOPRRI::Andi),
        spilltmp_reg(),
        rs,
        1,
    ));
    sink.put4(enc_rr_imm(
        alu_rrshift_base(AluOPRRShift::SrliD),
        spilltmp_reg2(),
        rs,
        1,
    ));
    sink.put4(enc_rrr(
        alu_rrr_base(AluOPRRR::Or),
        spilltmp_reg(),
        spilltmp_reg(),
        spilltmp_reg2(),
    ));
    sink.put4(enc_rr(0x0114_a800, fscratch(), spilltmp_reg()));
    sink.put4(enc_rr(fpu_rr_base(ffint, to), rd, fscratch()));
    // Double the result.
    let (fadd, fs) = match to {
        F32 => (fpu_rrr_base(FpuOPRRR::Fadd, F32), F32),
        F64 => (fpu_rrr_base(FpuOPRRR::Fadd, F64), F64),
        _ => panic!(),
    };
    sink.put4(fadd | reg_enc(rd) | (reg_enc(rd) << 5) | (reg_enc(rd) << 10));
    let _ = fs;
    sink.bind_label(label_done, &mut state.ctrl_plane);
}
