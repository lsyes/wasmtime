//! ISLE integration glue code for LoongArch64 lowering.

// Pull in the ISLE generated code.
pub mod generated_code;
use generated_code::MInst;

// Types that the generated ISLE code uses via `use super::*`.
use crate::isa::loongarch64::LoongArch64Backend;
use crate::machinst::Reg;
use crate::machinst::{CallInfo, MachInst, isle::*};
use crate::machinst::{VCodeConstant, VCodeConstantData};
use crate::{
    ir::immediates::Offset32,
    ir::{
        BlockCall, ExternalName, Inst, InstructionData, MemFlagsData, Opcode, StackSlot, TrapCode,
        Value, ValueList, immediates::*, types::*,
    },
    isa::loongarch64::inst::*,
    machinst::{ArgPair, CallArgList, CallRetList, InstOutput},
};
use alloc::boxed::Box;
use alloc::vec::Vec;
use regalloc2::PReg;
use wasmtime_core::math::{f32_cvt_to_int_bounds, f64_cvt_to_int_bounds};

type BoxCallInfo = Box<CallInfo<ExternalName>>;
type BoxCallIndInfo = Box<CallInfo<Reg>>;
type BoxReturnCallInfo = Box<ReturnCallInfo<ExternalName>>;
type BoxReturnCallIndInfo = Box<ReturnCallInfo<Reg>>;
type BoxExternalName = Box<ExternalName>;
type BoxedSliceArgPair = Box<[ArgPair]>;

pub(crate) struct LoongArch64IsleContext<'a, 'b, I, B>
where
    I: VCodeInst,
    B: LowerBackend,
{
    pub lower_ctx: &'a mut Lower<'b, I>,
    pub backend: &'a B,
}

impl<'a, 'b> LoongArch64IsleContext<'a, 'b, MInst, LoongArch64Backend> {
    fn new(lower_ctx: &'a mut Lower<'b, MInst>, backend: &'a LoongArch64Backend) -> Self {
        Self { lower_ctx, backend }
    }

    pub(crate) fn dfg(&self) -> &crate::ir::DataFlowGraph {
        &self.lower_ctx.f.dfg
    }
}

impl generated_code::Context for LoongArch64IsleContext<'_, '_, MInst, LoongArch64Backend> {
    isle_lower_prelude_methods!();

    fn has_lam_bh(&mut self) -> bool {
        self.backend.isa_flags.has_lam_bh()
    }

    fn has_lamcas(&mut self) -> bool {
        self.backend.isa_flags.has_lamcas()
    }

    fn valid_atomic_transaction(&mut self, ty: Type) -> Option<Type> {
        if ty.is_int() && ty.bits() <= 64 {
            Some(ty)
        } else {
            None
        }
    }

    fn gen_call_info(
        &mut self,
        sig: Sig,
        dest: ExternalName,
        uses: CallArgList,
        defs: CallRetList,
        try_call_info: Option<TryCallInfo>,
        patchable: bool,
    ) -> BoxCallInfo {
        let stack_ret_space = self.lower_ctx.sigs()[sig].sized_stack_ret_space();
        let stack_arg_space = self.lower_ctx.sigs()[sig].sized_stack_arg_space();
        self.lower_ctx
            .abi_mut()
            .accumulate_outgoing_args_size(stack_ret_space + stack_arg_space);

        Box::new(
            self.lower_ctx
                .gen_call_info(sig, dest, uses, defs, try_call_info, patchable),
        )
    }

    fn gen_call_ind_info(
        &mut self,
        sig: Sig,
        dest: Reg,
        uses: CallArgList,
        defs: CallRetList,
        try_call_info: Option<TryCallInfo>,
    ) -> BoxCallIndInfo {
        let stack_ret_space = self.lower_ctx.sigs()[sig].sized_stack_ret_space();
        let stack_arg_space = self.lower_ctx.sigs()[sig].sized_stack_arg_space();
        self.lower_ctx
            .abi_mut()
            .accumulate_outgoing_args_size(stack_ret_space + stack_arg_space);

        Box::new(
            self.lower_ctx
                .gen_call_info(sig, dest, uses, defs, try_call_info, false),
        )
    }

    fn gen_return_call_info(
        &mut self,
        sig: Sig,
        dest: ExternalName,
        uses: CallArgList,
    ) -> BoxReturnCallInfo {
        let new_stack_arg_size = self.lower_ctx.sigs()[sig].sized_stack_arg_space();
        self.lower_ctx
            .abi_mut()
            .accumulate_tail_args_size(new_stack_arg_size);

        Box::new(ReturnCallInfo {
            dest,
            uses,
            new_stack_arg_size,
        })
    }

    fn gen_return_call_ind_info(
        &mut self,
        sig: Sig,
        dest: Reg,
        uses: CallArgList,
    ) -> BoxReturnCallIndInfo {
        let new_stack_arg_size = self.lower_ctx.sigs()[sig].sized_stack_arg_space();
        self.lower_ctx
            .abi_mut()
            .accumulate_tail_args_size(new_stack_arg_size);

        Box::new(ReturnCallInfo {
            dest,
            uses,
            new_stack_arg_size,
        })
    }

    fn emit(&mut self, arg0: &MInst) -> Unit {
        self.lower_ctx.emit(arg0.clone());
    }

    fn loa_fconst32(&mut self, n: u32) -> Reg {
        let rd = self.temp_writable_reg(F32);
        self.emit(&MInst::LoadInlineConst {
            rd,
            ty: F32,
            imm: u64::from(n),
        });
        rd.to_reg()
    }

    fn loa_fconst64(&mut self, n: u64) -> Reg {
        let rd = self.temp_writable_reg(F64);
        self.emit(&MInst::LoadInlineConst {
            rd,
            ty: F64,
            imm: n,
        });
        rd.to_reg()
    }

    fn trusted_flags(&mut self) -> MemFlagsData {
        MemFlagsData::trusted()
    }

    fn amode(&mut self, addr: Value, offset: Offset32) -> AMode {
        let base = self.put_in_reg(addr);
        AMode::RegOffset(base, i32::from(offset) as i64)
    }

    fn amode_reg_offset(&mut self, base: Reg, offset: i32) -> AMode {
        AMode::RegOffset(base, i64::from(offset))
    }

    /// Like `amode_reg_offset`, but addressing the second 8-byte half of a
    /// 128-bit access.
    fn amode_reg_offset_hi(&mut self, base: Reg, offset: i32) -> AMode {
        AMode::RegOffset(base, i64::from(offset) + 8)
    }

    fn amode_sp_offset(&mut self, offset: i64) -> AMode {
        AMode::SPOffset(offset)
    }

    fn amode_fp_offset(&mut self, offset: i64) -> AMode {
        AMode::FPOffset(offset)
    }

    fn amode_slot_offset(&mut self, ss: StackSlot, offset: i32) -> AMode {
        // Offset from the beginning of the stack-slot area.
        let stack_off = self.lower_ctx.abi().sized_stackslot_offsets()[ss] as i64;
        AMode::SlotOffset(stack_off + i64::from(offset))
    }

    fn amode_incoming_arg(&mut self, offset: i64) -> AMode {
        AMode::IncomingArg(offset)
    }

    fn amode_const(&mut self, c: VCodeConstant) -> AMode {
        AMode::Const(c)
    }

    fn amode_label(&mut self, label: MachLabel) -> AMode {
        AMode::Label(label)
    }

    fn gen_stack_slot_amode(&mut self, ss: StackSlot, offset: i32) -> AMode {
        self.amode_slot_offset(ss, offset)
    }

    fn gen_stack_addr(&mut self, slot: StackSlot, offset: Offset32) -> Reg {
        let result = self.temp_writable_reg(I64);
        let i = self
            .lower_ctx
            .abi()
            .sized_stackslot_addr(slot, i32::from(offset), result);
        self.emit(&i);
        result.to_reg()
    }

    fn imm12(&mut self, arg0: i16) -> Imm12 {
        Imm12::from_i16(arg0)
    }

    fn imm20(&mut self, arg0: i32) -> Imm20 {
        Imm20::from_i32(arg0)
    }

    fn imm12_from_i64(&mut self, arg0: i64) -> Option<Imm12> {
        Imm12::maybe_from_i64(arg0)
    }

    fn imm20_from_i64(&mut self, arg0: i64) -> Option<Imm20> {
        Imm20::maybe_from_i64(arg0)
    }

    fn shift_imm_from_i64(&mut self, n: i64) -> Option<u8> {
        Some(((n as u64) & 63) as u8)
    }

    fn narrow_shift_imm(&mut self, ty: Type, n: i64) -> Option<u8> {
        Some(((n as u64) & (u64::from(ty.bits()) - 1)) as u8)
    }

    /// Shift amount usable by `alsl.d`/`alsl.w` (which scale by 1, 2, 4, 8 or
    /// 16), or `None` if the constant shift cannot be folded into an add.
    fn alsl_shift(&mut self, ty: Type, n: i64) -> Option<u8> {
        let mask = match ty.bits() {
            32 => 31,
            64 => 63,
            _ => return None,
        };
        let shamt = ((n as u64) & mask) as u8;
        (1..=4).contains(&shamt).then_some(shamt)
    }

    fn int_compare(&mut self, kind: &IntCC, rs1: Reg, rs2: Reg) -> IntegerCompare {
        IntegerCompare {
            kind: *kind,
            rs1,
            rs2,
        }
    }

    fn int_compare_inverse(&mut self, c: IntegerCompare) -> IntegerCompare {
        c.inverse()
    }

    fn label_to_br_target(&mut self, label: MachLabel) -> CondBrTarget {
        CondBrTarget::Label(label)
    }

    fn load_ra(&mut self) -> Reg {
        if self.backend.flags.preserve_frame_pointers() {
            let tmp = self.temp_writable_reg(I64);
            self.emit(&MInst::Load {
                rd: tmp,
                op: LoadOP::LdD,
                flags: MemFlagsData::trusted(),
                from: AMode::FPOffset(8),
            });
            tmp.to_reg()
        } else {
            link_reg()
        }
    }

    fn lower_br_table(&mut self, index: Reg, targets: &[MachLabel]) -> Unit {
        let tmp1 = self.temp_writable_reg(I64);
        let tmp2 = self.temp_writable_reg(I64);
        self.emit(&MInst::BrTable {
            index,
            tmp1,
            tmp2,
            default: targets[0],
            targets: Box::new(targets[1..].to_vec()),
        });
    }

    fn vec_shuffle_const(&mut self, mask: u128) -> VCodeConstant {
        let mut bytes = mask.to_le_bytes();
        for b in bytes.iter_mut() {
            // wasm: 0..16 selects the first vector, 16..32 the second.
            let src_first = *b < 16;
            let idx = *b & 0xf;
            *b = idx | if src_first { 0x10 } else { 0 };
        }
        self.lower_ctx
            .use_constant(VCodeConstantData::Generated(bytes.as_slice().into()))
    }

    fn ty_float_vec128(&mut self, ty: Type) -> Option<Type> {
        match ty {
            F32X4 | F64X2 => Some(ty),
            _ => None,
        }
    }

    fn zero_reg(&mut self) -> Reg {
        zero_reg()
    }

    fn stack_reg(&mut self) -> Reg {
        stack_reg()
    }

    fn writable_stack_reg(&mut self) -> WritableReg {
        writable_stack_reg()
    }

    fn link_reg(&mut self) -> Reg {
        link_reg()
    }

    fn writable_link_reg(&mut self) -> WritableReg {
        writable_link_reg()
    }

    fn fp_reg(&mut self) -> Reg {
        fp_reg()
    }

    fn writable_fp_reg(&mut self) -> WritableReg {
        writable_fp_reg()
    }

    fn spilltmp_reg(&mut self) -> Reg {
        spilltmp_reg()
    }

    fn writable_spilltmp_reg(&mut self) -> WritableReg {
        writable_spilltmp_reg()
    }

    fn spilltmp_reg2(&mut self) -> Reg {
        spilltmp_reg2()
    }

    fn sp_preg(&mut self) -> PReg {
        px_reg(3)
    }

    fn fp_preg(&mut self) -> PReg {
        px_reg(22)
    }

    fn fcvt_smin_bound(&mut self, float: Type, int: Type, saturating: bool) -> u64 {
        match (int, float) {
            (I8, F32) if saturating => f32::from(i8::MIN).to_bits().into(),
            (I8, F64) if saturating => f64::from(i8::MIN).to_bits(),
            (I16, F32) if saturating => f32::from(i16::MIN).to_bits().into(),
            (I16, F64) if saturating => f64::from(i16::MIN).to_bits(),

            (_, F32) if !saturating => f32_cvt_to_int_bounds(true, int.bits()).0.to_bits().into(),
            (_, F64) if !saturating => f64_cvt_to_int_bounds(true, int.bits()).0.to_bits(),
            _ => unimplemented!(),
        }
    }

    fn fcvt_smax_bound(&mut self, float: Type, int: Type, saturating: bool) -> u64 {
        match (int, float) {
            (I8, F32) if saturating => f32::from(i8::MAX).to_bits().into(),
            (I8, F64) if saturating => f64::from(i8::MAX).to_bits(),
            (I16, F32) if saturating => f32::from(i16::MAX).to_bits().into(),
            (I16, F64) if saturating => f64::from(i16::MAX).to_bits(),

            (_, F32) if !saturating => f32_cvt_to_int_bounds(true, int.bits()).1.to_bits().into(),
            (_, F64) if !saturating => f64_cvt_to_int_bounds(true, int.bits()).1.to_bits(),
            _ => unimplemented!(),
        }
    }

    fn fcvt_umax_bound(&mut self, float: Type, int: Type, saturating: bool) -> u64 {
        match (int, float) {
            (I8, F32) if saturating => f32::from(u8::MAX).to_bits().into(),
            (I8, F64) if saturating => f64::from(u8::MAX).to_bits(),
            (I16, F32) if saturating => f32::from(u16::MAX).to_bits().into(),
            (I16, F64) if saturating => f64::from(u16::MAX).to_bits(),

            (_, F32) if !saturating => f32_cvt_to_int_bounds(false, int.bits()).1.to_bits().into(),
            (_, F64) if !saturating => f64_cvt_to_int_bounds(false, int.bits()).1.to_bits(),
            _ => unimplemented!(),
        }
    }

    fn fcvt_umin_bound(&mut self, float: Type, saturating: bool) -> u64 {
        assert!(!saturating);
        match float {
            F32 => (-1.0f32).to_bits().into(),
            F64 => (-1.0f64).to_bits(),
            _ => unimplemented!(),
        }
    }

    fn imm12_from_u12(&mut self, arg0: i64) -> Option<Imm12> {
        if (0..=0xfff).contains(&arg0) {
            Some(Imm12::from_u16(arg0 as u16))
        } else {
            None
        }
    }

    fn int_compare_decompose(&mut self, c: IntegerCompare) -> (IntCC, Reg, Reg) {
        (c.kind, c.rs1, c.rs2)
    }
}

/// The main entry point for lowering with ISLE.
pub(crate) fn lower(
    lower_ctx: &mut Lower<MInst>,
    backend: &LoongArch64Backend,
    inst: Inst,
) -> Option<InstOutput> {
    let mut isle_ctx = LoongArch64IsleContext::new(lower_ctx, backend);
    generated_code::constructor_lower(&mut isle_ctx, inst)
}

/// The main entry point for branch lowering with ISLE.
pub(crate) fn lower_branch(
    lower_ctx: &mut Lower<MInst>,
    backend: &LoongArch64Backend,
    branch: Inst,
    targets: &[MachLabel],
) -> Option<()> {
    let mut isle_ctx = LoongArch64IsleContext::new(lower_ctx, backend);
    generated_code::constructor_lower_branch(&mut isle_ctx, branch, targets)
}
