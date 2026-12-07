use crate::{
    compile::{
        CompiledTrace,
        guard::{Guard, GuardId},
        j2::{
            codebuf::ExeCodeBuf,
            hir::{Mod, Switch, TraceEnd, TraceStart},
            regalloc::{RegT, VarLocs},
        },
        jitc_yk::aot_ir::{self, InstId, Statepoint},
    },
    location::HotLocation,
    mt::{CodeId, MT, TraceId},
};
use index_type::{IndexType, vec::TypedVec};
use parking_lot::{Mutex, MutexGuard};
use smallvec::SmallVec;
use std::{
    any::Any,
    ffi::c_void,
    sync::{
        Arc, Weak,
        atomic::{AtomicU32, Ordering},
    },
};

#[derive(Debug)]
pub(super) struct J2CompiledTrace<Reg: RegT> {
    pub mt: Arc<MT>,
    pub trid: TraceId,
    pub hl: Weak<Mutex<HotLocation>>,
    codebuf: ExeCodeBuf,
    pub guards: TypedVec<CompiledGuardIdx, J2CompiledGuard>,
    pub trace_start: J2TraceStart<Reg>,
    pub trace_end: J2TraceEnd,
    code_ids: Vec<CodeId>,
    /// The name used for this trace as linker symbol.
    symbol_name: String,
    vlocs: TypedVec<TraceVarLocsIdx, VarLocs<Reg>>,
    executing: AtomicU32,
}

impl<Reg: RegT + 'static> J2CompiledTrace<Reg> {
    pub(super) fn new(
        mt: Arc<MT>,
        m: &Mod<Reg>,
        hl: Weak<Mutex<HotLocation>>,
        codebuf: ExeCodeBuf,
        mut guards: TypedVec<CompiledGuardIdx, J2CompiledGuard>,
        trace_start: J2TraceStart<Reg>,
        code_ids: Vec<CodeId>,
        vlocs: TypedVec<TraceVarLocsIdx, VarLocs<Reg>>,
    ) -> Self {
        // Extract source trace ID for guard traces.
        let src_ctr = match &m.trace_start {
            TraceStart::Guard { src_ctr, .. } => Some(src_ctr.trid),
            _ => None,
        };

        // Extract target trace ID for coupler traces.
        let tgt_ctr = match &m.trace_end {
            TraceEnd::Coupler { tgt_ctr, .. } => Some(tgt_ctr.trid),
            _ => None,
        };

        let symbol_name =
            Self::get_trace_name(m.trid, &trace_start, &m.trace_end, src_ctr, tgt_ctr);

        let trace_end = match &m.trace_end {
            TraceEnd::Call { .. } => J2TraceEnd::Call,
            TraceEnd::Coupler { tgt_ctr, .. } => J2TraceEnd::Coupler(tgt_ctr.ctrid()),
            TraceEnd::Loop { .. } => J2TraceEnd::Loop,
            TraceEnd::Return { .. } => J2TraceEnd::Return,
            #[cfg(test)]
            TraceEnd::Test { .. } => todo!(),
            #[cfg(test)]
            TraceEnd::TestPeel { .. } => todo!(),
        };

        // Preserve each original deopt target before any side-trace patches it.
        //
        // FIXME: Reading from the code buffer is horendous, but the way we structure
        // `Guard`/`CompiledGuard` makes detangling the mess surprisingly difficult.
        for guard in guards.iter_mut() {
            guard.deopt_targets = guard
                .patch_offs
                .iter()
                .map(|off| {
                    let off = usize::try_from(*off).unwrap();
                    codebuf.read_deopt_ptr(off)
                })
                .collect();
        }
        Self {
            code_ids,
            mt,
            trid: m.trid,
            hl,
            codebuf,
            guards,
            trace_start,
            trace_end,
            symbol_name,
            vlocs,
            executing: AtomicU32::new(0),
        }
    }

    /// Generate a linker symbol name for the compiled trace.
    ///
    /// The symbol name follows the format `__yk_trace_{trid}_{start_type}_{end_type}`, where:
    /// - `start_type` is either `control` (for control point traces) or `guard` (for guard traces,
    ///   optionally including the source trace ID).
    /// - `end_type` indicates how the trace terminates (`loop`, `coupler`, `return`, etc.).
    fn get_trace_name<R: RegT>(
        trid: TraceId,
        trace_start: &J2TraceStart<R>,
        trace_end: &TraceEnd<R>,
        src_ctr: Option<TraceId>,
        tgt_ctr: Option<TraceId>,
    ) -> String {
        let trace_name = match (trace_start, src_ctr) {
            (J2TraceStart::ControlPoint { .. }, _) => {
                format!("__yk_trace_{trid}_control")
            }
            (J2TraceStart::Guard { .. }, Some(src)) => {
                format!("__yk_trace_{trid}_guard_{src}")
            }
            (J2TraceStart::Guard { .. }, None) => format!("__yk_trace_{trid}_guard"),
        };

        match trace_end {
            TraceEnd::Call { .. } => format!("{trace_name}_call"),
            TraceEnd::Loop { .. } => format!("{trace_name}_loop"),
            TraceEnd::Coupler { .. } => {
                let tgt = tgt_ctr.unwrap();
                format!("{trace_name}_coupler_{tgt}")
            }
            TraceEnd::Return { .. } => format!("{trace_name}_return"),
            #[cfg(test)]
            TraceEnd::Test { .. } => format!("{trace_name}_test"),
            #[cfg(test)]
            TraceEnd::TestPeel { .. } => format!("{trace_name}_testpeel"),
        }
    }

    pub(super) fn bid(&self, gidx: CompiledGuardIdx) -> aot_ir::BBlockId {
        self.guards[gidx].bid()
    }

    pub(super) fn guard(&self, gidx: CompiledGuardIdx) -> &J2CompiledGuard {
        &self.guards[gidx]
    }

    pub(super) fn args_vlocs(&self) -> &[VarLocs<Reg>] {
        match &self.trace_start {
            J2TraceStart::ControlPoint { args_vlocs, .. } => args_vlocs,
            J2TraceStart::Guard { stack_off: _ } => todo!(),
        }
    }

    pub(super) fn guard_stack_off(&self, gidx: CompiledGuardIdx) -> u32 {
        match self.trace_start {
            J2TraceStart::ControlPoint { stack_off, .. }
            | J2TraceStart::Guard { stack_off, .. } => {
                stack_off + self.guards[gidx].extra_stack_len
            }
        }
    }

    /// Return the size of the stack of the entry block. This is used by side-traces to set the
    /// stack pointer to the right value just before jumping to a loop / coupler trace.
    pub(super) fn entry_stack_off(&self) -> u32 {
        match self.trace_start {
            J2TraceStart::ControlPoint { stack_off, .. }
            | J2TraceStart::Guard { stack_off, .. } => stack_off,
        }
    }

    /// If a sidetrace can jump straight to this trace, return the address it should jump to.
    ///
    /// # Panics
    ///
    /// If this trace cannot be jumped straight to by a sidetrace.
    pub(super) fn sidetrace_entry(&self) -> *const u8 {
        match self.trace_start {
            J2TraceStart::ControlPoint { sidetrace_off, .. } => {
                self.codebuf.sidetrace_entry(sidetrace_off)
            }
            J2TraceStart::Guard { .. } => unreachable!(),
        }
    }

    /// Get the [VarLocs] at `idx` in this trace.
    ///
    /// # Panics
    ///
    /// If `idx` is out of bounds.
    pub(super) fn vlocs(&self, idx: TraceVarLocsIdx) -> &VarLocs<Reg> {
        self.vlocs.get(idx).unwrap()
    }
}

impl<Reg: RegT + 'static> CompiledTrace for J2CompiledTrace<Reg> {
    fn ctrid(&self) -> TraceId {
        self.trid
    }

    fn as_any(self: Arc<Self>) -> Arc<dyn Any + Send + Sync + 'static> {
        self
    }

    fn guard(&self, gid: GuardId) -> &Guard {
        let gidx = CompiledGuardIdx::from_raw_index(usize::from(gid));
        self.guards[gidx].guard()
    }

    // FIXME: This should really be handled in the backend, but the structure of CompiledTrace
    // / J2CompiledTrace makes this awkward.
    #[cfg(target_arch = "x86_64")]
    fn patch_guard(&self, gid: GuardId, tgt: *const std::ffi::c_void) {
        let gidx = CompiledGuardIdx::from_raw_index(usize::from(gid));
        let low = usize::try_from(*self.guards[gidx].patch_offs.iter().min().unwrap()).unwrap();
        let high =
            usize::try_from(*self.guards[gidx].patch_offs.iter().max().unwrap() + 8).unwrap();
        self.codebuf.patch(low, high - low, move |low_ptr| {
            for patch_off in &self.guards[gidx].patch_offs {
                let patch_off = usize::try_from(*patch_off).unwrap();
                let patch_addr = unsafe { low_ptr.byte_add(patch_off - low) };
                assert_eq!(patch_addr.addr() % 8, 0);
                unsafe {
                    (patch_addr as *mut u64).write(u64::try_from(tgt.addr()).unwrap());
                }
            }
        });
    }

    fn entry(&self) -> *const c_void {
        self.codebuf.entry_ptr() as *const c_void
    }

    fn hl(&self) -> &std::sync::Weak<parking_lot::Mutex<HotLocation>> {
        &self.hl
    }

    fn code(&self) -> &[u8] {
        self.codebuf.as_slice()
    }

    fn set_guard_to_deopt(&self, gid: GuardId, tid: TraceId) {
        let cgid = CompiledGuardIdx::from_raw_index(usize::from(gid));
        let guard = self.guard(cgid);
        guard.guard().retire_cid(tid, || {
            for (off, target) in guard.patch_offs.iter().zip(&guard.deopt_targets) {
                self.codebuf
                    .patch(usize::try_from(*off).unwrap(), 8, |addr| {
                        assert_eq!(addr.addr() % 8, 0);
                        unsafe {
                            (addr as *mut u64).write(u64::try_from(*target).unwrap());
                        }
                    });
            }
        });
    }

    fn code_ids(&self) -> &[CodeId] {
        &self.code_ids
    }

    fn coupler_target(&self) -> Option<TraceId> {
        match self.trace_end {
            J2TraceEnd::Call | J2TraceEnd::Loop | J2TraceEnd::Return => None,
            J2TraceEnd::Coupler(trid) => Some(trid),
        }
    }

    fn name(&self) -> String {
        self.symbol_name.clone()
    }

    fn is_executing<'a>(&'a self, _lk: &'a MutexGuard<'a, HotLocation>) -> bool {
        debug_assert!(std::ptr::eq(MutexGuard::mutex(_lk), self.hl.as_ptr()));
        self.executing.load(Ordering::Acquire) > 0
    }

    fn inc_executing<'a>(&'a self, _lk: &'a MutexGuard<'a, HotLocation>) {
        debug_assert!(std::ptr::eq(MutexGuard::mutex(_lk), self.hl.as_ptr()));
        self.executing.fetch_add(1, Ordering::Relaxed);
    }

    fn dec_executing(&self) {
        self.executing.fetch_sub(1, Ordering::Release);
    }
}

/// Where did this J2 compiled trace start?
#[derive(Debug)]
pub(super) enum J2TraceStart<Reg: RegT> {
    ControlPoint {
        entry_statepoint: &'static Statepoint,
        /// The offset into the compiled trace that sidetraces should jump to.
        sidetrace_off: usize,
        /// The variable locations at `sidetrace_off`. Every entry in `entry_statepoint.lives` will
        /// have an entry in `args_vlocs`, in order. In other words,
        /// `entry_statepoint.lives.iter().zip(args_vlocs.iter())` is guaranteed to work as
        /// expected.
        ///
        /// However, some variables will have empty `VarLocs`. In other words, while this coupler
        /// trace guarantees to accept variables being set in accordance with
        /// `entry_statepoint.lives`, it is also happy with a non-strict subset of those. That
        /// means that other traces jumping to this coupler trace only need to deal with the subset
        /// recorded in `args_vlocs` (i.e. they can ignore the superset in
        /// `entry_statepoint.lives`).
        args_vlocs: Vec<VarLocs<Reg>>,
        stack_off: u32,
    },
    Guard {
        stack_off: u32,
    },
}

/// Where did this J2 compiled trace end?
#[derive(Debug)]
pub(super) enum J2TraceEnd {
    Call,
    Coupler(TraceId),
    Loop,
    Return,
}

#[derive(Debug)]
pub(super) struct J2CompiledGuard {
    // Generic yk stuff that probably should be stored in a struct at the `compile/mod.rs` level.
    guard: Guard,

    // j2 specific stuff.
    pub kind: GuardKind,
    /// The block ID of the guard, needed for `prev_bid` in `aot_to_hir`.
    bid: aot_ir::BBlockId,
    /// The [DeoptFrame]s necessary to reconstruct the stackframes for this guard. See also
    /// [Self::deopt_vars].
    pub deopt_frames: SmallVec<[DeoptFrame; 2]>,
    /// The variables used on entry to the guard. These are stored as an ordered, flat, sequence,
    /// corresponding to the sequence of [Self::deopt_frames]. For example, if `deopt_frames` has 2
    /// frames, the first of which needs 3 variables and the second 1 variable entry_vars would
    /// look as follows:
    /// ```text
    /// [a, b, c, d]
    ///  ^^^^^^^
    ///     |     ^
    ///     |   deopt_frames[1] variable
    ///     |
    ///  deopt_frames[0] variables
    /// ```
    pub deopt_vars: Vec<DeoptVar>,
    /// All of the instruction offsets in the associated machine code which will need to be patched
    /// when a sidetrace is compiled. Stored in order of guards in the trace.
    patch_offs: SmallVec<[u32; 2]>,
    /// Pointers to the deopt stub. Stored in order of guards in the trace.
    deopt_targets: SmallVec<[usize; 2]>,
    /// How much additional space will this guard have consumed relative to the main part of the
    /// trace it was part of?
    pub extra_stack_len: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub(super) enum GuardKind {
    Normal,
    Promote {
        iid: InstId,
        /// The promoted value's offset in `deopt_vars`.
        var_off: usize,
        /// How many times have we specialised from this particular promotion call?
        depth: usize,
    },
    /// If this guard:
    ///
    ///   1. is the first guard in a trace,
    ///   2. relates to an LLVM-level `switch`,
    ///
    /// then this records the information necessary for subsequent sidetraces to deal with the
    /// switch properly.
    Switch(Switch),
}

/// The offset of a [VarLocs] within [J2CompiledTrace::vlocs].
#[derive(Clone, Copy, Debug, Eq, Hash, IndexType, Ord, PartialEq, PartialOrd)]
pub(super) struct TraceVarLocsIdx(u16);

impl J2CompiledGuard {
    pub(super) fn new(
        kind: GuardKind,
        bid: aot_ir::BBlockId,
        deopt_frames: SmallVec<[DeoptFrame; 2]>,
        deopt_vars: Vec<DeoptVar>,
        patch_offs: SmallVec<[u32; 2]>,
        extra_stack_len: u32,
    ) -> Self {
        Self {
            kind,
            bid,
            deopt_frames,
            deopt_vars,
            guard: Guard::new(),
            patch_offs,
            deopt_targets: SmallVec::new(),
            extra_stack_len,
        }
    }

    pub(super) fn bid(&self) -> aot_ir::BBlockId {
        self.bid
    }

    pub(super) fn guard(&self) -> &Guard {
        &self.guard
    }
}

/// The information about a frame necessary for deopt and side-tracing.
#[derive(Debug)]
pub(super) struct DeoptFrame {
    pub pc: InstId,
    pub pc_statepoint: &'static Statepoint,
}

impl PartialEq for DeoptFrame {
    fn eq(&self, other: &Self) -> bool {
        self.pc == other.pc && std::ptr::eq(self.pc_statepoint, other.pc_statepoint)
    }
}

/// Variable locations at the end of a guard body.
///
/// Since traces often have huge numbers of `DeoptVar`s, we optimise their storage: they don't
/// store [VarLocs] directly, but indirect into [J2CompiledTrace::vlocs]. Because guards tend to
/// vary only slightly from their predecessor, this allows us to share (fairly bulky) [VarLocs]
/// amongst many `DeoptVar`s. This is a significant win (more than halving memory) and worth the
/// indirection.
#[derive(Clone, Debug, PartialEq)]
#[repr(C, packed)]
pub(super) struct DeoptVar {
    pub bitw: u32,
    /// The variable locations relevant to deopt. None of these will be [VarLoc::Reg] only: they
    /// will contain at least one `Const`, `Stack`, or `StackOff`. This may contain "unnecessary"
    /// spills (but they're necessary for deopt)
    pub deopt_fromvlocs: TraceVarLocsIdx,
    /// Where deopt needs to put variables so that AOT execution can resume.
    pub deopt_tovlocs: TraceVarLocsIdx,
    /// The variable locations relevant to a sidetrace. Unlike [Self::deopt_fromvlocs] this can be
    /// a single [VarLoc::Reg] (and will not contain any spills only necessary for deopt).
    pub sidetrace_fromvlocs: TraceVarLocsIdx,
}

#[derive(Clone, Copy, Debug, Eq, Hash, IndexType, Ord, PartialEq, PartialOrd)]
pub(super) struct CompiledGuardIdx(u16);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        aotsmp::StackMapIdx,
        compile::j2::{
            hir::{Block, TraceEnd},
            x64::Reg,
        },
    };
    use index_type::vec::TypedVec;
    use std::sync::LazyLock;

    fn empty_block() -> Block {
        Block {
            insts: TypedVec::new(),
            guard_extras: TypedVec::new(),
        }
    }

    // Dummy DeoptStatepoint for testing
    static TEST_DEOPT_STATEPOINT: LazyLock<Statepoint> = LazyLock::new(|| Statepoint {
        smapidx: StackMapIdx::from_raw_index(0),
        lives: Vec::new(),
    });

    #[test]
    fn test_get_trace_name_control_loop() {
        let start = J2TraceStart::ControlPoint::<Reg> {
            entry_statepoint: &TEST_DEOPT_STATEPOINT,
            args_vlocs: vec![],
            stack_off: 0,
            sidetrace_off: 0,
        };
        let end = TraceEnd::Loop::<Reg> {
            entry: empty_block(),
            peel: None,
        };
        assert_eq!(
            J2CompiledTrace::<Reg>::get_trace_name(TraceId::from_u64(42), &start, &end, None, None),
            "__yk_trace_42_control_loop"
        );
    }

    #[test]
    fn test_format_trace_name_control_return() {
        let trid = TraceId::from_u64(42);
        let start = J2TraceStart::ControlPoint::<Reg> {
            entry_statepoint: &TEST_DEOPT_STATEPOINT,
            args_vlocs: vec![],
            stack_off: 0,
            sidetrace_off: 0,
        };
        let end = TraceEnd::Return::<Reg> {
            entry: empty_block(),
            exit_statepoint: &TEST_DEOPT_STATEPOINT,
        };
        assert_eq!(
            J2CompiledTrace::<Reg>::get_trace_name(trid, &start, &end, None, None),
            "__yk_trace_42_control_return"
        );
    }

    #[test]
    fn test_get_trace_name_guard_loop() {
        let trid = TraceId::from_u64(42);
        let start = J2TraceStart::Guard::<Reg> { stack_off: 0 };
        let end = TraceEnd::Loop::<Reg> {
            entry: empty_block(),
            peel: None,
        };
        assert_eq!(
            J2CompiledTrace::<Reg>::get_trace_name(
                trid,
                &start,
                &end,
                Some(TraceId::from_u64(5)),
                None
            ),
            "__yk_trace_42_guard_5_loop"
        );
    }

    #[test]
    fn test_get_trace_name_guard_return() {
        let trid = TraceId::from_u64(42_u64);
        let start = J2TraceStart::Guard::<Reg> { stack_off: 0 };
        let end = TraceEnd::Return::<Reg> {
            entry: empty_block(),
            exit_statepoint: &TEST_DEOPT_STATEPOINT,
        };
        assert_eq!(
            J2CompiledTrace::<Reg>::get_trace_name(
                trid,
                &start,
                &end,
                Some(TraceId::from_u64(5_u64)),
                None
            ),
            "__yk_trace_42_guard_5_return"
        );
    }
}
