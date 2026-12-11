//! High-level HIR to asm.
//!
//! This module is where j2 does the high-level parts of HIR to asm conversion ([HirToAsm]). It has
//! no understanding of backend details, which are hidden behind the [HirToAsmBackend] trait.
//! Backends (e.g. x64) then implement that trait to do all the platform specific things they need
//! and want to.
//!
//! We expect backends to want to perform optimisations of their own, which means that they may be
//! able to sometimes combine *m* HIR instructions into *n* machine instruction where *m > n*. When
//! this is done on the main body of a trace, it opens up further opportunities to push
//! instructions into a guard body. Because of this, the mechanism for assembling a trace is that
//! we first process the trace's main body and then process guard bodies.
//!
//!
//! ### Output format of different trace kinds
//!
//! Traces are represented as ([TraceStart], [TraceEnd]) pairs.
//!
//! ## (ControlPoint, Coupler) traces
//!
//! These traces take the form:
//!
//! ```text
//! <guard body n>
//! ...
//! <guard body 1>
//! call __yk_j2_deopt
//! <stack adjustment>
//! <control point args shuffle>
//! iter0_label:
//! <instrs>
//! jmp tgt_ctr.iter0_label
//! <data>
//! ```
//!
//! ## (ControlPoint, Loop) traces
//!
//! These traces have two different forms. If there is a peeled iteration they have the form:
//!
//! ```text
//! <guard body n>
//! ...
//! <guard body 1>
//! call __yk_j2_deopt
//! <stack adjustment>
//! <control point args shuffle>
//! iter0_label:
//! <instrs for first iteration of the loop>
//! peel_label:
//! <instrs for the first peeled iteration of the loop>
//! jmp peel_label
//! <data>
//! ```
//!
//! otherwise they take the form:
//!
//! ```text
//! <guard body n>
//! ...
//! <guard body 1>
//! call __yk_j2_deopt
//! <stack adjustment>
//! iter0_label:
//! <control point args shuffle>
//! <instrs for first iteration of the loop>
//! jmp iter0_label
//! <data>
//! ```
//!
//!
//! ## (ControlPoint, Return) traces
//!
//! These traces take the form:
//!
//! ```text
//! <guard body n>
//! ...
//! <guard body 1>
//! <data>
//! call __yk_j2_deopt
//! <stack adjustment>
//! <control point args shuffle>
//! iter0_label:
//! <instrs>
//! return
//! ```
//!
//! Where `return` is a machine level `return`.
//!
//!
//! ## (Guard, Coupler) traces
//!
//! These traces take the form:
//!
//! ```text
//! <instrs>
//! <stack adjustment>
//! jmp tgt_ctr.iter0_label
//! <guard body n>
//! ...
//! <guard body 1>
//! call __yk_j2_deopt
//! <data>
//! ```

use crate::{
    aotsmp::AOT_STACKMAPS,
    aotsmp::StackMapIdx,
    compile::{
        CompilationError, CompiledTrace, Statepoint,
        j2::{
            codebuf::ExeCodeBuf,
            compiled_trace::{
                CompiledGuardIdx, DeoptFrame, DeoptVar, GuardKind, J2CompiledGuard,
                J2CompiledTrace, J2TraceStart, TraceVarLocsIdx,
            },
            effects::Effects,
            hir::*,
            regalloc::{PeelRegsBuilderT, RegAlloc, RegFill, RegT, VarLoc, VarLocs},
        },
        jitc_yk::aot_ir::{self},
    },
    location::HotLocation,
    log::log_ir,
    mt::{CodeId, MT, TraceId},
    varlocs,
};
use index_type::{IndexType, vec::TypedVec};
use parking_lot::Mutex;
use rustc_hash::FxHashMap;
use smallvec::{SmallVec, smallvec, smallvec_inline};
use std::{collections::hash_map::Entry, ffi::c_void, mem, sync::Arc};
use test_stubs::test_stubs;
use vob::Vob;

pub(super) struct HirToAsm<'a, AB: HirToAsmBackend> {
    m: &'a Mod<AB::Reg>,
    hl: Arc<Mutex<HotLocation>>,
    be: AB,
    log: bool,
    /// The intermediate [AsmGuard] for each [Guard] block in a trace's "main" (i.e. non-[Guard])
    /// blocks. These use [GuardBlockIdx] to emphasise that there is a 1:1 mapping between
    /// [GuardExtra::gbidx] and this [TypedVec].
    /// These will initially be set to `None`; as the main blocks are processed, they will be set
    /// to `Some`. Note: [Self::asm_guards] will empty this [TypedVec] completely.
    gexits: Vec<GuardExit<'a, AB>>,
}

impl<'a, AB: HirToAsmBackend> HirToAsm<'a, AB> {
    pub(super) fn new(m: &'a Mod<AB::Reg>, hl: Arc<Mutex<HotLocation>>, be: AB, log: bool) -> Self {
        Self {
            m,
            hl,
            be,
            log,
            gexits: Vec::new(),
        }
    }

    pub(super) fn build(
        mut self,
        mt: Arc<MT>,
        code_ids: Vec<CodeId>,
    ) -> Result<Arc<dyn CompiledTrace>, CompilationError> {
        // `labels_off` are the offsets required by `gbodies`: note that some guard bodies have
        // multiple labels, so this is an M:N (where N>=M) relationship.
        let (buf, gbodies, labels_off, log, trace_start) = match &self.m.trace_start {
            TraceStart::ControlPoint { entry_statepoint } => {
                let aot_smaps = AOT_STACKMAPS.as_ref().unwrap();
                // FIXME: Relying on stackmap 0 being the control point is a horrible hack.
                let base_stack_off = u32::try_from({
                    let (smap, prologue) = aot_smaps.get(StackMapIdx::from_raw_index(0));
                    if prologue.hasfp {
                        // FIXME: This needs porting! https://github.com/ykjit/yk/issues/1936
                        #[cfg(not(target_arch = "x86_64"))]
                        panic!();
                        // The frame size includes RBP, but we only want to include the
                        // local variables.
                        smap.size - 8
                    } else {
                        smap.size
                    }
                })
                .unwrap();

                let spill_stack_off = base_stack_off + AB::SIZE_CONTROL_POINT_SAVE_AREA;

                let (rec, _) = aot_smaps.get(entry_statepoint.smapidx);
                let mut args_vlocs = rec
                    .live_vals
                    .iter()
                    .map(|smap| AB::smp_to_vloc(smap, RegFill::Undefined))
                    .collect::<Vec<_>>();

                for vlocs in args_vlocs.iter_mut() {
                    vlocs.retain(|x| {
                        if let VarLoc::Reg(reg, _fill) = x
                            && reg.is_caller_saved()
                        {
                            // Because of the way we call traces (see bc59d8bff411931440459fa3377a137e8537a32f
                            // for details), caller saved registers are potentially corrupted at the very start
                            // of ControlPoint traces
                            false
                        } else {
                            true
                        }
                    });
                }

                let (entry, ra, bentry) = match &self.m.trace_end {
                    TraceEnd::Call { entry } => {
                        let ra = RegAlloc::<AB>::new(self.m, entry, &args_vlocs, spill_stack_off);
                        (entry, ra, BlockEntry::ControlPoint)
                    }
                    TraceEnd::Coupler { entry, tgt_ctr } => {
                        let mut ra =
                            RegAlloc::<AB>::new(self.m, entry, &args_vlocs, spill_stack_off);
                        self.be.star_coupler_end(tgt_ctr)?;
                        ra.set_term_vlocs(
                            &mut self.be,
                            entry,
                            false,
                            &args_vlocs,
                            tgt_ctr.args_vlocs(),
                        )?;
                        (entry, ra, BlockEntry::ControlPoint)
                    }
                    TraceEnd::Loop { entry, peel } => match peel {
                        Some(peel) => {
                            assert_eq!(args_vlocs.len(), peel.term_vars().len());

                            let peel_vlocs = self.peel_vlocs(&args_vlocs, peel);
                            let mut ra =
                                RegAlloc::<AB>::new(self.m, peel, &peel_vlocs, spill_stack_off);
                            let peel_label = self.be.controlpoint_loop_end()?;
                            ra.set_term_vlocs(&mut self.be, peel, true, &peel_vlocs, &peel_vlocs)?;
                            let peel_stack_off = self
                                .p_block(peel, Some(peel), ra, &peel_vlocs, BlockEntry::Other)?
                                .stack_off;
                            self.be.controlpoint_peel_start(peel_label);

                            if self.log {
                                self.be.log("peel".to_owned());
                            }

                            let mut ra =
                                RegAlloc::<AB>::new(self.m, entry, &args_vlocs, peel_stack_off);
                            ra.set_term_vlocs(&mut self.be, entry, true, &args_vlocs, &peel_vlocs)?;
                            (entry, ra, BlockEntry::ControlPoint)
                        }
                        None => {
                            let mut ra =
                                RegAlloc::<AB>::new(self.m, entry, &args_vlocs, spill_stack_off);
                            let iter0_label = self.be.controlpoint_loop_end()?;
                            ra.set_term_vlocs(&mut self.be, entry, true, &args_vlocs, &args_vlocs)?;
                            (entry, ra, BlockEntry::UnpeeledLoop(iter0_label))
                        }
                    },
                    TraceEnd::Return {
                        entry,
                        exit_statepoint,
                    } => {
                        let mut ra =
                            RegAlloc::<AB>::new(self.m, entry, &args_vlocs, spill_stack_off);
                        let rtn_val = match entry.term_vars() {
                            [x] => Some(*x),
                            [] => None,
                            _ => unreachable!(),
                        };
                        self.be.star_return_end(
                            &mut ra,
                            entry,
                            InstIdx::from_raw_index(entry.insts_len() - 1),
                            exit_statepoint,
                            rtn_val,
                        )?;
                        ra.set_term_vlocs(&mut self.be, entry, false, &args_vlocs, &[])?;
                        (entry, ra, BlockEntry::ControlPoint)
                    }
                    #[cfg(test)]
                    TraceEnd::Test { .. } | TraceEnd::TestPeel { .. } => todo!(),
                };

                let GeneratedBlock {
                    stack_off: entry_stack_off,
                    inter_trace_entry: Some((iter0_label, iter0_vlocs)),
                } = self.p_block(entry, Some(entry), ra, &args_vlocs, bentry)?
                else {
                    unreachable!()
                };
                self.be.controlpoint_start(entry_stack_off - base_stack_off);

                if self.log {
                    self.be.log("entry".to_owned());
                }
                let gbodies = self.asm_guards()?;
                let all_labels = gbodies
                    .iter()
                    .flat_map(|GuardBody { patch_labels, .. }| patch_labels.iter().cloned())
                    .chain([iter0_label])
                    .collect::<Vec<_>>();
                let (buf, log, mut labels_off) = self.be.build_exe(&all_labels)?;
                let sidetrace_off = labels_off.pop().unwrap();
                let trace_start = J2TraceStart::ControlPoint {
                    args_vlocs: iter0_vlocs,
                    entry_statepoint,
                    stack_off: entry_stack_off,
                    sidetrace_off,
                };
                (buf, gbodies, labels_off, log, trace_start)
            }
            TraceStart::Guard {
                src_ctr,
                src_gidx: src_gridx,
                args_vlocs,
            } => {
                let src_stack_off = src_ctr.guard_stack_off(*src_gridx);
                let entry_stack_off = match &self.m.trace_end {
                    TraceEnd::Call { entry } => {
                        let ra = RegAlloc::<AB>::new(self.m, entry, args_vlocs, src_stack_off);
                        self.p_block(entry, Some(entry), ra, args_vlocs, BlockEntry::Other)?
                            .stack_off
                    }
                    TraceEnd::Coupler { entry, tgt_ctr } => {
                        let mut ra = RegAlloc::<AB>::new(self.m, entry, args_vlocs, src_stack_off);
                        self.be.star_coupler_end(tgt_ctr)?;
                        ra.set_term_vlocs(
                            &mut self.be,
                            entry,
                            false,
                            args_vlocs,
                            tgt_ctr.args_vlocs(),
                        )?;
                        self.p_block(entry, Some(entry), ra, args_vlocs, BlockEntry::Other)?
                            .stack_off
                    }
                    TraceEnd::Loop { .. } => unreachable!(),
                    TraceEnd::Return {
                        entry,
                        exit_statepoint,
                    } => {
                        let mut ra = RegAlloc::<AB>::new(self.m, entry, args_vlocs, src_stack_off);
                        let rtn_val = match entry.term_vars() {
                            [x] => Some(*x),
                            [] => None,
                            _ => unreachable!(),
                        };
                        self.be.star_return_end(
                            &mut ra,
                            entry,
                            InstIdx::from_raw_index(entry.insts_len() - 1),
                            exit_statepoint,
                            rtn_val,
                        )?;
                        ra.set_term_vlocs(&mut self.be, entry, false, args_vlocs, &[])?;
                        self.p_block(entry, Some(entry), ra, args_vlocs, BlockEntry::Other)?
                            .stack_off
                    }
                    #[cfg(test)]
                    TraceEnd::Test { .. } | TraceEnd::TestPeel { .. } => todo!(),
                };
                self.be.guard_coupler_start(entry_stack_off - src_stack_off);
                let gbodies = self.asm_guards()?;
                let modkind = J2TraceStart::Guard {
                    stack_off: entry_stack_off,
                };
                let all_labels = gbodies
                    .iter()
                    .flat_map(|GuardBody { patch_labels, .. }| patch_labels.iter().cloned())
                    .collect::<Vec<_>>();
                let (buf, log, labels_off) = self.be.build_exe(&all_labels)?;
                (buf, gbodies, labels_off, log, modkind)
            }
            #[cfg(test)]
            TraceStart::Test => unreachable!(),
        };

        // Convert [GuardBody]s into [J2CompiledGuard]s.
        let mut labels_iter = labels_off.into_iter();
        let mut vlocs_builder = TraceVarLocsBuilder::new();
        let mut guards: TypedVec<CompiledGuardIdx, J2CompiledGuard> =
            TypedVec::with_capacity(gbodies.len_usize());
        for GuardBody {
            kind,
            patch_labels,
            bid,
            deopt_frames,
            deopt_vars,
            extra_stack_len,
        } in gbodies
        {
            let prev = guards
                .last()
                .map(|g| g.deopt_vars.as_slice())
                .unwrap_or_default();
            let deopt_vars = deopt_vars
                .into_iter()
                .enumerate()
                .map(|(i, deopt_var)| {
                    let prev = prev.get(i);
                    Ok(DeoptVar {
                        bitw: deopt_var.bitw,
                        deopt_fromvlocs: vlocs_builder
                            .insert(deopt_var.deopt_fromvlocs, prev.map(|x| x.deopt_fromvlocs))?,
                        deopt_tovlocs: vlocs_builder
                            .insert(deopt_var.deopt_tovlocs, prev.map(|x| x.deopt_tovlocs))?,
                        sidetrace_fromvlocs: vlocs_builder.insert(
                            deopt_var.sidetrace_fromvlocs,
                            prev.map(|x| x.sidetrace_fromvlocs),
                        )?,
                    })
                })
                .collect::<Result<Vec<_>, CompilationError>>()?;

            guards.push(J2CompiledGuard::new(
                kind,
                bid,
                deopt_frames,
                deopt_vars,
                (0..patch_labels.len())
                    .map(|_| u32::try_from(labels_iter.next().unwrap()).unwrap())
                    .collect::<SmallVec<[_; 2]>>(),
                extra_stack_len,
            ));
        }

        if self.log {
            let ds = if let Some(x) = &self.hl.lock().debug_str {
                format!(": {}", x.as_str())
            } else {
                "".to_owned()
            };
            log_ir(&format!(
                "--- Begin jit-asm{ds} ---\n; {}\n{}\n--- End jit-asm ---\n",
                self.m
                    .json_info()
                    .split("\n")
                    .collect::<Vec<_>>()
                    .join("\n; "),
                log.unwrap()
            ));
        }

        Ok(Arc::new(J2CompiledTrace::<AB::Reg>::new(
            mt,
            self.m,
            Arc::downgrade(&self.hl),
            buf,
            guards,
            trace_start,
            code_ids,
            vlocs_builder.build(),
        )))
    }

    /// Test [TraceEnd::Test] builds. These are treated, roughly, as non-looping traces. Optionally
    /// they do not have to end in a [Term] instruction.
    #[cfg(test)]
    pub(super) fn build_test(mut self) -> Result<AB::BuildTest, CompilationError> {
        let TraceEnd::Test { args_vlocs, block } = &self.m.trace_end else {
            panic!()
        };
        // Assemble the body
        let mut ra = RegAlloc::<AB>::new(self.m, block, args_vlocs, 0);
        // Currently we don't force tests to end with [Term] instructions.
        if let Inst::Term(_) = block.insts.last().unwrap() {
            ra.set_term_vlocs(&mut self.be, block, true, args_vlocs, args_vlocs)?;
        }
        let stack_off = self
            .p_block(block, Some(block), ra, args_vlocs, BlockEntry::Other)?
            .stack_off;
        self.be.guard_coupler_start(stack_off);

        self.asm_guards()?;

        Ok(self.be.build_test(&[]))
    }

    /// Test [TraceEnd::TestPeel] builds. These have tighter requirements than [TraceEnd::Test]:
    /// both [Block]s in the test must end in [Term] instructions.
    #[cfg(test)]
    pub(super) fn build_test_peel(mut self) -> Result<AB::BuildTest, CompilationError> {
        let TraceEnd::TestPeel {
            args_vlocs,
            entry,
            peel,
        } = &self.m.trace_end
        else {
            panic!()
        };
        // Assemble the body
        let peel_vlocs = self.peel_vlocs(args_vlocs, peel);
        let mut ra = RegAlloc::<AB>::new(self.m, peel, &peel_vlocs, 0);
        let peel_label = self.be.controlpoint_loop_end()?;
        ra.set_term_vlocs(&mut self.be, peel, true, &peel_vlocs, &peel_vlocs)?;
        let peel_stack_off = self
            .p_block(peel, Some(peel), ra, &peel_vlocs, BlockEntry::Other)?
            .stack_off;
        self.be.controlpoint_peel_start(peel_label);

        let mut ra = RegAlloc::<AB>::new(self.m, entry, args_vlocs, peel_stack_off);
        ra.set_term_vlocs(&mut self.be, entry, true, args_vlocs, &peel_vlocs)?;
        let entry_stack_off = self
            .p_block(entry, Some(entry), ra, args_vlocs, BlockEntry::ControlPoint)?
            .stack_off;
        self.be.controlpoint_start(entry_stack_off);

        self.asm_guards()?;

        Ok(self.be.build_test(&[]))
    }

    /// Return decent (we can probably never get perfect!) [VarLocs] for the peeled block.
    fn peel_vlocs(&self, args_vlocs: &[VarLocs<AB::Reg>], peel: &Block) -> Vec<VarLocs<AB::Reg>> {
        // The challenge we have is that we can't know exactly what would the best set of [VarLocs]
        // will be until we've generated code, at which point it's far too late. Fortunately we can
        // do some things that are definite wins and some things that are likely to be wins.
        //
        // We start by trimming `args_vlocs` down so that (a) constants have no VarLocs (a
        // definite win) (b) we get rid of any register allocations coming from LLVM where there is
        // a non-register in the VarLocs (we might not even use some of these variables in the
        // peeled loop, so we don't want to waste a register on them). Then we use a
        // [PeelRegsBuilderT] object to make a reasonable stab at initial register allocations for
        // the vlocs.
        let mut peel_vlocs = args_vlocs
            .iter()
            .enumerate()
            .map(|(iidx, vlocs)| {
                if matches!(peel.inst(InstIdx::from_raw_index(iidx)), Inst::Const(_)) {
                    VarLocs::new()
                } else if let Some(x) = vlocs.iter().find(|x| matches!(x, VarLoc::Reg(_, _))) {
                    let mut new_vlocs = vlocs.clone();
                    new_vlocs.retain(|x| !matches!(x, VarLoc::Reg(_, _)));
                    if !new_vlocs.is_empty() {
                        new_vlocs
                    } else {
                        // If we do have to keep a register around, make sure
                        // we only keep one per `Arg`.
                        varlocs![x.to_owned()]
                    }
                } else {
                    vlocs.clone()
                }
            })
            .collect::<Vec<_>>();

        let mut prb = AB::peel_regs_builder();
        // We now have to make sure we don't allocate the same register twice. There may still be
        // registers we couldn't get rid of in `args_vlocs` (they may not have associated `Stack` /
        // `StackOff`s) so enumerate those.
        for vlocs in &peel_vlocs {
            for vloc in vlocs.iter() {
                if let VarLoc::Reg(reg, _) = vloc {
                    prb.force_set(*reg);
                }
            }
        }

        let mut process = |prb: &mut AB::PeelRegsBuilder,
                           ignore_caller_save: bool,
                           cur_iidx: InstIdx,
                           op_iidx: InstIdx| {
            if let Inst::Arg(_) = peel.inst(op_iidx)
                && !peel_vlocs[op_iidx.to_raw_index()]
                    .iter()
                    .any(|x| matches!(x, VarLoc::Reg(_, _)))
                && let Some(reg) =
                    prb.try_alloc_reg_for(self.m, peel, ignore_caller_save, cur_iidx, op_iidx)
            {
                if peel.term_vars().contains(&op_iidx) {
                    // For loop invariant values, we want to reuse stack values if there are any:
                    // donig so means we won't need to respill in the peel.
                    peel_vlocs[op_iidx.to_raw_index()].push(VarLoc::Reg(reg, RegFill::Undefined));
                } else {
                    // If this value isn't loop invariant, erasing any stack values is a win: if
                    // we're really lucky the value will never need to be spilt; if we're unlucky,
                    // it will at worst be spilt part of the way through a trace (and won't need a
                    // costly move at the trace's end).
                    peel_vlocs[op_iidx.to_raw_index()] =
                        varlocs![VarLoc::Reg(reg, RegFill::Undefined)];
                }
            }
        };
        let mut ignore_caller_save = false;
        for (iidx, inst) in peel
            .insts_iter(..)
            .skip_while(|(_, x)| matches!(x, Inst::Arg(_) | Inst::Const(_)))
            .take_while(|(_, x)| !matches!(x, Inst::Term(_)))
        {
            if prb.is_full(ignore_caller_save) {
                break;
            }
            if let Inst::Guard(Guard { cond, .. }) = inst {
                // We don't want guard exit variables to end up in registers,
                // but we do want the condition variable to do so (if it makes
                // sense).
                process(&mut prb, ignore_caller_save, iidx, *cond);
                continue;
            }
            for op_iidx in inst.iter_iidxs(peel) {
                process(&mut prb, ignore_caller_save, iidx, op_iidx);
            }
            if let Inst::Call(_) = inst {
                ignore_caller_save = true;
            }
        }

        peel_vlocs
    }

    /// Assemble guards.
    fn asm_guards(
        &mut self,
    ) -> Result<TypedVec<CompiledGuardIdx, GuardBody<AB>>, CompilationError> {
        // For each guard we've encountered while assembling the main [Block]s, we now get the
        // backend to produce code for the associated guard body. We've already identified which
        // instructions should end up in the guard body, so this mostly isn't too difficult: we
        // create a temporary [Block] with the appropriate instructions, work out the [VarLoc]s,
        // and call [Self::p_block]. The small complication is that we want to satisfy two
        // different needs: deopt needs every value to be spilt; but once a sidetrace is created we
        // want to pass as many things in registers to it as possible.

        // Since we're creating temporary [Block]s, we can reuse several allocations across each
        // iteration.
        let mut ginsts: TypedVec<InstIdx, Inst> = TypedVec::new();
        let mut main_block_map = TypedVec::<InstIdx, InstIdx>::new();
        let mut gterms: Vec<InstIdx> = Vec::new();
        let mut deopt_vars = Vec::new();
        let mut deopt_spills = Vec::new();
        let mut deopt_vlocs: TypedVec<InstIdx, Option<VarLoc<AB::Reg>>> = TypedVec::new();

        // There is a little bit of awkwardness in testing mode, where there are no stackmaps:
        // instead [Mod::smaps] contains stackmaps specified by the test author.
        #[cfg(not(test))]
        let aot_smaps = AOT_STACKMAPS.as_ref().unwrap();

        let gexits = std::mem::take(&mut self.gexits);
        let mut gbodies: TypedVec<CompiledGuardIdx, GuardBody<AB>> =
            TypedVec::with_capacity(gexits.len());
        // This map is an optimisation that allows us to only scan possible candidates for merging,
        // rather than a linear scan through all guards.
        let mut gbodies_map: FxHashMap<aot_ir::BBlockId, SmallVec<[CompiledGuardIdx; 5]>> =
            FxHashMap::default();
        for gexit in gexits.into_iter() {
            let gextra = gexit.block.gextra(gexit.geidx);

            // The temporary `Block` that is the guard body. This will end up as:
            //
            // ```
            // %0: arg
            // ...
            // %n: arg ; where `n` == gexit.exit_vars.len()
            // %n + 1: <copy_in[0]>
            // ...
            // %n + m: <copy_in[m]> ; where m == gexit.copy_in.len()
            // ```
            ginsts.clear();
            let mut gblock = Block {
                insts: std::mem::take(&mut ginsts),
                guard_extras: TypedVec::new(),
            };

            // Given an [InstIdx] `x` from the main `Block`, return its position in the guard's
            // `Block`.
            main_block_map.resize(gexit.block.insts.len(), InstIdx::MAX);

            // Push the `arg` instructions.
            for iidx in gexit.exit_vars.iter() {
                let tyidx = gexit.block.inst(*iidx).tyidx(self.m);
                main_block_map[*iidx] = gblock.insts.push(Arg { tyidx }.into());
            }
            // Push the `copy_in` instructions, rewriting their operands as we go.
            for iidx in gexit.copy_in.iter() {
                let mut inst = gexit.block.inst(*iidx).clone();
                inst.rewrite_iidxs(&mut gblock, |x| main_block_map[x]);
                main_block_map[*iidx] = gblock.insts.push(inst);
            }

            // Finally, push the `term` instruction.
            gterms.clear();
            gterms.extend(gextra.deopt_vars.iter().map(|x| main_block_map[*x]));
            gblock.insts.push(Inst::Term(Term(gterms)));

            // At this point we have a complete, correct, `Block` representing the guard body. Now
            // we have to set this up in a way that both side-tracing and deopt are happy with.

            let mut stack_off = gexit.stack_off;
            let mut ra = RegAlloc::<AB>::new(self.m, &gblock, &gexit.exit_vlocs, stack_off);
            let mut deopt_frames = SmallVec::with_capacity(gextra.deopt_frames.len());
            let sidetrace_fromvlocs = ra.set_guard_body_term_vlocs(&self.be);
            deopt_vars.clear();
            deopt_spills.clear();
            deopt_vlocs.clear();
            // These vecs are resized often enough that doing it once outside the loop is a real
            // payoff. The resize of `deopt_spills` is an overapproximation, but still is (just
            // about) a measurable win.
            deopt_spills.reserve(gextra.deopt_vars.len());
            deopt_vars.reserve(gextra.deopt_vars.len());
            deopt_vlocs.resize(gblock.insts.len(), None);
            assert_eq!(gextra.deopt_vars.len(), gblock.term_vars().len());
            let mut deopt_term_iter = gblock.term_vars().iter().zip(sidetrace_fromvlocs);
            for (frame_idx, frame) in gextra.deopt_frames.iter().enumerate() {
                let frame_deopt_vars_off = deopt_vars.len();
                // `max_bitw` is an optimisation that allows us to skip "is there a wider value?"
                // checks later.
                let mut max_bitw = 0;
                #[cfg(not(test))]
                let smap_lives_iter = aot_smaps
                    .get(frame.pc_statepoint.smapidx)
                    .0
                    .live_vals
                    .iter()
                    .take(frame.pc_statepoint.lives.len());
                #[cfg(test)]
                let smap_lives_iter = self.m.smaps[frame.smapidx].iter();

                for smap_loc in smap_lives_iter {
                    let (term_iidx, sidetrace_fromvlocs) = deopt_term_iter.next().unwrap();
                    // sidetrace_fromvlocs is the full set of VarLocs but deopt_fromvlocs must be a
                    // non-register. To keep things simple for deopt we select a single
                    // non-register VarLoc: if no such VarLoc exists, we forcibly spill a register
                    // and create a VarLoc::Stack.
                    let deopt_fromvloc = deopt_vlocs[*term_iidx]
                        .get_or_insert_with(|| {
                            if let Some(vloc) = sidetrace_fromvlocs
                                .iter()
                                .find(|vloc| !matches!(vloc, VarLoc::Reg(_, _)))
                            {
                                vloc.clone()
                            } else {
                                // We need to forcibly spill (one of the) register(s) for deopt.
                                let VarLoc::Reg(reg, fill) =
                                    sidetrace_fromvlocs.iter().next().unwrap()
                                else {
                                    unreachable!()
                                };
                                let bitw = gblock.inst_bitw(self.m, *term_iidx);
                                let off = ra.spill_space_for(&self.be, bitw);
                                deopt_spills.push((*reg, *fill, off, bitw));
                                VarLoc::Stack(off.try_into().unwrap())
                            }
                        })
                        .to_owned();
                    #[cfg(not(test))]
                    let tovlocs = AB::smp_to_vloc(smap_loc, RegFill::Zeroed);
                    #[cfg(test)]
                    let tovlocs = smap_loc.clone();
                    let bitw = gblock.inst_bitw(self.m, *term_iidx);
                    max_bitw = max_bitw.max(bitw);
                    deopt_vars.push(IntermediateDeoptVar {
                        bitw,
                        sidetrace_fromvlocs,
                        deopt_fromvlocs: varlocs![deopt_fromvloc],
                        deopt_tovlocs: tovlocs,
                    });
                }

                // We can end up in situations where multiple values map to the same location, so
                // we want to weed out smaller values, as those can accidentally overwrite wider
                // values at the same place.
                let frame_deopt_vars = &mut deopt_vars[frame_deopt_vars_off..];
                for i in 0..frame_deopt_vars.len() {
                    let (before, from_i) = frame_deopt_vars.split_at_mut(i);
                    let (deopt_var, after) = from_i.split_first_mut().unwrap();
                    if deopt_var.bitw == max_bitw {
                        // If value is the maxmimum bitwidth, there is no need to check for a wider
                        // value, allowing us to skip the (somewhat expensive) check below.
                        continue;
                    }
                    deopt_var.deopt_tovlocs.retain(|vloc| {
                        !before.iter().chain(after.iter()).any(|other| {
                            other.bitw > deopt_var.bitw
                                && other.deopt_tovlocs.iter().any(|other_vloc| {
                                    match (&*vloc, other_vloc) {
                                        (VarLoc::Stack(x), VarLoc::Stack(y)) => x == y,
                                        (VarLoc::Reg(x, _), VarLoc::Reg(y, _)) => x == y,
                                        _ => false,
                                    }
                                })
                        })
                    });
                }
                // Optimise no-ops. We have to be careful here: same-offset-stack-based writes are
                // no-ops in the controlpoint frame, but not in subsequent frames (since we create
                // the latter from scratch); and `Const` / `Reg` `StackOff` / `Const`s are no-ops
                // everywhere.
                for deopt_var in frame_deopt_vars {
                    if deopt_var.deopt_fromvlocs == deopt_var.deopt_tovlocs
                        && (frame_idx == 0
                            || deopt_var.deopt_fromvlocs.iter().all(|vloc| {
                                matches!(
                                    vloc,
                                    VarLoc::Const(_) | VarLoc::Reg(_, _) | VarLoc::StackOff(_)
                                )
                            }))
                    {
                        // We rely on deopt skipping over `tovlocs` when it's empty in order for
                        // no-ops to be a meaningful optimisation (though if a given backend's
                        // deopt doesn't do that, it doesn't affect correctness).
                        deopt_var.deopt_tovlocs = VarLocs::new();
                    }
                }
                deopt_frames.push(DeoptFrame {
                    pc: frame.pc.clone(),
                    pc_statepoint: frame.pc_statepoint,
                });
            }
            assert!(deopt_term_iter.next().is_none());
            assert!(!gblock.insts.is_empty());

            let mut merged = false;
            let mut gidx = gbodies.len();
            for &cnd_gidx in gbodies_map.get(&gextra.bid).into_iter().flatten() {
                let gbody = &mut gbodies[cnd_gidx];
                // NOTE: at this point we don't know what the `extra_stack_len` of the
                // about-to-be-created sidetrace is, so we can't factor that into our comparison.
                if gextra.bid == gbody.bid
                    && deopt_frames == gbody.deopt_frames
                    && deopt_vars_compatible(&gbody.deopt_vars, &deopt_vars)
                    && gextra.kind == gbody.kind
                {
                    gidx = cnd_gidx;
                    merged = true;
                    break;
                }
            }

            let patch_label = self.be.guard_end(self.m.trid, gidx, &deopt_spills)?;
            stack_off = self
                .p_block(&gblock, None, ra, &gexit.exit_vlocs, BlockEntry::Other)?
                .stack_off;
            let extra_stack_len = stack_off - gexit.stack_off;
            if merged {
                if extra_stack_len > gbodies[gidx].extra_stack_len {
                    // If we hit this case, it means that the guard body we're in the process of
                    // building requires too much stack to be merged. We could either increase the
                    // (hacky) amount we add to `extra_stack_len` a little below, or we could
                    // introduce a patching mechanism where we go back and patch the base guard
                    // body, and any other merged guard bodies, to share the same stack size.
                    todo!();
                }
                gbodies[gidx].patch_labels.push(patch_label.clone());
                self.be.guard_completed(
                    gexit.label.clone(),
                    gbodies[gidx].extra_stack_len,
                    deopt_vars
                        .iter()
                        .map(|x| (&x.deopt_fromvlocs, &x.deopt_tovlocs)),
                );
            } else {
                // FIXME: As a hack to ensure that probably (see the `assert` in the true branch
                // above) multiple merged guards succeed, we increase the size of the stack this
                // guard body thinks it needs. We don't want to increase this too much, or else
                // multiple coupler traces could cause us to run out of stack.
                let extra_stack_len = extra_stack_len + 128;
                self.be.guard_completed(
                    gexit.label.clone(),
                    extra_stack_len,
                    deopt_vars
                        .iter()
                        .map(|x| (&x.deopt_fromvlocs, &x.deopt_tovlocs)),
                );
                gbodies.push(GuardBody {
                    kind: gextra.kind.clone(),
                    patch_labels: smallvec![patch_label],
                    bid: gextra.bid,
                    deopt_frames,
                    deopt_vars: mem::take(&mut deopt_vars),
                    extra_stack_len,
                });
                gbodies_map.entry(gextra.bid).or_default().push(gidx);
            }
            if self.log {
                self.be.log(format!("gidx {}", gidx.to_raw_index()));
            }

            // Make sure we reuse the `ginsts` and `gterms` allocations.
            ginsts = std::mem::take(&mut gblock.insts);
            {
                let Inst::Term(Term(mut x)) = ginsts.pop().unwrap() else {
                    panic!()
                };
                gterms = std::mem::take(&mut x);
            }
        }

        Ok(gbodies)
    }

    /// Log information about the instruction `iidx`. `extra` is an additional string to add to the
    /// log after the "normal" instruction output has been logged.
    ///
    /// Note: it is the caller's duty to check that logging is enabled before calling this
    /// function.
    fn log_inst(&mut self, b: &Block, iidx: InstIdx, extra: &str) {
        let inst = b.inst(iidx);
        let ty = self.m.ty(inst.tyidx(self.m));
        if ty == &Ty::Void {
            self.be.log(inst.to_string(self.m, b));
        } else {
            self.be.log(format!(
                "%{}: {} = {}{extra}",
                iidx.to_raw_index(),
                ty.to_string(self.m),
                inst.to_string(self.m, b)
            ));
        }
    }

    /// Generate a code for a [Block] `b` with the exception of its [Term] instruction which _must_
    /// have been handled prior to calling this function.
    ///
    /// For blocks that contain [Guard] instructions, `b_self` must be `Some` and must point to the
    /// same block as `b` (albeit with a stricter lifetime requirement). Blocks which do not
    /// contain guards can pass `None` to `b_self`.
    fn p_block(
        &mut self,
        b: &Block,
        b_self: Option<&'a Block>,
        mut ra: RegAlloc<AB>,
        args_vlocs: &[VarLocs<AB::Reg>],
        bentry: BlockEntry<AB::Label>,
    ) -> Result<GeneratedBlock<AB>, CompilationError> {
        let logging_show = if self.log {
            let mut show = Vob::from_elem(false, b.insts_len());
            // Always show all of the block's arguments.
            for i in 0..args_vlocs.len() {
                show.set(i, true);
            }
            for (iidx, inst) in b.insts_iter(..).rev() {
                if show[iidx.to_raw_index()]
                    || inst.write_effects().interferes(Effects::all())
                    || inst
                        .read_effects()
                        .interferes(Effects::none().add_volatile())
                {
                    show.set(iidx.to_raw_index(), true);
                    for op_iidx in inst.iter_iidxs(b) {
                        show.set(op_iidx.to_raw_index(), true);
                    }
                }
            }
            show
        } else {
            Vob::new()
        };
        // These three variables are used to construct guard bodies: they're pulled out here
        // so that we only need to perform a single allocation per entry [Block]. See `Inst::Guard`
        // below to see how these are used.
        let mut gexit_vars = Vob::from_elem(false, b.insts_len());
        let mut gcopy = Vob::from_elem(false, b.insts_len());
        let mut gqueue: Vec<InstIdx> = Vec::new();

        self.be.about_to_process_block(b, args_vlocs);

        let mut insts_iter = b.insts_iter(..).rev().peekable();
        loop {
            if let Some((_iidx, Inst::Arg(_))) = insts_iter.peek() {
                break;
            }
            let Some((iidx, hinst)) = insts_iter.next() else {
                // No Arg instructions: Can happen when all live values at this control point are globals.
                // Their addresses are baked into the IR, so nothing needs to be passed in
                // via registers or stack at trace entry.
                break;
            };
            match hinst {
                Inst::Abs(x) => {
                    if ra.is_used(iidx) {
                        self.be.i_abs(&mut ra, b, iidx, x)?;
                    }
                }
                Inst::Add(x) => {
                    if ra.is_used(iidx) {
                        self.be.i_add(&mut ra, b, iidx, x)?;
                    }
                }
                Inst::And(x) => {
                    if ra.is_used(iidx) {
                        self.be.i_and(&mut ra, b, iidx, x)?;
                    }
                }
                Inst::Arg(_) => {
                    // These are handled specially after this loop.
                    unreachable!();
                }
                Inst::AShr(x) => {
                    if ra.is_used(iidx) {
                        self.be.i_ashr(&mut ra, b, iidx, x)?;
                    }
                }
                Inst::AtomicLoad(x) => {
                    self.be.i_atomicload(&mut ra, b, iidx, x)?;
                }
                Inst::AtomicStore(x) => self.be.i_atomicstore(&mut ra, b, iidx, x)?,
                Inst::BitCast(x) => {
                    if ra.is_used(iidx) {
                        self.be.i_bitcast(&mut ra, b, iidx, x)?;
                    }
                }
                #[cfg(test)]
                Inst::BlackBox(BlackBox { val }) => {
                    ra.blackbox(iidx, *val);
                }
                Inst::Call(x) => self.be.i_call(&mut ra, b, iidx, x)?,
                Inst::Const(_) => {
                    if ra.is_used(iidx) {
                        ra.alloc_const(&mut self.be, iidx)?;
                    }
                }
                Inst::CopySign(x) => {
                    if ra.is_used(iidx) {
                        self.be.i_copysign(&mut ra, b, iidx, x)?;
                    }
                }
                Inst::CtLz(x) => {
                    if ra.is_used(iidx) {
                        self.be.i_ctlz(&mut ra, b, iidx, x)?;
                    }
                }
                Inst::CtPop(x) => {
                    if ra.is_used(iidx) {
                        self.be.i_ctpop(&mut ra, b, iidx, x)?;
                    }
                }
                Inst::CtTz(x) => {
                    if ra.is_used(iidx) {
                        self.be.i_cttz(&mut ra, b, iidx, x)?;
                    }
                }
                Inst::DebugStr(..) => {}
                Inst::DynPtrAdd(x) => {
                    if ra.is_used(iidx) {
                        self.be.i_dynptradd(&mut ra, b, iidx, x)?;
                    }
                }
                Inst::ExtractVal(x) => {
                    if ra.is_used(iidx) {
                        self.be.i_extractval(&mut ra, b.inst(x.val), iidx, x)?;
                    }
                }
                Inst::FAbs(x) => {
                    if ra.is_used(iidx) {
                        self.be.i_fabs(&mut ra, b, iidx, x)?;
                    }
                }
                Inst::FAdd(x) => {
                    if ra.is_used(iidx) {
                        self.be.i_fadd(&mut ra, b, iidx, x)?;
                    }
                }
                Inst::FCmp(x) => {
                    if ra.is_used(iidx) {
                        self.be.i_fcmp(&mut ra, b, iidx, x)?;
                    }
                }
                Inst::FDiv(x) => {
                    if ra.is_used(iidx) {
                        self.be.i_fdiv(&mut ra, b, iidx, x)?;
                    }
                }
                Inst::Floor(x) => {
                    if ra.is_used(iidx) {
                        self.be.i_floor(&mut ra, b, iidx, x)?;
                    }
                }
                Inst::FMul(x) => {
                    if ra.is_used(iidx) {
                        self.be.i_fmul(&mut ra, b, iidx, x)?;
                    }
                }
                Inst::FNeg(x) => {
                    if ra.is_used(iidx) {
                        self.be.i_fneg(&mut ra, b, iidx, x)?;
                    }
                }
                Inst::FPClass(x) => {
                    if ra.is_used(iidx) {
                        self.be.i_fpclass(&mut ra, b, iidx, x)?;
                    }
                }
                Inst::FPExt(x) => {
                    if ra.is_used(iidx) {
                        self.be.i_fpext(&mut ra, b, iidx, x)?;
                    }
                }
                Inst::FSub(x) => {
                    if ra.is_used(iidx) {
                        self.be.i_fsub(&mut ra, b, iidx, x)?;
                    }
                }
                Inst::FPToSI(x) => {
                    if ra.is_used(iidx) {
                        self.be.i_fptosi(&mut ra, b, iidx, x)?;
                    }
                }
                Inst::FrameAddress(x) => {
                    if ra.is_used(iidx) {
                        self.be.i_frameaddress(&mut ra, b, iidx, x)?;
                    }
                }
                Inst::Freeze(x) => {
                    if ra.is_used(iidx) {
                        self.be.i_freeze(&mut ra, iidx, x)?;
                    }
                }
                Inst::Fshl(x) => {
                    if ra.is_used(iidx) {
                        self.be.i_fshl(&mut ra, b, iidx, x)?;
                    }
                }
                Inst::Guard(x @ Guard { geidx, .. }) => {
                    let gextra = b.gextra(*geidx);

                    // We now have to work out what will end up in the guard body. We have a simple
                    // fixed-point algorithm which examines instructions referenced in a guard's
                    // exit variables to see if they can be copied into the guard's body. This is
                    // done recursively until we hit instructions which can't (i.e. side effects)
                    // or shouldn't (e.g. in a register anyway) be copied.
                    //
                    // We make use of three variables (hoiked out of the loop for performance
                    // reasons) that we will use / calculate below:
                    // * `gexit_vars`: The new ordered, deduplicated, sequence of exit variables we
                    //   will associate the guard with.
                    // * `gcopy`: The ordered, deduplicated, sequence of instructions we've
                    //   determined should be copied into the guard body.
                    // * `gqueue`: The unordered queue of instructions we want to examine to see
                    //   how they affect the guard and guard body. Note: this may contain
                    //   duplicates and/or elements that have been processed before.
                    // The first two of these are `Vob`s, because they are naturally ordered and
                    // allow us to deduplicate for free.
                    gexit_vars.set_all(false);
                    gcopy.set_all(false);
                    assert!(gqueue.is_empty());
                    gqueue.extend(&gextra.deopt_vars);

                    while let Some(giidx) = gqueue.pop() {
                        if gcopy.get(giidx.to_raw_index()).unwrap() {
                            continue;
                        }
                        let inst = b.inst(giidx);

                        if let Inst::Load(Load {
                            is_volatile: false, ..
                        }) = inst
                        {
                            // We can copy non-volatile `Load`s in if there are no write effects
                            // between the `Load` and the current guard.
                            if ra.is_used(giidx)
                                || b.insts_iter(giidx.checked_add_scalar(1).unwrap()..iidx)
                                    .any(|(_, inst)| {
                                        inst.write_effects()
                                            .interferes(Effects::all().minus_guard())
                                    })
                            {
                                gexit_vars.set((giidx).to_raw_index(), true);
                                continue;
                            }
                        } else if inst.read_write_effects().interferes(Effects::all())
                            || (!matches!(inst, Inst::Const(_))
                                && (ra.is_in_reg(giidx)
                                    || b.inst(x.cond).iter_iidxs(b).any(|op| op == giidx)))
                        {
                            // Don't copy instructions that:
                            //   1. Have side effects.
                            //   1. Are already in a register.
                            //   2. Referenced by the guard's condition.
                            gexit_vars.set(giidx.to_raw_index(), true);
                            continue;
                        }

                        // We can copy this instruction!
                        gcopy.set(giidx.to_raw_index(), true);
                        // Add all this instruction's operand references to the queue.
                        for op_iidx in inst.iter_iidxs(b) {
                            gqueue.push(op_iidx);
                        }
                    }

                    // At this point, `gexit_vars` is a new sequence of exit variables for this
                    // guard.
                    let exit_vars = gexit_vars
                        .iter_set_bits(..)
                        .map(InstIdx::from_raw_index)
                        .collect::<Vec<_>>();
                    let label = self.be.i_guard(&mut ra, b, iidx, x, &exit_vars)?;
                    let exit_vlocs = ra.vlocs_from_iidxs(&exit_vars);
                    self.gexits.push(GuardExit {
                        geidx: *geidx,
                        block: b_self.unwrap(),
                        label,
                        exit_vars,
                        exit_vlocs,
                        copy_in: gcopy
                            .iter_set_bits(..)
                            .map(InstIdx::from_raw_index)
                            .collect::<Vec<_>>(),
                        stack_off: ra.stack_off(),
                    });
                }
                Inst::ICmp(x) => {
                    if ra.is_used(iidx) {
                        self.be.i_icmp(&mut ra, b, iidx, x)?;
                    }
                }
                Inst::IntToPtr(x) => {
                    if ra.is_used(iidx) {
                        self.be.i_inttoptr(&mut ra, b, iidx, x)?;
                    }
                }
                Inst::Load(x @ Load { is_volatile, .. }) => {
                    if *is_volatile || ra.is_used(iidx) {
                        self.be.i_load(&mut ra, b, iidx, x)?;
                    }
                }
                Inst::LShr(x) => {
                    if ra.is_used(iidx) {
                        self.be.i_lshr(&mut ra, b, iidx, x)?;
                    }
                }
                Inst::MemCpy(x) => {
                    self.be.i_memcpy(&mut ra, b, iidx, x)?;
                }
                Inst::MemSet(x) => {
                    self.be.i_memset(&mut ra, b, iidx, x)?;
                }
                Inst::Mul(x) => {
                    if ra.is_used(iidx) {
                        self.be.i_mul(&mut ra, b, iidx, x)?;
                    }
                }
                Inst::Or(x) => {
                    if ra.is_used(iidx) {
                        self.be.i_or(&mut ra, b, iidx, x)?;
                    }
                }
                Inst::PtrAdd(x) => {
                    if ra.is_used(iidx) {
                        self.be.i_ptradd(&mut ra, b, iidx, x)?;
                    }
                }
                Inst::PtrToInt(x) => {
                    if ra.is_used(iidx) {
                        self.be.i_ptrtoint(&mut ra, b, iidx, x)?;
                    }
                }
                Inst::SAddOverflow(_) => (),
                Inst::SDiv(x) => {
                    if ra.is_used(iidx) {
                        self.be.i_sdiv(&mut ra, b, iidx, x)?;
                    }
                }
                Inst::Select(x) => {
                    if ra.is_used(iidx) {
                        self.be.i_select(&mut ra, b, iidx, x)?;
                    }
                }
                Inst::SExt(x) => {
                    if ra.is_used(iidx) {
                        self.be.i_sext(&mut ra, b, iidx, x)?;
                    }
                }
                Inst::Shl(x) => {
                    if ra.is_used(iidx) {
                        self.be.i_shl(&mut ra, b, iidx, x)?;
                    }
                }
                Inst::SIToFP(x) => {
                    if ra.is_used(iidx) {
                        self.be.i_sitofp(&mut ra, b, iidx, x)?;
                    }
                }
                Inst::SMax(x) => {
                    if ra.is_used(iidx) {
                        self.be.i_smax(&mut ra, b, iidx, x)?;
                    }
                }
                Inst::SMin(x) => {
                    if ra.is_used(iidx) {
                        self.be.i_smin(&mut ra, b, iidx, x)?;
                    }
                }
                Inst::SMulOverflow(_) => (),
                Inst::SRem(x) => {
                    if ra.is_used(iidx) {
                        self.be.i_srem(&mut ra, b, iidx, x)?;
                    }
                }
                Inst::SSubOverflow(_) => (),
                Inst::Store(x) => self.be.i_store(&mut ra, b, iidx, x)?,
                Inst::Sub(x) => {
                    if ra.is_used(iidx) {
                        self.be.i_sub(&mut ra, b, iidx, x)?;
                    }
                }
                Inst::Term(Term(_)) => (),
                Inst::ThreadLocal(ThreadLocal(addr)) => {
                    if ra.is_used(iidx) {
                        let tloff = AB::thread_local_off(*addr);
                        self.be.i_threadlocal(&mut ra, b, iidx, tloff)?;
                    }
                }
                Inst::Trunc(x) => {
                    if ra.is_used(iidx) {
                        self.be.i_trunc(&mut ra, b, iidx, x)?;
                    }
                }
                Inst::UAddOverflow(_) => (),
                Inst::UDiv(x) => {
                    if ra.is_used(iidx) {
                        self.be.i_udiv(&mut ra, b, iidx, x)?;
                    }
                }
                Inst::UIToFP(x) => {
                    if ra.is_used(iidx) {
                        self.be.i_uitofp(&mut ra, b, iidx, x)?;
                    }
                }
                Inst::UMax(x) => {
                    if ra.is_used(iidx) {
                        self.be.i_umax(&mut ra, b, iidx, x)?;
                    }
                }
                Inst::UMin(x) => {
                    if ra.is_used(iidx) {
                        self.be.i_umin(&mut ra, b, iidx, x)?;
                    }
                }
                Inst::UMulOverflow(_) => (),
                Inst::URem(x) => {
                    if ra.is_used(iidx) {
                        self.be.i_urem(&mut ra, b, iidx, x)?;
                    }
                }
                Inst::USubOverflow(_) => (),
                Inst::Xor(x) => {
                    if ra.is_used(iidx) {
                        self.be.i_xor(&mut ra, b, iidx, x)?;
                    }
                }
                Inst::ZExt(x) => {
                    if ra.is_used(iidx) {
                        self.be.i_zext(&mut ra, b, iidx, x)?;
                    }
                }
            }
            if self.log && logging_show[iidx.to_raw_index()] {
                self.log_inst(b, iidx, "");
            }
        }

        let inter_trace_entry = ra.alloc_at_start(&mut self.be, args_vlocs, bentry)?;
        if self.log {
            for (iidx, _inst) in insts_iter {
                let pp_vlocs = args_vlocs[iidx.to_raw_index()]
                    .iter()
                    .map(|x| x.to_string())
                    .collect::<Vec<_>>()
                    .join(", ");
                let unused = if ra.is_used(iidx) { "" } else { " (unused)" };
                self.log_inst(b, iidx, &format!(" [{pp_vlocs}]{unused}"));
            }
        }

        Ok(GeneratedBlock {
            stack_off: ra.stack_off(),
            inter_trace_entry,
        })
    }
}

/// What kind of entry to a [Block] is needed?
#[derive(Clone, Copy)]
pub(super) enum BlockEntry<Label> {
    ControlPoint,
    UnpeeledLoop(Label),
    Other,
}

/// The outcome of generating a block with [HirToAsm::p_block].
struct GeneratedBlock<AB: HirToAsmBackend> {
    /// The space the block needs relative to the base of the interpreter frame.
    stack_off: u32,
    /// For those blocks where it is appropriate, a jump target and associated [VarLocs] where
    /// traces can jump directly to. See this module's top-level doc-level comment for details.
    inter_trace_entry: Option<(AB::Label, Vec<VarLocs<AB::Reg>>)>,
}

/// An intermediate [DeoptVar] before [VarLocs] have been deduplicated by [TraceVarLocsBuilder].
#[derive(Debug)]
struct IntermediateDeoptVar<Reg: RegT> {
    bitw: u32,
    deopt_fromvlocs: VarLocs<Reg>,
    deopt_tovlocs: VarLocs<Reg>,
    sidetrace_fromvlocs: VarLocs<Reg>,
}

/// Are the `deopt_fromvlocs` vars in `cnd` compatible with those in `with`? Note: this
/// relationship is not necessarily symmetric.
fn deopt_vars_compatible<Reg: RegT>(
    cnd: &[IntermediateDeoptVar<Reg>],
    with: &[IntermediateDeoptVar<Reg>],
) -> bool {
    if cnd.len() != with.len() {
        return false;
    }

    fn is_compatible<Reg: RegT>(x: &VarLocs<Reg>, y: &VarLocs<Reg>) -> bool {
        x.len() == y.len()
            && x.iter()
                .zip(y.iter())
                // OPT: We could do this unsorted, but then we have to do the checks in both
                // directions. It's unclear if that's worth it, when the common case is "both sides
                // have 1 entry".
                .all(|(x, y)| match (x, y) {
                    (VarLoc::Stack(lhs), VarLoc::Stack(rhs)) => lhs == rhs,
                    (VarLoc::StackOff(lhs), VarLoc::StackOff(rhs)) => lhs == rhs,
                    (VarLoc::Reg(reglhs, reglhs_fill), VarLoc::Reg(regrhs, regrhs_fill)) => {
                        reglhs == regrhs
                            && (reglhs_fill == regrhs_fill
                                || *reglhs_fill == RegFill::Undefined
                                || *regrhs_fill == RegFill::Undefined)
                    }
                    (VarLoc::Const(lhs), VarLoc::Const(rhs)) => lhs.bit_eq(rhs),
                    _ => false,
                })
    }

    // We compare in reverse order, because deopt vars tend to have a common prefix: comparing from
    // the end makes it more likely that we more quickly find incompatibility.
    cnd.iter().rev().zip(with.iter().rev()).all(|(x, y)| {
        x.bitw == y.bitw
            && is_compatible(&x.sidetrace_fromvlocs, &y.sidetrace_fromvlocs)
            && is_compatible(&x.deopt_fromvlocs, &y.deopt_fromvlocs)
    })
}

/// The trait that backends must implement to assemble a trace into machine code.
///
/// Backends must work with the following assumptions:
///
///   1. A fully assembled trace must appear to this module as a linear sequence of (abstract)
///      machine instructions, where each machine instruction can have one or more `Label`s
///      attached to it.
///   2. A fully compiled trace is a sequence of 1 or more blocks. The first block to be processed
///      is guaranteed to be the main body of the trace; subsequent blocks are guaranteed to be
///      guard bodies. Each block is assembled in reverse order.
///   3. After each block has been fully processed, [HirToAsmBackend::block_completed] will be
///      called.
#[test_stubs]
pub(super) trait HirToAsmBackend {
    type Reg: RegT + 'static;
    type PeelRegsBuilder: PeelRegsBuilderT<Self::Reg> + 'static;
    /// What is the size of the area for callee saved registers and the return address that must be
    /// stored just before `__ykrt_control_point_real` is called?
    const SIZE_CONTROL_POINT_SAVE_AREA: u32;

    /// A relocation label. These are generated by some functions (e.g.
    /// [Self::loop_backwards_jump]` and consumed by others (e.g. [Self::body_completed]). What
    /// exactly they mean is entirely up to the backend but one would expect that they are attached
    /// to backend instructions when generated, and when attached they cause jumps / calls (etc.)
    /// to be updated with a concrete address.
    type Label: Clone;

    #[cfg(test)]
    type BuildTest;

    /// Convert a yksmp stackmap to one or more `VarLoc`s. Since stack maps do not currently encode
    /// a register fill, any registers returned by this function will be given the fill `reg_fill`.
    fn smp_to_vloc(
        smp_locs: &SmallVec<[yksmp::Location; 1]>,
        reg_fill: RegFill,
    ) -> VarLocs<Self::Reg>;

    /// Given a set of [VarLocs], return a register that is not used by them. That register must be
    /// suitable for things like moving stack values, and pushing constants.
    fn tmp_reg_from_vlocs(vlocs: &[VarLocs<Self::Reg>]) -> Self::Reg;

    fn thread_local_off(addr: *const c_void) -> u32;

    /// Assemble everything into machine code. If `log` is `true`, return `Some(log)`. For each
    /// label [Self::Label] in `labels`, return a `usize` offset into the executable buffer for
    /// that label.
    fn build_exe(
        self,
        labels: &[Self::Label],
    ) -> Result<(ExeCodeBuf, Option<String>, Vec<usize>), CompilationError>;

    /// For testing purposes only, this method will be called by [HirToAsm::build_test] instead of
    /// [Self::build_exe].
    #[cfg(test)]
    fn build_test(self, labels: &[Self::Label]) -> Self::BuildTest;

    /// Return a [PeelRegsBuilderT] object suitable for building the [VarLocs] for a peeled block.
    fn peel_regs_builder() -> Self::PeelRegsBuilder;

    /// Return an iterator of the registers that `iidx` can end up in. It is acceptable to
    /// return a subset of the possible registers (indeed, returning the empty list is
    /// semantically correct, though may cause other problems) *but* it is unacceptable to
    /// return a register that `iidx` is not allowed to end up in.
    fn iter_possible_regs(&self, b: &Block, iidx: InstIdx) -> impl Iterator<Item = Self::Reg>;

    /// When processing the instruction at `cur_iidx`, what is a good register for `hint_iidx` to
    /// end up in? This is strictly optional: it is always acceptable to return `None`.
    fn reg_hint(
        &self,
        b: &Block,
        args_vlocs: &[VarLocs<Self::Reg>],
        cur_iidx: InstIdx,
        hint_iidx: InstIdx,
    ) -> Option<Self::Reg>;

    fn about_to_process_block(&mut self, b: &Block, args_vlocs: &[VarLocs<Self::Reg>]);

    fn log(&mut self, s: String);

    /// Move the constant `c` into `bitw` bits of `reg`, filling upper bits as per `tgt_fill`.
    fn move_const(
        &mut self,
        reg: Self::Reg,
        tgt_bitw: u32,
        tgt_fill: RegFill,
        c: &ConstKind,
    ) -> Result<(), CompilationError>;

    /// Move the [super::regalloc::VarLoc::StackOff] address `stack_off` into `reg`.
    fn move_stackoff(&mut self, reg: Self::Reg, stack_off: i32) -> Result<(), CompilationError>;

    /// Adjust `dst_bitw` bits of `reg` from `src_fill` to `dst_fill`.
    fn arrange_fill(&mut self, reg: Self::Reg, src_fill: RegFill, dst_bitw: u32, dst_fill: RegFill);

    /// Copy `src_reg` to `dst_reg`, adjusting the copied value's fill if necessary.
    fn copy_reg_with_fill(
        &mut self,
        src_reg: Self::Reg,
        src_fill: RegFill,
        dst_reg: Self::Reg,
        dst_fill: RegFill,
        dst_bitw: u32,
    ) -> Result<(), CompilationError>;

    /// If the stack is currently at offset `stack_off`, return an aligned offset suitable for a
    /// value of `bitw` bits: the value will be stored exactly at the returned offset. Note: this
    /// function can be called both before and after a value has been spilled, and should return
    /// the same value in all situations!
    ///
    /// In general, the backend will need to align for a value of `bitw` and account for storing
    /// `bitw` itself. For example, on x64, `align_spill(1, 64)` will return `((1 +
    /// 8).next_multiple_of(8)) == 16`, so there will be 7 bytes of padding before the first byte
    ///   of the spilt value.
    fn align_spill(&self, stack_off: u32, bitw: u32) -> u32;

    /// Spill `bitw` bits in `reg`, whose fill is `in_fill` to `stack_off` (which may or may not be
    /// aligned for `bitw`). Note: this function may leave CPU flags in an undefined state.
    fn spill(
        &mut self,
        reg: Self::Reg,
        in_fill: RegFill,
        stack_off: i32,
        bitw: u32,
    ) -> Result<(), CompilationError>;

    /// Unspill `bitw` bits from `stack_off` to `reg` with a fill of `out_fill`.
    fn unspill(
        &mut self,
        stack_off: i32,
        reg: Self::Reg,
        out_fill: RegFill,
        bitw: u32,
    ) -> Result<(), CompilationError>;

    /// At a `term` instruction move a value of `bitw` on the stack from `src_stack_off` to
    /// `dst_stack_off` using `tmp_reg`.
    fn move_stack_val_at_term(
        &mut self,
        bitw: u32,
        src_stack_off: i32,
        dst_stack_off: i32,
        tmp_reg: Self::Reg,
    );

    // Functions for the start and end of various kinds of traces. Note that some functions are
    // used by more than one (x, y) trace kind.

    /// Produce code for the beginning of a control point trace.
    fn controlpoint_start(&mut self, stack_off: u32);

    /// Produce the code for the start of `iter0` in a loop starting at a control point. If `label`
    /// is `Some` then that label is returned unchanged; if `label` is `None`, a new label is
    /// returned.
    fn controlpoint_iter0_start(&mut self, label: Option<Self::Label>) -> Self::Label;

    /// Set the label for the beginning of a peel loop (and optionally align the code, as
    /// appropriate for the platform).
    fn controlpoint_peel_start(&mut self, peel_label: Self::Label);

    /// Produce code for the backwards jump at the end of a (ControlPoint, Loop) trace.
    fn controlpoint_loop_end(&mut self) -> Result<Self::Label, CompilationError>;

    /// Produce code for the jump to `tgt_ctr` at the end of a (*, Coupler) trace.
    fn star_coupler_end(
        &mut self,
        tgt_ctr: &Arc<J2CompiledTrace<Self::Reg>>,
    ) -> Result<(), CompilationError>;

    /// Produce code for the completed body of a (Guard, Coupler) trace. It has consumed
    /// `stack_off` additional bytes of stack space.
    fn guard_coupler_start(&mut self, stack_off: u32);

    /// Produce code for the end of a (*, Return) trace. The statepoint of the `return` is
    /// `exit_statepoint`. If a value should be returned to the caller, the relevant [InstIdx] is
    /// passed in `ret_val`.
    fn star_return_end(
        &mut self,
        ra: &mut RegAlloc<Self>,
        b: &Block,
        iidx: InstIdx,
        exit_statepoint: &'static Statepoint,
        ret_val: Option<InstIdx>,
    ) -> Result<(), CompilationError>;

    // Functions for guards.

    /// Produce code for the end of a guard: return a label for the instruction to be patched when
    /// a side-trace is produced. Guards are expected to be generated as follows (in forward order
    /// to make reading this part easier!):
    ///
    /// ```text
    /// guard_body_entry:
    /// <guard body instructions>
    /// patch_label:
    /// jmp <to deopt_stub or to a sidetrace>
    /// deopt_stub:
    /// <spill everything in deopt_spills>
    /// jmp deopt
    /// ```
    ///
    /// `deopt_spills` are (register, fill, stack offset, bit width).
    fn guard_end(
        &mut self,
        trid: TraceId,
        gidx: CompiledGuardIdx,
        deopt_spills: &[(Self::Reg, RegFill, u32, u32)],
    ) -> Result<Self::Label, CompilationError>;

    /// The current guard has been completed. `start_label` should be set to the beginning of the
    /// guard body. `deopt_vlocs` is an iterator of pairs `(from_vlocs, to_vlocs)`.
    fn guard_completed<'a>(
        &mut self,
        start_label: Self::Label,
        extra_stack_len: u32,
        deopt_vlocs: impl Iterator<Item = (&'a VarLocs<Self::Reg>, &'a VarLocs<Self::Reg>)>,
    );

    // Functions for each HIR instruction.

    fn i_abs(
        &mut self,
        ra: &mut RegAlloc<Self>,
        b: &Block,
        iidx: InstIdx,
        inst: &Abs,
    ) -> Result<(), CompilationError>;

    fn i_add(
        &mut self,
        ra: &mut RegAlloc<Self>,
        b: &Block,
        iidx: InstIdx,
        inst: &Add,
    ) -> Result<(), CompilationError>;

    fn i_and(
        &mut self,
        ra: &mut RegAlloc<Self>,
        b: &Block,
        iidx: InstIdx,
        inst: &And,
    ) -> Result<(), CompilationError>;

    fn i_ashr(
        &mut self,
        ra: &mut RegAlloc<Self>,
        b: &Block,
        iidx: InstIdx,
        inst: &AShr,
    ) -> Result<(), CompilationError>;

    fn i_atomicload(
        &mut self,
        ra: &mut RegAlloc<Self>,
        b: &Block,
        iidx: InstIdx,
        inst: &AtomicLoad,
    ) -> Result<(), CompilationError>;

    fn i_atomicstore(
        &mut self,
        ra: &mut RegAlloc<Self>,
        b: &Block,
        iidx: InstIdx,
        inst: &AtomicStore,
    ) -> Result<(), CompilationError>;

    fn i_bitcast(
        &mut self,
        ra: &mut RegAlloc<Self>,
        b: &Block,
        iidx: InstIdx,
        inst: &BitCast,
    ) -> Result<(), CompilationError>;

    fn i_call(
        &mut self,
        ra: &mut RegAlloc<Self>,
        b: &Block,
        iidx: InstIdx,
        inst: &Call,
    ) -> Result<(), CompilationError>;

    fn i_copysign(
        &mut self,
        ra: &mut RegAlloc<Self>,
        b: &Block,
        iidx: InstIdx,
        inst: &CopySign,
    ) -> Result<(), CompilationError>;

    fn i_ctlz(
        &mut self,
        ra: &mut RegAlloc<Self>,
        b: &Block,
        iidx: InstIdx,
        inst: &CtLz,
    ) -> Result<(), CompilationError>;

    fn i_ctpop(
        &mut self,
        ra: &mut RegAlloc<Self>,
        b: &Block,
        iidx: InstIdx,
        inst: &CtPop,
    ) -> Result<(), CompilationError>;

    fn i_cttz(
        &mut self,
        ra: &mut RegAlloc<Self>,
        b: &Block,
        iidx: InstIdx,
        inst: &CtTz,
    ) -> Result<(), CompilationError>;

    fn i_dynptradd(
        &mut self,
        ra: &mut RegAlloc<Self>,
        b: &Block,
        iidx: InstIdx,
        inst: &DynPtrAdd,
    ) -> Result<(), CompilationError>;

    fn i_extractval(
        &mut self,
        ra: &mut RegAlloc<Self>,
        val_inst: &Inst,
        iidx: InstIdx,
        inst: &ExtractVal,
    ) -> Result<(), CompilationError>;

    fn i_fabs(
        &mut self,
        ra: &mut RegAlloc<Self>,
        b: &Block,
        iidx: InstIdx,
        inst: &FAbs,
    ) -> Result<(), CompilationError>;

    fn i_fadd(
        &mut self,
        ra: &mut RegAlloc<Self>,
        b: &Block,
        iidx: InstIdx,
        inst: &FAdd,
    ) -> Result<(), CompilationError>;

    fn i_fcmp(
        &mut self,
        ra: &mut RegAlloc<Self>,
        b: &Block,
        iidx: InstIdx,
        inst: &FCmp,
    ) -> Result<(), CompilationError>;

    fn i_fdiv(
        &mut self,
        ra: &mut RegAlloc<Self>,
        b: &Block,
        iidx: InstIdx,
        inst: &FDiv,
    ) -> Result<(), CompilationError>;

    fn i_floor(
        &mut self,
        ra: &mut RegAlloc<Self>,
        b: &Block,
        iidx: InstIdx,
        inst: &Floor,
    ) -> Result<(), CompilationError>;

    fn i_fmul(
        &mut self,
        ra: &mut RegAlloc<Self>,
        b: &Block,
        iidx: InstIdx,
        inst: &FMul,
    ) -> Result<(), CompilationError>;

    fn i_fneg(
        &mut self,
        ra: &mut RegAlloc<Self>,
        b: &Block,
        iidx: InstIdx,
        inst: &FNeg,
    ) -> Result<(), CompilationError>;

    fn i_fsub(
        &mut self,
        ra: &mut RegAlloc<Self>,
        b: &Block,
        iidx: InstIdx,
        inst: &FSub,
    ) -> Result<(), CompilationError>;

    fn i_fpclass(
        &mut self,
        ra: &mut RegAlloc<Self>,
        b: &Block,
        iidx: InstIdx,
        inst: &FPClass,
    ) -> Result<(), CompilationError>;

    fn i_fpext(
        &mut self,
        ra: &mut RegAlloc<Self>,
        b: &Block,
        iidx: InstIdx,
        inst: &FPExt,
    ) -> Result<(), CompilationError>;

    fn i_fptosi(
        &mut self,
        ra: &mut RegAlloc<Self>,
        b: &Block,
        iidx: InstIdx,
        inst: &FPToSI,
    ) -> Result<(), CompilationError>;

    fn i_frameaddress(
        &mut self,
        ra: &mut RegAlloc<Self>,
        b: &Block,
        iidx: InstIdx,
        inst: &FrameAddress,
    ) -> Result<(), CompilationError>;

    fn i_freeze(
        &mut self,
        ra: &mut RegAlloc<Self>,
        iidx: InstIdx,
        inst: &Freeze,
    ) -> Result<(), CompilationError>;

    fn i_fshl(
        &mut self,
        ra: &mut RegAlloc<Self>,
        b: &Block,
        iidx: InstIdx,
        inst: &Fshl,
    ) -> Result<(), CompilationError>;

    /// The instruction should use [super::regalloc::RegCnstr::KeepAlive] for the values in
    /// `exit_vars`.
    ///
    /// The label returned should be the jump instruction to the guard body.
    fn i_guard(
        &mut self,
        ra: &mut RegAlloc<Self>,
        b: &Block,
        iidx: InstIdx,
        inst: &Guard,
        exit_vars: &[InstIdx],
    ) -> Result<Self::Label, CompilationError>;

    fn i_icmp(
        &mut self,
        ra: &mut RegAlloc<Self>,
        b: &Block,
        iidx: InstIdx,
        inst: &ICmp,
    ) -> Result<(), CompilationError>;

    fn i_inttoptr(
        &mut self,
        ra: &mut RegAlloc<Self>,
        b: &Block,
        iidx: InstIdx,
        inst: &IntToPtr,
    ) -> Result<(), CompilationError>;

    fn i_load(
        &mut self,
        ra: &mut RegAlloc<Self>,
        b: &Block,
        iidx: InstIdx,
        inst: &Load,
    ) -> Result<(), CompilationError>;

    fn i_lshr(
        &mut self,
        ra: &mut RegAlloc<Self>,
        b: &Block,
        iidx: InstIdx,
        inst: &LShr,
    ) -> Result<(), CompilationError>;

    fn i_memcpy(
        &mut self,
        ra: &mut RegAlloc<Self>,
        b: &Block,
        iidx: InstIdx,
        inst: &MemCpy,
    ) -> Result<(), CompilationError>;

    fn i_memset(
        &mut self,
        ra: &mut RegAlloc<Self>,
        b: &Block,
        iidx: InstIdx,
        inst: &MemSet,
    ) -> Result<(), CompilationError>;

    fn i_mul(
        &mut self,
        ra: &mut RegAlloc<Self>,
        b: &Block,
        iidx: InstIdx,
        inst: &Mul,
    ) -> Result<(), CompilationError>;

    fn i_or(
        &mut self,
        ra: &mut RegAlloc<Self>,
        b: &Block,
        iidx: InstIdx,
        inst: &Or,
    ) -> Result<(), CompilationError>;

    fn i_ptradd(
        &mut self,
        ra: &mut RegAlloc<Self>,
        b: &Block,
        iidx: InstIdx,
        inst: &PtrAdd,
    ) -> Result<(), CompilationError>;

    fn i_ptrtoint(
        &mut self,
        ra: &mut RegAlloc<Self>,
        b: &Block,
        iidx: InstIdx,
        inst: &PtrToInt,
    ) -> Result<(), CompilationError>;

    fn i_sdiv(
        &mut self,
        ra: &mut RegAlloc<Self>,
        b: &Block,
        iidx: InstIdx,
        inst: &SDiv,
    ) -> Result<(), CompilationError>;

    fn i_select(
        &mut self,
        ra: &mut RegAlloc<Self>,
        b: &Block,
        iidx: InstIdx,
        inst: &Select,
    ) -> Result<(), CompilationError>;

    fn i_sext(
        &mut self,
        ra: &mut RegAlloc<Self>,
        b: &Block,
        iidx: InstIdx,
        inst: &SExt,
    ) -> Result<(), CompilationError>;

    fn i_shl(
        &mut self,
        ra: &mut RegAlloc<Self>,
        b: &Block,
        iidx: InstIdx,
        inst: &Shl,
    ) -> Result<(), CompilationError>;

    fn i_sitofp(
        &mut self,
        ra: &mut RegAlloc<Self>,
        b: &Block,
        iidx: InstIdx,
        inst: &SIToFP,
    ) -> Result<(), CompilationError>;

    fn i_smax(
        &mut self,
        ra: &mut RegAlloc<Self>,
        b: &Block,
        iidx: InstIdx,
        inst: &SMax,
    ) -> Result<(), CompilationError>;

    fn i_smin(
        &mut self,
        ra: &mut RegAlloc<Self>,
        b: &Block,
        iidx: InstIdx,
        inst: &SMin,
    ) -> Result<(), CompilationError>;

    fn i_srem(
        &mut self,
        ra: &mut RegAlloc<Self>,
        b: &Block,
        iidx: InstIdx,
        inst: &SRem,
    ) -> Result<(), CompilationError>;

    fn i_store(
        &mut self,
        ra: &mut RegAlloc<Self>,
        b: &Block,
        iidx: InstIdx,
        inst: &Store,
    ) -> Result<(), CompilationError>;

    fn i_sub(
        &mut self,
        ra: &mut RegAlloc<Self>,
        b: &Block,
        iidx: InstIdx,
        inst: &Sub,
    ) -> Result<(), CompilationError>;

    fn i_threadlocal(
        &mut self,
        ra: &mut RegAlloc<Self>,
        b: &Block,
        iidx: InstIdx,
        tl_off: u32,
    ) -> Result<(), CompilationError>;

    fn i_trunc(
        &mut self,
        ra: &mut RegAlloc<Self>,
        b: &Block,
        iidx: InstIdx,
        inst: &Trunc,
    ) -> Result<(), CompilationError>;

    fn i_udiv(
        &mut self,
        ra: &mut RegAlloc<Self>,
        b: &Block,
        iidx: InstIdx,
        inst: &UDiv,
    ) -> Result<(), CompilationError>;

    fn i_uitofp(
        &mut self,
        ra: &mut RegAlloc<Self>,
        b: &Block,
        iidx: InstIdx,
        inst: &UIToFP,
    ) -> Result<(), CompilationError>;

    fn i_umax(
        &mut self,
        ra: &mut RegAlloc<Self>,
        b: &Block,
        iidx: InstIdx,
        inst: &UMax,
    ) -> Result<(), CompilationError>;

    fn i_umin(
        &mut self,
        ra: &mut RegAlloc<Self>,
        b: &Block,
        iidx: InstIdx,
        inst: &UMin,
    ) -> Result<(), CompilationError>;

    fn i_urem(
        &mut self,
        ra: &mut RegAlloc<Self>,
        b: &Block,
        iidx: InstIdx,
        inst: &URem,
    ) -> Result<(), CompilationError>;

    fn i_xor(
        &mut self,
        ra: &mut RegAlloc<Self>,
        b: &Block,
        iidx: InstIdx,
        inst: &Xor,
    ) -> Result<(), CompilationError>;

    fn i_zext(
        &mut self,
        ra: &mut RegAlloc<Self>,
        b: &Block,
        iidx: InstIdx,
        inst: &ZExt,
    ) -> Result<(), CompilationError>;
}

/// The information known about a guard if it fails: these are produced when traversing the main
/// body of a trace. They will be converted by [HirToAsm::asm_guards] to [GuardBody]s.
#[derive(Debug)]
struct GuardExit<'a, AB: HirToAsmBackend + ?Sized> {
    geidx: GuardExtraIdx,
    label: AB::Label,
    /// The block that contained the associated guard.
    block: &'a Block,
    /// The post-guard-body list of variables live at the point of the guard's exit. Must be sorted
    /// and not contain duplicates.
    exit_vars: Vec<InstIdx>,
    /// For each variable in [Self::exit_Vars], its corresponding [VarLocs].
    exit_vlocs: Vec<VarLocs<AB::Reg>>,
    /// The instructions that should be copied into the guard body when it is created. Must be
    /// sorted, not contain duplicates, and have an empty intersection with [Self::exit_vars].
    copy_in: Vec<InstIdx>,
    /// The stack offset of the register allocator at the entry point of the guard.
    stack_off: u32,
}

/// A compiled guard: we store information in this way for guard merging and for later conversion
/// to [J2CompiledGuard].
#[derive(Debug)]
struct GuardBody<AB: HirToAsmBackend + ?Sized> {
    kind: GuardKind,
    /// The [AB::Label]s of machine code which will need patching. Must contain at least one label.
    patch_labels: SmallVec<[AB::Label; 2]>,
    bid: aot_ir::BBlockId,
    deopt_frames: SmallVec<[DeoptFrame; 2]>,
    deopt_vars: Vec<IntermediateDeoptVar<AB::Reg>>,
    extra_stack_len: u32,
}

/// A custom implementation of an indexed hashset for [VarLocs]. We are able to use a couple of
/// properties of [VarLocs] to make this more efficient than the general case. Because this is
/// called a lot -- and [VarLocs] can take up huge amounts of memory -- this extra machinery is
/// worth it.
///
/// Note: [VarLocs] are sets and this struct can and does reorder [VarLocs]. You might
/// `insert(varlocs![a, b])` and find that when you look it up later you get back `varlocs![b, a]`.
/// This is by definition correct, but can be surprising. This struct chooses an ordering of
/// elements based on what is typically cheaper (e.g. registers are first), although this is
/// neither guaranteed nor stable.
struct TraceVarLocsBuilder<Reg: RegT> {
    /// The sequence of deduplicated [VarLocs] we're building and will eventually return to the
    /// user. It always contains at least one entry, and that first entry is always the empty
    /// [VarLocs].
    store: TypedVec<TraceVarLocsIdx, VarLocs<Reg>>,
    /// This map is used to speed up searching for duplicates in [Self::store]. Note: this doesn't
    /// contain the empty `HashableVarLocs`.
    map: FxHashMap<HashableVarLocs<Reg>, TraceVarLocsIdx>,
}

impl<Reg: RegT> TraceVarLocsBuilder<Reg> {
    fn new() -> Self {
        let mut store = TypedVec::new();
        store.push(VarLocs::new());
        Self {
            store,
            map: FxHashMap::default(),
        }
    }

    /// Return the [TraceVarLocsIdx] for `vlocs`. Note: this is not a monotonically increasing
    /// number!
    ///
    /// `last` can optionally be used to give an index for "the last time I inserted [VarLocs] that
    /// are likely to be the same as these". This is a pure optimisation and can be set to `None`
    /// (or, indeed, any random index) without affecting correctness (but affecting performance).
    fn insert(
        &mut self,
        vlocs: VarLocs<Reg>,
        last: Option<TraceVarLocsIdx>,
    ) -> Result<TraceVarLocsIdx, CompilationError> {
        // This function is a significant performance bottleneck, so we go out of our way to
        // optimise common cases.

        // Avoid hashmap lookups on the simple, common, case of empty [VarLocs].
        if vlocs.is_empty() {
            return Ok(TraceVarLocsIdx::from_raw_index(0));
        }

        // In most cases, the [VarLocs] for guard n are the same as for guard n-1, so we can often
        // just check the last case and see if it's a direct match. Note: this deliberately treats
        // [VarLocs] as ordered for speed reasons. If we get a hit, we know it's correct: if we
        // don't get a hit, it might be for ordering reasons, and we can then rely on the (much
        // slower) hashmap lookup below to catch that case.
        if let Some(idx) = last
            && vlocs.len() == self.store[idx].len()
            && vlocs
                .iter()
                .zip(self.store[idx].iter())
                .all(|(x, y)| match (x, y) {
                    (VarLoc::Const(x), VarLoc::Const(y)) => x.bit_eq(y),
                    _ => x == y,
                })
        {
            return Ok(idx);
        }

        // We expect to get a cache hit in the majority of cases, so we deliberately don't do
        // `vlocs.clone`: if there is no hit, we recover the `VarLocs` from the `HashableVarLocs`.
        // This is a bit awkward but faster.
        match self.map.entry(HashableVarLocs::new(vlocs)) {
            Entry::Occupied(entry) => Ok(*entry.get()),
            Entry::Vacant(entry) => {
                let vlocs = entry.key().raw.iter().cloned().map(VarLoc::from).collect();
                let idx = self
                    .store
                    .try_push(vlocs)
                    .map_err(|_| CompilationError::LimitExceeded("Too many `VarLoc`s".into()))?;
                entry.insert(idx);
                Ok(idx)
            }
        }
    }

    fn build(mut self) -> TypedVec<TraceVarLocsIdx, VarLocs<Reg>> {
        self.store.shrink_to_fit();
        self.store
    }
}

/// Hashable [VarLocs]. Because of floating point numbers, [VarLocs] are not hashable in the normal
/// sense: we can only do a conservative job that sometimes misses what naively seem like "equal" floating
/// point numbers. That means this struct is only safe in situations where you can accept this.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
struct HashableVarLocs<Reg> {
    raw: SmallVec<[HashableVarLoc<Reg>; 1]>,
}

impl<Reg: RegT> HashableVarLocs<Reg> {
    fn new(x: VarLocs<Reg>) -> Self {
        // In most cases we only have a [VarLoc], in which case smallvec_inline can generate better
        // code (given the fixed size).
        if x.len() == 1 {
            let loc = x.into_iter().into_iter().next().unwrap();
            return Self {
                raw: smallvec_inline![HashableVarLoc::new(loc)],
            };
        }
        let mut raw = SmallVec::from_iter(
            x.into_iter()
                .into_iter()
                .map(|vloc| HashableVarLoc::new(vloc)),
        );
        if raw.len() > 1 {
            raw.sort_unstable();
        }
        HashableVarLocs { raw }
    }
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub(super) enum HashableVarLoc<Reg> {
    Stack(i32),
    StackOff(i32),
    Reg(Reg, RegFill),
    Const(HashableConstKind),
}

impl<Reg: RegT> HashableVarLoc<Reg> {
    fn new(x: VarLoc<Reg>) -> Self {
        match x {
            VarLoc::Stack(x) => HashableVarLoc::Stack(x),
            VarLoc::StackOff(x) => HashableVarLoc::StackOff(x),
            VarLoc::Reg(reg, fill) => HashableVarLoc::Reg(reg, fill),
            VarLoc::Const(x) => HashableVarLoc::Const(HashableConstKind::from(x)),
        }
    }
}

impl<Reg: RegT> From<HashableVarLoc<Reg>> for VarLoc<Reg> {
    fn from(loc: HashableVarLoc<Reg>) -> Self {
        match loc {
            HashableVarLoc::Stack(x) => Self::Stack(x),
            HashableVarLoc::StackOff(x) => Self::StackOff(x),
            HashableVarLoc::Reg(reg, fill) => Self::Reg(reg, fill),
            HashableVarLoc::Const(c) => Self::Const(c.into()),
        }
    }
}

impl<Reg: RegT> Ord for HashableVarLoc<Reg> {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        // All we're looking to do here is canonicalise `VarLoc`s such that we notice most
        // equivalent sets.
        use {ConstKind as C, HashableVarLoc::*};

        // The ordering in here is deliberate: it means that `VarLocs` end up with the cheapest
        // things (registers, consts, `StackOff`s) at the start and the most expensive things
        // (`Stack`s) at the end.
        let rank = |loc: &Self| match loc {
            Reg(_, _) => 0,
            Const(c) => match c.as_constkind() {
                C::Double(_) => 1,
                C::Float(_) => 2,
                C::Int(_) => 3,
                C::Ptr(_) => 4,
            },
            StackOff(_) => 5,
            Stack(_) => 6,
        };

        rank(self)
            .cmp(&rank(other))
            .then_with(|| match (self, other) {
                (Stack(a), Stack(b)) | (StackOff(a), StackOff(b)) => a.cmp(b),
                (Reg(a, af), Reg(b, bf)) => a.cmp(b).then_with(|| af.cmp(bf)),
                (Const(a), Const(b)) => match (a.as_constkind(), b.as_constkind()) {
                    (C::Double(a), C::Double(b)) => a.total_cmp(b),
                    (C::Float(a), C::Float(b)) => a.total_cmp(b),
                    (C::Int(a), C::Int(b)) => a.bitw().cmp(&b.bitw()).then_with(|| {
                        a.to_zero_ext_u64()
                            .unwrap()
                            .cmp(&b.to_zero_ext_u64().unwrap())
                    }),
                    (C::Ptr(a), C::Ptr(b)) => a.cmp(b),
                    _ => unreachable!(),
                },
                _ => unreachable!(),
            })
    }
}

impl<Reg: RegT> PartialOrd for HashableVarLoc<Reg> {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::{
        compile::j2::{
            compiled_trace::CompiledGuardIdx,
            hir::Mod,
            hir_parser::str_to_mod,
            opt::fullopt::test::str_to_peel_mod,
            regalloc::{PeelRegsBuilderT, RegCnstr, RegCnstrFill, TestRegIter},
        },
        location::{HotLocation, HotLocationKind},
        mt::TraceId,
        varlocs,
    };
    use fm::{FMBuilder, FMatcher};

    use lazy_static::lazy_static;
    use parking_lot::Mutex;
    use regex::Regex;
    use std::sync::Arc;
    use strum::{Display, EnumCount, FromRepr};

    #[test]
    fn deopt_vars_compatibility() {
        let x = vec![IntermediateDeoptVar {
            bitw: 64,
            sidetrace_fromvlocs: VarLocs::new(),
            deopt_fromvlocs: varlocs![
                VarLoc::Stack(8),
                VarLoc::Reg(TestReg::R0, RegFill::Undefined)
            ],
            deopt_tovlocs: VarLocs::new(),
        }];
        let y = vec![IntermediateDeoptVar {
            bitw: 64,
            sidetrace_fromvlocs: VarLocs::new(),
            deopt_fromvlocs: varlocs![
                VarLoc::Stack(8),
                VarLoc::Reg(TestReg::R0, RegFill::Undefined)
            ],
            deopt_tovlocs: VarLocs::new(),
        }];
        let z = vec![IntermediateDeoptVar {
            bitw: 64,
            sidetrace_fromvlocs: VarLocs::new(),
            deopt_fromvlocs: varlocs![VarLoc::Stack(8), VarLoc::Reg(TestReg::R0, RegFill::Zeroed)],
            deopt_tovlocs: VarLocs::new(),
        }];

        assert!(deopt_vars_compatible(&x, &x));
        assert!(deopt_vars_compatible(&y, &y));
        assert!(deopt_vars_compatible(&x, &y));
        assert!(deopt_vars_compatible(&y, &x));
        assert!(deopt_vars_compatible(&x, &z));
        assert!(deopt_vars_compatible(&z, &x));

        let sgn = vec![IntermediateDeoptVar {
            bitw: 64,
            sidetrace_fromvlocs: VarLocs::new(),
            deopt_fromvlocs: varlocs![VarLoc::Stack(8), VarLoc::Reg(TestReg::R0, RegFill::Signed)],
            deopt_tovlocs: VarLocs::new(),
        }];
        assert!(!deopt_vars_compatible(&z, &sgn));
        assert!(!deopt_vars_compatible(&sgn, &z));

        let f1 = vec![IntermediateDeoptVar {
            bitw: 64,
            sidetrace_fromvlocs: VarLocs::new(),
            deopt_fromvlocs: varlocs![
                VarLoc::Const(ConstKind::Float(-0.0)),
                VarLoc::Reg(TestReg::R0, RegFill::Zeroed)
            ],
            deopt_tovlocs: VarLocs::new(),
        }];
        let f2 = vec![IntermediateDeoptVar {
            bitw: 64,
            sidetrace_fromvlocs: VarLocs::new(),
            deopt_fromvlocs: varlocs![
                VarLoc::Const(ConstKind::Float(0.0)),
                VarLoc::Reg(TestReg::R0, RegFill::Zeroed)
            ],
            deopt_tovlocs: VarLocs::new(),
        }];
        assert!(deopt_vars_compatible(&f1, &f1));
        assert!(deopt_vars_compatible(&f2, &f2));
        assert!(!deopt_vars_compatible(&f1, &f2));
    }

    #[derive(
        Copy, Clone, Debug, Display, EnumCount, Eq, FromRepr, Hash, Ord, PartialEq, PartialOrd,
    )]
    #[repr(u8)]
    enum TestReg {
        R0,
        R1,
        R2,
        R3,
        Undefined,
    }

    const GP_REGS: [TestReg; 4] = [TestReg::R0, TestReg::R1, TestReg::R2, TestReg::R3];

    impl RegT for TestReg {
        type RegIdx = TestRegIdx;
        // `TestReg` has fewer than `u8::MAX` variants, so its count fits in `TestRegIdx`.
        const MAX_REGIDX: TestRegIdx = TestRegIdx(TestReg::COUNT as u8);

        fn undefined() -> Self {
            TestReg::Undefined
        }

        fn from_regidx(idx: Self::RegIdx) -> Self {
            TestReg::from_repr(idx.to_scalar()).unwrap()
        }

        fn regidx(&self) -> Self::RegIdx {
            TestRegIdx::from_raw_index(*self as usize)
        }

        fn is_caller_saved(&self) -> bool {
            todo!()
        }

        fn iter_test_regs() -> impl TestRegIter<Self> {
            TestRegTestIter::new()
        }

        fn from_str(s: &str) -> Option<Self> {
            match s {
                "R0" => Some(Self::R0),
                "R1" => Some(Self::R1),
                "R2" => Some(Self::R2),
                "R3" => Some(Self::R3),
                _ => None,
            }
        }
    }

    #[derive(Clone, Copy, Debug, Eq, Hash, IndexType, Ord, PartialEq, PartialOrd)]
    pub(crate) struct TestRegIdx(u8);

    struct TestRegTestIter<Reg> {
        gp_regs: Box<dyn Iterator<Item = Reg>>,
    }

    impl TestRegTestIter<TestReg> {
        fn new() -> Self {
            Self {
                gp_regs: Box::new(
                    [TestReg::R0, TestReg::R1, TestReg::R2, TestReg::R3]
                        .iter()
                        .cloned(),
                ),
            }
        }
    }

    impl TestRegIter<TestReg> for TestRegTestIter<TestReg> {
        fn next_reg(&mut self, ty: &Ty) -> Option<TestReg> {
            match ty {
                Ty::Double | Ty::Float => todo!(),
                Ty::Func(_func_ty) => todo!(),
                Ty::Int(bitw) => {
                    if *bitw <= 64 {
                        self.gp_regs.next()
                    } else {
                        todo!()
                    }
                }
                Ty::Ptr(addrspace) => {
                    assert_eq!(*addrspace, 0);
                    self.gp_regs.next()
                }
                Ty::Void => todo!(),
            }
        }
    }

    #[derive(Clone, Copy, Eq, Hash, IndexType, Ord, PartialEq, PartialOrd)]
    struct TestLabelIdx(u32);

    impl std::fmt::Debug for TestLabelIdx {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            std::fmt::Debug::fmt(&self.to_raw_index(), f)
        }
    }

    struct TestPeelRegsBuilder {
        set_regs: [bool; GP_REGS.len()],
    }

    impl TestPeelRegsBuilder {
        fn new() -> Self {
            Self {
                set_regs: [false; GP_REGS.len()],
            }
        }
    }

    impl PeelRegsBuilderT<TestReg> for TestPeelRegsBuilder {
        fn force_set(&mut self, reg: TestReg) {
            self.set_regs[reg.regidx().to_raw_index()] = true;
        }

        fn is_full(&self, _ignore_caller_save: bool) -> bool {
            self.set_regs.iter().filter(|x| **x).count() > GP_REGS.len() - 1
        }

        fn try_alloc_reg_for(
            &mut self,
            _m: &Mod<TestReg>,
            _b: &Block,
            _ignore_caller_save: bool,
            _cur_iidx: InstIdx,
            _op_iidx: InstIdx,
        ) -> Option<TestReg> {
            todo!()
        }
    }

    struct TestHirToAsm<'a> {
        m: &'a Mod<TestReg>,
        log: Vec<String>,
    }

    impl<'a> TestHirToAsm<'a> {
        fn new(m: &'a Mod<TestReg>) -> Self {
            Self { m, log: Vec::new() }
        }
    }

    impl<'a> HirToAsmBackend for TestHirToAsm<'a> {
        type Label = TestLabelIdx;
        type Reg = TestReg;
        type PeelRegsBuilder = TestPeelRegsBuilder;
        type BuildTest = String;
        const SIZE_CONTROL_POINT_SAVE_AREA: u32 = 8;

        fn build_test(self, _labels: &[Self::Label]) -> Self::BuildTest {
            self.log.join("\n")
        }

        fn peel_regs_builder() -> Self::PeelRegsBuilder {
            TestPeelRegsBuilder::new()
        }

        fn iter_possible_regs(&self, b: &Block, iidx: InstIdx) -> impl Iterator<Item = Self::Reg> {
            match b.inst_ty(self.m, iidx) {
                Ty::Double | Ty::Float => todo!(),
                Ty::Func(_func_ty) => todo!(),
                Ty::Int(_) | Ty::Ptr(_) => GP_REGS.iter().cloned(),
                Ty::Void => todo!(),
            }
        }

        fn reg_hint(
            &self,
            _b: &Block,
            _args_vlocs: &[VarLocs<Self::Reg>],
            _cur_iidx: InstIdx,
            _hint_iidx: InstIdx,
        ) -> Option<Self::Reg> {
            None
        }

        /// This function is called when a [Block] is about to be processed. A backend can use this
        /// for whatever purposes it wants (e.g. building up a register hints cache).
        fn about_to_process_block(&mut self, _b: &Block, _args_vlocs: &[VarLocs<Self::Reg>]) {}

        fn log(&mut self, s: String) {
            self.log.push(format!("; {s}"));
        }

        fn arrange_fill(
            &mut self,
            reg: Self::Reg,
            src_fill: RegFill,
            dst_bitw: u32,
            dst_fill: RegFill,
        ) {
            self.log.push(format!(
                "arrange_fill: reg={reg:?}, from={src_fill:?}, dst_bitw={dst_bitw}, to={dst_fill:?}"
            ));
        }

        fn copy_reg_with_fill(
            &mut self,
            src_reg: Self::Reg,
            src_fill: RegFill,
            dst_reg: Self::Reg,
            dst_fill: RegFill,
            dst_bitw: u32,
        ) -> Result<(), CompilationError> {
            self.log.push(format!("copy_reg: src_reg={src_reg:?}, src_fill={src_fill:?}, dst_reg={dst_reg:?}, dst_fill={dst_fill:?}, dst_bitw={dst_bitw:?}"));
            Ok(())
        }

        fn align_spill(&self, stack_off: u32, bitw: u32) -> u32 {
            stack_off + (bitw / 8).next_multiple_of(8)
        }

        fn spill(
            &mut self,
            reg: Self::Reg,
            in_fill: RegFill,
            stack_off: i32,
            bitw: u32,
        ) -> Result<(), CompilationError> {
            self.log.push(format!(
                "spill: reg={reg:?}, in_fill={in_fill:?}, stack_off={stack_off}, bitw={bitw}"
            ));
            Ok(())
        }

        fn controlpoint_loop_end(&mut self) -> Result<Self::Label, CompilationError> {
            self.log.push("controlpoint_loop_end".to_owned());
            Ok(TestLabelIdx::from_raw_index(1))
        }

        fn controlpoint_peel_start(&mut self, peel_label: Self::Label) {
            self.log
                .push(format!("controlpoint_peel_start {peel_label:?}"));
        }

        fn controlpoint_start(&mut self, stack_off: u32) {
            self.log.push(format!("controlpoint_start {stack_off}"));
        }

        fn controlpoint_iter0_start(&mut self, label: Option<Self::Label>) -> Self::Label {
            self.log.push("iter0_entry".to_owned());
            label.unwrap_or_else(|| TestLabelIdx::from_raw_index(3))
        }

        fn guard_coupler_start(&mut self, stack_off: u32) {
            self.log
                .push(format!("guard_coupler_start: stack_off={stack_off}"));
        }

        fn guard_end(
            &mut self,
            _trid: TraceId,
            _gidx: CompiledGuardIdx,
            deopt_spills: &[(Self::Reg, RegFill, u32, u32)],
        ) -> Result<Self::Label, CompilationError> {
            for (reg, fill, stack_off, bitw) in deopt_spills {
                self.log.push(format!(
                    "deopt_spill: reg={reg:?}, in_fill={fill:?}, stack_off={stack_off}, bitw={bitw}"
                ));
            }
            Ok(TestLabelIdx::from_raw_index(0))
        }

        fn guard_completed<'b>(
            &mut self,
            _start_label: Self::Label,
            _stack_off: u32,
            deopt_vlocs: impl Iterator<Item = (&'b VarLocs<Self::Reg>, &'b VarLocs<Self::Reg>)>,
        ) {
            let deopt_vlocs = deopt_vlocs.collect::<Vec<_>>();
            self.log.push(format!(
                "guard_completed:\n{}",
                deopt_vlocs
                    .iter()
                    .map(|x| format!(
                        "  fromvlocs=[{}]\n  tovlocs=[{}]",
                        x.0.iter()
                            .map(|x| format!("{x:?}"))
                            .collect::<Vec<_>>()
                            .join(", "),
                        x.1.iter()
                            .map(|x| format!("{x:?}"))
                            .collect::<Vec<_>>()
                            .join(", ")
                    ))
                    .collect::<Vec<_>>()
                    .join("\n"),
            ));
        }

        fn i_add(
            &mut self,
            ra: &mut RegAlloc<Self>,
            _b: &Block,
            iidx: InstIdx,
            Add { lhs, rhs, .. }: &Add,
        ) -> Result<(), CompilationError> {
            let [lhsr, rhsr, outr] = ra.alloc(
                self,
                iidx,
                [
                    RegCnstr::Input {
                        in_iidx: *lhs,
                        in_fill: RegCnstrFill::Undefined,
                        regs: &GP_REGS,
                        clobber: false,
                    },
                    RegCnstr::Input {
                        in_iidx: *rhs,
                        in_fill: RegCnstrFill::Undefined,
                        regs: &GP_REGS,
                        clobber: false,
                    },
                    RegCnstr::Output {
                        out_iidx: iidx,
                        out_fill: RegCnstrFill::Undefined,
                        regs: &GP_REGS,
                        can_be_same_as_input: true,
                    },
                ],
            )?;
            self.log.push(format!("add: {outr:?}={lhsr:?} + {rhsr:?}"));
            Ok(())
        }

        fn i_dynptradd(
            &mut self,
            ra: &mut RegAlloc<Self>,
            _b: &Block,
            iidx: InstIdx,
            DynPtrAdd {
                ptr,
                num_elems,
                elem_size,
            }: &DynPtrAdd,
        ) -> Result<(), CompilationError> {
            let [ptrr, nelemsr, outr] = ra.alloc(
                self,
                iidx,
                [
                    RegCnstr::Input {
                        in_iidx: *ptr,
                        in_fill: RegCnstrFill::Undefined,
                        regs: &GP_REGS,
                        clobber: false,
                    },
                    RegCnstr::Input {
                        in_iidx: *num_elems,
                        in_fill: RegCnstrFill::Zeroed,
                        regs: &GP_REGS,
                        clobber: false,
                    },
                    RegCnstr::Output {
                        out_iidx: iidx,
                        out_fill: RegCnstrFill::Undefined,
                        regs: &GP_REGS,
                        can_be_same_as_input: true,
                    },
                ],
            )?;
            self.log.push(format!(
                "dynptradd: {outr:?}={ptrr:?} + ({nelemsr:?}*{elem_size})"
            ));
            Ok(())
        }

        fn i_guard(
            &mut self,
            ra: &mut RegAlloc<Self>,
            _b: &Block,
            iidx: InstIdx,
            Guard { cond, .. }: &Guard,
            exit_vars: &[InstIdx],
        ) -> Result<Self::Label, CompilationError> {
            let [_condr, _] = ra.alloc(
                self,
                iidx,
                [
                    RegCnstr::Input {
                        in_iidx: *cond,
                        in_fill: RegCnstrFill::Undefined,
                        regs: &GP_REGS,
                        clobber: false,
                    },
                    RegCnstr::KeepAlive { iidxs: exit_vars },
                ],
            )?;
            self.log.push(format!(
                "i_guard: [{}]",
                exit_vars
                    .iter()
                    .map(|x| format!("%{x:?}"))
                    .collect::<Vec<_>>()
                    .join(", "),
            ));
            Ok(TestLabelIdx::from_raw_index(0))
        }

        fn i_load(
            &mut self,
            ra: &mut RegAlloc<Self>,
            _b: &Block,
            iidx: InstIdx,
            Load { ptr, .. }: &Load,
        ) -> Result<(), CompilationError> {
            let [ptrr, outr] = ra.alloc(
                self,
                iidx,
                [
                    RegCnstr::Input {
                        in_iidx: *ptr,
                        in_fill: RegCnstrFill::Undefined,
                        regs: &GP_REGS,
                        clobber: false,
                    },
                    RegCnstr::Output {
                        out_iidx: iidx,
                        out_fill: RegCnstrFill::Undefined,
                        regs: &GP_REGS,
                        can_be_same_as_input: true,
                    },
                ],
            )?;
            self.log.push(format!("load: {outr:?}=*{ptrr:?}"));
            Ok(())
        }

        fn i_ptradd(
            &mut self,
            ra: &mut RegAlloc<Self>,
            _b: &Block,
            iidx: InstIdx,
            PtrAdd { ptr, off, .. }: &PtrAdd,
        ) -> Result<(), CompilationError> {
            let [inr, outr] = ra.alloc(
                self,
                iidx,
                [
                    RegCnstr::Input {
                        in_iidx: *ptr,
                        in_fill: RegCnstrFill::Undefined,
                        regs: &GP_REGS,
                        clobber: false,
                    },
                    RegCnstr::Output {
                        out_iidx: iidx,
                        out_fill: RegCnstrFill::Undefined,
                        regs: &GP_REGS,
                        can_be_same_as_input: true,
                    },
                ],
            )?;
            self.log.push(format!("ptradd: {outr:?}={inr:?} + {off}"));
            Ok(())
        }

        fn i_store(
            &mut self,
            ra: &mut RegAlloc<Self>,
            _b: &Block,
            iidx: InstIdx,
            Store { ptr, val, .. }: &Store,
        ) -> Result<(), CompilationError> {
            let [ptrr, valr] = ra.alloc(
                self,
                iidx,
                [
                    RegCnstr::Input {
                        in_iidx: *ptr,
                        in_fill: RegCnstrFill::Undefined,
                        regs: &GP_REGS,
                        clobber: false,
                    },
                    RegCnstr::Input {
                        in_iidx: *val,
                        in_fill: RegCnstrFill::Undefined,
                        regs: &GP_REGS,
                        clobber: false,
                    },
                ],
            )?;
            self.log.push(format!("store: *{ptrr:?}={valr:?}"));
            Ok(())
        }
    }

    lazy_static! {
        /// Use `{{name}}` to match non-literal strings in tests.
        static ref PTN_RE: Regex = {
            Regex::new(r"\{\{.+?\}\}").unwrap()
        };

        static ref PTN_RE_IGNORE: Regex = {
            Regex::new(r"\{\{_}\}").unwrap()
        };

        static ref TEXT_RE: Regex = {
            Regex::new(r"[a-zA-Z0-9\._]+").unwrap()
        };
    }

    fn fmatcher(ptn: &str) -> FMatcher<'_> {
        FMBuilder::new(ptn)
            .unwrap()
            .name_matcher(PTN_RE.clone(), TEXT_RE.clone())
            .name_matcher_ignore(PTN_RE_IGNORE.clone(), TEXT_RE.clone())
            .build()
            .unwrap()
    }

    /// Enable simple tests of hir_to_asm.
    ///
    /// This function takes a module `s` in and runs [HirToAsm] it with our "test" backend above.
    /// It then runs each line of the log through `log_filter`, only keeping lines where
    /// `log_filter` returns `true`. It recombines the log and then matches it against the [fm]
    /// pattern `ptn`.
    fn build_and_test<F>(s: &str, log_filter: F, ptns: &[&str])
    where
        F: Fn(&str) -> bool,
    {
        let m = str_to_mod::<TestReg>(s);

        let hl = Arc::new(Mutex::new(HotLocation {
            kind: HotLocationKind::Tracing(TraceId::testing()),
            tracecompilation_errors: 0,
            #[cfg(feature = "ykd")]
            debug_str: None,
        }));

        let be = TestHirToAsm::new(&m);
        let log = HirToAsm::new(&m, hl, be, true).build_test().unwrap();
        let log = log
            .lines()
            .filter(|s| log_filter(s))
            .collect::<Vec<_>>()
            .join("\n");
        let mut failures = Vec::with_capacity(ptns.len());
        for ptn in ptns {
            match fmatcher(ptn).matches(&log) {
                Ok(_) => return,
                Err(e) => failures.push(format!("{e}")),
            }
        }

        panic!("{}", failures.join("\n\n"));
    }

    fn build_and_test_peel<F>(s: &str, log_filter: F, ptns: &[&str])
    where
        F: Fn(&str) -> bool,
    {
        let m = str_to_peel_mod::<TestReg>(s);

        let hl = Arc::new(Mutex::new(HotLocation {
            kind: HotLocationKind::Tracing(TraceId::testing()),
            tracecompilation_errors: 0,
            #[cfg(feature = "ykd")]
            debug_str: None,
        }));

        let be = TestHirToAsm::new(&m);
        let log = HirToAsm::new(&m, hl, be, true).build_test_peel().unwrap();
        let log = log
            .lines()
            .filter(|s| log_filter(s))
            .collect::<Vec<_>>()
            .join("\n");
        let mut failures = Vec::with_capacity(ptns.len());
        for ptn in ptns {
            match fmatcher(ptn).matches(&log) {
                Ok(_) => return,
                Err(e) => failures.push(format!("{e}")),
            }
        }

        panic!("{}", failures.join("\n\n"));
    }

    #[test]
    fn gbody_moves() {
        // Nothing can be moved into the guard body.
        build_and_test(
            r#"
          %0: i1 = arg [reg]
          %1: ptr = arg [reg]
          guard true, %0, [%1], [[[reg("R0", undefined)]]]
          term [%0, %1]
        "#,
            |_| true,
            &[r#"
          ...
          i_guard: [%1]
          ...
        "#],
        );

        // Move one instruction into the guard body.
        build_and_test(
            r#"
          %0: i1 = arg [reg]
          %1: ptr = arg [reg]
          %2: ptr = ptradd %1, 8
          guard true, %0, [%2], [[[reg("R0", undefined)]]]
          term [%0, %1]
        "#,
            |_| true,
            &[r#"
          ; term [%0, %1]
          i_guard: [%1]
          ...
          ; %0: i1 = arg [Reg("R0", Undefined)]
          guard_coupler_start: stack_off=0
          deopt_spill: reg=R0, in_fill=Undefined, stack_off=8, bitw=64
          ; term [%1]
          ptradd: R0=R0 + 8
          ; %1: ptr = ptradd %0, 8
          copy_reg: src_reg=R1, src_fill=Undefined, dst_reg=R0, dst_fill=Undefined, dst_bitw=64
          ; %0: ptr = arg [Reg("R1", Undefined)]
          guard_completed:
            fromvlocs=[Stack(8)]
            tovlocs=[Reg(R0, Undefined)]
          ; gidx 0
        "#],
        );

        // Move two unrelated instructions into the guard body.
        build_and_test(
            r#"
          %0: i1 = arg [reg]
          %1: ptr = arg [reg]
          %2: ptr = ptradd %1, 8
          %3: ptr = ptradd %1, 16
          guard true, %0, [%2, %3], [[[reg("R0", undefined)]], [[reg("R1", undefined)]]]
          term [%0, %1]
        "#,
            |_| true,
            &[r#"
          ; term [%0, %1]
          i_guard: [%1]
          ...
          deopt_spill: reg=R0, in_fill=Undefined, stack_off=8, bitw=64
          deopt_spill: reg=R1, in_fill=Undefined, stack_off=16, bitw=64
          ; term [%1, %2]
          ptradd: R1=R1 + 16
          ; %2: ptr = ptradd %0, 16
          ptradd: R0=R1 + 8
          ; %1: ptr = ptradd %0, 8
          ; %0: ptr = arg [Reg("R1", Undefined)]
          guard_completed:
            fromvlocs=[Stack(8)]
            tovlocs=[Reg(R0, Undefined)]
            fromvlocs=[Stack(16)]
            tovlocs=[Reg(R1, Undefined)]
          ; gidx 0
        "#],
        );

        // Move two recursively-related instructions into the guard body.
        build_and_test(
            r#"
          %0: i1 = arg [reg]
          %1: ptr = arg [reg]
          %2: i64 = arg [reg]
          %3: ptr = ptradd %1, 8
          %4: ptr = dynptradd %3, %2, 8
          guard true, %0, [%4], [[[reg("R0", undefined)]]]
          term [%0, %1, %2]
        "#,
            |_| true,
            &[r#"
          ; term [%0, %1, %2]
          i_guard: [%1, %2]
          ...
          deopt_spill: reg=R0, in_fill=Undefined, stack_off=8, bitw=64
          ; term [%3]
          dynptradd: R0=R0 + (R1*8)
          ; %3: ptr = dynptradd %2, %1, 8
          ptradd: R0=R0 + 8
          ; %2: ptr = ptradd %0, 8
          copy_reg: src_reg=R2, src_fill=Undefined, dst_reg=R1, dst_fill=Zeroed, dst_bitw=64
          copy_reg: src_reg=R1, src_fill=Undefined, dst_reg=R0, dst_fill=Undefined, dst_bitw=64
          ; %1: i64 = arg [Reg("R2", Undefined)]
          ; %0: ptr = arg [Reg("R1", Undefined)]
          guard_completed:
            fromvlocs=[Stack(8)]
            tovlocs=[Reg(R0, Undefined)]
          ; gidx 0
        "#],
        );

        // Move something that we don't use at the point of the guard but then use later. This
        // doesn't hurt, but does mean we compute things twice.
        build_and_test(
            r#"
          %0: i1 = arg [reg]
          %1: ptr = arg [reg]
          %2: ptr = ptradd %1, 8
          blackbox %2
          guard true, %0, [%2], [[[reg("R0", undefined)]]]
          term [%0, %1]
        "#,
            |_| true,
            &[r#"
          ; term [%0, %1]
          i_guard: [%1]
          ; guard true, %0, [%2]
          ; blackbox %2
          ptradd: R2=R1 + 8
          ; %2: ptr = ptradd %1, 8
          ...
          ; term [%1]
          ...
          ptradd: R0=R0 + 8
          ; %1: ptr = ptradd %0, 8
          ...
        "#],
        );

        // Move a (safe to move!) `load` into a guard body.
        build_and_test(
            r#"
          %0: i1 = arg [reg]
          %1: ptr = arg [reg]
          %2: i8 = load %1
          guard true, %0, [%2], [[[reg("R0", undefined)]]]
          term [%0, %1]
        "#,
            |_| true,
            &[r#"
          ; term [%0, %1]
          i_guard: [%1]
          ; guard true, %0, [%2]
          ; %2: i8 = load %1
          ...
          ; term [%1]
          ...
          load: R0=*R0
          ; %1: i8 = load %0
          ...
        "#],
        );

        // Don't move a (not safe to move!) `load` into a guard body.
        build_and_test(
            r#"
          %0: i1 = arg [reg]
          %1: ptr = arg [reg]
          %2: i8 = arg [reg]
          %3: i8 = load %1
          store %2, %1
          guard true, %0, [%3], [[[reg("R0", undefined)]]]
          term [%0, %1, %2]
        "#,
            |_| true,
            &[r#"
          ; term [%0, %1, %2]
          i_guard: [%3]
          ; guard true, %0, [%3]
          store: *R1=R2
          ; store %2, %1
          load: R3=*R1
          ; %3: i8 = load %1
          ...
        "#],
        );

        // Don't move something into a guard if doing so makes the lifetime of other values worse.
        build_and_test(
            r#"
          %0: ptr = arg [reg]
          %1: ptr = ptradd %0, 8
          %2: i1 = load %1
          guard true, %2, [%1], [[[reg("R0", undefined)]]]
          term [%0]
        "#,
            |_| true,
            &[r#"
          ; term [%0]
          i_guard: [%1]
          ; guard true, %2, [%1]
          load: R1=*R2
          ; %2: i1 = load %1
          ptradd: R2=R0 + 8
          ; %1: ptr = ptradd %0, 8
          ; %0: ptr = arg [Reg("R0", Undefined)]
          guard_coupler_start: stack_off=0
          deopt_spill: reg=R2, in_fill=Undefined, stack_off=8, bitw=64
          ; term [%0]
          ; %0: ptr = arg [Reg("R2", Undefined)]
          guard_completed:
            fromvlocs=[Stack(8)]
            tovlocs=[Reg(R0, Undefined)]
          ; gidx 0
            "#],
        );
    }

    #[test]
    fn gbody_volatile_load() {
        // Volatile loads cannot be moved into guard bodies.
        build_and_test(
            r#"
          %0: ptr = arg [reg]
          %1: i1 = arg [reg]
          %2: i8 = load %0
          %3: i8 = load volatile %0
          %4: i8 = load %0
          guard true, %1, [%2, %3, %4], [[[reg("R0", undefined)]], [[reg("R1", undefined)]], [[reg("R2", undefined)]]]
          term [%0, %1]
        "#,
            |_| true,
            &[r#"
          ; term [%0, %1]
          i_guard: [%0, %3]
          ; guard true, %1, [%2, %3, %4]
          ...
        "#],
        );
    }

    #[test]
    fn gbody_deopt_vars() {
        // Test `VarLoc::Stack`.
        build_and_test(
            r#"
          %0: i1 = arg [reg]
          %1: ptr = arg [reg]
          %2: ptr = ptradd %1, 8
          guard true, %0, [%2], [[[stack(24)]]]
          term [%0, %1]
        "#,
            |_| true,
            &[r#"
          ; term [%0, %1]
          i_guard: [%1]
          ...
          ; %0: i1 = arg [Reg("R0", Undefined)]
          guard_coupler_start: stack_off=0
          deopt_spill: reg=R0, in_fill=Undefined, stack_off=8, bitw=64
          ; term [%1]
          ptradd: R0=R0 + 8
          ; %1: ptr = ptradd %0, 8
          copy_reg: src_reg=R1, src_fill=Undefined, dst_reg=R0, dst_fill=Undefined, dst_bitw=64
          ; %0: ptr = arg [Reg("R1", Undefined)]
          guard_completed:
            fromvlocs=[Stack(8)]
            tovlocs=[Stack(24)]
          ; gidx 0
            "#],
        );

        // Test that when multiple values deopt to the same place, the wider value is the one used.
        build_and_test(
            r#"
          %0: i1 = arg [reg]
          %1: i8 = arg [reg]
          %2: i64 = arg [reg]
          guard true, %0, [%1, %2], [[[reg("R0", undefined)], [reg("R0", undefined)]]]
          term [%0, %1, %2]
        "#,
            |s| {
                s == "guard_completed:"
                    || s.trim_start().starts_with("fromvlocs=")
                    || s.trim_start().starts_with("tovlocs=")
            },
            &[r#"
          guard_completed:
            fromvlocs=[Stack(8)]
            tovlocs=[]
            fromvlocs=[Stack(16)]
            tovlocs=[Reg(R0, Undefined)]
        "#],
        );

        // Stack VarLocs are only a no-op (i.e. empty `tovlocs`) in the controlpoint frame.
        build_and_test(
            r#"
          %0: i1 = arg [reg]
          %1: ptr = arg [stack(8)]
          guard true, %0, [%1, %1], [[[stack(8)]], [[stack(8)]]]
          term [%0, %1]
        "#,
            |s| {
                s == "guard_completed:"
                    || s.trim_start().starts_with("fromvlocs=")
                    || s.trim_start().starts_with("tovlocs=")
            },
            &[r#"
          guard_completed:
            fromvlocs=[Stack(8)]
            tovlocs=[]
            fromvlocs=[Stack(8)]
            tovlocs=[Stack(8)]
        "#],
        );
    }

    #[test]
    fn peel() {
        // Basic peeling with nothing to optimise
        build_and_test_peel(
            r#"
          %0: i8 = arg [reg]
          %1: i8 = arg [reg]
          %2: i8 = add %0, %1
          term [%0, %2]
        "#,
            |_| true,
            &[r#"
          controlpoint_loop_end
          ; term [%0, %2]
          add: R1=R0 + R1
          ; %2: i8 = add %0, %1
          ; %1: i8 = arg [Reg("R1", Undefined)]
          ; %0: i8 = arg [Reg("R0", Undefined)]
          controlpoint_peel_start 1
          ; term [%0, %2]
          add: R1=R0 + R1
          ; %2: i8 = add %0, %1
          iter0_entry
          ; %1: i8 = arg [Reg("R1", Undefined)]
          ; %0: i8 = arg [Reg("R0", Undefined)]
          controlpoint_start 0
        "#],
        );

        // Basic peeling with optimisable guard
        build_and_test_peel(
            r#"
          %0: i8 = arg [reg]
          %1: i8 = 4
          %2: i1 = icmp eq %0, %1
          guard true, %2, [%0], [[[reg("R2", undefined)]]]
          term [%0]
        "#,
            |_| true,
            &[r#"
          controlpoint_loop_end
          ; term [%0]
          ; %0: i8 = 4
          controlpoint_peel_start 1
          ; term [%1]
          i_guard: [%0]
          ; guard true, %2, [%0]
          ; %2: i1 = icmp eq %0, %1
          ; %1: i8 = 4
          iter0_entry
          copy_reg: src_reg=R0, src_fill=Undefined, dst_reg=R1, dst_fill=Undefined, dst_bitw=8
          ; %0: i8 = arg [Reg("R0", Undefined)]
          controlpoint_start 0
          deopt_spill: reg=R1, in_fill=Undefined, stack_off=8, bitw=8
          ; term [%0]
          ; %0: i8 = arg [Reg("R1", Undefined)]
          guard_completed:
            fromvlocs=[Stack(8)]
            tovlocs=[Reg(R2, Undefined)]
          ; gidx 0
        "#],
        );
    }
}
