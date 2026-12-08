//! Trace optimisation.
//!
//! This is a forward-pass optimiser: as it advances, it builds up knowledge about past values that
//! can be taken advantage of by later values. In essence, as we go along we can view earlier
//! instructions as [equivalent](#equivalence) to later instructions.
//!
//! For example consider:
//!
//! ```text
//! %0: i8 = arg [reg]
//! %1: i8 = 9
//! %2: i1 = icmp eq, %0, %1
//! guard true, %2, []
//! %4: i8 = 4
//! %5: i8 = add %0, %4
//! blackbox %5
//! ```
//!
//! What do we know about `%2` as this trace is fed into the optimiser?
//!
//! * When feeding in `%0` and `%1` we do not know that `%2` will even exist: it is an error to ask
//!   questions about `%2` at this point.
//! * When feeding in the `icmp` we do not know if we will be able to prove that it is equivalent
//!   to a previous instruction. In other words we don't know if the `icmp` will become `%2` or
//!   will not be inserted.
//! * At the `guard` we know that `%2` is an `i1` whose values will be 0..255 (inc.).
//! * After the `guard` we know that `%0` must be exactly equal to `9` (otherwise the guard will
//!   have failed).
//!
//! After this point, we can then make use of our knowledge that `%0` and `%1` are equivalent:
//!
//! * We can now view the `add` instruction as equivalent to `add %1, %4`.
//! * Recognising that the `add` is thus adding two constants, we can constant fold the `add` to
//!   the constant 13.
//!
//! Thus after optimisation (including dead code elimination) the trace will look as follows:
//!
//! ```text
//! %0: i8 = arg [reg]
//! %1: i8 = 9
//! %2: i1 = icmp eq, %0, %1
//! guard true, %2, []
//! %5: i8 = 13
//! blackbox %5
//! ```
//!
//!
//! ## Equivalence
//!
//! The notion of instruction "equivalence" is both intuitive and easy to over-generalise.
//! Importantly: "equivalence" only makes sense during forward-pass optimisation. If at point X we
//! prove that instruction A is equivalent to instruction B, that knowledge is only correct for
//! instructions at positions > X. In other words, that knowledge is correctly iff one has
//! consecutively executed all instructions (notably guards!) up to, and including, X. After
//! optimisation is complete, and a HIR [Mod] is created, we throw away all notions of
//! equivalence: they are by definition baked into the optimised trace.
//!
//! Equivalence is identified in two distinct ways:
//!
//! 1. When an instruction A is fed into the optimiser, it might be identified as equivalent to an
//!    existing instruction B, at which point A will be discarded, and the caller informed that B
//!    can be used instead of A.
//! 2. During optimisation, two earlier instructions might be identified as equivalent.
//!
//! In the case of (1), B is by definition the "winner": A is never inserted. In the case of (2),
//! the winner is the instruction that will be used henceforth. If A and B are identified as
//! equivalent, then: if one, but not both, of A or B is a constant, that instruction is the
//! winner; otherwise B will be the winner. This latter condition is not fundamental, but is
//! necessary to make writing tests plausible.
//!
//!
//! ## Structure of the optimiser
//!
//! The optimiser consists of an "outward facing to [aot_to_hir]" part ([FullOpt], implementing
//! [OptT]) and in "inward facing to passes" part ([PassOpt]). What links these two things is
//! [OptInternal]: the outer and inner parts both have access to this, passing ownership between
//! themselves as appropriate.
//!
//! The optimiser API is deliberately simple: an instruction goes into the optimisation chain and
//! passes operate on it. At the end it is either: committed to the trace; determined to be
//! equivalent to another instruction; or shown not to be needed at all.
//!
//!
//! ## Committing a pass's results
//!
//! As a pass operates, it may wish to add new instructions to the trace and/or identify new
//! instruction equivalences. To keep passes simple, nothing about a trace is mutated _during_ a
//! pass: instead a pass can identify changes which will be committed _after_ the pass has
//! completed. For clarity: if pass A identifies changes, those will be committed before pass B is
//! run.
//!
//!
//! ### Preinstructions
//!
//! Inserting instructions into the trace does not fit with the "optimise one instruction" model.
//! The [PassOpt] API thus has the concept of "preinstructions": that is, instructions which will
//! be committed to the trace before the current instruction. Preinstructions should be used
//! carefully:
//!
//! 1. They are not available via [PassOpt::inst] during the current pass.
//!
//! 2. They are not run through the optimisation pipeline unless [OptOutcome::Rerun] is used.
//!
//! 3. When [OptOutcome::Rewritten] is used, preinstructions are committed unconditionally at the
//!    end of the current pass. Note: it is guaranteed that the [InstIdx]s returned by
//!    [PassOpt::push_pre_inst] will be valid after the preinstructions are subsequently committed.
//!
//! In general, if your only preinstructions are constants, [OptOutcome::Rewritten] works as
//! normal; if you insert any other instructions, [OptOutcome::Rerun] is more likely to do what you
//! want.
//!
//!
//! ### New equivalences
//!
//! As a pass operates, it may identify that two previous instructions in the trace are now
//! equivalent to each other. [PassOpt::push_equiv] can be called as often as desired during a
//! pass, bearing in mind that these instruction equivalences will only be committed when the pass
//! completes.

use crate::compile::{
    CompilationError,
    j2::{
        effects::Effects,
        hir::*,
        opt::{
            EquivIIdxT, OptT, cse::CSE, known_bits::KnownBits, load_store::LoadStore,
            strength_fold::StrengthFold,
        },
    },
    jitc_yk::arbbitint::ArbBitInt,
};
use index_type::{IndexType, typed_vec, vec::TypedVec};
use rustc_hash::FxHashMap;
use smallvec::SmallVec;
use std::{assert_matches, mem};
use vob::Vob;

////////////////////////////////////////////////////////////////////////////////
// The external-facing part of the optimiser.

pub(in crate::compile::j2) struct FullOpt {
    /// The ordered set of optimisation passes that all instructions will be fed through.
    passes: [Box<dyn PassT>; 4],
    inner: OptInternal,
}

impl FullOpt {
    pub(in crate::compile::j2) fn new() -> Self {
        let mut tys = TypedVec::new();
        let mut ty_map = FxHashMap::default();
        let tyidx_void = tys.push(Ty::Void);
        ty_map.insert(Ty::Void, tyidx_void);
        let tyidx_ptr0 = tys.push(Ty::Ptr(0));
        ty_map.insert(Ty::Ptr(0), tyidx_ptr0);
        let tyidx_int1 = tys.push(Ty::Int(1));
        ty_map.insert(Ty::Int(1), tyidx_int1);
        Self {
            passes: [
                Box::new(KnownBits::new()),
                Box::new(StrengthFold::new()),
                Box::new(LoadStore::new()),
                Box::new(CSE::new()),
            ],
            inner: OptInternal {
                insts: TypedVec::new(),
                consts_map: FxHashMap::default(),
                guard_extras: TypedVec::new(),
                tys,
                tyidx_int1,
                tyidx_ptr0,
                tyidx_void,
                ty_map,
            },
        }
    }

    #[cfg(test)]
    pub(in crate::compile::j2) fn new_testing(tys: TypedVec<TyIdx, Ty>) -> Self {
        let ty_map = FxHashMap::from_iter(
            tys.iter()
                .enumerate()
                .map(|(x, y)| (y.to_owned(), TyIdx::from_raw_index(x))),
        );
        let tyidx_ptr0 = *ty_map.get(&Ty::Ptr(0)).unwrap_or_else(|| panic!());
        let tyidx_void = *ty_map.get(&Ty::Void).unwrap_or_else(|| panic!());
        let tyidx_int1 = *ty_map.get(&Ty::Int(1)).unwrap_or_else(|| panic!());
        Self {
            passes: [
                Box::new(KnownBits::new()),
                Box::new(StrengthFold::new()),
                Box::new(LoadStore::new()),
                Box::new(CSE::new()),
            ],
            inner: OptInternal {
                insts: TypedVec::new(),
                consts_map: FxHashMap::default(),
                guard_extras: TypedVec::new(),
                tys,
                tyidx_int1,
                tyidx_ptr0,
                tyidx_void,
                ty_map,
            },
        }
    }

    /// Used by [Self::feed] and [Self::feed_void].
    fn feed_internal(
        &mut self,
        mut popt_inner: PassOptInner,
        mut inst: Inst,
    ) -> Result<Option<InstIdx>, CompilationError> {
        let mut pass = 0;
        while pass < self.passes.len() {
            let mut opt = PassOpt {
                optinternal: &mut self.inner,
                inner: &mut popt_inner,
            };

            let fed = self.passes[pass].feed(&mut opt, inst);

            if let OptOutcome::Rerun(mut new_inst) = fed {
                self.feed_pre_insts(&mut popt_inner, &mut new_inst, |opt, inst| opt.feed(inst))?;
                inst = new_inst;
                pass = 0;
                continue;
            }

            for inst in popt_inner.pre_insts.drain(..) {
                self.commit_preinst(inst);
            }

            match fed {
                OptOutcome::NotNeeded => return Ok(None),
                OptOutcome::Rerun(_) => unreachable!(),
                OptOutcome::Rewritten(new_inst) => {
                    inst = new_inst;
                    pass += 1;
                }
                OptOutcome::Equiv(iidx) => return Ok(Some(iidx)),
            }
        }

        for (equiv1, equiv2) in popt_inner.new_equivs.drain(..) {
            let (equiv1, equiv2) = match (self.inst(equiv1), self.inst(equiv2)) {
                (Inst::Const(_), Inst::Const(_)) => {
                    continue;
                }
                (_, Inst::Const(_)) => (equiv1, equiv2),
                (_, _) => (equiv2, equiv1),
            };
            self.inner.insts.get_mut(equiv1).unwrap().equiv = equiv2;
            for pass in &mut self.passes {
                pass.equiv_committed(equiv1, equiv2);
            }
        }

        if let Inst::Guard(Guard { ref mut geidx, .. }) = inst {
            assert_eq!(*geidx, GuardExtraIdx::MAX);
            *geidx = self.inner.guard_extras.push(popt_inner.gextra.unwrap());
        } else {
            assert!(popt_inner.gextra.is_none());
        }

        if let Inst::Const(x) = &inst
            && let Some(x) = self.inner.consts_map.get(&HashableConst::new(x.to_owned()))
        {
            return Ok(Some(*x));
        }

        Ok(Some(self.commit_inst(inst)))
    }

    /// Feed the current preinstructions into the pipeline.
    fn feed_pre_insts<F>(
        &mut self,
        inner: &mut PassOptInner,
        inst: &mut Inst,
        mut feed: F,
    ) -> Result<(), CompilationError>
    where
        F: FnMut(&mut Self, Inst) -> Result<InstIdx, CompilationError>,
    {
        let cur_end = self.inner.insts.len_usize();
        let mut map = TypedVec::new();
        for mut preinst in mem::take(&mut inner.pre_insts) {
            preinst.rewrite_iidxs(self, |idx| {
                if idx.to_raw_index() < cur_end {
                    idx
                } else {
                    map[InstIdx::from_raw_index(idx.to_raw_index() - cur_end)]
                }
            });
            map.push(feed(self, preinst)?);
        }
        let remap = |idx: InstIdx| {
            if idx.to_raw_index() < cur_end {
                idx
            } else {
                map[InstIdx::from_raw_index(idx.to_raw_index() - cur_end)]
            }
        };
        inst.rewrite_iidxs(
            &mut PassOpt {
                optinternal: &mut self.inner,
                inner,
            },
            remap,
        );
        for (lhs, rhs) in &mut inner.new_equivs {
            *lhs = remap(*lhs);
            *rhs = remap(*rhs);
        }
        Ok(())
    }

    fn commit_inst(&mut self, inst: Inst) -> InstIdx {
        self.commit_inst_internal(|pass, opt, iidx| pass.inst_committed(opt, iidx), inst)
    }

    fn commit_preinst(&mut self, inst: Inst) -> InstIdx {
        self.commit_inst_internal(|pass, opt, iidx| pass.preinst_committed(opt, iidx), inst)
    }

    /// Commit `inst` to this trace, calling `f` for each pass in this optimiser.
    fn commit_inst_internal<F>(&mut self, mut f: F, inst: Inst) -> InstIdx
    where
        F: FnMut(&mut dyn PassT, &CommitInstOpt, InstIdx),
    {
        if let Inst::Const(x) = &inst {
            let iidx = self.inner.insts.len();
            self.inner
                .consts_map
                .insert(HashableConst::new(x.to_owned()), iidx);
        }
        let iidx = self.inner.insts.push(InstEquiv {
            inst,
            equiv: InstIdx::MAX,
        });

        let opt = CommitInstOpt { inner: &self.inner };
        for pass in &mut self.passes {
            f(&mut **pass, &opt, iidx);
        }
        iidx
    }
}

impl ModLikeT for FullOpt {
    fn addr_to_name(&self, _addr: usize) -> Option<&str> {
        panic!("Not available in optimiser");
    }

    fn ty(&self, tyidx: TyIdx) -> &Ty {
        self.inner.ty(tyidx)
    }

    fn tyidx_int1(&self) -> TyIdx {
        self.inner.tyidx_int1
    }

    fn tyidx_ptr0(&self) -> TyIdx {
        self.inner.tyidx_ptr0
    }

    fn tyidx_void(&self) -> TyIdx {
        self.inner.tyidx_void
    }
}

impl BlockLikeT for FullOpt {
    fn inst(&self, idx: InstIdx) -> &Inst {
        &self.inner.insts[idx].inst
    }

    fn insts_len(&self) -> usize {
        self.inner.insts.len_usize()
    }

    fn gextra(&self, geidx: GuardExtraIdx) -> &GuardExtra {
        &self.inner.guard_extras[geidx]
    }

    fn gextra_mut(&mut self, geidx: GuardExtraIdx) -> &mut GuardExtra {
        &mut self.inner.guard_extras[geidx]
    }
}

impl OptT for FullOpt {
    fn build(self: Box<Self>) -> Result<(Block, TypedVec<TyIdx, Ty>), CompilationError> {
        Ok((
            Block {
                insts: self
                    .inner
                    .insts
                    .into_iter()
                    .map(|x| x.inst)
                    .collect::<TypedVec<_, _>>(),
                guard_extras: self.inner.guard_extras,
            },
            self.inner.tys,
        ))
    }

    fn build_with_peel(
        mut self: Box<Self>,
    ) -> Result<(Block, Option<Block>, TypedVec<TyIdx, Ty>), CompilationError> {
        // First of all create the entry iteration `Block`. This is useful when we're creating the
        // peel `Block` below.
        let entry = Block {
            insts: mem::take(&mut self.inner.insts)
                .into_iter()
                .map(|x| x.inst)
                .collect::<TypedVec<_, _>>(),
            guard_extras: mem::take(&mut self.inner.guard_extras),
        };
        self.inner.consts_map.clear();
        assert!(self.inner.guard_extras.is_empty());

        // Dead code analysis: we don't want to waste energy feeding things into the peel that
        // can't possibly be used.
        let mut is_used = Vob::from_elem(false, entry.insts.len_usize());
        for (iidx, inst) in entry.insts_iter(..).rev() {
            if is_used[iidx.to_raw_index()]
                || inst
                    .read_effects()
                    .interferes(Effects::none().add_volatile())
                || inst.write_effects().interferes(Effects::all())
            {
                is_used.set(iidx.to_raw_index(), true);
                for op_iidx in inst.iter_iidxs(&entry) {
                    is_used.set(op_iidx.to_raw_index(), true);
                }
            }
        }

        let mut entry_term_map = typed_vec![InstIdx::MAX; entry.insts.len_usize()];
        for entry_iidx in entry.term_vars() {
            let peel_iidx = self.inner.insts.len();
            entry_term_map[*entry_iidx] = peel_iidx;
            match entry.inst(*entry_iidx) {
                Inst::Const(x) => {
                    self.inner.insts.push(InstEquiv {
                        inst: x.clone().into(),
                        equiv: InstIdx::MAX,
                    });
                    self.inner
                        .consts_map
                        .insert(HashableConst::new(x.to_owned()), peel_iidx);
                }
                _ => {
                    let tyidx = entry.inst(*entry_iidx).tyidx(&*self);
                    self.inner.insts.push(InstEquiv {
                        inst: Arg { tyidx }.into(),
                        equiv: InstIdx::MAX,
                    });
                }
            }
        }

        // Set the optimisation passes up for peeling.
        let mut popt_inner = PassOptInner::new();
        let mut popt = PassOpt {
            optinternal: &mut self.inner,
            inner: &mut popt_inner,
        };
        for pass in &mut self.passes {
            pass.prepare_for_peel(&mut popt, &entry, &entry_term_map);
        }
        assert!(popt_inner.gextra.is_none());
        assert!(popt_inner.new_equivs.is_empty());
        for inst in popt_inner.pre_insts.drain(..) {
            self.commit_preinst(inst);
        }

        // Feed each instruction from `entry` (except the arguments!) into the peel.
        let mut peel_map: TypedVec<_, _> = entry
            .term_vars()
            .iter()
            .map(|v| entry_term_map[*v])
            .collect();
        peel_map.resize(entry.insts.len(), InstIdx::MAX);
        for iidx in (entry.term_vars().len()..entry.insts_len()).map(InstIdx::from_raw_index) {
            if !is_used[iidx.to_raw_index()] {
                continue;
            }
            let mut inst = entry.inst(iidx).clone();
            if let Inst::Guard(mut x) = inst {
                if let Inst::Const(Const {
                    kind: ConstKind::Int(y),
                    ..
                }) = self.inst(self.equiv_iidx(peel_map[x.cond]))
                {
                    let v = y.to_zero_ext_u8().unwrap();
                    if (x.expect && v == 0) || (!x.expect && v == 1) {
                        // We've found a contradiction. The peel is semi-pointless: we could
                        // generate it up to this instruction, but the risk of creating extra
                        // sidetraces doesn't seem worth it.
                        return Ok((entry, None, self.inner.tys));
                    }
                }

                let old_gextra = &entry.guard_extras[x.geidx];
                let gextra = GuardExtra {
                    kind: old_gextra.kind.clone(),
                    bid: old_gextra.bid,
                    deopt_vars: old_gextra
                        .deopt_vars
                        .iter()
                        .map(|x| peel_map[*x])
                        .collect::<Vec<_>>(),
                    deopt_frames: old_gextra.deopt_frames.clone(),
                };
                x.cond = peel_map[x.cond];
                x.geidx = GuardExtraIdx::MAX;
                self.feed_guard(x, gextra)?;
            } else if inst.tyidx(&*self) == self.inner.tyidx_void {
                inst.rewrite_iidxs(&mut *self, |x| peel_map[x]);
                self.feed_void(inst)?;
            } else {
                inst.rewrite_iidxs(&mut *self, |x| peel_map[x]);
                peel_map[iidx] = self.feed(inst)?;
            }
        }

        let peel = Block {
            insts: mem::take(&mut self.inner.insts)
                .into_iter()
                .map(|x| x.inst)
                .collect::<TypedVec<_, _>>(),
            guard_extras: mem::take(&mut self.inner.guard_extras),
        };

        Ok((entry, Some(peel), self.inner.tys))
    }

    fn feed(&mut self, inst: Inst) -> Result<InstIdx, CompilationError> {
        assert_ne!(inst.tyidx(self), self.tyidx_void());
        // Duplicated constants are common enough that it's a useful performance win to avoid
        // pushing them through the optimisation passes.
        if let Inst::Const(c) = &inst
            && let Some(&iidx) = self.inner.consts_map.get(&HashableConst::new(c.clone()))
        {
            return Ok(iidx);
        }
        self.feed_internal(PassOptInner::new(), inst)
            .map(|x| x.unwrap())
    }

    fn feed_void(&mut self, inst: Inst) -> Result<Option<InstIdx>, CompilationError> {
        assert_eq!(inst.tyidx(self), self.tyidx_void());
        assert!(!matches!(inst, Inst::Guard(_)));
        self.feed_internal(PassOptInner::new(), inst)
    }

    fn feed_arg(&mut self, inst: Inst) -> Result<InstIdx, CompilationError> {
        assert_matches!(inst, Inst::Arg(_) | Inst::Const(_));
        Ok(self.commit_inst(inst))
    }

    fn feed_guard(
        &mut self,
        inst: Guard,
        gextra: GuardExtra,
    ) -> Result<Option<InstIdx>, CompilationError> {
        assert_eq!(inst.geidx, GuardExtraIdx::MAX);
        self.feed_internal(PassOptInner::with_gextra(gextra), inst.into())
    }

    fn push_ty(&mut self, ty: Ty) -> Result<TyIdx, CompilationError> {
        self.inner.push_ty(ty)
    }
}

impl EquivIIdxT for FullOpt {
    fn equiv_iidx(&self, iidx: InstIdx) -> InstIdx {
        self.inner.equiv_iidx(iidx)
    }
}

////////////////////////////////////////////////////////////////////////////////
// The shared part of the optimiser.

struct OptInternal {
    insts: TypedVec<InstIdx, InstEquiv>,
    /// A map allowing us to deduplicate constants. Note the use of [HashableConst]: constant
    /// deduplication is "best effort" because of the difficulties imposed by floating point
    /// numbers.
    consts_map: FxHashMap<HashableConst, InstIdx>,
    guard_extras: TypedVec<GuardExtraIdx, GuardExtra>,
    tys: TypedVec<TyIdx, Ty>,
    /// The [TyIdx] for [Ty::Int(1)].
    tyidx_int1: TyIdx,
    /// The [TyIdx] for [Ty::Ptr(0)].
    tyidx_ptr0: TyIdx,
    /// The [TyIdx] for [Ty::Void].
    tyidx_void: TyIdx,
    /// A map allowing us to deduplicate types. This guarantees that a given [Ty] appears exactly
    /// once in a module.
    ty_map: FxHashMap<Ty, TyIdx>,
}

impl OptInternal {
    fn equiv_iidx(&self, iidx: InstIdx) -> InstIdx {
        let mut search = iidx;
        loop {
            let equiv = self.insts[search].equiv;
            if equiv == InstIdx::MAX {
                // FIXME: Reinstate this.
                // if search != iidx {
                //     self.insts[iidx].equiv = search;
                // }
                return search;
            }
            search = equiv;
        }
    }

    fn inst(&self, iidx: InstIdx) -> &Inst {
        &self.insts[iidx].inst
    }

    fn push_ty(&mut self, ty: Ty) -> Result<TyIdx, CompilationError> {
        if let Some(tyidx) = self.ty_map.get(&ty) {
            return Ok(*tyidx);
        }
        let tyidx = self.tys.push(ty.clone());
        self.ty_map.insert(ty, tyidx);
        Ok(tyidx)
    }

    fn ty(&self, tyidx: TyIdx) -> &Ty {
        &self.tys[tyidx]
    }
}

/// What an optimisation has managed to make of a given input [Inst].
#[derive(Debug)]
pub enum OptOutcome {
    NotNeeded,
    /// The input [Inst] has been rewritten to a new [Inst]. Rerun the optimisation pipieline,
    /// first with the current preinstructions, then with the `Inst` passed to `Rerun`.
    Rerun(Inst),
    /// The input [Inst] has been rewritten to a new [Inst].
    Rewritten(Inst),
    /// The input [Inst] is equivalent to [InstIdx].
    Equiv(InstIdx),
}

/// A wrapper around an [Inst] and our current knowledge of another instruction it is equivalent
/// to.
#[derive(Debug)]
struct InstEquiv {
    /// The [Inst] at a given [InstIdx].
    inst: Inst,
    /// As the optimiser has advanced, we might have been able to prove that `inst` is equivalent
    /// to a later instruction: if so, `equiv` will give the index of that instruction; if not, it
    /// will be set [InstIdx::MAX].
    equiv: InstIdx,
}

////////////////////////////////////////////////////////////////////////////////
// The internal-facing part of the optimiser.

/// The interface that passes must implement.
pub(super) trait PassT {
    /// Feed [inst] instruction into the optimiser.
    fn feed(&mut self, opt: &mut PassOpt, inst: Inst) -> OptOutcome;

    /// After a pass has completed, it may have generated preinsts: for each, it will be appended
    /// to the trace and this function will be called on all passes (including the pass that
    /// generated the preinst).
    fn preinst_committed(&mut self, opt: &CommitInstOpt, iidx: InstIdx);

    /// After all passes have completed, if `inst` -- which may have been rewritten many times --
    /// is still needed, it will be appended to the trace and then this function will be called on
    /// all passes.
    fn inst_committed(&mut self, ci: &CommitInstOpt, iidx: InstIdx);

    /// `equiv1` and `equiv2` have been identified as equivalent and henceforth `equiv1` will be
    /// rewritten to `equiv2`.
    fn equiv_committed(&mut self, equiv1: InstIdx, equiv2: InstIdx);

    /// Prepare for peeling on `entry`: the pass can copy information across from the first
    /// iteration to the peel. `map` contains a map from instructions in the entry block to their
    /// peeled argument.
    fn prepare_for_peel(
        &mut self,
        opt: &mut PassOpt,
        entry: &Block,
        map: &TypedVec<InstIdx, InstIdx>,
    );
}

/// The object passed to [PassT::feed] so that they can interact with the optimiser.
pub struct PassOpt<'a> {
    optinternal: &'a mut OptInternal,
    inner: &'a mut PassOptInner,
}

impl PassOpt<'_> {
    /// If `iidx` can be considered a constant, return an owned [ConstKind], or `None` otherwise.
    pub(super) fn as_constkind(&self, iidx: InstIdx) -> Option<ConstKind> {
        let inst = self.inst(iidx);
        match inst {
            Inst::Const(Const { kind, .. }) => Some(kind.to_owned()),
            Inst::ZExt(ZExt { tyidx, val })
            | Inst::SExt(SExt { tyidx, val })
            | Inst::Trunc(Trunc { tyidx, val, .. }) => {
                let Inst::Const(Const {
                    kind: ConstKind::Int(value),
                    ..
                }) = self.inst(self.equiv_iidx(*val))
                else {
                    return None;
                };
                let bitw = self.ty(*tyidx).bitw();
                Some(ConstKind::Int(match inst {
                    Inst::ZExt(_) => value.zero_extend(bitw),
                    Inst::SExt(_) => value.sign_extend(bitw),
                    Inst::Trunc(_) => value.truncate(bitw),
                    _ => unreachable!(),
                }))
            }
            _ => None,
        }
    }

    /// Push `ty`: this is safe for passes to call at any point.
    pub(super) fn push_ty(&mut self, ty: Ty) -> Result<TyIdx, CompilationError> {
        self.optinternal.push_ty(ty)
    }

    /// Add the "preinstruction" `preinst`. The [InstIdx] returned is only valid for use _after_
    /// the current pass has completed. Attempting to make use of it before then (e.g. by querying
    /// `Opt`) is undefined behaviour.
    pub(super) fn push_pre_inst(&mut self, preinst: Inst) -> InstIdx {
        if let Inst::Const(c) = &preinst {
            // Try and find a match in the overall trace.
            if let Some(x) = self
                .optinternal
                .consts_map
                .get(&HashableConst::new(c.to_owned()))
            {
                return *x;
            }
            if !self.inner.pre_insts.is_empty() {
                // Do a linear search through the preinsts for a match. This is potentially quite
                // slow, though in practise there tend to be zero pre_insts so we don't even hit
                // this branch.
                let ch = HashableConst::new(c.to_owned());
                if let Some(x) = self.inner.pre_insts.iter().position(|x| match x {
                    Inst::Const(c) => HashableConst::new(c.to_owned()) == ch,
                    _ => false,
                }) {
                    return InstIdx::from_raw_index(self.optinternal.insts.len_usize() + x);
                }
            }
        }
        let iidx = InstIdx::from_raw_index(
            self.optinternal.insts.len_usize() + self.inner.pre_insts.len(),
        );
        self.inner.pre_insts.push(preinst);
        iidx
    }

    /// When the current pass has completed, `equiv1` will be considered equivalent to `equiv2`.
    /// One of these will necessarily be picked as the "winner" in the sense that, after this pass,
    /// `equiv1` will always be rewritten to `equiv2` or vice versa. If one, but both, of the
    /// instructions is a constant, it is guaranteed to be the winner; otherwise `equiv2` will be
    /// picked as the winner. The latter is not fundamental, but is necessary to make writing tests
    /// plausible.
    ///
    /// Note: it is the caller's job to ensure that `iidx` and `equiv_to` have already been
    /// transformed for equivalence.
    pub(super) fn push_equiv(&mut self, equiv1: InstIdx, equiv2: InstIdx) {
        self.inner.new_equivs.push((equiv1, equiv2));
    }

    /// Make the instruction at `iidx` a nop. This should be used with caution and not "nop out" an
    /// instruction that other instructions rely upon: doing so leads to undefined behaviour.
    pub(super) fn set_to_nop(&mut self, iidx: InstIdx) {
        // We don't have a dedicated NOP instruction, so bung a constant in.
        self.optinternal.insts[iidx] = InstEquiv {
            inst: Inst::Const(Const {
                tyidx: self.optinternal.tyidx_int1,
                kind: ConstKind::Int(ArbBitInt::from_u64(1, 0)),
            }),
            equiv: InstIdx::MAX,
        };
    }
}

impl BlockLikeT for PassOpt<'_> {
    fn inst(&self, iidx: InstIdx) -> &Inst {
        self.optinternal.inst(iidx)
    }

    fn insts_len(&self) -> usize {
        self.optinternal.insts.len_usize()
    }

    fn gextra(&self, geidx: GuardExtraIdx) -> &GuardExtra {
        if geidx == GuardExtraIdx::MAX {
            self.inner.gextra.as_ref().unwrap()
        } else {
            &self.optinternal.guard_extras[geidx]
        }
    }

    fn gextra_mut(&mut self, geidx: GuardExtraIdx) -> &mut GuardExtra {
        if geidx == GuardExtraIdx::MAX {
            self.inner.gextra.as_mut().unwrap()
        } else {
            &mut self.optinternal.guard_extras[geidx]
        }
    }
}

impl ModLikeT for PassOpt<'_> {
    fn ty(&self, tyidx: TyIdx) -> &Ty {
        self.optinternal.ty(tyidx)
    }

    fn tyidx_int1(&self) -> TyIdx {
        self.optinternal.tyidx_int1
    }

    fn tyidx_ptr0(&self) -> TyIdx {
        self.optinternal.tyidx_ptr0
    }

    fn tyidx_void(&self) -> TyIdx {
        self.optinternal.tyidx_void
    }

    fn addr_to_name(&self, _addr: usize) -> Option<&str> {
        todo!()
    }
}

impl EquivIIdxT for PassOpt<'_> {
    fn equiv_iidx(&self, iidx: InstIdx) -> InstIdx {
        self.optinternal.equiv_iidx(iidx)
    }
}

struct PassOptInner {
    gextra: Option<GuardExtra>,
    new_equivs: SmallVec<[(InstIdx, InstIdx); 1]>,
    pre_insts: SmallVec<[Inst; 1]>,
}

impl PassOptInner {
    fn new() -> Self {
        Self {
            gextra: None,
            new_equivs: SmallVec::new(),
            pre_insts: SmallVec::new(),
        }
    }

    fn with_gextra(gextra: GuardExtra) -> Self {
        Self {
            gextra: Some(gextra),
            new_equivs: SmallVec::new(),
            pre_insts: SmallVec::new(),
        }
    }
}

/// The object passed to [PassT::inst_committed] so that they can interact with the optimiser.
pub struct CommitInstOpt<'a> {
    inner: &'a OptInternal,
}

impl BlockLikeT for CommitInstOpt<'_> {
    fn inst(&self, iidx: InstIdx) -> &Inst {
        self.inner.inst(iidx)
    }

    fn insts_len(&self) -> usize {
        self.inner.insts.len_usize()
    }

    fn gextra(&self, _geidx: GuardExtraIdx) -> &GuardExtra {
        todo!();
    }

    fn gextra_mut(&mut self, _geidx: GuardExtraIdx) -> &mut GuardExtra {
        todo!();
    }
}

impl ModLikeT for CommitInstOpt<'_> {
    fn ty(&self, tyidx: TyIdx) -> &Ty {
        self.inner.ty(tyidx)
    }

    fn tyidx_int1(&self) -> TyIdx {
        self.inner.tyidx_int1
    }

    fn tyidx_ptr0(&self) -> TyIdx {
        self.inner.tyidx_ptr0
    }

    fn tyidx_void(&self) -> TyIdx {
        self.inner.tyidx_void
    }

    fn addr_to_name(&self, _addr: usize) -> Option<&str> {
        todo!()
    }
}

impl EquivIIdxT for CommitInstOpt<'_> {
    fn equiv_iidx(&self, iidx: InstIdx) -> InstIdx {
        self.inner.equiv_iidx(iidx)
    }
}

#[cfg(test)]
pub(in crate::compile::j2) mod test {
    use super::*;
    use crate::compile::j2::{hir_parser::str_to_mod, regalloc::RegT, regalloc::test::TestReg};
    use fm::FMBuilder;
    use index_type::vec::TypedVec;
    use lazy_static::lazy_static;
    use regex::Regex;

    lazy_static! {
        static ref PTN_RE: Regex = Regex::new(r"\{\{.+?\}\}").unwrap();
        static ref PTN_RE_IGNORE: Regex = Regex::new(r"\{\{_}\}").unwrap();
        static ref TEXT_RE: Regex = Regex::new(r"[a-zA-Z0-9\._]+").unwrap();
    }

    pub(in crate::compile::j2) fn str_to_peel_mod<Reg: RegT>(mod_s: &str) -> Mod<Reg> {
        let m = str_to_mod::<Reg>(mod_s);
        let TraceEnd::Test {
            args_vlocs,
            block: Block {
                insts,
                guard_extras,
            },
        } = &m.trace_end
        else {
            panic!()
        };
        let mut fopt = Box::new(FullOpt::new());
        fopt.inner.guard_extras = guard_extras.clone();
        fopt.inner.tys = m.tys.clone();

        // We need to maintain a manual map of iidxs the user has written in their test to the
        // current state of the actual optimiser. Consider:
        //
        // ```
        // %0: i8 = arg [reg]
        // %1: i8 = 0
        // %2: i8 = add %0, %1
        // %3: blackbox %2
        // ```
        //
        // The `add` is a no-op, and won't be inserted into the optimisation's ongoing module at
        // all, so when we get to `blackbox %2` there is no `%2` to reference: we'd get an
        // out-of-bounds error! We thus need to rewrite this to `blackbox %0` _before_ feeding the
        // instruction to the optimiser.
        let mut opt_map = TypedVec::with_capacity(insts.len_usize());
        let mut insts_iter = insts.into_iter();
        for _ in 0..args_vlocs.len() {
            opt_map.push(opt_map.len());
            fopt.feed_arg(insts_iter.next().unwrap().clone()).unwrap();
        }
        for inst in insts_iter {
            let mut inst = inst.clone();
            inst.rewrite_iidxs(&mut *fopt, |x| opt_map[x]);
            if let Inst::Guard(mut x @ Guard { geidx, .. }) = inst {
                x.geidx = GuardExtraIdx::MAX;
                fopt.feed_guard(x, fopt.inner.guard_extras[geidx].clone())
                    .unwrap();
                opt_map.push(opt_map.len());
            } else if let Inst::Arg(_) = inst {
                unreachable!();
            } else if *m.ty(inst.tyidx(&m)) == Ty::Void {
                if let Some(x) = fopt.feed_void(inst).unwrap() {
                    opt_map.push(x);
                } else {
                    opt_map.push(opt_map.len());
                }
            } else {
                opt_map.push(fopt.feed(inst).unwrap());
            }
        }
        let tyidx_int1 = fopt.inner.tyidx_int1;
        let tyidx_ptr0 = fopt.inner.tyidx_ptr0;
        let tyidx_void = fopt.inner.tyidx_void;
        let (entry, peel, tys) = fopt.build_with_peel().unwrap();
        let trace_end = if let Some(peel) = peel {
            TraceEnd::TestPeel {
                args_vlocs: args_vlocs.to_owned(),
                entry,
                peel,
            }
        } else {
            TraceEnd::Test {
                args_vlocs: args_vlocs.to_owned(),
                block: entry,
            }
        };
        Mod {
            trid: m.trid,
            trace_start: TraceStart::Test,
            trace_end,
            tys,
            tyidx_int1,
            tyidx_ptr0,
            tyidx_void,
            addr_name_map: None,
            smaps: m.smaps,
        }
    }

    pub(in crate::compile::j2::opt) fn full_opt_test(mod_s: &str, ptn: &str) {
        let m = str_to_peel_mod::<TestReg>(mod_s);
        let s = m.to_string();
        let fmb = FMBuilder::new(ptn)
            .unwrap()
            .name_matcher_ignore(PTN_RE_IGNORE.clone(), TEXT_RE.clone())
            .name_matcher(PTN_RE.clone(), TEXT_RE.clone())
            .build()
            .unwrap();
        if let Err(e) = fmb.matches(&s) {
            eprintln!("{e}");
            panic!();
        }
    }

    /// Take an input module string `mod_s` and run it through user-defined passes in the function
    /// `feed_f`. After each call of `feed_f`, `inst_committed` and/or `equiv_committed` will be
    /// called as appropriate.
    pub(in crate::compile::j2) fn user_defined_opt_test<F, G, H>(
        mod_s: &str,
        feed_f: F,
        inst_committed_f: G,
        equiv_committed_f: H,
        ptn: &str,
    ) where
        for<'a> F: Fn(&'a mut PassOpt, Inst) -> OptOutcome,
        for<'a> G: Fn(&'a CommitInstOpt, InstIdx),
        for<'a> H: Fn(InstIdx, InstIdx),
    {
        let m = str_to_mod::<TestReg>(mod_s);
        let mut fopt = Box::new(FullOpt::new());
        let TraceEnd::Test {
            args_vlocs,
            block: Block {
                insts,
                guard_extras,
            },
        } = m.trace_end
        else {
            panic!()
        };
        fopt.inner.guard_extras = guard_extras;
        fopt.inner.tys = m.tys;
        for (tyidx, ty) in fopt.inner.tys.iter_enumerated() {
            fopt.inner.ty_map.insert(ty.clone(), tyidx);
        }
        // We need to maintain a manual map of iidxs the user has written in their test to the
        // current state of the actual optimiser. See the comment in [full_opt_test].
        let mut opt_map = TypedVec::with_capacity(insts.len_usize());

        fn feed_test<F, G, H>(
            fopt: &mut FullOpt,
            mut inst: Inst,
            feed_f: &F,
            inst_committed_f: &G,
            equiv_committed_f: &H,
        ) -> InstIdx
        where
            for<'a> F: Fn(&'a mut PassOpt, Inst) -> OptOutcome,
            for<'a> G: Fn(&'a CommitInstOpt, InstIdx),
            H: Fn(InstIdx, InstIdx),
        {
            loop {
                let mut popt_inner = PassOptInner::new();
                let mut opt = PassOpt {
                    optinternal: &mut fopt.inner,
                    inner: &mut popt_inner,
                };
                let mut fed = feed_f(&mut opt, inst);

                if let OptOutcome::Rerun(mut new_inst) = fed {
                    fopt.feed_pre_insts(&mut popt_inner, &mut new_inst, |opt, inst| {
                        let iidx =
                            feed_test(opt, inst, feed_f, inst_committed_f, equiv_committed_f);
                        if let Inst::Const(c) = opt.inst(iidx) {
                            opt.inner
                                .consts_map
                                .insert(HashableConst::new(c.clone()), iidx);
                        }
                        Ok(iidx)
                    })
                    .unwrap();
                    fed = OptOutcome::Rerun(new_inst);
                }

                for inst in popt_inner.pre_insts.drain(..) {
                    if let Inst::Const(c) = &inst {
                        fopt.inner
                            .consts_map
                            .insert(HashableConst::new(c.clone()), fopt.inner.insts.len());
                    }
                    let iidx = fopt.inner.insts.push(InstEquiv {
                        inst,
                        equiv: InstIdx::MAX,
                    });
                    let opt = CommitInstOpt { inner: &fopt.inner };
                    inst_committed_f(&opt, iidx);
                }

                for (equiv1, equiv2) in popt_inner.new_equivs.drain(..) {
                    let (equiv1, equiv2) = match (fopt.inst(equiv1), fopt.inst(equiv2)) {
                        (_, Inst::Const(_)) => (equiv1, equiv2),
                        (_, _) => (equiv2, equiv1),
                    };
                    fopt.inner.insts.get_mut(equiv1).unwrap().equiv = equiv2;
                    equiv_committed_f(equiv1, equiv2);
                }

                match fed {
                    OptOutcome::NotNeeded => {
                        return InstIdx::MAX;
                    }
                    OptOutcome::Rerun(new_inst) => {
                        inst = new_inst;
                    }
                    OptOutcome::Rewritten(new_inst) => {
                        inst = new_inst;
                        break;
                    }
                    OptOutcome::Equiv(iidx) => {
                        return iidx;
                    }
                }
            }

            let iidx = fopt.inner.insts.len();
            fopt.inner.insts.push(InstEquiv {
                inst,
                equiv: InstIdx::MAX,
            });
            let opt = CommitInstOpt { inner: &fopt.inner };
            inst_committed_f(&opt, iidx);
            iidx
        }

        for mut inst in insts.into_iter() {
            inst.rewrite_iidxs(&mut *fopt, |x| opt_map[x]);
            opt_map.push(feed_test(
                &mut fopt,
                inst,
                &feed_f,
                &inst_committed_f,
                &equiv_committed_f,
            ));
        }

        let tyidx_int1 = fopt.inner.tyidx_int1;
        let tyidx_ptr0 = fopt.inner.tyidx_ptr0;
        let tyidx_void = fopt.inner.tyidx_void;
        let (block, tys) = fopt.build().unwrap();
        let m = Mod {
            trid: m.trid,
            trace_start: TraceStart::Test,
            trace_end: TraceEnd::Test { args_vlocs, block },
            tys,
            tyidx_int1,
            tyidx_ptr0,
            tyidx_void,
            addr_name_map: None,
            smaps: m.smaps,
        };
        let s = m.to_string();
        let fmb = FMBuilder::new(ptn)
            .unwrap()
            .name_matcher_ignore(PTN_RE_IGNORE.clone(), TEXT_RE.clone())
            .name_matcher(PTN_RE.clone(), TEXT_RE.clone())
            .build()
            .unwrap();
        if let Err(e) = fmb.matches(&s) {
            eprintln!("{e}");
            panic!();
        }
    }

    #[test]
    fn equivalency() {
        // This test is a somewhat weak test -- but better than nothing! -- that instruction
        // equivalency works during optimisation stages. This partly tests functions in this module
        // but also relies on `strength_fold` doing the right thing.

        fn test_sf(mod_s: &str, ptn: &str) {
            user_defined_opt_test(
                mod_s,
                |opt, mut inst| {
                    inst.canonicalise(opt);
                    StrengthFold::new().feed(opt, inst)
                },
                |_, _| (),
                |_, _| (),
                ptn,
            );
        }

        test_sf(
            "
          %0: i8 = arg [reg]
          %1: i8 = 1
          %2: i8 = 4
          %3: i1 = icmp eq %0, %2
          %4: i8 = 4
          %5: i1 = icmp eq %0, %4
          guard true, %3, []
          guard true, %5, []
          blackbox %0
          blackbox %4
          term [%0]
        ",
            "
          %0: i8 = arg
          %2: i8 = 4
          %3: i1 = icmp eq %0, %2
          %4: i8 = 4
          %5: i1 = icmp eq %0, %4
          guard true, %3, []
          guard true, %5, []
          blackbox %4
          blackbox %4
          term [%4]
        ",
        );

        test_sf(
            "
          %0: i8 = arg [reg]
          %1: i8 = arg [reg]
          %2: i8 = 1
          %3: i8 = 4
          %4: i1 = icmp eq %0, %3
          %5: i1 = icmp eq %0, %1
          guard true, %4, []
          guard true, %5, []
          blackbox %0
          blackbox %1
          term [%0, %1]
        ",
            "
          %0: i8 = arg
          %1: i8 = arg
          %3: i8 = 4
          %4: i1 = icmp eq %0, %3
          %5: i1 = icmp eq %0, %1
          guard true, %4, []
          guard true, %5, []
          blackbox %3
          blackbox %3
          term [%3, %3]
        ",
        );
    }

    #[test]
    fn peeling() {
        // Simple constant propagation and strength/fold in the peel.
        full_opt_test(
            "
          %0: i8 = arg [reg]
          %1: i8 = 4
          %2: i1 = icmp eq %0, %1
          guard true, %2, []
          term [%0]
        ",
            "
          %0: i8 = arg
          %1: i8 = 4
          %2: i1 = icmp eq %0, %1
          guard true, %2, []
          term [%1]
          ; peel
          %0: i8 = 4
          term [%0]
        ",
        );

        // Simple load/store optimisation across the peel.
        full_opt_test(
            "
          %0: ptr = arg [reg]
          %1: i8 = arg [reg]
          %2: i8 = load %0
          %3: i8 = 4
          %4: i1 = icmp eq %2, %3
          guard true, %4, []
          term [%0, %2]
        ",
            "
          %0: ptr = arg
          %1: i8 = arg
          %2: i8 = load %0
          %3: i8 = 4
          %4: i1 = icmp eq %2, %3
          guard true, %4, []
          term [%0, %3]
          ; peel
          %0: ptr = arg
          %1: i8 = 4
          term [%0, %1]
        ",
        );

        // Guard contradiction prevents a peel being created.
        full_opt_test(
            "
          %0: i8 = arg [reg]
          %1: i8 = 0
          %2: i1 = icmp eq %0, %1
          guard true, %2, []
          %4: i8 = 1
          term [%4]
        ",
            "
          %0: i8 = arg
          %1: i8 = 0
          %2: i1 = icmp eq %0, %1
          guard true, %2, []
          %{{5}}: i8 = 1
          term [%{{5}}]
        ",
        );

        // Peeling mustn't muddle arguments across the peel.
        full_opt_test(
            "
          %0: ptr = arg [reg]
          %1: ptr = arg [reg]
          term [%1, %0]
            ",
            "
          %0: ptr = arg
          %1: ptr = arg
          term [%1, %0]
          ; peel
          %0: ptr = arg
          %1: ptr = arg
          term [%1, %0]
        ",
        );

        full_opt_test(
            "
          %0: ptr = arg [reg]
          %1: i8 = load %0
          blackbox %1
          %3: i8 = 42
          store %3, %0
          %5: ptr = ptradd %0, 1
          term [%5]
            ",
            "
          %0: ptr = arg
          %1: i8 = load %0
          blackbox %1
          %3: i8 = 42
          store %3, %0
          %5: ptr = ptradd %0, 1
          term [%5]
          ; peel
          %0: ptr = arg
          %1: i8 = load %0
          blackbox %1
          %3: i8 = 42
          store %3, %0
          %5: ptr = ptradd %0, 1
          term [%5]
        ",
        );
    }

    #[test]
    fn rerun_optimises_pre_insts() {
        use crate::compile::jitc_yk::arbbitint::ArbBitInt;

        user_defined_opt_test(
            "
              %0: i64 = arg [reg]
              %1: i64 = 2
              %2: i64 = mul %0, %1
              blackbox %2
            ",
            |opt, inst| {
                if let Inst::Mul(Mul { tyidx, lhs, .. }) = inst {
                    let zero = opt.push_pre_inst(Inst::Const(Const {
                        tyidx,
                        kind: ConstKind::Int(ArbBitInt::from_u64(64, 0)),
                    }));
                    let identity = opt.push_pre_inst(Inst::Add(Add {
                        tyidx,
                        lhs,
                        rhs: zero,
                        nuw: false,
                        nsw: false,
                    }));
                    let doubled = opt.push_pre_inst(Inst::Add(Add {
                        tyidx,
                        lhs: identity,
                        rhs: lhs,
                        nuw: false,
                        nsw: false,
                    }));
                    return OptOutcome::Rerun(Inst::Add(Add {
                        tyidx,
                        lhs: doubled,
                        rhs: zero,
                        nuw: false,
                        nsw: false,
                    }));
                }
                StrengthFold::new().feed(opt, inst)
            },
            |_, _| (),
            |_, _| (),
            "
              %0: i64 = arg
              %1: i64 = 2
              %2: i64 = 0
              %3: i64 = add %0, %0
              blackbox %3
            ",
        );
    }

    #[test]
    fn casts_become_consts() {
        // Check that casts are recognised as constants when they reference a value which, after
        // the cast, becomes constant.
        full_opt_test(
            "
          %0: i16 = arg [reg]
          %1: i8 = trunc %0
          %2: i32 = sext %0
          %3: i32 = zext %0
          %4: i16 = 65535
          %5: i1 = icmp eq %0, %4
          guard true, %5, []
          %7: i8 = 1
          %8: i8 = add %1, %7
          blackbox %8
          %10: i32 = 2
          %11: i32 = add %2, %10
          blackbox %11
          %13: i32 = add %3, %10
          blackbox %13
          term [%0]
        ",
            "
          %0: i16 = arg
          %4: i16 = 65535
          %5: i1 = icmp eq %0, %4
          guard true, %5, []
          %10: i8 = 0
          blackbox %10
          %13: i32 = 1
          blackbox %13
          %15: i32 = 65537
          blackbox %15
          term [%4]
          ; peel
          %0: i16 = 65535
          %2: i8 = 0
          blackbox %2
          %4: i32 = 1
          blackbox %4
          %6: i32 = 65537
          blackbox %6
          term [%0]
        ",
        );
    }
}
