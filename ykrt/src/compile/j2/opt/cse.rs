//! Common subexpression elimination.
//!
//! CSE is simple but if implemented naively it has O(n^2) costs. To reduce the cost, we make use
//! of the fact that most instructions' values are used by few other instructions. Consider this:
//!
//! ```text
//! %5: i8 = add %3, %4
//! %6: i1 = icmp eq %2, %3
//! guard true, %6, [...]
//! %8: i8 = add %2, %4
//! ```
//!
//! We would, as each instruction is committed, build up a map of `definition: {used_by}` (where
//! `@x` means "after x is committed"):
//!
//! ```text
//! @5: {%3: {%5}, %4: {%5}}
//! @6: {%2: {%6}, %3: {%5, %6}, %4: {%5}}
//! @7: {%2: {%5, %6}, %4: {%5}}
//! ```
//!
//! Notice that the guard caused `%2` and `%3` to be merged.
//!
//! When we come to process `%8` we then look at the used_by sets of each of its operands, select
//! the shortest (`%4: {%5}`), and then call `InstT::cse_eq` on each member. [Conceptually this is
//! equivalent to calculating the intersection of `%2` and `%4`. Since the sets involved are
//! generally small, we can get away without this calculation.]
//!
//! The minor fly in the ointment for this approach is that some instructions (specifically
//! `FrameAddress` and `ThreadLocal`) have no users so we can't use the approach above. Instead, we
//! just have to remember each of their locations and do a linear scan.

use crate::compile::j2::{
    effects::Effects,
    hir::{Block, Inst, InstIdx, InstT},
    opt::{
        BlockLikeT, EquivIIdxT,
        fullopt::{CommitInstOpt, OptOutcome, PassOpt, PassT},
    },
};
use index_type::{IndexType, vec::TypedVec};
use smallvec::SmallVec;
use std::mem;

/// Common subexpression elimination.
pub(super) struct CSE {
    /// A map from an instruction to the users of that instruction's value. The [SmallVec]
    /// represents a set, though we do not promise to store it a canonical form: users need to
    /// consider the merits of deduplication carefully. Note: we only record instructions for which
    /// [InstT::is_cse_candidate] returned true.
    users_map: TypedVec<InstIdx, SmallVec<[InstIdx; 2]>>,
    /// A linear list of instructions which have no operands (e.g. `FrameAddress`). Note: we only
    /// record instructions for which [InstT::is_cse_candidate] returned true.
    no_ops: Vec<InstIdx>,
}

impl CSE {
    pub(super) fn new() -> Self {
        Self {
            users_map: TypedVec::new(),
            no_ops: Vec::new(),
        }
    }
}

impl PassT for CSE {
    fn feed(&mut self, opt: &mut PassOpt, inst: Inst) -> OptOutcome {
        if !inst.is_cse_candidate() {
            return OptOutcome::Rewritten(inst);
        }

        assert!(!inst.read_write_effects().interferes(Effects::all()));

        let cnds = inst
            .iter_iidxs(opt)
            .map(|x| self.users_map[x].as_slice())
            .min_by_key(|users| users.len())
            .unwrap_or(&self.no_ops);
        for &cnd in cnds.iter().rev() {
            if opt.inst(cnd).cse_eq(opt, &inst) {
                return OptOutcome::Equiv(opt.equiv_iidx(cnd));
            }
        }
        OptOutcome::Rewritten(inst)
    }

    fn preinst_committed(&mut self, opt: &CommitInstOpt, iidx: InstIdx) {
        self.inst_committed(opt, iidx);
    }

    fn inst_committed(&mut self, opt: &CommitInstOpt, iidx: InstIdx) {
        self.users_map.push(SmallVec::new());
        let inst = opt.inst(iidx);
        if !inst.is_cse_candidate() {
            return;
        }
        // Rather than hardcode which instruction kinds have no operands, we can do this
        // dynamically. Note: this doesn't match undesirable things like `call f()` because that's
        // been weeded out by the `!inst.is_cse_candidate()` above.
        let mut ops = inst.iter_iidxs(opt).peekable();
        if ops.peek().is_some() {
            for op in ops {
                let users = &mut self.users_map[opt.equiv_iidx(op)];
                // Perform crude, but very effective, deduplication (it misses perhaps 1 in 10,000
                // candidates) without suffering from the quadratic runtime of `if
                // users.contains(...)`.
                if users.last() != Some(&iidx) {
                    users.push(iidx);
                }
            }
        } else {
            self.no_ops.push(iidx);
        }
    }

    fn equiv_committed(&mut self, old: InstIdx, new: InstIdx) {
        if !self.users_map[old].is_empty() {
            let mut old_users = mem::take(&mut self.users_map[old]);
            let new_users = &mut self.users_map[new];
            if old_users.len() > new_users.len() {
                mem::swap(&mut old_users, new_users);
            }
            // Spot obvious common suffixes between the two sets. This does miss some potential
            // duplicates, but it is fast.
            let common = new_users
                .iter()
                .rev()
                .zip(old_users.iter().rev())
                .take_while(|(x, y)| x == y)
                .count();
            new_users.truncate(new_users.len() - common);
            new_users.extend(old_users);
        }
    }

    fn prepare_for_peel(
        &mut self,
        opt: &mut PassOpt,
        _entry: &Block,
        _map: &TypedVec<InstIdx, InstIdx>,
    ) {
        self.users_map.clear();
        self.users_map
            .resize(InstIdx::from_raw_index(opt.insts_len()), SmallVec::new());
        self.no_ops.clear();
    }
}

#[cfg(test)]
mod test {
    use super::*;
    use crate::compile::j2::opt::{
        fullopt::test::user_defined_opt_test, strength_fold::StrengthFold,
    };
    use std::{cell::RefCell, rc::Rc};

    fn test_cse(mod_s: &str, ptn: &str) {
        let cse = Rc::new(RefCell::new(CSE::new()));
        let strength_fold = Rc::new(RefCell::new(StrengthFold::new()));
        user_defined_opt_test(
            mod_s,
            |opt, mut inst| {
                if let Inst::Guard(_) = inst {
                    strength_fold.borrow_mut().feed(opt, inst)
                } else {
                    inst.canonicalise(opt);
                    cse.borrow_mut().feed(opt, inst)
                }
            },
            |opt, iidx| cse.borrow_mut().inst_committed(opt, iidx),
            |equiv1, equiv2| cse.borrow_mut().equiv_committed(equiv1, equiv2),
            ptn,
        );
    }

    #[test]
    fn cse() {
        test_cse(
            "
          %0: i8 = arg [reg]
          %1: i8 = arg [reg]
          %2: i8 = add %0, %1
          %3: i8 = add %0, %1
          blackbox %2
          blackbox %3
        ",
            "
          %0: i8 = arg
          %1: i8 = arg
          %2: i8 = add %0, %1
          blackbox %2
          blackbox %2
        ",
        );

        // Test that CSE isn't impacted by intermediate instructions.
        test_cse(
            "
          extern abort()

          %0: i8 = arg [reg]
          %1: i8 = arg [reg]
          %2: i8 = add %0, %1
          %3: ptr = @abort
          call abort %3()
          %5: i8 = add %0, %1
          blackbox %2
          blackbox %5
        ",
            "
          %0: i8 = arg
          %1: i8 = arg
          %2: i8 = add %0, %1
          %3: ptr = ...
          call %3()
          blackbox %2
          blackbox %2
        ",
        );

        test_cse(
            "
          %0: i8 = arg [reg]
          %1: i8 = arg [reg]
          %2: i8 = urem %0, %1
          %3: i8 = urem %0, %1
          blackbox %2
          blackbox %3
        ",
            "
          %0: i8 = arg
          %1: i8 = arg
          %2: i8 = urem %0, %1
          blackbox %2
          blackbox %2
        ",
        );
    }

    #[test]
    fn cse_equiv() {
        // Test that deep instruction equivalence works
        test_cse(
            "
          %0: i8 = arg [reg]
          %1: i8 = arg [reg]
          %2: i1 = icmp eq %0, %1
          guard true, %2, []
          %4: i8 = add %0, %0
          %5: i8 = add %1, %1
          blackbox %4
          blackbox %5
          term [%0, %1]
        ",
            "
          %0: i8 = arg
          %1: i8 = arg
          %2: i1 = icmp eq %0, %1
          guard true, %2, []
          %5: i8 = add %0, %0
          blackbox %5
          blackbox %5
          term [%0, %0]
          ...
        ",
        );

        test_cse(
            "
          %0: i8 = arg [reg]
          %1: i8 = arg [reg]
          %2: i8 = add %1, %1
          %3: i1 = icmp eq %0, %1
          guard true, %3, []
          %5: i8 = add %0, %0
          blackbox %2
          blackbox %5
          term [%0, %1]
        ",
            "
          %0: i8 = arg
          %1: i8 = arg
          %2: i8 = add %1, %1
          %3: i1 = icmp eq %0, %1
          guard true, %3, []
          blackbox %2
          blackbox %2
          term [%0, %0]
          ...
        ",
        );

        // Test that guards establishing facts after an instruction still identify CSE.
        test_cse(
            "
          %0: i8 = arg [reg]
          %1: i8 = arg [reg]
          %2: i8 = add %0, %1
          %3: i8 = 7
          %4: i1 = icmp eq %1, %3
          guard true, %4, []
          %6: i8 = add %0, %3
          blackbox %6
        ",
            "
          %0: i8 = arg
          %1: i8 = arg
          %2: i8 = add %0, %1
          %3: i8 = 7
          %4: i1 = icmp eq %1, %3
          %5: i1 = 1
          guard true, %4, []
          blackbox %2
        ",
        );

        // Test that CSE isn't blinded by instruction equivalence: it needs to check against the
        // first `and` rather than the (equivalent) `4` in order to identify the second `and` as
        // CSEable.
        test_cse(
            "
          %0: i8 = arg [reg]
          %1: i8 = arg [reg]
          %2: i8 = and %0, %1
          %3: i8 = 4
          %4: i1 = icmp eq %2, %3
          guard true, %4, []
          %6: i8 = and %0, %1
          blackbox %6
        ",
            "
          %0: i8 = arg
          %1: i8 = arg
          %2: i8 = and %0, %1
          %3: i8 = 4
          %4: i1 = icmp eq %2, %3
          %5: i1 = 1
          guard true, %4, []
          blackbox %3
        ",
        );

        test_cse(
            "
          %0: i8 = arg [reg]
          %1: i8 = arg [reg]
          %2: i8 = arg [reg]
          %3: i8 = arg [reg]
          %4: i8 = and %0, %1
          %5: i8 = add %0, %2
          %6: i1 = icmp eq %5, %0
          guard true, %6, []
          %8: i8 = and %2, %3
          %9: i1 = icmp eq %4, %8
          guard true, %9, []
          %11: i8 = and %5, %1
          blackbox %11
        ",
            "
          %0: i8 = arg
          %1: i8 = arg
          %2: i8 = arg
          %3: i8 = arg
          %4: i8 = and %0, %1
          %5: i8 = add %0, %2
          %6: i1 = icmp eq %5, %0
          %7: i1 = 1
          guard true, %6, []
          %9: i8 = and %2, %3
          %10: i1 = icmp eq %4, %9
          guard true, %10, []
          blackbox %4
        ",
        );

        // Check when equivalence changes instruction class (`and` to `load` here).
        test_cse(
            "
          %0: ptr = arg [reg]
          %1: i8 = arg [reg]
          %2: i8 = load %0
          %3: i8 = load %0
          %4: i8 = and %1, %3
          %5: i1 = icmp eq %2, %4
          guard true, %5, []
          %7: i8 = and %3, %3
          blackbox %7
        ",
            "
          %0: ptr = arg
          %1: i8 = arg
          %2: i8 = load %0
          %3: i8 = load %0
          %4: i8 = and %1, %3
          %5: i1 = icmp eq %2, %4
          %6: i1 = 1
          guard true, %5, []
          %8: i8 = and %3, %3
          blackbox %8
        ",
        );
    }

    #[test]
    fn cse_never_equiv() {
        // For each instruction kind that CSE should never be able to remove, a test should be
        // added here.

        // arg
        test_cse(
            "
          %0: i8 = arg [reg]
          %1: i8 = arg [reg]
        ",
            "
          %0: i8 = arg
          %1: i8 = arg
        ",
        );

        // blackbox
        test_cse(
            "
          %0: i8 = arg [reg]
          blackbox %0
          blackbox %0
        ",
            "
          %0: i8 = arg
          blackbox %0
          blackbox %0
        ",
        );

        // call
        test_cse(
            "
          extern f() memory(none)

          %0: ptr = arg [reg]
          call f %0()
          call f %0()
        ",
            "
          %0: ptr = arg
          call %0()
          call %0()
        ",
        );

        // guard
        test_cse(
            "
          %0: i1 = arg [reg]
          guard true, %0, []
          guard true, %0, []
          term [%0]
        ",
            "
          %0: i1 = arg
          %1: i1 = 1
          guard true, %0, []
          term [%1]
          ...
        ",
        );

        // load
        test_cse(
            "
          %0: ptr = arg [reg]
          %1: i8 = load %0
          %2: i8 = load %0
        ",
            "
          %0: ptr = arg
          %1: i8 = load %0
          %2: i8 = load %0
        ",
        );

        // memcpy
        test_cse(
            "
          %0: ptr = arg [reg]
          %1: ptr = arg [reg]
          %2: i64 = arg [reg]
          memcpy %0, %1, %2, true
          memcpy %0, %1, %2, true
        ",
            "
          %0: ptr = arg
          %1: ptr = arg
          %2: i64 = arg
          memcpy %0, %1, %2, true
          memcpy %0, %1, %2, true
        ",
        );

        // memset
        test_cse(
            "
          %0: ptr = arg [reg]
          %1: i8 = arg [reg]
          %2: i32 = arg [reg]
          memset %0, %1, %2, true
          memset %0, %1, %2, true
        ",
            "
          %0: ptr = arg
          %1: i8 = arg
          %2: i32 = arg
          memset %0, %1, %2, true
          memset %0, %1, %2, true
        ",
        );

        // store
        test_cse(
            "
          %0: ptr = arg [reg]
          %1: i8 = arg [reg]
          store %1, %0
          store %1, %0
        ",
            "
          %0: ptr = arg
          %1: i8 = arg
          store %1, %0
          store %1, %0
        ",
        );
    }
}
