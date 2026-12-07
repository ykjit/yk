//! JIT compiler interfaces.
//!
//! This module contains the various traits and structs that different compilers in yk need to
//! implement.
//!
//!
//! ## Trace kinds
//!
//! Traces come in different flavours, which we represent as a pair ([TraceStart], [TraceEnd]).
//! This allows us to subsume the traditional notion of a "loop trace" and so on. 5 of the 6
//! possibilities are valid ([TraceStart]s in rows, [TraceEnd]s in columns):
//!
//! |              | Coupler | Loop | Return |
//! |--------------|---------|------|--------|
//! | ControlPoint | ✓       | ✓    | ✓      |
//! | Guard        | ✓       | ✗    | ✓      |
//!
//! Note: this doesn't mean that a guard trace can't end up back at the start of the loop the guard
//! was in. It does mean that we don't need to treat this as a special option: it is a guard
//! coupler that happens to end up back at the same trace.
//!
//! Depending on the kind of trace (loop etc.), the [TraceEnd] will contain one or more [Block]s
//! (where a block is a sequence of instructions). Blocks can (or, more accurately, "will")
//! represent two subtly different things: "body" blocks (including peeled blocks) represent the
//! core of a trace; "guard" blocks represent side-exits (note: we currently don't do this!). Only
//! body blocks can contain guards and thus reference guard blocks.

use crate::{
    compile::jitc_yk::aot_ir::Statepoint,
    location::HotLocation,
    mt::{CodeId, MT, TraceId},
    trace::AOTTraceIterator,
};
use libc::c_void;
use parking_lot::{Mutex, MutexGuard};
use std::{
    error::Error,
    fmt,
    iter::Peekable,
    sync::{Arc, Weak},
};
use thiserror::Error;

pub(crate) mod guard;
pub(crate) use guard::{Guard, GuardId};
pub mod j2;
pub mod jitc_yk;

/// A failure to compile a trace.
#[derive(Error, Debug)]
pub(crate) enum CompilationError {
    #[error("General error: {0}")]
    /// Compilation failed for reasons that might be of interest to a programmer augmenting an
    /// interpreter with yk but not to the end user running a program on the interpreter.
    General(String),
    #[error("Internal error: {0}")]
    /// Something went wrong when compiling that is probably the result of a bug in yk.
    #[allow(unused)]
    InternalError(String),
    #[error("Internal error: {0}")]
    /// A limit was exceeded (e.g. a pointer add that went beyond a struct). We try and check for
    /// as many of these as possible at compile time, but some can only be detected at JIT time.
    /// Most, perhaps all, of these suggest bugs in the interpreter.
    LimitExceeded(String),
    #[error("Internal error: {0:}")]
    /// Compilation failed because an external resource was exhausted: the end user running the
    /// interpreter probably wants to be informed of this.
    #[allow(unused)]
    ResourceExhausted(Box<dyn Error>),
}

/// The trait that every JIT compiler backend must implement.
pub(crate) trait Compiler: Send + Sync {
    /// Compile the [Trace] `trace`.
    fn compile(
        self: Arc<Self>,
        mt: Arc<MT>,
        trace: &mut Trace,
    ) -> Result<Arc<dyn CompiledTrace>, CompilationError>;
}

pub(crate) fn default_compiler() -> Result<Arc<dyn Compiler>, Box<dyn Error>> {
    return Ok(j2::J2::new()?);

    #[allow(unreachable_code)]
    {
        Err("No JIT compiler supported on this platform/configuration".into())
    }
}

/// A recorded (but not yet compiled) trace.
pub(crate) struct Trace {
    pub(crate) trace_start: TraceStart,
    pub(crate) trace_end: TraceEnd,
    /// The [TraceId] this trace should have when compiled.
    pub(crate) ctrid: TraceId,
    pub(crate) ta_iter: Peekable<Box<dyn AOTTraceIterator>>,
    pub(crate) promotions: Box<[u8]>,
    pub(crate) debug_strs: Vec<String>,
}

/// How a recorded trace started.
#[derive(Clone)]
pub(crate) enum TraceStart {
    /// This trace started at a control point.
    ControlPoint { hl: Arc<Mutex<HotLocation>> },
    /// This trace started at guard [TraceStart::Guard::gid] in [TraceStart::Guard::parent_ctr].
    Guard {
        hl: Arc<Mutex<HotLocation>>,
        parent_ctr: Arc<dyn CompiledTrace>,
        gid: GuardId,
    },
}

/// How a recorded trace ended.
#[derive(Clone)]
pub(crate) enum TraceEnd {
    /// A [TraceStart::ControlPoint] trace looped. Note: by definition a [TraceStart::Guard] can
    /// not end in [TraceEnd::Loop].
    Loop,
    /// A trace ended at another (possibly compiled, possibly tracing, possibly compiling) trace
    /// that has/will have the tid [TraceId].
    Coupler(TraceId),
    /// This trace ended early when a `return` statement in the function containing the control
    /// point function was encountered.
    Return,
}

pub(crate) trait CompiledTrace: fmt::Debug + Send + Sync {
    /// Return this trace's [TraceId].
    fn ctrid(&self) -> TraceId;

    /// Upcast this [CompiledTrace] to `Any`. This method is a hack that's only needed since trait
    /// upcasting in Rust is incomplete.
    fn as_any(self: Arc<Self>) -> Arc<dyn std::any::Any + Send + Sync + 'static>;

    /// Return a reference to the guard `id`.
    fn guard(&self, gid: GuardId) -> &Guard;

    fn patch_guard(&self, gid: GuardId, target: *const std::ffi::c_void);

    /// The pointer to this trace's executable code.
    fn entry(&self) -> *const c_void;

    /// Return a weak reference to the [HotLocation] that started the top-level trace. Note that a
    /// given `CompiledTrace` may be a side (i.e. a "sub") trace of that top-level trace: the same
    /// [HotLocation] is passed down to each of the child `CompiledTrace`s.
    fn hl(&self) -> &Weak<Mutex<HotLocation>>;

    /// Return a slice containing the native executable code.
    fn code(&self) -> &[u8];

    /// Guest-code generations referenced by this trace.
    fn code_ids(&self) -> &[CodeId];

    /// The trace `tid` starting at `gid` will be retired immediately after this call and the guard
    /// should be set to deoptimise.
    fn set_guard_to_deopt(&self, gid: GuardId, tid: TraceId);

    /// If this trace ends in a jump to another trace, return that trace's [TraceId].
    fn coupler_target(&self) -> Option<TraceId>;

    /// Return a unique name for the trace that can be used for (e.g.) a symbol name.
    fn name(&self) -> String;

    /// Return true if this trace is executing somewhere.
    ///
    /// # Safety
    ///
    /// `lk` must be the lock for this compiled trace's [HotLocation]. Failure to provide this
    /// lock leads to undefined behaviour.
    #[allow(unused)]
    fn is_executing<'a>(&'a self, lk: &'a MutexGuard<'a, HotLocation>) -> bool;

    /// Increment the live number of executions of this compiled trace.
    ///
    /// # Safety
    ///
    /// `lk` must be the lock for this compiled trace's [HotLocation]. Failure to provide this
    /// lock leads to undefined behaviour.
    fn inc_executing<'a>(&'a self, lk: &'a MutexGuard<'a, HotLocation>);

    /// Decrement the number of live executions of this compiled trace.
    fn dec_executing(&self);
}

#[cfg(test)]
pub(crate) use compiled_trace_testing::*;

#[cfg(test)]
mod compiled_trace_testing {
    use super::*;

    /// A [CompiledTrace] implementation suitable only for testing: when any of its methods are
    /// called it will `panic`.
    #[derive(Debug)]
    pub(crate) struct CompiledTraceTestingMinimal;

    impl CompiledTraceTestingMinimal {
        pub(crate) fn new() -> Self {
            Self
        }
    }

    impl CompiledTrace for CompiledTraceTestingMinimal {
        fn ctrid(&self) -> TraceId {
            TraceId::testing()
        }

        fn as_any(self: Arc<Self>) -> Arc<dyn std::any::Any + Send + Sync + 'static> {
            panic!();
        }

        fn guard(&self, _gid: GuardId) -> &Guard {
            panic!();
        }

        fn patch_guard(&self, _gid: GuardId, _target: *const std::ffi::c_void) {
            panic!();
        }

        fn entry(&self) -> *const c_void {
            panic!();
        }

        fn hl(&self) -> &Weak<Mutex<HotLocation>> {
            panic!();
        }

        fn code(&self) -> &[u8] {
            panic!()
        }

        fn name(&self) -> String {
            panic!();
        }

        fn code_ids(&self) -> &[CodeId] {
            todo!()
        }

        fn coupler_target(&self) -> Option<TraceId> {
            todo!();
        }

        fn set_guard_to_deopt(&self, _gid: GuardId, _tid: TraceId) {
            panic!()
        }

        fn is_executing<'a>(&'a self, _lk: &'a MutexGuard<'a, HotLocation>) -> bool {
            todo!();
        }

        fn inc_executing<'a>(&'a self, _lk: &'a MutexGuard<'a, HotLocation>) {}

        fn dec_executing(&self) {
            todo!();
        }
    }

    /// A [CompiledTrace] implementation suitable only for testing basic transitions. The `hl` method will return a
    /// [HotLocation] but all other methods will `panic` if called.
    #[derive(Debug)]
    pub(crate) struct CompiledTraceTestingBasicTransitions {
        guard: Guard,
        hl: Weak<Mutex<HotLocation>>,
    }

    impl CompiledTraceTestingBasicTransitions {
        pub(crate) fn new(hl: Weak<Mutex<HotLocation>>) -> Self {
            Self {
                guard: Guard::new(),
                hl,
            }
        }
    }

    impl CompiledTrace for CompiledTraceTestingBasicTransitions {
        fn ctrid(&self) -> TraceId {
            TraceId::testing()
        }

        fn as_any(self: Arc<Self>) -> Arc<dyn std::any::Any + Send + Sync + 'static> {
            panic!();
        }

        fn guard(&self, gid: GuardId) -> &Guard {
            assert_eq!(usize::from(gid), 0);
            &self.guard
        }

        fn patch_guard(&self, _gid: GuardId, _target: *const std::ffi::c_void) {
            panic!();
        }

        fn entry(&self) -> *const c_void {
            panic!();
        }

        fn hl(&self) -> &Weak<Mutex<HotLocation>> {
            &self.hl
        }

        fn code(&self) -> &[u8] {
            panic!()
        }

        fn name(&self) -> String {
            panic!();
        }

        fn code_ids(&self) -> &[CodeId] {
            todo!()
        }

        fn coupler_target(&self) -> Option<TraceId> {
            todo!();
        }

        fn set_guard_to_deopt(&self, _gid: GuardId, _tid: TraceId) {
            panic!()
        }

        fn is_executing<'a>(&'a self, _lk: &'a MutexGuard<'a, HotLocation>) -> bool {
            todo!();
        }

        fn inc_executing<'a>(&'a self, _lk: &'a MutexGuard<'a, HotLocation>) {}

        fn dec_executing(&self) {
            todo!();
        }
    }
}
