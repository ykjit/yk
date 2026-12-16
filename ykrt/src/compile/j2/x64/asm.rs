//! The X64 assembler. Currently uses [iced_x86] to assemble X64 operations.
//!
//! This module is not quite an MVP, but its design is fairly simplistic. For example: there is
//! surely a more efficient way of laying out the code than using pairs and vecs of vecs;
//! `near_callable` is something of a hack right now; and so on.
//!
//!
//! ## Terminology and indexing
//!
//! To avoid readers confusing HIR instructions with x64 instructions and, in particular, the
//! different indexing system this module uses, we call iced64 instructions "operations" within
//! this module. Operations are indexed by pairs `([BlockIdx], [OpIdx])`.
//!
//!
//! ## Layout of the eventual code
//!
//! Because the first part of a trace we assemble is the trace body, and only then the guard
//! bodies, the natural assembly layout would become `<guard bodies>, <main body>`. This would then
//! confuse a typical branch predictor when executing the main body, which is likely to default to
//! "backward jumps are probably loops and are probably taken". We thus want to lay the eventual
//! machine code out as `<main body>, <guard bodies>`. We therefore store each block individually,
//! and then do the final machine code layout in reverse block order. This is invisible to
//! everything outside this module.

use crate::compile::{
    CompilationError,
    j2::codebuf::{CodeBufInProgress, ExeCodeBuf},
};
use iced_x86::{Encoder, Formatter, Instruction as Op, NasmFormatter};
use index_type::{IndexType, typed_vec, vec::TypedVec};
use std::{arch::x86_64::__cpuid, slice};
use yep_cache_line_size::{CacheLevel, CacheType, get_cache_line_size};

pub(super) struct Asm {
    buf: CodeBufInProgress,
    /// The offset from the end of [Self::buf] we are currently at. This starts at
    /// [Self::buf.len] and counts down to zero.
    buf_end_off: u32,
    /// A scratch Icedx86 encoding buffer used solely by [Self::push_inst] to avoid
    /// reallocations.
    enc: Encoder,
    /// A scratch Icedx86 formatter used solely by [Self::push_inst]. Set to `None` if logging is
    /// not enabled.
    fmtr: Option<NasmFormatter>,
    /// Labels. New labels start with a value of `None`; when they are assigned to an instruction,
    /// this will become `Some(...)`.
    labels: TypedVec<LabelIdx, Option<u32>>,
    /// Operations (CALLs, JMPs), which need relocating. These are not stored in any particular
    /// order.
    relocs: Vec<(u32, u8, RelocKind)>,
    /// If `Some(...)`, log instructions.
    log: Option<Vec<String>>,
}

impl Asm {
    pub(super) fn new(buf: CodeBufInProgress, log: bool) -> Self {
        let buf_used = u32::try_from(buf.len()).unwrap();
        let fmtr = if log {
            let mut fmtr = iced_x86::NasmFormatter::new();
            fmtr.options_mut().set_branch_leading_zeros(false);
            fmtr.options_mut().set_hex_prefix("0x");
            fmtr.options_mut().set_hex_suffix("");
            fmtr.options_mut().set_rip_relative_addresses(true);
            fmtr.options_mut().set_show_branch_size(false);
            fmtr.options_mut().set_space_after_operand_separator(true);
            fmtr.options_mut().set_use_pseudo_ops(false);
            Some(fmtr)
        } else {
            None
        };
        Asm {
            buf,
            buf_end_off: buf_used,
            enc: Encoder::new(64),
            fmtr,
            labels: typed_vec![],
            relocs: Vec::new(),
            log: if log { Some(Vec::new()) } else { None },
        }
    }

    pub(super) fn block_completed(&mut self) {}

    /// Align the entire buffer to an appropriate value.
    ///
    /// WARNING: This is not yet a very general function, and is really only intended to align
    /// the peeled portion of loops.
    pub(super) fn align_buffer(&mut self) {
        // Exactly what the right alignment requirements are boils down to some combination of CPU
        // vendor, the specific CPU generation, and the phase of the moon. After some
        // experimentation on the CPUs I have available to me the easiest summary is: for tight
        // loops on AMD align to the end of a cache line (which we do naturally); for tight loops
        // on Intel align to the start of a cache line. How far this generalises to other CPUs is
        // difficult to know, but this is all I have to go on.
        if cpu_vendor() == "GenuineIntel" {
            let old_start = self.buf_end_off;
            // Since we started writing from the end of a cache-line-aligned block, `% 64` is
            // enough to shift things down to the start of the current cache line.
            let shift = old_start % 64;
            let new_start = old_start - shift;
            if shift != 0 {
                let len = self.buf.len() - usize::try_from(self.buf_end_off).unwrap();
                unsafe {
                    let src = self
                        .buf
                        .as_ptr()
                        .byte_add(usize::try_from(self.buf_end_off).unwrap());
                    let dst = self
                        .buf
                        .as_ptr()
                        .byte_add(usize::try_from(self.buf_end_off - shift).unwrap());
                    src.copy_to(dst, len);
                }
                for off in self
                    .labels
                    .iter_mut()
                    .flatten()
                    .chain(self.relocs.iter_mut().map(|x| &mut x.0))
                {
                    *off -= shift;
                }
                self.buf_end_off = new_start;
            }
        }
    }

    pub(super) fn log(&mut self, s: String) {
        if let Some(x) = &mut self.log {
            x.push(format!("; {s}"))
        }
    }

    /// Create a new free-floating label: it will only be attached when `attach_label` is called on
    /// the label.
    pub(super) fn mk_label(&mut self) -> LabelIdx {
        self.labels.push(None)
    }

    /// Attach `lidx` to the most recently pushed instruction (i.e. the last instruction `push`ed
    /// before `attach_label` is called).
    pub(super) fn attach_label(&mut self, lidx: LabelIdx) {
        if let Some(log) = &mut self.log {
            log.push(format!("; l{}", (lidx).to_raw_index()));
        }
        self.labels[lidx] = Some(self.buf_end_off);
    }

    /// Add padding so that `len` bytes can be stored at alignment `align`.
    pub(super) fn align(&mut self, align: u32, len: u32) {
        self.buf_end_off -= self.buf_end_off.strict_sub(len) % align;
    }

    /// Push an icedx64 [Op].
    pub(super) fn push_inst(&mut self, op: Result<Op, iced_x86::IcedError>) {
        let mut inst = op.unwrap();

        // At this point we don't necessarily know where
        // branch/jump/other-memory-displacement operations should go to: if they have an
        // address of 0, we know we'll be relocating the operation later. However, icedx86
        // will (rightfully) complain about address 0, so we stuff in a dummy IP that's nearby, and
        // which we'll patch later.
        let ip = u64::try_from(self.buf.as_ptr().addr()).unwrap();
        if (inst.is_call_near() || inst.is_jmp_near() || inst.is_jcc_near())
            && inst.near_branch64() == 0
        {
            inst.set_near_branch64(ip);
        }
        if inst.is_ip_rel_memory_operand() && inst.memory_displacement64() == 0 {
            inst.set_memory_displacement64(ip);
        }
        self.enc.encode(&inst, ip).unwrap();

        let mut enc_buf = self.enc.take_buffer();
        let len = enc_buf.len();
        self.buf_end_off = self
            .buf_end_off
            .checked_sub(u32::try_from(len).unwrap())
            .expect("Would exceed preallocated code buffer");
        unsafe {
            self.buf
                .as_ptr()
                .byte_add(usize::try_from(self.buf_end_off).unwrap())
                .copy_from_nonoverlapping(enc_buf.as_ptr(), len)
        };
        enc_buf.clear();
        self.enc.set_buffer(enc_buf);

        if let Some(log) = &mut self.log {
            let ip = u64::try_from(
                self.buf.as_ptr().addr() + usize::try_from(self.buf_end_off).unwrap(),
            )
            .unwrap();
            if inst.is_ip_rel_memory_operand() && inst.memory_displacement64() == 0 {
                inst.set_memory_displacement64(ip);
            }
            let mut inst_s = String::new();
            self.fmtr.as_mut().unwrap().format(&inst, &mut inst_s);
            log.push(inst_s);
        }
    }

    /// Push an operation and an associated [RelocKind].
    ///
    /// If `op` is an icedx64 branch / call, it must be a near branch with its address set to 0.
    /// Failing to do so will result in undefined behaviour.
    pub(super) fn push_reloc(
        &mut self,
        op: Result<iced_x86::Instruction, iced_x86::IcedError>,
        reloc: RelocKind,
    ) {
        let old_buf_off = self.buf_end_off;
        self.push_inst(op);

        if let Some(log) = &mut self.log {
            let s = log.last_mut().unwrap();
            let off = s.rfind(' ').unwrap();
            match &reloc {
                RelocKind::AbsoluteWithLabel(lidx) | RelocKind::NearWithLabel(lidx) => {
                    s.replace_range(off.., &format!(" l{}", (*lidx).to_raw_index()));
                }
                RelocKind::NearWithAddr(addr) | RelocKind::NearCallWithAddr(addr) => {
                    s.replace_range(off.., &format!(" 0x{addr:X}"));
                }
            }
        }

        self.relocs.push((
            self.buf_end_off,
            u8::try_from(old_buf_off - self.buf_end_off).unwrap(),
            reloc,
        ));
    }

    /// Is `addr` representable as an x64 near call (a signed 32 bit int) relative to where this
    /// trace will be stored in memory?
    pub(super) fn is_near_callable(&self, addr: usize) -> bool {
        // At this point all we know about the trace is its lowest (`self.buf.addr(`)) and highest
        // (`self.buf.addr() + self.buflen`) addresses. We need to make sure that `addr` is at most
        // 2GiB away from the lowest or highest addresses.
        let delta = if addr < self.buf.as_ptr().addr() {
            self.buf.as_ptr().addr() + self.buf.len() - addr
        } else {
            addr - self.buf.as_ptr().addr()
        };
        delta < 0x80000000
    }

    /// Convert this semi-assembled trace into a fully assembled trace, performing relocations etc.
    ///
    /// # Panics
    ///
    /// If `block_completed` has not been called immediately prior to this function.
    pub(super) fn into_exe(
        mut self,
        entry_label: LabelIdx,
        labels: &[LabelIdx],
    ) -> Result<(ExeCodeBuf, Option<String>, Vec<usize>), CompilationError> {
        let base = self.buf.as_ptr().addr();
        let bufs = unsafe { slice::from_raw_parts_mut(self.buf.as_ptr(), self.buf.len()) };

        // Both Intel and AMD have a (surprising to me) simple i-cache policy: each page 0..n is divided
        // into cache lines we'll label 0..m; the i-cache stores n entries where i-cache[n] ∈
        // pages[...][n]. In other words, if we align multiple small tight loops to the end of a
        // page, at most one of them can be in the i-cache!
        //
        // To avoid hitting this, we move traces forward a (safe!) random number of bytes (still
        // aligning the end) so that small tight loops in particular are more likely to stay in the
        // i-cache.
        //
        // If and when CPUs use a more sophisticated i-cache policy, this should still be safe, but
        // it might be partially or wholly unnecessary.
        let icache_line_size = get_cache_line_size(CacheLevel::L1, CacheType::Instruction).unwrap();
        let start = usize::try_from(self.buf_end_off).unwrap();
        let slack = start % page_size::get();
        let shift = rand::random_range(0..=slack / icache_line_size) * icache_line_size;
        let used = start - shift..bufs.len() - shift;
        bufs.copy_within(start.., used.start);

        for (off, inst_len, reloc) in self.relocs {
            let off = usize::try_from(off).unwrap() - shift;
            let inst_len = usize::from(inst_len);
            let next_ip = unsafe { self.buf.as_ptr().byte_add(off + inst_len) }.addr();
            // We now have a not-very-nice hack where we examine the instruction to see
            // which part of it we write the relocation to.
            match reloc {
                RelocKind::AbsoluteWithLabel(lidx) => {
                    let addr = base + usize::try_from(self.labels[lidx].unwrap()).unwrap() - shift;
                    bufs[off..off + 8].copy_from_slice(&addr.to_le_bytes());
                }
                RelocKind::NearWithAddr(_) | RelocKind::NearWithLabel(_) => {
                    #[allow(clippy::if_same_then_else)]
                    let patch_off = if bufs[off] == 0xe9 {
                        off + 1 // JMP
                    } else if bufs[off] == 0xFF && bufs[off + 1] == 0x25 {
                        off + 2 // JMP [rip+disp32]
                    } else if bufs[off] == 0x0F && bufs[off + 1] >= 0x80 && bufs[off + 1] <= 0x08F {
                        off + 2 // JCC
                    } else if bufs[off] == 0x66
                        && bufs[off + 1] == 0x0F
                        && (bufs[off + 2] >= 0x5C && bufs[off + 2] <= 0x62)
                    {
                        off + 4 // PUNPCKLDQ / SUBPD
                    } else if (bufs[off] == 0xF2 || bufs[off] == 0xF3) && bufs[off + 1] == 0x0F {
                        off + 4 // MOVSD / MOVSS / SUBSD / SUBSS
                    } else if (bufs[off] == 0xF2 || bufs[off] == 0xF3)
                        && (bufs[off + 1] & 0xF0) == 0x40
                        && bufs[off + 2] == 0x0F
                    {
                        off + 5 // REX-prefixed MOVSD / MOVSS / SUBSD / SUBSS
                    } else {
                        todo!("{:X?}", &bufs[off..off + 3])
                    };
                    let addr = match reloc {
                        RelocKind::NearWithAddr(addr) => addr,
                        RelocKind::NearWithLabel(lidx) => {
                            base + usize::try_from(self.labels[lidx].unwrap()).unwrap() - shift
                        }
                        _ => unreachable!(),
                    };
                    let diff = i32::try_from(addr.checked_signed_diff(next_ip).unwrap()).unwrap();
                    bufs[patch_off..patch_off + 4].copy_from_slice(&diff.to_le_bytes());
                }
                RelocKind::NearCallWithAddr(addr) => {
                    assert_eq!(bufs[off], 0xE8);
                    let diff = i32::try_from(addr.checked_signed_diff(next_ip).unwrap()).unwrap();
                    bufs[off + 1..off + 1 + 4].copy_from_slice(&diff.to_le_bytes());
                }
            }
        }

        let entry_off = usize::try_from(self.labels[entry_label].unwrap()).unwrap() - shift;
        let entry_addr = unsafe { self.buf.as_ptr().byte_add(entry_off) };
        let exe = unsafe { self.buf.into_execodebuf(used, entry_addr) };
        let log = if let Some(mut log) = self.log.take() {
            log.reverse();
            Some(log.join("\n"))
        } else {
            None
        };
        Ok((
            exe,
            log,
            labels
                .iter()
                .map(|lidx| {
                    usize::try_from(self.labels[*lidx].unwrap() - self.buf_end_off).unwrap()
                })
                .collect::<Vec<_>>(),
        ))
    }
}

/// A relocation kind: these are all relative to the eventual address of the associated operation.
#[derive(Clone, Debug)]
pub(super) enum RelocKind {
    /// A data position referencing the absolute address of `LabelIdx`.
    AbsoluteWithLabel(LabelIdx),
    /// A relative branch to the address at `usize`.
    NearWithAddr(usize),
    /// An instruction with a near reference, which must have been validated by
    /// [Asm::is_near_callable]. Using this requires teaching `into_exe` about the specific
    /// encoding and the offset of the address in the instruction. Instructions supported are: JMP,
    /// JCC, MOVSD, MOVSS, PUNPCKLDQ, and SUBPD.
    NearWithLabel(LabelIdx),
    /// A near call to the address at `usize`. That this is possible should have been validated
    /// with [Asm::near_callable], or an exception will ensue.
    NearCallWithAddr(usize),
}

#[derive(Clone, Copy, Debug, Eq, Hash, IndexType, Ord, PartialEq, PartialOrd)]
#[allow(dead_code)]
struct BlockIdx(u16);

/// The offset of an operation in a [Block].
#[derive(Clone, Copy, Debug, Eq, Hash, IndexType, Ord, PartialEq, PartialOrd)]
#[allow(dead_code)]
struct OpIdx(u32);

#[derive(Clone, Copy, Debug, Eq, Hash, IndexType, Ord, PartialEq, PartialOrd)]
pub(in crate::compile::j2) struct LabelIdx(u32);

fn cpu_vendor() -> String {
    let x = __cpuid(0);
    let bytes = [
        x.ebx.to_le_bytes(),
        x.edx.to_le_bytes(),
        x.ecx.to_le_bytes(),
    ]
    .concat();
    String::from_utf8(bytes).unwrap()
}
