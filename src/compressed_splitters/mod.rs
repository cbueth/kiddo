//! Bounded prototype of the immutable fixed-fanout compressed-splitter hybrid
//! described in `.paseo/research/skd-tree-compressed-splitters.md`.
//!
//! This module is an **unstable demo**, gated behind the
//! `compressed_splitters` feature. It is deliberately not wired into
//! [`KdTree`](crate::KdTree): the memo's recommended production shape needs a
//! dedicated splitter buffer on the tree, which is a wider integration than a
//! demo should carry. Instead this module owns a stand-alone compressed block
//! store and validates the algorithmic core end-to-end.
//!
//! # What is demonstrated
//!
//! * The logical tree is still the ordinary complete binary tree that Kiddo's
//!   immutable soft construction builds. Leaf indices are still the binary path
//!   bits.
//! * `BH` binary levels of the same dimension are grouped into one implicit
//!   block. Block addressing reuses
//!   `DonnellyCore`, so no child pointers are stored and no per-node fanout is
//!   needed. The prototype
//!   sizes the key buffer to the deepest *pivot* block; Kiddo's generic
//!   construction sizes a stem array by walking to a leaf, which for a block
//!   layout would include one unused further block level. The buffer therefore
//!   follows Donnelly's block addressing (including its address gaps) but does
//!   not pay for leaf-level block bases it never stores.
//! * Each pivot is stored as a 32-bit order-preserving key (N32): 15 keys plus
//!   one sentinel lane per 64-byte block for `BH = 4` (fanout 16). Descent
//!   compares one quantized query key against a block and popcounts the
//!   `>=` mask to select the child, mirroring Kiddo's Block3/Block4 kernels.
//! * Pivots are quantized **before** partitioning. The partition boundary is the
//!   floor-grid point that the stored key decodes to, so the tree invariant
//!   `left < boundary <= right` matches the stored comparison exactly.
//! * Duplicate pivots and empty child intervals are preserved rather than
//!   compacted. Popcount then maps to the same binary-path leaf index, and an
//!   empty interval is simply unreachable.
//! * A node that cannot split stores its interval's upper-bound key, exactly as
//!   Kiddo's construction stores the upper bound rather than `+inf`. This keeps
//!   the empty interval in its correct place inside the block. Only the padding
//!   lane and the unbounded root upper bound use the all-ones sentinel. Real
//!   keys are clamped below it and finite queries can never count it.
//!
//! # Explicit limits for this demo
//!
//! * N32 (`u32` keys) and `BH = 4` (16-way) are the intended configuration.
//!   The store is generic over `BH` so the family is visible, but only the
//!   4-level layout is supported by the underlying addressing.
//! * Supported coordinates are finite `f64` (via a monotone IEEE-754 transform)
//!   and `u32`. NaN and infinities are rejected for `f64`; `u32::MAX` is
//!   rejected because it collides with the sentinel. The memo recommends
//!   falling back to the ordinary strategy in those cases.
//! * Query coordinates are quantized per dimension with a per-tree,
//!   per-dimension offset/shift derived from the construction data. Below-range
//!   queries key below every pivot; above-range queries clamp just below the
//!   sentinel, so padding is never selected.
//! * Only descent / approximate routing is implemented. Exact backtracking,
//!   periodic queries, archived trees, and mutable leaves are out of scope.
//!
//! The public surface here is intentionally tiny and makes no stability
//! promise. It exists so the layout, builder, and descent kernels can be
//! reviewed and later lifted into a feature-gated `StemStrategy`.

use std::fmt;

mod key;
mod store;

pub use key::{OrderedKeyCoord, MAX_REAL_KEY};
pub use store::CompressedSplitters;

/// Errors produced by construction or routing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompressedSplitterError {
    /// Buckets must hold at least one point.
    ZeroBucketSize,
    /// A coordinate has no total-order key embedding (NaN/infinity for `f64`,
    /// or the reserved all-ones value for `u32`).
    UnsupportedCoordinate,
    /// The padded leaf count no longer fits the implicit 32-bit Donnelly
    /// addressing used by the block layout.
    TreeTooLarge,
    /// The compressed block buffer length overflowed `usize`.
    LayoutOverflow,
}

impl fmt::Display for CompressedSplitterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroBucketSize => f.write_str("bucket size must be greater than zero"),
            Self::UnsupportedCoordinate => f.write_str(
                "coordinate has no supported order-preserving key (NaN, infinity, or u32::MAX)",
            ),
            Self::TreeTooLarge => {
                f.write_str("padded tree is too large for 32-bit stem addressing")
            }
            Self::LayoutOverflow => f.write_str("compressed splitter layout overflowed usize"),
        }
    }
}

impl std::error::Error for CompressedSplitterError {}

#[cfg(test)]
mod tests;
