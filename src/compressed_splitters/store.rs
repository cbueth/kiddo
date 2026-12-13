//! Stand-alone N32 compressed block store.

use std::marker::PhantomData;
use std::ptr::NonNull;

use crate::stem_strategy::donnelly::core::DonnellyCore;
use crate::StemStrategy;

use super::key::{KeyQuantizer, OrderedKeyCoord, SENTINEL_KEY};
use super::CompressedSplitterError;

/// Compressed fixed-fanout splitter store for an immutable, complete binary
/// tree.
///
/// The logical tree, its leaf count, and its binary-path leaf indices are
/// exactly those of Kiddo's soft immutable construction. This type only
/// repackages the pivots into `BH`-level blocks of 32-bit keys and descends them
/// through `DonnellyCore`'s implicit addressing.
#[derive(Clone, Debug)]
pub struct CompressedSplitters<A, const K: usize, const BH: usize = 4> {
    keys: Vec<u32>,
    quantizer: KeyQuantizer<K>,
    max_stem_level: i32,
    leaf_count: usize,
    _axis: PhantomData<A>,
}

impl<A, const K: usize, const BH: usize> CompressedSplitters<A, K, BH>
where
    A: OrderedKeyCoord,
{
    /// Build a compressed splitter store for `points`.
    ///
    /// `bucket_size` plays the same role as Kiddo's leaf bucket size: the tree
    /// is padded to a power-of-two leaf count and then to a whole number of
    /// blocks. Data is partitioned at the quantized boundary, never at the
    /// unquantized candidate.
    pub fn build(points: &[[A; K]], bucket_size: usize) -> Result<Self, CompressedSplitterError> {
        Ok(Self::build_with_assignment(points, bucket_size)?.0)
    }

    /// As [`Self::build`], but also returns the leaf index assigned to each
    /// input point. Used by the tests to check routing against construction.
    pub(crate) fn build_with_assignment(
        points: &[[A; K]],
        bucket_size: usize,
    ) -> Result<(Self, Vec<usize>), CompressedSplitterError> {
        const { assert!(K > 0, "at least one dimension is required") };
        const {
            assert!(
                BH >= 1 && BH <= 7,
                "the Donnelly block core supports block heights 1..=7"
            )
        };

        if bucket_size == 0 {
            return Err(CompressedSplitterError::ZeroBucketSize);
        }

        let quantizer = KeyQuantizer::from_points(points)?;

        if points.is_empty() {
            return Ok((
                Self {
                    keys: Vec::new(),
                    quantizer,
                    max_stem_level: -1,
                    leaf_count: 0,
                    _axis: PhantomData,
                },
                Vec::new(),
            ));
        }

        let leaf_node_count = points.len().div_ceil(bucket_size);
        let mut stems_depth = leaf_node_count.next_power_of_two().ilog2() as usize;
        let padding = if stems_depth.is_multiple_of(BH) {
            0
        } else {
            BH - (stems_depth % BH)
        };
        stems_depth += padding;

        // Donnelly block addressing is 32-bit and `leaf_idx` is a `u32`.
        if stems_depth >= 31 {
            return Err(CompressedSplitterError::TreeTooLarge);
        }
        let leaf_count = 1usize
            .checked_shl(stems_depth as u32)
            .ok_or(CompressedSplitterError::TreeTooLarge)?;
        let max_stem_level = stems_depth as i32 - 1;

        let items_per_block = 1usize << BH;
        let slot_count = Self::pivot_slot_count(max_stem_level, items_per_block)?;
        let mut keys = vec![SENTINEL_KEY; slot_count];
        let mut point_leaf_indices = vec![0usize; points.len()];
        let mut sort_index: Vec<usize> = (0..points.len()).collect();

        let core = <DonnellyCore<BH> as StemStrategy>::new(NonNull::dangling());
        Self::populate(
            points,
            &quantizer,
            &mut keys,
            &mut sort_index,
            core,
            max_stem_level,
            leaf_count,
            [SENTINEL_KEY; K],
            &mut point_leaf_indices,
        );

        Ok((
            Self {
                keys,
                quantizer,
                max_stem_level,
                leaf_count,
                _axis: PhantomData,
            },
            point_leaf_indices,
        ))
    }

    /// Number of key slots needed for every pivot block, stopping at the
    /// deepest pivot rather than at the rightmost leaf.
    ///
    /// Kiddo's generic construction sizes the stem array by walking all the way
    /// to a leaf, which for a block layout would include the next (unused) block
    /// level. This prototype never stores leaf-level block bases, so it walks to
    /// the deepest pivot instead.
    fn pivot_slot_count(
        max_stem_level: i32,
        items_per_block: usize,
    ) -> Result<usize, CompressedSplitterError> {
        let mut sizing_core = <DonnellyCore<BH> as StemStrategy>::new(NonNull::dangling());
        while sizing_core.level() < max_stem_level {
            sizing_core.traverse::<A, K>(true);
        }
        let last_block_base = sizing_core.stem_idx() & !(items_per_block - 1);
        let slot_count = last_block_base
            .checked_add(items_per_block)
            .ok_or(CompressedSplitterError::LayoutOverflow)?;
        if slot_count > u32::MAX as usize {
            return Err(CompressedSplitterError::TreeTooLarge);
        }
        Ok(slot_count)
    }

    #[allow(clippy::too_many_arguments)]
    fn populate(
        points: &[[A; K]],
        quantizer: &KeyQuantizer<K>,
        keys: &mut [u32],
        sort_index: &mut [usize],
        mut core: DonnellyCore<BH>,
        max_stem_level: i32,
        leaf_budget: usize,
        upper_keys: [u32; K],
        point_leaf_indices: &mut [usize],
    ) {
        if leaf_budget == 0 {
            return;
        }

        if core.level() > max_stem_level {
            let leaf_idx = core.leaf_idx();
            for &src in sort_index.iter() {
                point_leaf_indices[src] = leaf_idx;
            }
            return;
        }

        let level = core.level() as usize;
        // All binary levels in a block split on the same dimension, matching
        // `DonnellySimdFull`'s block construction cadence.
        let dim = (level / BH) % K;
        let stem_index = core.stem_idx();
        debug_assert!(
            stem_index < keys.len(),
            "pivot slot is outside the block buffer"
        );

        let (left_leaf_budget, right_leaf_budget) = if leaf_budget == 1 {
            (1usize, 0usize)
        } else {
            let left = Self::soft_left_leaf_budget(leaf_budget);
            (left, leaf_budget - left)
        };

        let chunk_length = sort_index.len();
        let ideal_pivot = Self::soft_ideal_pivot(chunk_length, left_leaf_budget, leaf_budget);

        let mut left_upper_keys = upper_keys;
        let split_idx;

        if ideal_pivot >= chunk_length {
            // No candidate to split against: this node sends every query left.
            // Store this node's interval upper bound - which is a grid boundary
            // in key space, or the all-ones sentinel at the root - rather than
            // the sentinel unconditionally. A finite duplicate keeps the empty
            // right interval in its correct place, exactly like Kiddo's
            // construction does for unsplittable nodes.
            keys[stem_index] = upper_keys[dim];
            split_idx = chunk_length;
        } else {
            let candidate = points[sort_index[ideal_pivot]][dim];
            let pivot_key = quantizer
                .key::<A>(dim, candidate)
                .expect("construction validated every coordinate");
            debug_assert!(pivot_key <= super::MAX_REAL_KEY);
            let boundary = quantizer.boundary::<A>(dim, pivot_key);

            keys[stem_index] = pivot_key;
            // Partition on the value that will actually be stored. Floor
            // quantization guarantees `boundary <= candidate`, so anything in
            // `[boundary, candidate)` moves right together with the candidate.
            split_idx = partition_below(points, sort_index, dim, boundary);
            left_upper_keys[dim] = pivot_key;
        }

        let right_core = core.branch::<A, K>();
        let (left_sort_index, right_sort_index) = sort_index.split_at_mut(split_idx);

        Self::populate(
            points,
            quantizer,
            keys,
            left_sort_index,
            core,
            max_stem_level,
            left_leaf_budget,
            left_upper_keys,
            point_leaf_indices,
        );
        Self::populate(
            points,
            quantizer,
            keys,
            right_sort_index,
            right_core,
            max_stem_level,
            right_leaf_budget,
            upper_keys,
            point_leaf_indices,
        );
    }

    #[inline(always)]
    fn soft_left_leaf_budget(leaf_budget: usize) -> usize {
        debug_assert!(leaf_budget > 1);
        1usize << (usize::BITS - 1 - (leaf_budget - 1).leading_zeros())
    }

    #[inline(always)]
    fn soft_ideal_pivot(chunk_length: usize, left_leaf_budget: usize, leaf_budget: usize) -> usize {
        debug_assert!(leaf_budget > 0);
        debug_assert!(left_leaf_budget < leaf_budget);

        if chunk_length == 0 {
            return 0;
        }

        chunk_length
            .saturating_mul(left_leaf_budget)
            .div_ceil(leaf_budget)
            .clamp(1, chunk_length)
    }

    /// Resolve the leaf for `query` through whole blocks.
    ///
    /// Returns `Err(UnsupportedCoordinate)` for NaN, infinities, or `u32::MAX`.
    pub fn get_leaf_idx(&self, query: &[A; K]) -> Result<usize, CompressedSplitterError> {
        const { assert!(K > 0) };

        // Quantize every dimension first. This rejects unsupported coordinates
        // even on dimensions the tree never compares against, and prepares one
        // key array for the whole descent.
        let mut query_keys = [0i128; K];
        for dim in 0..K {
            query_keys[dim] = self.quantizer.query_key::<A>(dim, query[dim])?;
        }

        if self.keys.is_empty() {
            return Ok(0);
        }

        let mut core = <DonnellyCore<BH> as StemStrategy>::new(NonNull::dangling());

        while core.level() + BH as i32 - 1 <= self.max_stem_level {
            let dim = (core.level() as usize / BH) % K;
            let child_idx = self.compare_block(core.stem_idx(), query_keys[dim]);
            core.traverse_block::<K>(child_idx, BH as u32);
        }

        // The construction pads depth to a whole block, so this loop is empty
        // for every built store. Keep it as a defensive scalar fallback.
        while core.level() <= self.max_stem_level {
            let dim = (core.level() as usize / BH) % K;
            let pivot = self.keys[core.stem_idx()];
            core.traverse::<A, K>(query_keys[dim] >= i128::from(pivot));
        }

        Ok(core.leaf_idx())
    }

    /// Level-at-a-time reference descent using the same stored keys.
    ///
    /// This mirrors what a scalar `StemStrategy` would do and is used to prove
    /// the whole-block popcount descent selects the same path.
    pub fn scalar_leaf_idx(&self, query: &[A; K]) -> Result<usize, CompressedSplitterError> {
        const { assert!(K > 0) };

        let mut query_keys = [0i128; K];
        for dim in 0..K {
            query_keys[dim] = self.quantizer.query_key::<A>(dim, query[dim])?;
        }

        if self.keys.is_empty() {
            return Ok(0);
        }

        let mut core = <DonnellyCore<BH> as StemStrategy>::new(NonNull::dangling());

        while core.level() <= self.max_stem_level {
            let dim = (core.level() as usize / BH) % K;
            let pivot = self.keys[core.stem_idx()];
            core.traverse::<A, K>(query_keys[dim] >= i128::from(pivot));
        }

        Ok(core.leaf_idx())
    }

    /// Popcount of the `query_key >= pivot_key` mask over one block.
    ///
    /// The padding lane and the unbounded root upper bound store the all-ones
    /// sentinel, which is larger than every real query key, so neither is
    /// counted by a finite query.
    #[inline(always)]
    fn compare_block(&self, block_base: usize, query_key: i128) -> u8 {
        let items_per_block = 1usize << BH;
        debug_assert!(block_base + items_per_block <= self.keys.len());
        debug_assert!(query_key <= i128::from(super::MAX_REAL_KEY));

        let mut count = 0u8;
        for &pivot in &self.keys[block_base..block_base + items_per_block] {
            count += u8::from(query_key >= i128::from(pivot));
        }
        debug_assert!(count < items_per_block as u8);
        count
    }

    /// Packed N32 keys, one block per `1 << BH` contiguous slots.
    pub fn keys(&self) -> &[u32] {
        &self.keys
    }

    /// Total number of key slots, including one sentinel lane per block.
    pub fn slot_count(&self) -> usize {
        self.keys.len()
    }

    /// Padded leaf count. Zero for an empty tree.
    pub fn leaf_count(&self) -> usize {
        self.leaf_count
    }

    /// Deepest level that contains a real pivot. `-1` for an empty tree.
    pub fn max_stem_level(&self) -> i32 {
        self.max_stem_level
    }

    /// Fanout of one block (`2^BH`).
    pub fn block_fanout(&self) -> usize {
        1usize << BH
    }
}

/// Partition `sort_index` so values strictly below `boundary` come first.
///
/// Equal values go right, matching Kiddo's `left < pivot, right >= pivot`
/// invariant. Returns the number of elements moved left.
fn partition_below<A: OrderedKeyCoord, const K: usize>(
    points: &[[A; K]],
    sort_index: &mut [usize],
    dim: usize,
    boundary: A,
) -> usize {
    let mut left = 0usize;
    for read in 0..sort_index.len() {
        if A::cmp(points[sort_index[read]][dim], boundary) == std::cmp::Ordering::Less {
            sort_index.swap(left, read);
            left += 1;
        }
    }
    left
}
