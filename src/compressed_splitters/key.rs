//! Order-preserving key transforms and per-tree quantization.

use crate::Axis;

/// Reserved all-ones key. Padding lanes and the unbounded root upper bound
/// store this value; real keys are clamped below it.
pub(crate) const SENTINEL_KEY: u32 = u32::MAX;

/// Largest key a real (non-sentinel) pivot or query may use.
pub const MAX_REAL_KEY: u32 = SENTINEL_KEY - 1;

/// An [`Axis`] coordinate with an order-preserving embedding into `u64`.
///
/// The embedding must be strict: `a < b` iff `ordered_key(a) < ordered_key(b)`
/// for every pair the transform accepts.
pub trait OrderedKeyCoord: Axis<Coord = Self> + Sized {
    /// Returns `None` when the coordinate has no total-order embedding. For
    /// floating point that is NaN and both infinities.
    fn ordered_key(self) -> Option<u64>;

    /// Inverse of [`Self::ordered_key`] for keys produced by the transform.
    fn from_ordered_key(key: u64) -> Self;
}

impl OrderedKeyCoord for f64 {
    #[inline(always)]
    fn ordered_key(self) -> Option<u64> {
        if !self.is_finite() {
            return None;
        }
        // Kiddo's float comparison treats `-0.0` and `+0.0` as equal, so they
        // must share a key. Canonicalise before the monotone bit flip.
        let value = if self == 0.0 { 0.0 } else { self };
        let bits = value.to_bits();
        Some(if bits & (1u64 << 63) != 0 {
            !bits
        } else {
            bits | (1u64 << 63)
        })
    }

    #[inline(always)]
    fn from_ordered_key(key: u64) -> Self {
        let bits = if key & (1u64 << 63) != 0 {
            key & !(1u64 << 63)
        } else {
            !key
        };
        f64::from_bits(bits)
    }
}

impl OrderedKeyCoord for u32 {
    #[inline(always)]
    fn ordered_key(self) -> Option<u64> {
        // `u32::MAX` is the reserved all-ones sentinel. Kiddo already has a
        // documented MAX-value hazard for integer axes; the demo rejects the
        // value outright instead of silently mis-bucketing it.
        if self == u32::MAX {
            None
        } else {
            Some(u64::from(self))
        }
    }

    #[inline(always)]
    fn from_ordered_key(key: u64) -> Self {
        key.min(u64::from(u32::MAX)) as u32
    }
}

/// Per-tree, per-dimension fixed-point quantizer.
///
/// Each dimension gets a minimum key (`offset`) and a right shift. A coordinate
/// maps to `(ordered_key - offset) >> shift`, clamped below the sentinel. The
/// shift is chosen so the observed key range maps into the real N32 key space.
#[derive(Clone, Debug)]
pub(crate) struct KeyQuantizer<const K: usize> {
    offset: [u64; K],
    shift: [u32; K],
}

impl<const K: usize> KeyQuantizer<K> {
    pub(crate) fn from_points<A: OrderedKeyCoord>(
        points: &[[A; K]],
    ) -> Result<Self, super::CompressedSplitterError> {
        let mut offset = [0u64; K];
        let mut shift = [0u32; K];

        for dim in 0..K {
            let mut min = u64::MAX;
            let mut max = 0u64;
            for point in points {
                let key = point[dim]
                    .ordered_key()
                    .ok_or(super::CompressedSplitterError::UnsupportedCoordinate)?;
                min = min.min(key);
                max = max.max(key);
            }
            if points.is_empty() {
                continue;
            }

            let range = max - min;
            // Smallest shift whose top key fits in the real key space. `range`
            // is at most `u64::MAX`, so this loop terminates at 33.
            let mut dim_shift = 0u32;
            while (range >> dim_shift) > u64::from(MAX_REAL_KEY) {
                dim_shift += 1;
            }

            offset[dim] = min;
            shift[dim] = dim_shift;
        }

        Ok(Self { offset, shift })
    }

    /// Signed, floor-quantized key used for queries.
    ///
    /// Unlike construction keys this is not clamped to the non-negative N32
    /// range, so a query below the construction range compares strictly below
    /// every stored pivot. The upper clamp keeps a very large query below the
    /// all-ones sentinel lane.
    #[inline(always)]
    pub(crate) fn query_key<A: OrderedKeyCoord>(
        &self,
        dim: usize,
        value: A,
    ) -> Result<i128, super::CompressedSplitterError> {
        let raw = i128::from(
            value
                .ordered_key()
                .ok_or(super::CompressedSplitterError::UnsupportedCoordinate)?,
        );
        let relative = raw - i128::from(self.offset[dim]);
        Ok((relative >> self.shift[dim]).min(i128::from(MAX_REAL_KEY)))
    }

    /// Quantize a construction coordinate to an N32 key.
    ///
    /// Construction coordinates are known to lie inside the range sampled by
    /// [`Self::from_points`], so the result is always in `0..=MAX_REAL_KEY`.
    #[inline(always)]
    pub(crate) fn key<A: OrderedKeyCoord>(
        &self,
        dim: usize,
        value: A,
    ) -> Result<u32, super::CompressedSplitterError> {
        let raw = value
            .ordered_key()
            .ok_or(super::CompressedSplitterError::UnsupportedCoordinate)?;
        let relative = i128::from(raw) - i128::from(self.offset[dim]);
        debug_assert!(
            relative >= 0,
            "construction point is below its sampled minimum"
        );
        let key = (relative >> self.shift[dim]).min(i128::from(MAX_REAL_KEY));
        Ok(key as u32)
    }

    /// Decode a stored key back to the floor-grid coordinate it represents.
    ///
    /// For a key produced by [`Self::key`], the returned value is the largest
    /// coordinate with that key, so `boundary <= original`.
    #[inline(always)]
    pub(crate) fn boundary<A: OrderedKeyCoord>(&self, dim: usize, key: u32) -> A {
        debug_assert!(key <= MAX_REAL_KEY);
        let raw = self.offset[dim].saturating_add(u64::from(key) << self.shift[dim]);
        A::from_ordered_key(raw)
    }
}
