use super::key::{KeyQuantizer, OrderedKeyCoord, SENTINEL_KEY};
use super::{CompressedSplitterError, CompressedSplitters, MAX_REAL_KEY};

const BH: usize = 4;

fn next_u64(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    *state
}

fn f64_points_2d(count: usize) -> Vec<[f64; 2]> {
    let mut state = 0x1234_5678_9abc_def0u64;
    (0..count)
        .map(|_| {
            let a = ((next_u64(&mut state) % 2_001) as f64 - 1_000.0) * 0.25;
            let b = ((next_u64(&mut state) % 1_571) as f64 - 785.0) * 0.5;
            [a, b]
        })
        .collect()
}

fn f64_points_3d(count: usize) -> Vec<[f64; 3]> {
    let mut state = 0x0f0e_0d0c_0b0a_0908u64;
    (0..count)
        .map(|_| {
            let a = ((next_u64(&mut state) % 997) as f64 - 498.0) * 0.125;
            let b = ((next_u64(&mut state) % 1_009) as f64 - 504.0) * 0.375;
            let c = ((next_u64(&mut state) % 983) as f64 - 491.0) * 0.0625;
            [a, b, c]
        })
        .collect()
}

fn u32_points_3d(count: usize) -> Vec<[u32; 3]> {
    let mut state = 0xdead_beef_cafe_babeu64;
    (0..count)
        .map(|_| {
            [
                (next_u64(&mut state) % 100_000) as u32,
                (next_u64(&mut state) % 250_000) as u32,
                (next_u64(&mut state) % 500_000) as u32,
            ]
        })
        .collect()
}

/// Every input point must route back to the leaf construction assigned it, both
/// through the whole-block popcount descent and through the scalar reference.
fn assert_points_route_to_assigned_leaf<A: OrderedKeyCoord, const K: usize>(
    points: &[[A; K]],
    bucket_size: usize,
) {
    let (store, assigned) =
        CompressedSplitters::<A, K, BH>::build_with_assignment(points, bucket_size).unwrap();
    assert_eq!(assigned.len(), points.len());

    for (idx, point) in points.iter().enumerate() {
        assert_eq!(
            store.get_leaf_idx(point).unwrap(),
            assigned[idx],
            "point {idx}"
        );
        assert_eq!(
            store.scalar_leaf_idx(point).unwrap(),
            assigned[idx],
            "point {idx} (scalar)"
        );
    }
}

fn assert_block_and_scalar_agree<A: OrderedKeyCoord, const K: usize>(
    store: &CompressedSplitters<A, K, BH>,
    queries: &[[A; K]],
) {
    for (idx, query) in queries.iter().enumerate() {
        assert_eq!(
            store.get_leaf_idx(query).unwrap(),
            store.scalar_leaf_idx(query).unwrap(),
            "query {idx}"
        );
    }
}

#[test]
fn f64_two_dimensional_points_route_to_their_assigned_leaf() {
    let points = f64_points_2d(600);
    assert_points_route_to_assigned_leaf::<f64, 2>(&points, 8);

    let store = CompressedSplitters::<f64, 2, BH>::build(&points, 8).unwrap();
    let queries = vec![
        [-5_000.0, 5_000.0],
        [-1_000.0, -785.0],
        [0.0, 0.0],
        [1_000.0, 785.0],
        [1e300, -1e300],
    ];
    assert_block_and_scalar_agree(&store, &queries);
}

#[test]
fn f64_three_dimensional_points_route_to_their_assigned_leaf() {
    // Three dimensions force the block dimension to cycle between blocks.
    let points = f64_points_3d(1_200);
    assert_points_route_to_assigned_leaf::<f64, 3>(&points, 4);

    let store = CompressedSplitters::<f64, 3, BH>::build(&points, 4).unwrap();
    let queries = vec![[-500.0, 0.0, 500.0], [0.0, 0.0, 0.0], [498.0, 504.0, 491.0]];
    assert_block_and_scalar_agree(&store, &queries);
}

#[test]
fn u32_three_dimensional_points_route_to_their_assigned_leaf() {
    let points = u32_points_3d(900);
    assert_points_route_to_assigned_leaf::<u32, 3>(&points, 16);

    let store = CompressedSplitters::<u32, 3, BH>::build(&points, 16).unwrap();
    let queries = vec![
        [0, 0, 0],
        [50_000, 125_000, 250_000],
        [100_000, 250_000, 500_000],
    ];
    assert_block_and_scalar_agree(&store, &queries);
}

#[test]
fn duplicate_heavy_f64_data_preserves_routing_and_duplicate_pivots() {
    // Snap the data to a coarse grid so quantization and construction both see
    // large equal runs and produce duplicate boundaries.
    let mut state = 0x00c0_ffee_0bad_f00du64;
    let points: Vec<[f64; 2]> = (0..800)
        .map(|_| {
            let a = (next_u64(&mut state) % 7) as f64;
            let b = (next_u64(&mut state) % 5) as f64;
            [a, b]
        })
        .collect();

    assert_points_route_to_assigned_leaf::<f64, 2>(&points, 8);

    let store = CompressedSplitters::<f64, 2, BH>::build(&points, 8).unwrap();
    let mut duplicate_blocks = 0usize;
    for base in (0..store.slot_count()).step_by(store.block_fanout()) {
        let real = &store.keys()[base..base + store.block_fanout() - 1];
        let mut sorted = real.to_vec();
        sorted.sort_unstable();
        if sorted.windows(2).any(|w| w[0] == w[1]) {
            duplicate_blocks += 1;
        }
    }
    assert!(duplicate_blocks > 0, "expected duplicate pivot keys");
}

#[test]
fn all_equal_f64_data_is_routable_and_skips_empty_children() {
    let points = vec![[42.0f64, -7.0f64]; 64];
    assert_points_route_to_assigned_leaf::<f64, 2>(&points, 8);

    let (store, assigned) =
        CompressedSplitters::<f64, 2, BH>::build_with_assignment(&points, 8).unwrap();
    let leaf = assigned[0];
    assert!(assigned.iter().all(|&candidate| candidate == leaf));

    // The query at the data value must reach that leaf. A query strictly below
    // the value must take the empty left side and never claim a data leaf.
    assert_eq!(store.get_leaf_idx(&[42.0, -7.0]).unwrap(), leaf);
    assert_eq!(store.scalar_leaf_idx(&[42.0, -7.0]).unwrap(), leaf);
    let below = store.get_leaf_idx(&[41.0, -7.0]).unwrap();
    assert_ne!(below, leaf);
    assert_eq!(store.scalar_leaf_idx(&[41.0, -7.0]).unwrap(), below);

    // Every block's padding lane is untouched, and the all-equal run produces
    // repeated real pivots (the empty intervals between them).
    let fanout = store.block_fanout();
    for base in (0..store.slot_count()).step_by(fanout) {
        assert_eq!(store.keys()[base + fanout - 1], SENTINEL_KEY);
    }
    assert!(
        store
            .keys()
            .iter()
            .filter(|&&key| key < SENTINEL_KEY)
            .count()
            > 1
    );
}

#[test]
fn one_dimensional_outlier_under_finite_upper_bound_routes_correctly() {
    // The lone far-left point ends up in a single-point chunk whose interval
    // upper bound is finite (0.0). That node cannot split, so it must store the
    // finite upper-bound key rather than the all-ones sentinel; otherwise the
    // empty interval would sort above 0.0 and shift every later child rank.
    let mut points = vec![[-10.0f64]; 1];
    points.extend(std::iter::repeat_n([0.0f64], 200));

    assert_points_route_to_assigned_leaf::<f64, 1>(&points, 1);

    let store = CompressedSplitters::<f64, 1, BH>::build(&points, 1).unwrap();
    let queries = [[-20.0], [-10.0], [-1.0], [0.0], [1.0], [1e300]];
    assert_block_and_scalar_agree(&store, &queries);
}

#[test]
fn query_key_is_signed_below_range_and_clamped_above_it() {
    // A tiny data range leaves the quantizer at shift zero, so a far-away
    // query really does need the upper clamp.
    let points = vec![[1000.0f64], [1000.000001]];
    let quantizer = KeyQuantizer::<1>::from_points(&points).unwrap();

    let below = quantizer.query_key::<f64>(0, 999.0).unwrap();
    let at_min = quantizer.query_key::<f64>(0, 1000.0).unwrap();
    let at_max = quantizer.query_key::<f64>(0, 1000.000001).unwrap();
    let above = quantizer.query_key::<f64>(0, 1e300).unwrap();

    assert!(
        below < at_min,
        "below-range query must key below the minimum"
    );
    assert_eq!(at_min, 0);
    assert!(at_max > at_min);
    assert_eq!(above, i128::from(MAX_REAL_KEY));
}

#[test]
fn negative_zero_is_canonicalised() {
    let points = vec![[-0.0f64, 1.0], [0.0, 2.0], [3.0, 4.0]];
    let (_store, assigned) =
        CompressedSplitters::<f64, 2, BH>::build_with_assignment(&points, 1).unwrap();
    let store = CompressedSplitters::<f64, 2, BH>::build(&points, 1).unwrap();

    assert_eq!(store.get_leaf_idx(&[-0.0, 1.0]).unwrap(), assigned[0]);
    assert_eq!(store.get_leaf_idx(&[0.0, 1.0]).unwrap(), assigned[0]);
    assert_eq!(
        store.get_leaf_idx(&[-0.0, 1.0]).unwrap(),
        store.get_leaf_idx(&[0.0, 1.0]).unwrap()
    );
}

#[test]
fn rejects_unsupported_build_coordinates() {
    let cases: &[[f64; 2]] = &[
        [f64::NAN, 0.0],
        [f64::INFINITY, 0.0],
        [f64::NEG_INFINITY, 0.0],
        [0.0, f64::NAN],
    ];
    for case in cases {
        assert_eq!(
            CompressedSplitters::<f64, 2, BH>::build(std::slice::from_ref(case), 4).unwrap_err(),
            CompressedSplitterError::UnsupportedCoordinate
        );
    }

    assert_eq!(
        CompressedSplitters::<u32, 2, BH>::build(&[[u32::MAX, 0]], 4).unwrap_err(),
        CompressedSplitterError::UnsupportedCoordinate
    );
}

#[test]
fn rejects_unsupported_query_coordinates() {
    let f64_store = CompressedSplitters::<f64, 2, BH>::build(&f64_points_2d(64), 8).unwrap();
    for query in [
        [f64::NAN, 0.0],
        [0.0, f64::INFINITY],
        [f64::NEG_INFINITY, 0.0],
    ] {
        assert_eq!(
            f64_store.get_leaf_idx(&query).unwrap_err(),
            CompressedSplitterError::UnsupportedCoordinate
        );
        assert_eq!(
            f64_store.scalar_leaf_idx(&query).unwrap_err(),
            CompressedSplitterError::UnsupportedCoordinate
        );
    }
}

#[test]
fn u32_near_max_is_supported_but_max_is_not() {
    let points = [
        [u32::MAX - 1, u32::MAX - 2],
        [u32::MAX - 3, u32::MAX - 4],
        [u32::MAX - 5, u32::MAX - 6],
    ];
    assert_points_route_to_assigned_leaf::<u32, 2>(&points, 1);

    let store = CompressedSplitters::<u32, 2, BH>::build(&points, 1).unwrap();
    assert!(store.get_leaf_idx(&[u32::MAX - 1, u32::MAX - 2]).is_ok());
    assert_eq!(
        store.get_leaf_idx(&[u32::MAX, 0]).unwrap_err(),
        CompressedSplitterError::UnsupportedCoordinate
    );
}

#[test]
fn blocks_have_one_cache_line_and_sentinel_padding() {
    let points = f64_points_2d(16);
    let store = CompressedSplitters::<f64, 2, BH>::build(&points, 1).unwrap();

    let fanout = store.block_fanout();
    assert_eq!(fanout, 16);
    assert_eq!(fanout * std::mem::size_of::<u32>(), 64);
    assert_eq!(store.slot_count() % fanout, 0);
    assert_eq!(store.leaf_count(), 16);
    assert_eq!(
        store.slot_count(),
        16,
        "one 16-leaf block needs one 64-byte block"
    );

    for base in (0..store.slot_count()).step_by(fanout) {
        assert_eq!(store.keys()[base + fanout - 1], SENTINEL_KEY);
    }
    assert!(
        store
            .keys()
            .iter()
            .filter(|&&key| key < SENTINEL_KEY)
            .count()
            > 0
    );
    assert_eq!(store.max_stem_level(), 3);
}

#[test]
fn quantizer_floors_and_round_trips_f64() {
    let points = f64_points_2d(500);
    let quantizer = KeyQuantizer::<2>::from_points(&points).unwrap();

    for point in &points {
        for dim in 0..2 {
            let key = quantizer.key::<f64>(dim, point[dim]).unwrap();
            assert!(key <= MAX_REAL_KEY);
            let boundary = quantizer.boundary::<f64>(dim, key);
            assert!(
                boundary <= point[dim],
                "boundary {boundary} must not exceed its own point {}",
                point[dim]
            );
            assert_eq!(quantizer.key::<f64>(dim, boundary).unwrap(), key);
        }
    }

    let mut values: Vec<f64> = points.iter().map(|point| point[0]).collect();
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mut previous = 0;
    for value in values {
        let key = quantizer.key::<f64>(0, value).unwrap();
        assert!(key >= previous, "quantization must be monotone");
        previous = key;
    }
}

#[test]
fn quantizer_floors_and_round_trips_u32() {
    let points = u32_points_3d(500);
    let quantizer = KeyQuantizer::<3>::from_points(&points).unwrap();

    for point in &points {
        for dim in 0..3 {
            let key = quantizer.key::<u32>(dim, point[dim]).unwrap();
            assert!(key <= MAX_REAL_KEY);
            let boundary = quantizer.boundary::<u32>(dim, key);
            assert!(boundary <= point[dim]);
            assert_eq!(quantizer.key::<u32>(dim, boundary).unwrap(), key);
        }
    }
}

#[test]
fn empty_tree_routes_to_leaf_zero() {
    let points: Vec<[f64; 2]> = Vec::new();
    let store = CompressedSplitters::<f64, 2, BH>::build(&points, 4).unwrap();

    assert_eq!(store.leaf_count(), 0);
    assert_eq!(store.max_stem_level(), -1);
    assert!(store.keys().is_empty());
    assert_eq!(store.get_leaf_idx(&[0.0, 0.0]).unwrap(), 0);
    assert_eq!(store.scalar_leaf_idx(&[0.0, 0.0]).unwrap(), 0);
}

#[test]
fn zero_bucket_size_is_rejected() {
    let points = f64_points_2d(4);
    assert_eq!(
        CompressedSplitters::<f64, 2, BH>::build(&points, 0).unwrap_err(),
        CompressedSplitterError::ZeroBucketSize
    );
}
