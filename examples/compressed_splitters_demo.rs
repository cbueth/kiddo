//! Small runnable tour of the `compressed_splitters` prototype.
//!
//! Run with:
//! `cargo run --example compressed_splitters_demo --features compressed_splitters`
//!
//! This is the standalone demo store, not a `KdTree` stem strategy. It shows the
//! N32/BH4 layout, the block size, and that whole-block descent agrees with a
//! level-at-a-time reference walk.

use kiddo::compressed_splitters::{CompressedSplitters, OrderedKeyCoord};

fn next_u64(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    *state
}

fn main() {
    let mut state = 0x1234_5678_9abc_def0u64;
    let f64_points: Vec<[f64; 2]> = (0..1_024)
        .map(|_| {
            let x = ((next_u64(&mut state) % 2_001) as f64 - 1_000.0) * 0.25;
            let y = ((next_u64(&mut state) % 1_571) as f64 - 785.0) * 0.5;
            [x, y]
        })
        .collect();

    let f64_store = CompressedSplitters::<f64, 2, 4>::build(&f64_points, 8).expect("build f64");
    print_layout("f64 2D", &f64_store);
    for query in [[0.0, 0.0], [250.0, -100.0], [1e9, -1e9]] {
        let block = f64_store.get_leaf_idx(&query).expect("query");
        let scalar = f64_store.scalar_leaf_idx(&query).expect("query");
        println!("  query {query:?} -> leaf {block} (scalar {scalar})");
    }

    let mut state = 0xdead_beef_cafe_babeu64;
    let u32_points: Vec<[u32; 3]> = (0..2_048)
        .map(|_| {
            [
                (next_u64(&mut state) % 100_000) as u32,
                (next_u64(&mut state) % 250_000) as u32,
                (next_u64(&mut state) % 500_000) as u32,
            ]
        })
        .collect();

    let u32_store = CompressedSplitters::<u32, 3, 4>::build(&u32_points, 16).expect("build u32");
    print_layout("u32 3D", &u32_store);
    for query in [[0, 0, 0], [50_000, 125_000, 250_000]] {
        let block = u32_store.get_leaf_idx(&query).expect("query");
        let scalar = u32_store.scalar_leaf_idx(&query).expect("query");
        println!("  query {query:?} -> leaf {block} (scalar {scalar})");
    }
}

fn print_layout<A: OrderedKeyCoord, const K: usize>(
    label: &str,
    store: &CompressedSplitters<A, K, 4>,
) {
    let fanout = store.block_fanout();
    println!("\n{label}");
    println!("  fanout:        {fanout} ({}-byte block)", fanout * 4);
    println!("  padded leaves: {}", store.leaf_count());
    println!("  max stem level: {}", store.max_stem_level());
    println!(
        "  key slots:     {} ({} bytes, incl. padding lanes)",
        store.slot_count(),
        store.slot_count() * std::mem::size_of::<u32>()
    );
    if !store.keys().is_empty() {
        println!("  first block:   {:?}", &store.keys()[..fanout]);
    }
}
