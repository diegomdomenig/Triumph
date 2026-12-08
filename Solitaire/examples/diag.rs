use klondike_bot::{rng::Rng, solver::{Solver, IdSet}, state::State};
fn main() {
    std::thread::Builder::new().stack_size(512 << 20).spawn(|| {
        for seed in [35u64, 73, 1000, 1003, 1004, 1005] {
            let mut perm = [0u8; 52];
            for i in 0..52 { perm[i] = i as u8; }
            Rng::new(seed).shuffle(&mut perm);
            let s = State::deal(&perm);
            let mut solver = Solver::new();
            solver.diag = Some(IdSet::default());
            let r = solver.solve(&s, 3_000_000, None);
            println!("seed {seed}: {:?} nodes {} abstract {}", r, solver.total_nodes, solver.diag.as_ref().unwrap().len());
        }
    }).unwrap().join().unwrap();
}
