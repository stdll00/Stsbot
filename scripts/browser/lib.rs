//! One simulator episode, used only to generate a policy trace for analysis.
use std::cell::RefCell;
use sts_env::{
    EnvConfig, buffers::RingStore, game::EnvGame, slot::EnvSlot,
    sts::{CHARACTER_NAMES, Episode, StsConfig, StsGame},
};

struct Run {
    slot: EnvSlot<StsGame>,
    cfg: EnvConfig,
    pool: StsConfig,
    ring: RingStore,
    packed: Vec<u8>,
    branches: Vec<EnvSlot<StsGame>>,
    requests: Vec<[i32; 3]>,
}

thread_local! {
    static RUN: RefCell<Option<Run>> = const { RefCell::new(None) };
}

#[unsafe(no_mangle)]
pub extern "C" fn start(seed: u64, hero: u32) {
    let cfg = EnvConfig {
        decision_cap: 3000, turn_cap: 30, stall_turns: 20, turn_stall_plays: 15,
        stall_best: true, revive_turn_cap: 50, caps_lose: true,
        ..Default::default()
    };
    let sts = StsConfig {
        episode: Episode::Run, neow_fraction: 1.0, neow_ascension: vec![20],
        final_act: Some(true), free_kill: true, gold_escrow: true,
        ..Default::default()
    }.with_character(CHARACTER_NAMES[hero as usize].1);
    let mut slot = EnvSlot::new(0, 2026, &sts);
    let mut ring = RingStore::new(1, 1);
    slot.set_seed_queue(&[seed]);
    slot.start_episode(&mut ring.obs.block().row(0), &cfg).unwrap();
    assert_eq!(slot.seed(), seed);
    RUN.with(|cell| *cell.borrow_mut() = Some(Run {
        slot, cfg, pool: StsGame::pool_config(&sts), ring, packed: Vec::new(),
        branches: Vec::new(), requests: Vec::new(),
    }));
}

// One row per active branch: stable branch index, legal action, public sampling
// seed on the first step (-1 to continue). No slot ever advances the live game.
#[unsafe(no_mangle)]
pub extern "C" fn requests(n: usize) -> *mut [i32; 3] {
    RUN.with(|cell| {
        let mut state = cell.borrow_mut();
        let r = state.as_mut().unwrap();
        r.requests.resize(n, [0; 3]);
        r.requests.as_mut_ptr()
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn rollout() -> *const u8 {
    RUN.with(|cell| {
        let mut state = cell.borrow_mut();
        let r = state.as_mut().unwrap();
        let n = r.requests.len();
        while r.branches.len() < n {
            r.branches.push(EnvSlot::new(r.branches.len() as u64, 2026, &r.pool));
        }
        let mut block = RingStore::new(1, n);
        let mut view = block.view();
        let mut rows = view.slot(0, None).0;
        for (i, &[index, action, seed]) in r.requests.iter().enumerate() {
            let branch = &mut r.branches[index as usize];
            if seed >= 0 {
                branch.copy_episode_from(&r.slot);
                if branch.determinize(seed as u64).is_err() {
                    // Some hidden intents cannot be resampled. Fall back to the actor.
                    return std::ptr::null();
                }
            }
            assert!(branch.is_legal(action));
            branch.step_leaf(action, &mut rows.row(i), &r.cfg);
        }
        assert!(block.error_code.iter().chain(&block.truncated).all(|&x| x == 0));
        r.packed.clear();
        block.obs.for_each_bytes(|data| r.packed.extend_from_slice(data));
        for event in block.events {
            r.packed.extend_from_slice(&event.to_le_bytes());
        }
        r.packed.extend_from_slice(&block.terminated);
        r.packed.as_ptr()
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn observe() -> *const u8 {
    RUN.with(|cell| {
        let mut state = cell.borrow_mut();
        let r = state.as_mut().unwrap();
        r.packed.clear();
        r.ring.obs.for_each_bytes(|bytes| r.packed.extend_from_slice(bytes));
        r.packed.as_ptr()
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn step(action: i32) -> bool {
    RUN.with(|cell| {
        let mut state = cell.borrow_mut();
        let r = state.as_mut().unwrap();
        let mut ring = r.ring.view();
        let mut row = ring.slot(0, None).0;
        assert!(r.slot.is_legal(action));
        r.slot.step_no_reset(action, &mut row.row(0), &r.cfg).unwrap()
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn events() -> *const i32 {
    RUN.with(|cell| cell.borrow().as_ref().unwrap().ring.events.as_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn stats() -> *const i32 {
    RUN.with(|cell| cell.borrow().as_ref().unwrap().ring.ep_stats.as_ptr())
}
