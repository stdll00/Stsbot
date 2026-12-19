//! One simulator episode, used only to generate a policy trace for analysis.
use std::cell::RefCell;
use sts_env::{
    EnvConfig, buffers::RingStore, slot::EnvSlot,
    sts::{CHARACTER_NAMES, Episode, StsConfig, StsGame},
};

struct Run {
    slot: EnvSlot<StsGame>,
    cfg: EnvConfig,
    ring: RingStore,
    packed: Vec<u8>,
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
    RUN.with(|cell| *cell.borrow_mut() = Some(Run { slot, cfg, ring, packed: Vec::new() }));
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
