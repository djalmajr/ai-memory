//! A small seeded property runner.
//!
//! `tear-pbt` cannot enter as a dev-dependency yet: `deny.toml` refuses its git
//! source. The shape here is the one it uses (a tape of choices, a property
//! over a generator, a shrinker), so a property moves by changing its draws.
//! `ai-memory-llm` has the same file.
//!
//! Runs are deterministic. A failure prints the seed, the case and the
//! smallest input found; `PROPERTY_SEED` and `PROPERTY_RUNS` repeat it or
//! search longer.

use std::panic::{AssertUnwindSafe, catch_unwind};

const DEFAULT_SEED: u64 = 0x7EA2_0001;
const SHRINK_ATTEMPTS: usize = 3_000;

/// The choices of one case. The lower a choice, the simpler the input.
pub(crate) struct Gen {
    tape: Vec<u64>,
    at: usize,
    /// `None` while replaying: past the end of the tape every choice is 0.
    random: Option<u64>,
}

impl Gen {
    /// A number below `limit`.
    pub(crate) fn below(&mut self, limit: usize) -> usize {
        assert!(limit > 0, "an empty choice");
        let limit = limit as u64;
        let choice = match (self.tape.get(self.at), &mut self.random) {
            (Some(choice), _) => choice % limit,
            (None, Some(state)) => {
                let choice = next_random(state) % limit;
                self.tape.push(choice);
                choice
            }
            (None, None) => 0,
        };
        self.at += 1;
        choice as usize
    }

    /// True once in `times`; false is the simpler choice.
    pub(crate) fn once_in(&mut self, times: usize) -> bool {
        self.below(times) == times - 1
    }

    pub(crate) fn pick<'a, T: ?Sized>(&mut self, options: &[&'a T]) -> &'a T {
        options[self.below(options.len())]
    }
}

/// `SplitMix64`.
fn next_random(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut mixed = *state;
    mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    mixed ^ (mixed >> 31)
}

fn setting(name: &str) -> Option<u64> {
    let value = std::env::var(name).ok()?;
    Some(
        value
            .parse()
            .unwrap_or_else(|_| panic!("{name} is not a number: {value}")),
    )
}

/// Run `property` on `runs` generated cases. An `Err` or a panic fails it.
pub(crate) fn check(name: &str, runs: u64, property: impl Fn(&mut Gen) -> Result<(), String>) {
    let seed = setting("PROPERTY_SEED").unwrap_or(DEFAULT_SEED);
    let runs = setting("PROPERTY_RUNS").unwrap_or(runs);
    let run = |generator: &mut Gen| {
        catch_unwind(AssertUnwindSafe(|| property(generator))).unwrap_or_else(|panic| {
            let text = panic
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| panic.downcast_ref::<&str>().copied());
            Err(format!("panicked: {}", text.unwrap_or("no message")))
        })
    };
    let started = std::time::Instant::now();
    for case in 0..runs {
        let mut state = seed ^ case.wrapping_mul(0xD6E8_FEB8_6659_FD93);
        next_random(&mut state);
        let mut generator = Gen {
            tape: Vec::new(),
            at: 0,
            random: Some(state),
        };
        if let Err(first) = run(&mut generator) {
            let (tape, smallest) = shrink(generator.tape, first, &run);
            panic!(
                "{name} failed at case {case}; repeat with PROPERTY_SEED={seed} \
                 PROPERTY_RUNS={}\n{smallest}\nchoices: {tape:?}",
                case + 1
            );
        }
    }
    println!(
        "{name}: {runs} cases in {:?}, seed {seed}",
        started.elapsed()
    );
}

/// Drop and lower choices while the property still fails.
fn shrink(
    mut tape: Vec<u64>,
    mut failure: String,
    run: &impl Fn(&mut Gen) -> Result<(), String>,
) -> (Vec<u64>, String) {
    let mut attempts = 0;
    let mut try_tape = |candidate: &[u64]| {
        attempts += 1;
        let mut generator = Gen {
            tape: candidate.to_vec(),
            at: 0,
            random: None,
        };
        (attempts <= SHRINK_ATTEMPTS)
            .then(|| run(&mut generator).err())
            .flatten()
    };
    loop {
        let before = tape.clone();
        for size in [16, 8, 4, 2, 1] {
            let mut start = tape.len();
            while start > 0 {
                start = start.saturating_sub(size);
                let mut candidate = tape.clone();
                candidate.drain(start..(start + size).min(tape.len()));
                if let Some(smaller) = try_tape(&candidate) {
                    (tape, failure) = (candidate, smaller);
                }
            }
        }
        for at in 0..tape.len() {
            for lower in [0, tape[at] / 2, tape[at].saturating_sub(1)] {
                if lower < tape[at] {
                    let mut candidate = tape.clone();
                    candidate[at] = lower;
                    if let Some(smaller) = try_tape(&candidate) {
                        (tape, failure) = (candidate, smaller);
                    }
                }
            }
        }
        if tape == before {
            return (tape, failure);
        }
    }
}

#[test]
fn a_failure_is_found_and_shrunk_to_its_smallest_input() {
    let failure = catch_unwind(|| {
        check("sum below 50", 200, |g| {
            let numbers: Vec<usize> = (0..g.below(8)).map(|_| g.below(100)).collect();
            if numbers.iter().sum::<usize>() < 50 {
                Ok(())
            } else {
                Err(format!("{numbers:?}"))
            }
        });
    })
    .expect_err("the property is false");
    let report = failure.downcast_ref::<String>().unwrap();
    assert!(report.contains("PROPERTY_SEED="), "{report}");
    assert!(report.contains("\n[50]\n"), "{report}");
}
