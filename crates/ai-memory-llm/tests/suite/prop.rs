//! The runner of the generated tests. Its crate ships no test binary, so its own
//! test is here.

use std::panic::catch_unwind;

use ai_memory_test_support::prop::check;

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
