//! This crate's integration tests. Every file here is a module of the lib's
//! test harness (see the `integration` module in `src/lib.rs`), so they cost
//! no extra binary; a new file must be declared below.

mod documentation;
mod graph;
mod health;
mod history_replay;
mod names;
mod operations;
mod pending;
mod recall_trace;
mod retrievals;
mod routes;
mod source_files;
mod transcribe;
mod workstreams;

#[cfg(feature = "management-ui")]
mod management;

mod assistant;
mod assistant_cases;
mod assistant_feedback;
mod assistant_images;
mod assistant_notices;
mod assistant_operations;
mod contextual;
mod distinct_projects;

mod dashboard_api;

mod design_tokens;

mod localization;

mod logout;
