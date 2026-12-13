//! AO Photo — foundational types and interfaces.

pub mod config;
pub mod error;
pub mod id;
mod macros;
pub mod tensor;
pub mod types;

pub use error::{AopError, AopResult};
