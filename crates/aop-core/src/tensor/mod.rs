//! Tensor structures and abstractions.

mod layout;
mod shape;
mod storage;

pub use layout::TensorLayout;
pub use shape::TensorShape;
pub use storage::TensorStorage;
