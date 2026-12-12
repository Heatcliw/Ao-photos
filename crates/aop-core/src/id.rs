//! Type-safe identifiers for AO Photo.

use crate::{AopError, AopResult};
use std::fmt;

macro_rules! define_id {
    ($name:ident, $test:ident) => {
        #[repr(transparent)]
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
        pub struct $name(u32);

        impl $name {
            pub const INVALID: u32 = 0;
            pub const MIN: u32 = 1;
            pub const MAX: u32 = u32::MAX;

            pub const fn new(value: u32) -> AopResult<Self> {
                match value {
                    Self::INVALID => Err(AopError::InvalidId),
                    _ => Ok(Self(value)),
                }
            }

            pub const fn get(self) -> u32 {
                self.0
            }
        }

        impl TryFrom<u32> for $name {
            type Error = AopError;

            fn try_from(value: u32) -> AopResult<Self> {
                Self::new(value)
            }
        }

        impl From<$name> for u32 {
            fn from(value: $name) -> Self {
                value.get()
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "{}({})", stringify!($name), self.0)
            }
        }

        #[cfg(test)]
        mod $test {

            use super::*;

            #[test]
            fn valid_id() {
                let id = $name::new(42).unwrap();
                assert_eq!(id.get(), 42);
            }

            #[test]
            fn invalid_id() {
                let id = $name::new(0);
                assert_eq!(id, Err(AopError::InvalidId));
            }

            #[test]
            fn max_id() {
                let id = $name::new(u32::MAX).unwrap();
                assert_eq!(id.get(), u32::MAX);
            }

            #[test]
            fn conversion() {
                let id = $name::try_from(125).unwrap();
                let raw = u32::from(id);
                assert_eq!(raw, 125);
            }

            #[test]
            fn display() {
                let id = $name::new(100).unwrap();
                assert_eq!(id.to_string(), concat!(stringify!($name), "(100)"));
            }
        }
    };
}

define_id!(GeneId, gene_tests);
define_id!(GroupId, group_tests);
define_id!(TensorId, tensor_tests);
define_id!(ConnectionId, connection_tests);
define_id!(BlockId, block_tests);
define_id!(TaskId, task_tests);
define_id!(RequestId, request_tests);
define_id!(ResourceId, resource_tests);
