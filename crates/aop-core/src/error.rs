//! Common error types for AO Photo.
use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AopError {
    InvalidParameter,
    InvalidState,
    InvalidId,
    NotInitialized,
    AlreadyInitialized,
    UnsupportedOperation,
    OutOfMemory,
    ResourceBusy,
    ResourceNotFound,
    InternalError,
}

pub type AopResult<T> = Result<T, AopError>;
impl fmt::Display for AopError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        macro_rules! fmt_error {
            ($error:ident) => {
                write!(f, "({})", stringify!($error))
            };
        }

        match self {
            Self::InvalidParameter => fmt_error!(InvalidParameter),
            Self::InvalidState => fmt_error!(InvalidState),
            Self::InvalidId => fmt_error!(InvalidId),
            Self::NotInitialized => fmt_error!(NotInitialized),
            Self::AlreadyInitialized => fmt_error!(AlreadyInitialized),
            Self::UnsupportedOperation => fmt_error!(UnsupportedOperation),
            Self::OutOfMemory => fmt_error!(OutOfMemory),
            Self::ResourceBusy => fmt_error!(ResourceBusy),
            Self::ResourceNotFound => fmt_error!(ResourceNotFound),
            Self::InternalError => fmt_error!(InternalError),
        }
    }
}

impl std::error::Error for AopError {}
