/// Returns an error if the condition is not satisfied.
#[macro_export]
macro_rules! ensure {
    ($condition:expr, $error:expr $(,)?) => {
        if !($condition) {
            return Err($error);
        }
    };
}

/// Returns the specified value if the condition is true.
#[macro_export]
macro_rules! return_if {
    ($condition:expr, $value:expr $(,)?) => {
        if $condition {
            return $value;
        }
    };
}
