//! Common data types for AO Photo.

use std::fmt;

#[repr(u8)]
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DataType {
    F64,
    #[default]
    F32,
    F16,
    BF16,
    I64,
    I32,
    I16,
    I8,
    U8,
    Bool,
}
impl DataType {
    pub const fn size_bytes(self) -> usize {
        match self {
            Self::F64 | Self::I64 => 8,
            Self::F32 | Self::I32 => 4,
            Self::F16 | Self::BF16 | Self::I16 => 2,
            Self::U8 | Self::I8 | Self::Bool => 1,
        }
    }
    pub const fn size_bits(self) -> usize {
        self.size_bytes() * 8
    }
    pub const fn is_float(self) -> bool {
        matches!(self, Self::F64 | Self::F32 | Self::F16 | Self::BF16)
    }
    pub const fn is_integer(self) -> bool {
        matches!(
            self,
            Self::I64 | Self::I32 | Self::I16 | Self::I8 | Self::U8
        )
    }
    pub const fn is_signed(self) -> bool {
        self.is_float() || matches!(self, Self::I64 | Self::I32 | Self::I16 | Self::I8)
    }
    pub const fn is_bool(self) -> bool {
        matches!(self, Self::Bool)
    }
}

impl fmt::Display for DataType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Self::F64 => "f64",
            Self::I64 => "i64",
            Self::F32 => "f32",
            Self::I32 => "i32",
            Self::F16 => "f16",
            Self::I16 => "i16",
            Self::U8 => "u8",
            Self::I8 => "i8",
            Self::BF16 => "bf16",
            Self::Bool => "bool",
        };

        f.write_str(name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn size_bytes() {
        assert_eq!(DataType::F64.size_bytes(), 8);
        assert_eq!(DataType::I64.size_bytes(), 8);
        assert_eq!(DataType::F32.size_bytes(), 4);
        assert_eq!(DataType::I32.size_bytes(), 4);
        assert_eq!(DataType::F16.size_bytes(), 2);
        assert_eq!(DataType::I16.size_bytes(), 2);
        assert_eq!(DataType::U8.size_bytes(), 1);
        assert_eq!(DataType::I8.size_bytes(), 1);
        assert_eq!(DataType::BF16.size_bytes(), 2);
        assert_eq!(DataType::Bool.size_bytes(), 1);
    }
    #[test]
    fn size_bits() {
        assert_eq!(DataType::F64.size_bits(), 64);
        assert_eq!(DataType::I64.size_bits(), 64);
        assert_eq!(DataType::F32.size_bits(), 32);
        assert_eq!(DataType::I32.size_bits(), 32);
        assert_eq!(DataType::F16.size_bits(), 16);
        assert_eq!(DataType::I16.size_bits(), 16);
        assert_eq!(DataType::I8.size_bits(), 8);
        assert_eq!(DataType::U8.size_bits(), 8);
        assert_eq!(DataType::BF16.size_bits(), 16);
        assert_eq!(DataType::Bool.size_bits(), 8);
    }
    #[test]
    fn is_float() {
        // Floating-point types
        assert!(DataType::F64.is_float());
        assert!(DataType::F32.is_float());
        assert!(DataType::F16.is_float());
        assert!(DataType::BF16.is_float());

        // Non-floating-point types
        assert!(!DataType::I64.is_float());
        assert!(!DataType::I32.is_float());
        assert!(!DataType::I16.is_float());
        assert!(!DataType::I8.is_float());
        assert!(!DataType::U8.is_float());
        assert!(!DataType::Bool.is_float());
    }
    #[test]
    fn is_integer() {
        // Floating-point types
        assert!(!DataType::F64.is_integer());
        assert!(!DataType::F32.is_integer());
        assert!(!DataType::F16.is_integer());
        assert!(!DataType::BF16.is_integer());

        // Non-floating-point types
        assert!(DataType::I64.is_integer());
        assert!(DataType::I32.is_integer());
        assert!(DataType::I16.is_integer());
        assert!(DataType::I8.is_integer());
        assert!(DataType::U8.is_integer());
        assert!(!DataType::Bool.is_integer());
    }
    #[test]
    fn is_signed() {
        // Floating-point types
        assert!(DataType::F64.is_signed());
        assert!(DataType::F32.is_signed());
        assert!(DataType::F16.is_signed());
        assert!(DataType::BF16.is_signed());

        // Non-floating-point types
        assert!(DataType::I64.is_signed());
        assert!(DataType::I32.is_signed());
        assert!(DataType::I16.is_signed());
        assert!(DataType::I8.is_signed());
        assert!(!DataType::U8.is_signed());
        assert!(!DataType::Bool.is_signed());
    }
    #[test]
    fn is_bool() {
        // Floating-point types
        assert!(!DataType::F64.is_bool());
        assert!(!DataType::F32.is_bool());
        assert!(!DataType::F16.is_bool());
        assert!(!DataType::BF16.is_bool());

        // Non-floating-point types
        assert!(!DataType::I64.is_bool());
        assert!(!DataType::I32.is_bool());
        assert!(!DataType::I16.is_bool());
        assert!(!DataType::I8.is_bool());
        assert!(!DataType::U8.is_bool());
        assert!(DataType::Bool.is_bool());
    }
    #[test]
    fn default() {
        let dt = DataType::default();
        assert_eq!(dt, DataType::F32)
    }
    #[test]
    fn display() {
        assert_eq!(DataType::F64.to_string(), "f64");
        assert_eq!(DataType::I64.to_string(), "i64");
        assert_eq!(DataType::F32.to_string(), "f32");
        assert_eq!(DataType::I32.to_string(), "i32");
        assert_eq!(DataType::F16.to_string(), "f16");
        assert_eq!(DataType::I16.to_string(), "i16");
        assert_eq!(DataType::I8.to_string(), "i8");
        assert_eq!(DataType::U8.to_string(), "u8");
        assert_eq!(DataType::BF16.to_string(), "bf16");
        assert_eq!(DataType::Bool.to_string(), "bool");
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Device {
    #[default]
    Cpu,
    Cuda(u32),
}
impl Device {
    pub const fn is_cpu(self) -> bool {
        matches!(self, Self::Cpu)
    }
    pub const fn is_cuda(self) -> bool {
        matches!(self, Self::Cuda(_))
    }
    pub const fn cuda_index(self) -> Option<u32> {
        match self {
            Self::Cpu => None,
            Self::Cuda(index) => Some(index),
        }
    }
}
impl fmt::Display for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cpu => f.write_str("cpu"),
            Self::Cuda(index) => write!(f, "cuda:{}", index),
        }
    }
}

#[cfg(test)]
mod device_tests {
    use super::*;

    #[test]
    fn is_cpu() {
        assert!(Device::Cpu.is_cpu());
        assert!(!Device::Cuda(0).is_cpu());
        assert!(!Device::Cuda(1).is_cpu());
    }

    #[test]
    fn is_cuda() {
        assert!(!Device::Cpu.is_cuda());
        assert!(Device::Cuda(0).is_cuda());
        assert!(Device::Cuda(1).is_cuda());
    }

    #[test]
    fn cuda_index() {
        assert_eq!(Device::Cpu.cuda_index(), None);
        assert_eq!(Device::Cuda(0).cuda_index(), Some(0));
        assert_eq!(Device::Cuda(1).cuda_index(), Some(1));
        assert_eq!(Device::Cuda(u32::MAX).cuda_index(), Some(u32::MAX));
    }

    #[test]
    fn default() {
        assert_eq!(Device::default(), Device::Cpu);
    }

    #[test]
    fn display() {
        assert_eq!(Device::Cpu.to_string(), "cpu");
        assert_eq!(Device::Cuda(0).to_string(), "cuda:0");
        assert_eq!(Device::Cuda(1).to_string(), "cuda:1");
    }
}
