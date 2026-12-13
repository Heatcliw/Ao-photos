//! Tensor shape and dimension management.

use crate::error::{AopError, AopResult};
use crate::types::DataType;
use crate::{ensure, return_if};

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TensorShape {
    dims: Vec<usize>,
}
impl TensorShape {
    pub fn new(dims: Vec<usize>) -> AopResult<Self> {
        return_if!(dims.contains(&0), Ok(Self { dims }));

        let mut count: usize = 1;

        for &dim in &dims {
            count = count.checked_mul(dim).ok_or(AopError::InvalidParameter)?;
        }
        Ok(Self { dims })
    }
    pub fn dims(&self) -> &[usize] {
        self.dims.as_slice()
    }

    /// Returns the number of tensor dimensions.
    pub fn rank(&self) -> usize {
        self.dims.len()
    }

    pub fn numel(&self) -> usize {
        return_if!(self.is_empty(), 0);

        self.dims.iter().product()
    }

    pub fn size_bytes(&self, dtype: DataType) -> AopResult<usize> {
        self.numel()
            .checked_mul(dtype.size_bytes())
            .ok_or(AopError::InvalidParameter)
    }
    /// Returns true if the tensor has no dimensions.
    pub fn is_scalar(&self) -> bool {
        self.dims.is_empty()
    }

    /// Returns true if the tensor contains no elements.
    pub fn is_empty(&self) -> bool {
        self.dims.contains(&0)
    }
    /// Returns a new shape with the same number of elements.
    pub fn reshape(&self, dims: Vec<usize>) -> AopResult<Self> {
        let shape = TensorShape::new(dims)?;
        ensure!(self.numel() == shape.numel(), AopError::InvalidParameter);
        Ok(shape)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new() {
        // Valid dimensions.
        let dims = vec![1, 2, 34, 5, 67, 89];
        let shape = TensorShape::new(dims.clone());

        assert_eq!(shape.unwrap().dims, dims);

        // Scalar.
        assert!(TensorShape::new(vec![]).is_ok());

        // Empty tensor.
        assert!(TensorShape::new(vec![3, 0, 128]).is_ok());

        // Overflow.
        assert_eq!(
            TensorShape::new(vec![usize::MAX, 2]),
            Err(AopError::InvalidParameter)
        );

        // Empty tensor with potentially overflowing dimensions.
        assert!(TensorShape::new(vec![usize::MAX, 2, 0]).is_ok());
    }
    #[test]
    fn dims() {
        let mut shape = TensorShape::new(vec![3, 1080, 1920]).unwrap();
        assert_eq!(shape.dims(), &[3, 1080, 1920]);

        // Scalar.
        shape = TensorShape::new(vec![]).unwrap();
        assert_eq!(shape.dims(), &[]);

        // Empty tensor.
        shape = TensorShape::new(vec![3, 0, 128]).unwrap();
        assert_eq!(shape.dims(), &[3, 0, 128]);
    }
    #[test]
    fn rank() {
        let mut shape = TensorShape::new(vec![3, 1080, 1920]).unwrap();
        assert_eq!(shape.rank(), 3);

        shape = TensorShape::new(vec![]).unwrap();
        assert_eq!(shape.rank(), 0);

        shape = TensorShape::new(vec![3, 0, 128]).unwrap();
        assert_eq!(shape.rank(), 3);
    }
    #[test]
    fn numel() {
        let mut shape = TensorShape::new(vec![2, 3, 4]).unwrap();
        assert_eq!(shape.numel(), 24);

        // Scalar.
        shape = TensorShape::new(vec![]).unwrap();
        assert_eq!(shape.numel(), 1);

        // Empty tensor.
        shape = TensorShape::new(vec![3, 0, 128]).unwrap();
        assert_eq!(shape.numel(), 0);

        // 2K image tensor.
        shape = TensorShape::new(vec![3, 2048, 2048]).unwrap();
        assert_eq!(shape.numel(), 12_582_912);

        // Empty tensor with large dimensions.
        shape = TensorShape::new(vec![usize::MAX, 2, 0]).unwrap();
        assert_eq!(shape.numel(), 0);
    }
    #[test]
    fn size_bytes() {
        let mut shape = TensorShape::new(vec![2, 3, 4]).unwrap();

        assert_eq!(shape.size_bytes(DataType::F32), Ok(96));
        assert_eq!(shape.size_bytes(DataType::F16), Ok(48));

        // Scalar.
        shape = TensorShape::new(vec![]).unwrap();
        assert_eq!(shape.size_bytes(DataType::F32), Ok(4));

        // Empty tensor.
        shape = TensorShape::new(vec![3, 0, 128]).unwrap();
        assert_eq!(shape.size_bytes(DataType::F32), Ok(0));

        // 2K image tensor.
        shape = TensorShape::new(vec![3, 2048, 2048]).unwrap();
        assert_eq!(shape.size_bytes(DataType::F32), Ok(50_331_648));
        assert_eq!(shape.size_bytes(DataType::F16), Ok(25_165_824));
        assert_eq!(shape.size_bytes(DataType::U8), Ok(12_582_912));

        // Byte size overflow.
        shape = TensorShape::new(vec![usize::MAX]).unwrap();
        assert_eq!(
            shape.size_bytes(DataType::F32),
            Err(AopError::InvalidParameter)
        );
        assert_eq!(shape.size_bytes(DataType::U8), Ok(usize::MAX));
    }
    #[test]
    fn is_scalar() {
        let mut shape = TensorShape::new(vec![]).unwrap();
        assert!(shape.is_scalar());

        shape = TensorShape::new(vec![1]).unwrap();
        assert!(!shape.is_scalar());

        shape = TensorShape::new(vec![3, 2048, 2048]).unwrap();
        assert!(!shape.is_scalar());

        shape = TensorShape::new(vec![0]).unwrap();
        assert!(!shape.is_scalar());
    }

    #[test]
    fn is_empty() {
        let mut shape = TensorShape::new(vec![]).unwrap();
        assert!(!shape.is_empty());

        shape = TensorShape::new(vec![1]).unwrap();
        assert!(!shape.is_empty());

        shape = TensorShape::new(vec![3, 2048, 2048]).unwrap();
        assert!(!shape.is_empty());

        shape = TensorShape::new(vec![3, 0, 128]).unwrap();
        assert!(shape.is_empty());

        shape = TensorShape::new(vec![usize::MAX, 2, 0]).unwrap();
        assert!(shape.is_empty());
    }
    #[test]
    fn reshape() {
        let mut shape = TensorShape::new(vec![3, 4]).unwrap();

        // Valid reshape.
        assert_eq!(shape.reshape(vec![2, 6]).unwrap().dims(), &[2, 6]);

        // Invalid element count.
        assert_eq!(shape.reshape(vec![2, 5]), Err(AopError::InvalidParameter));

        // Overflow.
        assert_eq!(
            shape.reshape(vec![usize::MAX, 2]),
            Err(AopError::InvalidParameter)
        );

        // Original shape remains unchanged.
        assert_eq!(shape.dims(), &[3, 4]);

        // Scalar reshape.
        shape = TensorShape::new(vec![]).unwrap();
        assert_eq!(shape.reshape(vec![1]).unwrap().dims(), &[1]);

        // Reverse scalar reshape.
        shape = TensorShape::new(vec![1]).unwrap();
        assert_eq!(shape.reshape(vec![]).unwrap().dims(), &[]);

        // Empty tensor reshape.
        shape = TensorShape::new(vec![3, 0, 128]).unwrap();
        assert_eq!(shape.reshape(vec![0, 256]).unwrap().dims(), &[0, 256]);
    }
}
