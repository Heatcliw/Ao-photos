//! Tensor memory layout and stride management.

use super::TensorShape;
use crate::error::{AopError, AopResult};
use crate::{ensure, return_if};

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TensorLayout {
    shape: TensorShape,
    strides: Vec<usize>,
    offset: usize,
}

impl TensorLayout {
    /// Creates a contiguous row-major tensor layout.
    pub fn contiguous(shape: TensorShape) -> AopResult<Self> {
        let mut strides = vec![0; shape.rank()];
        let mut stride: usize = 1;

        return_if!(
            shape.is_empty(),
            Ok(Self {
                shape,
                strides,
                offset: 0,
            })
        );

        for i in (0..shape.rank()).rev() {
            let dim = shape.dims()[i];

            strides[i] = stride;

            ensure!(stride <= usize::MAX / dim, AopError::InvalidParameter);

            stride *= dim;
        }

        Ok(Self {
            shape,
            strides,
            offset: 0,
        })
    }

    /// Creates a custom tensor memory layout.
    pub fn new(shape: TensorShape, strides: Vec<usize>, offset: usize) -> AopResult<Self> {
        ensure!(shape.rank() == strides.len(), AopError::InvalidParameter);

        let layout = Self {
            shape,
            strides,
            offset,
        };

        layout.required_len()?;

        Ok(layout)
    }

    /// Returns the tensor shape.
    pub fn shape(&self) -> &TensorShape {
        &self.shape
    }

    /// Returns the tensor strides.
    pub fn strides(&self) -> &[usize] {
        self.strides.as_slice()
    }

    /// Returns the storage offset in elements.
    pub const fn offset(&self) -> usize {
        self.offset
    }

    /// Returns the number of tensor dimensions.
    pub fn rank(&self) -> usize {
        self.shape.rank()
    }

    /// Returns the total number of tensor elements.
    pub fn numel(&self) -> usize {
        self.shape.numel()
    }

    /// Checks whether the layout is row-major contiguous.
    pub fn is_contiguous(&self) -> bool {
        return_if!(self.shape.is_empty(), true);

        let mut expected: usize = 1;

        for i in (0..self.rank()).rev() {
            let dim = self.shape.dims()[i];

            return_if!(dim > 1 && self.strides[i] != expected, false);

            expected *= dim;
        }

        true
    }

    /// Converts tensor coordinates into a storage index.
    pub fn index(&self, indices: &[usize]) -> AopResult<usize> {
        ensure!(indices.len() == self.rank(), AopError::InvalidParameter);

        ensure!(!self.shape.is_empty(), AopError::InvalidParameter);

        let mut index = self.offset;

        for ((&coordinate, &dim), &stride) in
            indices.iter().zip(self.shape.dims()).zip(self.strides())
        {
            ensure!(coordinate < dim, AopError::InvalidParameter);

            ensure!(
                stride == 0 || coordinate <= usize::MAX / stride,
                AopError::InvalidParameter
            );

            let step = coordinate * stride;

            ensure!(index <= usize::MAX - step, AopError::InvalidParameter);

            index += step;
        }

        Ok(index)
    }

    /// Returns the minimum required storage length in elements.
    pub fn required_len(&self) -> AopResult<usize> {
        return_if!(self.shape.is_empty(), Ok(0));

        let mut max_index = self.offset;

        for (&dim, &stride) in self.shape.dims().iter().zip(self.strides()) {
            let last = dim - 1;

            ensure!(
                stride == 0 || last <= usize::MAX / stride,
                AopError::InvalidParameter
            );

            let step = last * stride;

            ensure!(max_index <= usize::MAX - step, AopError::InvalidParameter);

            max_index += step;
        }

        ensure!(max_index < usize::MAX, AopError::InvalidParameter);

        Ok(max_index + 1)
    }

    /// Swaps two tensor axes.
    pub fn transpose(&self, axis_a: usize, axis_b: usize) -> AopResult<Self> {
        ensure!(
            axis_a < self.rank() && axis_b < self.rank(),
            AopError::InvalidParameter
        );

        let mut dims = self.shape.dims().to_vec();
        let mut strides = self.strides.clone();

        dims.swap(axis_a, axis_b);
        strides.swap(axis_a, axis_b);

        Self::new(TensorShape::new(dims)?, strides, self.offset)
    }

    /// Reorders tensor axes.
    pub fn permute(&self, axes: &[usize]) -> AopResult<Self> {
        ensure!(axes.len() == self.rank(), AopError::InvalidParameter);

        let mut visited = vec![false; self.rank()];
        let mut dims = Vec::with_capacity(self.rank());
        let mut strides = Vec::with_capacity(self.rank());

        for &axis in axes {
            ensure!(axis < self.rank(), AopError::InvalidParameter);

            ensure!(!visited[axis], AopError::InvalidParameter);

            visited[axis] = true;

            dims.push(self.shape.dims()[axis]);
            strides.push(self.strides[axis]);
        }

        Self::new(TensorShape::new(dims)?, strides, self.offset)
    }

    /// Reshapes a contiguous layout without copying data.
    pub fn reshape(&self, dims: Vec<usize>) -> AopResult<Self> {
        ensure!(self.is_contiguous(), AopError::UnsupportedOperation);

        let shape = self.shape.reshape(dims)?;
        let mut layout = Self::contiguous(shape)?;

        layout.offset = self.offset;
        layout.required_len()?;

        Ok(layout)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contiguous() {
        let mut layout =
            TensorLayout::contiguous(TensorShape::new(vec![2, 3, 4]).unwrap()).unwrap();

        assert_eq!(layout.shape.dims(), &[2, 3, 4]);
        assert_eq!(layout.strides, &[12, 4, 1]);
        assert_eq!(layout.offset, 0);

        // Scalar.
        layout = TensorLayout::contiguous(TensorShape::new(vec![]).unwrap()).unwrap();

        assert_eq!(layout.strides, &[]);

        // Vector.
        layout = TensorLayout::contiguous(TensorShape::new(vec![128]).unwrap()).unwrap();

        assert_eq!(layout.strides, &[1]);

        // Empty tensor.
        layout = TensorLayout::contiguous(TensorShape::new(vec![3, 0, 128]).unwrap()).unwrap();

        assert_eq!(layout.strides, &[0, 0, 0]);

        // 2K RGB tensor.
        layout = TensorLayout::contiguous(TensorShape::new(vec![3, 2048, 2048]).unwrap()).unwrap();

        assert_eq!(layout.strides, &[4_194_304, 2048, 1]);

        // Maximum dimension.
        layout = TensorLayout::contiguous(TensorShape::new(vec![usize::MAX]).unwrap()).unwrap();

        assert_eq!(layout.strides, &[1]);

        // Empty tensor with large dimensions.
        layout =
            TensorLayout::contiguous(TensorShape::new(vec![usize::MAX, 2, 0]).unwrap()).unwrap();

        assert_eq!(layout.strides, &[0, 0, 0]);
    }

    #[test]
    fn new() {
        let shape = TensorShape::new(vec![3, 4]).unwrap();

        let layout = TensorLayout::new(shape.clone(), vec![4, 1], 0).unwrap();

        assert_eq!(layout.strides(), &[4, 1]);

        // Invalid stride count.
        assert_eq!(
            TensorLayout::new(shape.clone(), vec![1], 0),
            Err(AopError::InvalidParameter)
        );

        // Stride multiplication overflow.
        assert_eq!(
            TensorLayout::new(shape.clone(), vec![usize::MAX, 1], 0,),
            Err(AopError::InvalidParameter)
        );

        // Offset overflow.
        assert_eq!(
            TensorLayout::new(shape, vec![4, 1], usize::MAX),
            Err(AopError::InvalidParameter)
        );

        // Scalar storage length overflow.
        assert_eq!(
            TensorLayout::new(TensorShape::new(vec![]).unwrap(), vec![], usize::MAX,),
            Err(AopError::InvalidParameter)
        );
    }

    #[test]
    fn shape() {
        let layout = TensorLayout::contiguous(TensorShape::new(vec![3, 4]).unwrap()).unwrap();

        assert_eq!(layout.shape().dims(), &[3, 4]);
    }

    #[test]
    fn strides() {
        let layout = TensorLayout::contiguous(TensorShape::new(vec![2, 3, 4]).unwrap()).unwrap();

        assert_eq!(layout.strides(), &[12, 4, 1]);
    }

    #[test]
    fn offset() {
        let mut layout = TensorLayout::contiguous(TensorShape::new(vec![3, 4]).unwrap()).unwrap();

        assert_eq!(layout.offset(), 0);

        layout = TensorLayout::new(TensorShape::new(vec![3, 4]).unwrap(), vec![4, 1], 16).unwrap();

        assert_eq!(layout.offset(), 16);
    }

    #[test]
    fn rank() {
        let mut layout =
            TensorLayout::contiguous(TensorShape::new(vec![2, 3, 4]).unwrap()).unwrap();

        assert_eq!(layout.rank(), 3);

        layout = TensorLayout::contiguous(TensorShape::new(vec![]).unwrap()).unwrap();

        assert_eq!(layout.rank(), 0);
    }

    #[test]
    fn numel() {
        let mut layout =
            TensorLayout::contiguous(TensorShape::new(vec![2, 3, 4]).unwrap()).unwrap();

        assert_eq!(layout.numel(), 24);

        layout = TensorLayout::contiguous(TensorShape::new(vec![]).unwrap()).unwrap();

        assert_eq!(layout.numel(), 1);

        layout = TensorLayout::contiguous(TensorShape::new(vec![3, 0, 128]).unwrap()).unwrap();

        assert_eq!(layout.numel(), 0);
    }

    #[test]
    fn is_contiguous() {
        let mut layout = TensorLayout::contiguous(TensorShape::new(vec![3, 4]).unwrap()).unwrap();

        assert!(layout.is_contiguous());

        // Transposed layout.
        layout = layout.transpose(0, 1).unwrap();

        assert!(!layout.is_contiguous());

        // Empty tensor.
        layout = TensorLayout::contiguous(TensorShape::new(vec![3, 0, 128]).unwrap()).unwrap();

        assert!(layout.is_contiguous());

        // Scalar.
        layout = TensorLayout::contiguous(TensorShape::new(vec![]).unwrap()).unwrap();

        assert!(layout.is_contiguous());

        // Singleton dimension with arbitrary stride.
        layout = TensorLayout::new(TensorShape::new(vec![1, 4]).unwrap(), vec![100, 1], 0).unwrap();

        assert!(layout.is_contiguous());

        // Broadcast layout.
        layout = TensorLayout::new(TensorShape::new(vec![3, 4]).unwrap(), vec![0, 1], 0).unwrap();

        assert!(!layout.is_contiguous());
    }

    #[test]
    fn index() {
        let mut layout = TensorLayout::contiguous(TensorShape::new(vec![3, 4]).unwrap()).unwrap();

        assert_eq!(layout.index(&[0, 0]), Ok(0));
        assert_eq!(layout.index(&[1, 1]), Ok(5));
        assert_eq!(layout.index(&[2, 3]), Ok(11));

        // Invalid coordinates.
        assert_eq!(layout.index(&[3, 0]), Err(AopError::InvalidParameter));

        assert_eq!(layout.index(&[0]), Err(AopError::InvalidParameter));

        // Custom offset.
        layout = TensorLayout::new(TensorShape::new(vec![3, 4]).unwrap(), vec![4, 1], 16).unwrap();

        assert_eq!(layout.index(&[1, 1]), Ok(21));

        // Scalar.
        layout = TensorLayout::contiguous(TensorShape::new(vec![]).unwrap()).unwrap();

        assert_eq!(layout.index(&[]), Ok(0));

        // Empty tensor.
        layout = TensorLayout::contiguous(TensorShape::new(vec![0, 4]).unwrap()).unwrap();

        assert_eq!(layout.index(&[0, 0]), Err(AopError::InvalidParameter));
    }

    #[test]
    fn required_len() {
        let mut layout = TensorLayout::contiguous(TensorShape::new(vec![3, 4]).unwrap()).unwrap();

        assert_eq!(layout.required_len(), Ok(12));

        // Offset.
        layout = TensorLayout::new(TensorShape::new(vec![3, 4]).unwrap(), vec![4, 1], 16).unwrap();

        assert_eq!(layout.required_len(), Ok(28));

        // Non-contiguous layout.
        layout = TensorLayout::new(TensorShape::new(vec![3, 4]).unwrap(), vec![8, 1], 0).unwrap();

        assert_eq!(layout.required_len(), Ok(20));

        // Broadcast layout.
        layout = TensorLayout::new(TensorShape::new(vec![3, 4]).unwrap(), vec![0, 1], 0).unwrap();

        assert_eq!(layout.required_len(), Ok(4));

        // Scalar.
        layout = TensorLayout::contiguous(TensorShape::new(vec![]).unwrap()).unwrap();

        assert_eq!(layout.required_len(), Ok(1));

        // Empty tensor.
        layout = TensorLayout::contiguous(TensorShape::new(vec![3, 0, 128]).unwrap()).unwrap();

        assert_eq!(layout.required_len(), Ok(0));

        // Maximum storage length.
        layout = TensorLayout::contiguous(TensorShape::new(vec![usize::MAX]).unwrap()).unwrap();

        assert_eq!(layout.required_len(), Ok(usize::MAX));
    }

    #[test]
    fn transpose() {
        let layout = TensorLayout::contiguous(TensorShape::new(vec![3, 4]).unwrap()).unwrap();

        let transposed = layout.transpose(0, 1).unwrap();

        assert_eq!(transposed.shape().dims(), &[4, 3]);
        assert_eq!(transposed.strides(), &[1, 4]);
        assert_eq!(transposed.numel(), 12);

        assert_eq!(transposed.index(&[3, 2]), layout.index(&[2, 3]));

        // Same axis.
        assert_eq!(layout.transpose(0, 0), Ok(layout.clone()));

        // Invalid axis.
        assert_eq!(layout.transpose(0, 2), Err(AopError::InvalidParameter));

        // Original layout remains unchanged.
        assert_eq!(layout.shape().dims(), &[3, 4]);
    }

    #[test]
    fn permute() {
        let layout = TensorLayout::contiguous(TensorShape::new(vec![2, 3, 4]).unwrap()).unwrap();

        let permuted = layout.permute(&[2, 0, 1]).unwrap();

        assert_eq!(permuted.shape().dims(), &[4, 2, 3]);
        assert_eq!(permuted.strides(), &[1, 12, 4]);
        assert_eq!(permuted.numel(), 24);

        assert_eq!(permuted.index(&[3, 1, 2]), layout.index(&[1, 2, 3]));

        // Identity permutation.
        assert_eq!(layout.permute(&[0, 1, 2]), Ok(layout.clone()));

        // Duplicate axis.
        assert_eq!(layout.permute(&[0, 0, 2]), Err(AopError::InvalidParameter));

        // Invalid axis.
        assert_eq!(layout.permute(&[0, 1, 3]), Err(AopError::InvalidParameter));

        // Invalid rank.
        assert_eq!(layout.permute(&[0, 1]), Err(AopError::InvalidParameter));
    }

    #[test]
    fn reshape() {
        let mut layout = TensorLayout::contiguous(TensorShape::new(vec![3, 4]).unwrap()).unwrap();

        let reshaped = layout.reshape(vec![2, 6]).unwrap();

        assert_eq!(reshaped.shape().dims(), &[2, 6]);
        assert_eq!(reshaped.strides(), &[6, 1]);
        assert_eq!(reshaped.numel(), 12);

        // Invalid element count.
        assert_eq!(layout.reshape(vec![2, 5]), Err(AopError::InvalidParameter));

        // Non-contiguous layout.
        layout = layout.transpose(0, 1).unwrap();

        assert_eq!(
            layout.reshape(vec![12]),
            Err(AopError::UnsupportedOperation)
        );

        // Preserve offset.
        layout = TensorLayout::new(TensorShape::new(vec![3, 4]).unwrap(), vec![4, 1], 16).unwrap();

        let reshaped = layout.reshape(vec![12]).unwrap();

        assert_eq!(reshaped.offset(), 16);
        assert_eq!(reshaped.strides(), &[1]);

        // Scalar reshape.
        layout = TensorLayout::contiguous(TensorShape::new(vec![]).unwrap()).unwrap();

        assert_eq!(layout.reshape(vec![1]).unwrap().shape().dims(), &[1]);

        // Empty tensor reshape.
        layout = TensorLayout::contiguous(TensorShape::new(vec![3, 0, 128]).unwrap()).unwrap();

        assert_eq!(layout.reshape(vec![0, 256]).unwrap().strides(), &[0, 0]);
    }
}
