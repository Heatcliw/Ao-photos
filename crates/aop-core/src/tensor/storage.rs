
//! Tensor storage and physical memory management.

use crate::error::{AopError, AopResult};
use crate::types::{DataType, Device};
use crate::{ensure, return_if};

#[derive(Debug)]
enum StorageBuffer {
    Cpu(Vec<u8>),
}

#[derive(Debug)]
pub struct TensorStorage {
    buffer: StorageBuffer,
    dtype: DataType,
    device: Device,
    len: usize,
}

impl TensorStorage {
    /// Allocates zero-initialized tensor storage.
    pub fn new(
        len: usize,
        dtype: DataType,
        device: Device,
    ) -> AopResult<Self> {
        match device {
            Device::Cpu => Self::allocate_cpu(len, dtype),

            Device::Cuda(_) => {
                Err(AopError::UnsupportedOperation)
            }
        }
    }

    /// Allocates zero-initialized CPU memory.
    fn allocate_cpu(
        len: usize,
        dtype: DataType,
    ) -> AopResult<Self> {
        let size = dtype.size_bytes();

        ensure!(
            size != 0,
            AopError::InvalidParameter
        );

        ensure!(
            len <= usize::MAX / size,
            AopError::InvalidParameter
        );

        let size_bytes = len * size;

        let mut buffer = Vec::new();

        buffer
            .try_reserve_exact(size_bytes)
            .map_err(|_| AopError::OutOfMemory)?;

        buffer.resize(size_bytes, 0);

        Ok(Self {
            buffer: StorageBuffer::Cpu(buffer),
            dtype,
            device: Device::Cpu,
            len,
        })
    }

    /// Creates CPU storage from an existing byte buffer.
    pub fn from_bytes(
        bytes: Vec<u8>,
        dtype: DataType,
    ) -> AopResult<Self> {
        let size = dtype.size_bytes();

        ensure!(
            size != 0,
            AopError::InvalidParameter
        );

        ensure!(
            bytes.len().is_multiple_of(size),
            AopError::InvalidParameter
        );

        let len = bytes.len() / size;

        Ok(Self {
            buffer: StorageBuffer::Cpu(bytes),
            dtype,
            device: Device::Cpu,
            len,
        })
    }

    /// Returns the stored data type.
    pub const fn dtype(&self) -> DataType {
        self.dtype
    }

    /// Returns the storage device.
    pub const fn device(&self) -> Device {
        self.device
    }

    /// Returns the number of stored elements.
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns the logical storage size in bytes.
    pub fn size_bytes(&self) -> usize {
        self.len * self.dtype.size_bytes()
    }

    /// Checks whether storage contains no elements.
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Checks whether storage resides in CPU memory.
    pub const fn is_cpu(&self) -> bool {
        self.device.is_cpu()
    }

    /// Checks whether storage resides in CUDA memory.
    pub const fn is_cuda(&self) -> bool {
        self.device.is_cuda()
    }

    /// Returns an immutable CPU byte slice.
    pub fn as_bytes(&self) -> AopResult<&[u8]> {
        match &self.buffer {
            StorageBuffer::Cpu(buffer) => {
                Ok(buffer.as_slice())
            }
        }
    }

    /// Returns a mutable CPU byte slice.
    pub fn as_bytes_mut(&mut self) -> AopResult<&mut [u8]> {
        match &mut self.buffer {
            StorageBuffer::Cpu(buffer) => {
                Ok(buffer.as_mut_slice())
            }
        }
    }

    /// Returns the bytes of a single element.
    pub fn read_element(&self, index: usize) -> AopResult<&[u8]> {
        ensure!(
            index < self.len,
            AopError::InvalidParameter
        );

        let size = self.dtype.size_bytes();
        let start = index * size;
        let end = start + size;

        Ok(&self.as_bytes()?[start..end])
    }

    /// Writes the bytes of a single element.
    pub fn write_element(
        &mut self,
        index: usize,
        bytes: &[u8],
    ) -> AopResult<()> {
        ensure!(
            index < self.len,
            AopError::InvalidParameter
        );

        let size = self.dtype.size_bytes();

        ensure!(
            bytes.len() == size,
            AopError::InvalidParameter
        );

        let start = index * size;
        let end = start + size;

        self.as_bytes_mut()?[start..end]
            .copy_from_slice(bytes);

        Ok(())
    }

    /// Copies bytes from another compatible storage.
    pub fn copy_from(
        &mut self,
        source: &Self,
    ) -> AopResult<()> {
        ensure!(
            self.dtype == source.dtype,
            AopError::InvalidParameter
        );

        ensure!(
            self.len == source.len,
            AopError::InvalidParameter
        );

        ensure!(
            self.device == source.device,
            AopError::UnsupportedOperation
        );

        self.as_bytes_mut()?
            .copy_from_slice(source.as_bytes()?);

        Ok(())
    }

    /// Fills storage with zero bytes.
    pub fn zero(&mut self) -> AopResult<()> {
        return_if!(self.is_empty(), Ok(()));

        self.as_bytes_mut()?.fill(0);

        Ok(())
    }

    /// Creates an independent copy of the storage.
    pub fn try_clone(&self) -> AopResult<Self> {
        let mut storage = Self::new(
            self.len,
            self.dtype,
            self.device,
        )?;

        storage.copy_from(self)?;

        Ok(storage)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new() {
        let mut storage = TensorStorage::new(
            24, DataType::F32, Device::Cpu
        ).unwrap();

        assert_eq!(storage.len(), 24);
        assert_eq!(storage.size_bytes(), 96);

        // Empty storage.
        storage = TensorStorage::new(
            0, DataType::F32, Device::Cpu
        ).unwrap();

        assert!(storage.is_empty());

        // Unsupported CUDA allocation.
        assert_eq!(
            TensorStorage::new(
                24, DataType::F32, Device::Cuda(0)
            ).unwrap_err(),
            AopError::UnsupportedOperation
        );

        // Size overflow.
        assert_eq!(
            TensorStorage::new(
                usize::MAX, DataType::F32, Device::Cpu
            ).unwrap_err(),
            AopError::InvalidParameter
        );
    }

    #[test]
    fn allocate_cpu() {
        let storage = TensorStorage::allocate_cpu(
            4, DataType::F32
        ).unwrap();

        assert_eq!(storage.size_bytes(), 16);
        assert_eq!(storage.as_bytes().unwrap(), &[0; 16]);

        // Impossible allocation.
        assert_eq!(
            TensorStorage::allocate_cpu(
                usize::MAX, DataType::U8
            ).unwrap_err(),
            AopError::OutOfMemory
        );
    }

    #[test]
    fn from_bytes() {
        let mut storage = TensorStorage::from_bytes(
            vec![1, 2, 3, 4],
            DataType::U8,
        ).unwrap();

        assert_eq!(storage.len(), 4);
        assert_eq!(storage.as_bytes().unwrap(), &[1, 2, 3, 4]);

        storage = TensorStorage::from_bytes(
            vec![0; 16],
            DataType::F32,
        ).unwrap();

        assert_eq!(storage.len(), 4);

        // Invalid byte count.
        assert_eq!(
            TensorStorage::from_bytes(
                vec![0; 3], DataType::F32
            ).unwrap_err(),
            AopError::InvalidParameter
        );
    }

    #[test]
    fn dtype() {
        let storage = TensorStorage::new(
            4, DataType::F16, Device::Cpu
        ).unwrap();

        assert_eq!(storage.dtype(), DataType::F16);
    }

    #[test]
    fn device() {
        let storage = TensorStorage::new(
            4, DataType::F32, Device::Cpu
        ).unwrap();

        assert_eq!(storage.device(), Device::Cpu);
    }

    #[test]
    fn len() {
        let storage = TensorStorage::new(
            128, DataType::F32, Device::Cpu
        ).unwrap();

        assert_eq!(storage.len(), 128);
    }

    #[test]
    fn size_bytes() {
        let mut storage = TensorStorage::new(
            24, DataType::F32, Device::Cpu
        ).unwrap();

        assert_eq!(storage.size_bytes(), 96);

        storage = TensorStorage::new(
            24, DataType::F16, Device::Cpu
        ).unwrap();

        assert_eq!(storage.size_bytes(), 48);

        storage = TensorStorage::new(
            0, DataType::F32, Device::Cpu
        ).unwrap();

        assert_eq!(storage.size_bytes(), 0);
    }

    #[test]
    fn is_empty() {
        let mut storage = TensorStorage::new(
            0, DataType::F32, Device::Cpu
        ).unwrap();

        assert!(storage.is_empty());

        storage = TensorStorage::new(
            1, DataType::F32, Device::Cpu
        ).unwrap();

        assert!(!storage.is_empty());
    }

    #[test]
    fn is_cpu() {
        let storage = TensorStorage::new(
            1, DataType::F32, Device::Cpu
        ).unwrap();

        assert!(storage.is_cpu());
    }

    #[test]
    fn is_cuda() {
        let storage = TensorStorage::new(
            1, DataType::F32, Device::Cpu
        ).unwrap();

        assert!(!storage.is_cuda());
    }

    #[test]
    fn as_bytes() {
        let storage = TensorStorage::from_bytes(
            vec![1, 2, 3, 4],
            DataType::U8,
        ).unwrap();

        assert_eq!(storage.as_bytes().unwrap(), &[1, 2, 3, 4]);
    }

    #[test]
    fn as_bytes_mut() {
        let mut storage = TensorStorage::new(
            4, DataType::U8, Device::Cpu
        ).unwrap();

        storage.as_bytes_mut().unwrap()[0] = 128;

        assert_eq!(
            storage.as_bytes().unwrap(),
            &[128, 0, 0, 0]
        );
    }

    #[test]
    fn read_element() {
        let storage = TensorStorage::from_bytes(
            vec![1, 2, 3, 4],
            DataType::I16,
        ).unwrap();

        assert_eq!(storage.read_element(0).unwrap(), &[1, 2]);
        assert_eq!(storage.read_element(1).unwrap(), &[3, 4]);

        assert_eq!(
            storage.read_element(2),
            Err(AopError::InvalidParameter)
        );
    }

    #[test]
    fn write_element() {
        let mut storage = TensorStorage::new(
            2, DataType::F32, Device::Cpu
        ).unwrap();

        let value = 3.5_f32.to_le_bytes();

        storage.write_element(1, &value).unwrap();

        assert_eq!(
            storage.read_element(1).unwrap(),
            &value
        );

        // Invalid index.
        assert_eq!(
            storage.write_element(2, &value),
            Err(AopError::InvalidParameter)
        );

        // Invalid element size.
        assert_eq!(
            storage.write_element(0, &[1, 2]),
            Err(AopError::InvalidParameter)
        );
    }

    #[test]
    fn copy_from() {
        let source = TensorStorage::from_bytes(
            vec![1, 2, 3, 4],
            DataType::U8,
        ).unwrap();

        let mut target = TensorStorage::new(
            4, DataType::U8, Device::Cpu
        ).unwrap();

        target.copy_from(&source).unwrap();

        assert_eq!(
            target.as_bytes().unwrap(),
            source.as_bytes().unwrap()
        );

        // Invalid length.
        target = TensorStorage::new(
            2, DataType::U8, Device::Cpu
        ).unwrap();

        assert_eq!(
            target.copy_from(&source),
            Err(AopError::InvalidParameter)
        );

        // Invalid data type.
        target = TensorStorage::new(
            4, DataType::F32, Device::Cpu
        ).unwrap();

        assert_eq!(
            target.copy_from(&source),
            Err(AopError::InvalidParameter)
        );
    }

    #[test]
    fn zero() {
        let mut storage = TensorStorage::from_bytes(
            vec![1, 2, 3, 4],
            DataType::U8,
        ).unwrap();

        storage.zero().unwrap();

        assert_eq!(storage.as_bytes().unwrap(), &[0; 4]);

        storage = TensorStorage::new(
            0, DataType::U8, Device::Cpu
        ).unwrap();

        assert_eq!(storage.zero(), Ok(()));
    }

    #[test]
    fn try_clone() {
        let source = TensorStorage::from_bytes(
            vec![1, 2, 3, 4],
            DataType::U8,
        ).unwrap();

        let mut cloned = source.try_clone().unwrap();

        assert_eq!(cloned.dtype(), source.dtype());
        assert_eq!(cloned.device(), source.device());
        assert_eq!(cloned.len(), source.len());

        assert_eq!(
            cloned.as_bytes().unwrap(),
            source.as_bytes().unwrap()
        );

        // Independent memory.
        cloned.write_element(0, &[128]).unwrap();

        assert_eq!(source.read_element(0).unwrap(), &[1]);
        assert_eq!(cloned.read_element(0).unwrap(), &[128]);
    }
}

