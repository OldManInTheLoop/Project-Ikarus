//! Batched transfers between a resident slot and one packed, pinned RAM image.
//! Resident owns the list and allocations. No second copy of the sequence is needed.
use crate::{MAX_CONTEXT, TOKEN_BYTES};
use std::{cell::Cell, ffi::c_void, fmt};

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum Direction {
    Save,
    Restore,
}

#[derive(Debug, PartialEq, Eq)]
pub enum TransferError<E = std::convert::Infallible> {
    Position,
    Shape,
    Budget,
    Quarantined,
    /// Submission failed, but all earlier commands completed. Discard the destination.
    Rejected(E),
    /// Completion unknown. Both allocations and the list must remain quarantined.
    Unconfirmed(E),
}

impl<E: fmt::Debug> fmt::Display for TransferError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "snapshot transfer {self:?}")
    }
}
impl<E: fmt::Debug> std::error::Error for TransferError<E> {}

/// Layout is part of the snapshot identity, including when byte counts coincide.
/// Resident uses F16Tiles. F32Tiles remains available for reference images.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IndexLayout {
    F32Tiles,
    F16Tiles,
    F16Rows,
}

/// Bind an experimental image to its logical owner before restoring any bytes.
/// A slot generation must change when its history is replaced, even at equal length.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndexStamp {
    pub layout: IndexLayout,
    pub slot: usize,
    pub generation: u64,
    pub position: usize,
}

impl IndexStamp {
    pub fn validate(&self, expected: Self, bytes: usize) -> Result<(), TransferError> {
        if *self != expected
            || LayerBytes::with_index(self.position, self.layout)?.index_keys != bytes
        {
            return Err(TransferError::Shape);
        }
        Ok(())
    }
}

/// Live bytes per QSA layer. The incomplete group lives in the separate index tail.
#[derive(Debug, PartialEq, Eq)]
pub struct LayerBytes {
    pub tokens: usize,
    pub status: usize,
    pub index_keys: usize,
}
impl LayerBytes {
    /// Original FP32 reference shape. Resident passes its layout explicitly.
    pub fn new(pos: usize) -> Result<Self, TransferError> {
        Self::with_index(pos, IndexLayout::F32Tiles)
    }

    pub fn with_index(pos: usize, layout: IndexLayout) -> Result<Self, TransferError> {
        if !(1..=MAX_CONTEXT).contains(&pos) {
            return Err(TransferError::Position);
        }
        Ok(Self {
            tokens: pos * TOKEN_BYTES,
            status: pos * 4,
            index_keys: match layout {
                IndexLayout::F32Tiles => (pos / 4).next_multiple_of(16) * 128 * 4,
                IndexLayout::F16Tiles => (pos / 4).next_multiple_of(16) * 128 * 2,
                IndexLayout::F16Rows => (pos / 4) * 128 * 2,
            },
        })
    }
}

/// The owner must check this flag before reuse and in Drop, including on unwind.
pub struct Host<'a> {
    pub ptr: *mut c_void,
    pub bytes: usize,
    pub quarantine: &'a Cell<bool>,
}

/// Regions must be in identical semantic order for save and restore. Omit empty regions.
#[derive(Debug)]
pub struct Plan<'a> {
    regions: &'a [(*const c_void, usize)],
    bytes: usize,
}

fn valid(ptr: *const c_void, n: usize) -> bool {
    !ptr.is_null() && n > 0 && n <= isize::MAX as usize && ptr.addr().checked_add(n).is_some()
}

impl<'a> Plan<'a> {
    /// Pass the remaining shared RAM budget before allocating the image.
    pub fn new(
        regions: &'a [(*const c_void, usize)],
        budget: usize,
    ) -> Result<Self, TransferError> {
        let mut bytes = 0usize;
        for &(p, n) in regions {
            if !valid(p, n) {
                return Err(TransferError::Shape);
            }
            bytes = bytes.checked_add(n).ok_or(TransferError::Budget)?;
        }
        if bytes == 0 {
            return Err(TransferError::Shape);
        }
        if bytes > budget || bytes > isize::MAX as usize {
            return Err(TransferError::Budget);
        }
        Ok(Self { regions, bytes })
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Submit (destination, source, bytes) on one list, then fence exactly once.
    /// The caller validates allocation sizes, disjointness, slot identity and lifetime.
    /// The resident flag covers both the list and all device buffers. Both owners
    /// must suppress release/reuse while flagged. Publish only on Ok and a live lease.
    pub fn transfer<E>(
        &self,
        direction: Direction,
        host: Host<'_>,
        resident_quarantine: &mut bool,
        mut copy: impl FnMut(*mut c_void, *const c_void, usize) -> Result<(), E>,
        sync: impl FnOnce() -> Result<(), E>,
    ) -> Result<(), TransferError<E>> {
        if *resident_quarantine || host.quarantine.get() {
            return Err(TransferError::Quarantined);
        }
        if host.bytes != self.bytes || !valid(host.ptr, host.bytes) {
            return Err(TransferError::Shape);
        }
        *resident_quarantine = true;
        host.quarantine.set(true);
        let mut offset = 0;
        let result = self.regions.iter().try_for_each(|&(device, n)| {
            let ram = host.ptr.wrapping_byte_add(offset);
            offset += n;
            match direction {
                Direction::Save => copy(ram, device, n),
                Direction::Restore => copy(device.cast_mut(), ram.cast_const(), n),
            }
        });
        // Even on submission failure earlier copies can still reference both ends.
        sync().map_err(TransferError::Unconfirmed)?;
        *resident_quarantine = false;
        host.quarantine.set(false);
        result.map_err(TransferError::Rejected)
    }
}
