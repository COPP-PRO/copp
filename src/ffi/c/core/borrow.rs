//! Lightweight atomic borrow tracking for opaque C ABI handles.
//!
//! C callers pass raw `*const` / `*mut` handle pointers across FFI and may
//! invoke COPP functions from inside user callbacks (`CoppInverseDynamicsFn`,
//! `CoppPathEvaluate*Fn`) or across threads. `AtomicBorrow` enforces Rust's
//! shared-XOR-exclusive aliasing discipline dynamically without mutex blocking:
//! - `0`: idle
//! - `1..usize::MAX - 1`: active shared borrows
//! - `usize::MAX`: active exclusive (`&mut`) borrow or handle being freed

use crate::ffi::c::core::status::{CoppStatus, set_last_error_message};
use std::cell::UnsafeCell;
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicUsize, Ordering};

const IDLE: usize = 0;
const EXCLUSIVE: usize = usize::MAX;
const MAX_SHARED: usize = usize::MAX - 1;

pub(crate) struct AtomicBorrow {
    state: AtomicUsize,
}

impl AtomicBorrow {
    #[inline]
    pub(crate) const fn new() -> Self {
        Self {
            state: AtomicUsize::new(IDLE),
        }
    }

    #[inline]
    pub(crate) fn try_read(&self, handle_name: &str) -> Result<ReadBorrowGuard<'_>, CoppStatus> {
        let mut current = self.state.load(Ordering::Relaxed);
        loop {
            if current >= MAX_SHARED {
                set_last_error_message(
                    CoppStatus::InvalidArgument,
                    format!(
                        "reentrant or concurrent mutable borrow of {handle_name} handle is not allowed"
                    ),
                );
                return Err(CoppStatus::InvalidArgument);
            }
            match self.state.compare_exchange_weak(
                current,
                current + 1,
                Ordering::Acquire,
                Ordering::Relaxed,
            ) {
                Ok(_) => return Ok(ReadBorrowGuard { tracker: self }),
                Err(actual) => current = actual,
            }
        }
    }

    #[inline]
    pub(crate) fn try_write(&self, handle_name: &str) -> Result<WriteBorrowGuard<'_>, CoppStatus> {
        match self
            .state
            .compare_exchange(IDLE, EXCLUSIVE, Ordering::Acquire, Ordering::Relaxed)
        {
            Ok(_) => Ok(WriteBorrowGuard { tracker: self }),
            Err(_) => {
                set_last_error_message(
                    CoppStatus::InvalidArgument,
                    format!(
                        "reentrant or concurrent borrow of {handle_name} handle is not allowed"
                    ),
                );
                Err(CoppStatus::InvalidArgument)
            }
        }
    }

    /// Claim exclusive ownership immediately prior to dropping the handle box.
    ///
    /// Returns `false` if any shared or exclusive borrow is currently active,
    /// allowing `copp_*_free` to refuse freeing an in-use handle mid-callback
    /// instead of causing a Use-After-Free.
    #[inline]
    pub(crate) fn try_claim_for_free(&self) -> bool {
        self.state
            .compare_exchange(IDLE, EXCLUSIVE, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
    }
}

pub(crate) struct ReadBorrowGuard<'a> {
    tracker: &'a AtomicBorrow,
}

impl Drop for ReadBorrowGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.tracker.state.fetch_sub(1, Ordering::Release);
    }
}

pub(crate) struct WriteBorrowGuard<'a> {
    tracker: &'a AtomicBorrow,
}

impl Drop for WriteBorrowGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.tracker.state.store(IDLE, Ordering::Release);
    }
}

/// A library-owned value behind an opaque C handle.
///
/// The handle is the address of the cell, cast to the opaque C type. Every
/// access borrows the value through `AtomicBorrow`, so a reentrant call from a
/// user callback fails with an error instead of aliasing the value, and a
/// handle in use is never released.
pub(crate) struct FfiCell<T> {
    borrows: AtomicBorrow,
    value: UnsafeCell<T>,
}

impl<T> FfiCell<T> {
    /// Move `value` to the heap and return the opaque handle that owns it.
    pub(crate) fn into_handle<H>(value: T) -> *mut H {
        let cell = Box::new(Self {
            borrows: AtomicBorrow::new(),
            value: UnsafeCell::new(value),
        });
        Box::into_raw(cell).cast::<H>()
    }

    // The address of the cell behind `handle`, or an error for a handle that
    // is null or not aligned.
    fn checked<H>(handle: *const H, name: &str) -> Result<*const Self, CoppStatus> {
        if handle.is_null() {
            return Err(CoppStatus::NullPointer);
        }
        let cell = handle.cast::<Self>();
        if !cell.is_aligned() {
            set_last_error_message(
                CoppStatus::InvalidArgument,
                format!("{name} handle pointer is not aligned"),
            );
            return Err(CoppStatus::InvalidArgument);
        }
        Ok(cell)
    }

    /// Borrow the value of `handle` with shared access.
    ///
    /// # Safety
    /// `handle` must be null or a live handle returned by
    /// [`FfiCell::into_handle`] for the same `T`.
    pub(crate) unsafe fn read<'a, H>(
        handle: *const H,
        name: &str,
    ) -> Result<FfiRef<'a, T>, CoppStatus> {
        let cell = Self::checked(handle, name)?;
        // SAFETY: The caller guarantees that `handle` points to a live cell.
        // Only `&FfiCell` is formed; the value is reached through `UnsafeCell`.
        let cell = unsafe { &*cell };
        let guard = cell.borrows.try_read(name)?;
        Ok(FfiRef {
            value: cell.value.get().cast_const(),
            _guard: guard,
        })
    }

    /// Borrow the value of `handle` with exclusive access.
    ///
    /// # Safety
    /// Same handle contract as [`FfiCell::read`].
    pub(crate) unsafe fn write<'a, H>(
        handle: *mut H,
        name: &str,
    ) -> Result<FfiMut<'a, T>, CoppStatus> {
        let cell = Self::checked(handle, name)?;
        // SAFETY: Same handle contract as `read`.
        let cell = unsafe { &*cell };
        let guard = cell.borrows.try_write(name)?;
        Ok(FfiMut {
            value: cell.value.get(),
            _guard: guard,
        })
    }

    /// Release `handle` and return its value.
    ///
    /// A handle in use is not released: this returns an error and the handle
    /// stays valid.
    ///
    /// # Safety
    /// Same handle contract as [`FfiCell::read`]. On success the handle is
    /// dangling and must not be used again.
    pub(crate) unsafe fn take<H>(handle: *mut H, name: &str) -> Result<T, CoppStatus> {
        let cell = Self::checked(handle, name)?;
        // SAFETY: Same handle contract as `read`.
        let cell = unsafe { &*cell };
        if !cell.borrows.try_claim_for_free() {
            set_last_error_message(
                CoppStatus::InvalidArgument,
                format!("cannot release {name} handle while it is actively borrowed"),
            );
            return Err(CoppStatus::InvalidArgument);
        }
        // SAFETY: The cell came from `Box::into_raw` in `into_handle`, and the
        // claim above rules out any other borrow.
        let cell = unsafe { Box::from_raw(handle.cast::<Self>()) };
        Ok(cell.value.into_inner())
    }

    /// Release `handle` and drop its value. Null is allowed and does nothing.
    ///
    /// # Safety
    /// `handle` must be null or a live handle returned by
    /// [`FfiCell::into_handle`] for the same `T` that has not been released.
    pub(crate) unsafe fn free<H>(handle: *mut H, name: &str) {
        if handle.is_null() {
            return;
        }
        // SAFETY: Same handle contract as `take`.
        if let Ok(value) = unsafe { Self::take(handle, name) } {
            drop(value);
        }
    }
}

/// Shared borrow of the value of an [`FfiCell`].
pub(crate) struct FfiRef<'a, T> {
    value: *const T,
    _guard: ReadBorrowGuard<'a>,
}

impl<T> Deref for FfiRef<'_, T> {
    type Target = T;

    #[inline(always)]
    fn deref(&self) -> &T {
        // SAFETY: `_guard` holds a shared borrow token, so no exclusive borrow
        // or release can occur while `self` is alive.
        unsafe { &*self.value }
    }
}

/// Exclusive borrow of the value of an [`FfiCell`].
pub(crate) struct FfiMut<'a, T> {
    value: *mut T,
    _guard: WriteBorrowGuard<'a>,
}

impl<T> Deref for FfiMut<'_, T> {
    type Target = T;

    #[inline(always)]
    fn deref(&self) -> &T {
        // SAFETY: `_guard` holds the exclusive borrow token.
        unsafe { &*self.value }
    }
}

impl<T> DerefMut for FfiMut<'_, T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut T {
        // SAFETY: `_guard` holds the exclusive borrow token.
        unsafe { &mut *self.value }
    }
}
