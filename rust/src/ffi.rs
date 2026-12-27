use std::{mem::size_of, slice};

/// Borrow an array owned by the caller. The caller guarantees its allocation,
/// initialization and immutability for the returned lifetime.
pub(crate) unsafe fn buffer<'a, T>(pointer: *const T, len: usize) -> Option<&'a [T]> {
    if len == 0 {
        return Some(&[]);
    }
    if pointer.is_null() || !pointer.is_aligned() || len > isize::MAX as usize / size_of::<T>() {
        return None;
    }
    Some(unsafe { slice::from_raw_parts(pointer, len) })
}

/// Borrow an initialized caller-owned array with exclusive access.
pub(crate) unsafe fn buffer_mut<'a, T>(pointer: *mut T, len: usize) -> Option<&'a mut [T]> {
    if len == 0 {
        return Some(&mut []);
    }
    if pointer.is_null() || !pointer.is_aligned() || len > isize::MAX as usize / size_of::<T>() {
        return None;
    }
    Some(unsafe { slice::from_raw_parts_mut(pointer, len) })
}
