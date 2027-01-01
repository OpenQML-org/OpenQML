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

/// Allocate without invoking the process-wide allocation failure handler.
pub(crate) fn reserved<T>(capacity: usize) -> Option<Vec<T>> {
    let mut values = Vec::new();
    values.try_reserve_exact(capacity).ok()?;
    Some(values)
}

pub(crate) fn filled<T: Clone>(length: usize, value: T) -> Option<Vec<T>> {
    let mut values = reserved(length)?;
    values.resize(length, value);
    Some(values)
}

/// Each C-ABI entry catches unwind panics before they cross the FFI boundary.
/// Use an out-of-band return value; callers must discard all partially written
/// output. This cannot recover from invalid foreign pointers or allocator aborts.
pub(crate) fn catch_panic<T>(fallback: T, run: impl FnOnce() -> T) -> T {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)) {
        Ok(value) => value,
        Err(payload) => {
            // A user-supplied panic payload may itself panic during Drop.
            std::mem::forget(payload);
            fallback
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unwind_stops_at_native_boundary() {
        assert_eq!(catch_panic(i32::MIN, || panic!("kernel panic")), i32::MIN);
        assert_eq!(catch_panic(i32::MIN, || 7), 7);
    }
}
