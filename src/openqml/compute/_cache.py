"""Bounded single-flight caches; independent keys compile concurrently."""

import os
from collections import OrderedDict
from concurrent.futures import Future
from numbers import Integral
from threading import RLock, get_ident
from weakref import WeakSet

from ..errors import ValidationError

_CACHES = WeakSet()
_CACHES_LOCK = RLock()


def _reset_child_caches():
    global _CACHES_LOCK
    _CACHES_LOCK = RLock()
    with _CACHES_LOCK:
        caches = tuple(_CACHES)
    for cache in caches:
        cache._reset()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_child_caches)


def _cache_key(value):
    value_type = type(value)
    if isinstance(value, tuple):
        return (value_type, tuple(_cache_key(item) for item in value))
    if isinstance(value, frozenset):
        return (value_type, frozenset(_cache_key(item) for item in value))
    return (value_type, value)


class SingleFlightCache:
    def __init__(self, entries, max_bytes=None, size=None):
        if isinstance(entries, bool) or not isinstance(entries, Integral) or entries < 0:
            raise ValidationError("Cache entries must be a nonnegative integer.")
        if max_bytes is not None and (
            isinstance(max_bytes, bool) or not isinstance(max_bytes, Integral) or max_bytes < 0
        ):
            raise ValidationError("Cache max_bytes must be a nonnegative integer.")
        self.capacity = int(entries)
        self.max_bytes = None if max_bytes is None else int(max_bytes)
        self.size = size
        self._reset()
        with _CACHES_LOCK:
            _CACHES.add(self)

    def _reset(self):
        self.values, self.pending, self.lock = OrderedDict(), {}, RLock()
        self.bytes = self.hits = self.misses = self.evictions = self.epoch = 0

    def __reduce__(self):
        return type(self), (self.capacity, self.max_bytes, self.size)

    def _get_if_present(self, key):
        """Look up a validated entry without starting a new compilation."""
        try:
            lookup = _cache_key(key)
            with self.lock:
                hit = self.values.get(lookup)
                if hit is not None:
                    self.hits += 1
                    self.values.move_to_end(lookup)
                    return hit[0]
        except TypeError:
            # Unnormalized caller inputs can be unhashable.
            pass
        return None

    def get(self, key, build):
        return self._get(key, _cache_key(key), build)

    def _get(self, key, lookup, build):
        with self.lock:
            if lookup in self.values:
                self.hits += 1
                self.values.move_to_end(lookup)
                return self.values[lookup][0]
            epoch = self.epoch
            flight = epoch, lookup
            waiting = self.pending.get(flight)
            if waiting is None:
                future = Future()
                self.pending[flight] = future, get_ident()
                self.misses += 1
            else:
                future, owner = waiting
                if owner == get_ident():
                    raise ValidationError("Recursive compilation of the same cache key.")
                self.hits += 1
        if waiting is not None:
            return future.result()
        try:
            value = build()
            size = 0 if self.size is None else self.size(key, value)
            if isinstance(size, bool) or not isinstance(size, Integral) or size < 0:
                raise ValidationError("Cache byte accounting must be a nonnegative integer.")
        except BaseException as exc:
            with self.lock:
                self.pending.pop(flight, None)
            future.set_exception(exc)
            raise
        with self.lock:
            if (
                epoch == self.epoch
                and self.capacity
                and (self.max_bytes is None or size <= self.max_bytes)
            ):
                if lookup in self.values:
                    _, old_size = self.values.pop(lookup)
                    self.bytes -= old_size
                while self.values and (
                    len(self.values) >= self.capacity
                    or (self.max_bytes is not None and self.bytes + size > self.max_bytes)
                ):
                    _, (_, removed) = self.values.popitem(last=False)
                    self.bytes -= removed
                    self.evictions += 1
                self.values[lookup] = value, size
                self.bytes += size
            self.pending.pop(flight, None)
        future.set_result(value)
        return value

    def info(self):
        with self.lock:
            return {
                "entries": len(self.values),
                "bytes": self.bytes,
                "hits": self.hits,
                "misses": self.misses,
                "evictions": self.evictions,
                "max_entries": self.capacity,
                "max_bytes": self.max_bytes,
            }

    def clear(self):
        with self.lock:
            self.epoch += 1
            self.values.clear()
            self.bytes = self.hits = self.misses = self.evictions = 0
