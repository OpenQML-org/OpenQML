"""Bounded recovery of submitted provider jobs and QPU circuit breaking."""

import copy
import time
from concurrent.futures import Future
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from dataclasses import dataclass
from inspect import Parameter, signature
from numbers import Integral
from sys import modules
from threading import RLock, Thread
from weakref import finalize

from ..compute.kernel import compute_context, get_compute_kernel
from ..errors import BackendError, ValidationError, _as_tuple
from ..ir.core import integer
from ..ir.parameters import real

_RECOVERY_CONTEXT = ContextVar("openqml_job_recovery", default=None)


@contextmanager
def recovery_context(policy):
    if policy is not None and not isinstance(policy, RecoveryPolicy):
        raise ValidationError("recovery must be RecoveryPolicy.")
    token = _RECOVERY_CONTEXT.set(policy)
    try:
        yield
    finally:
        _RECOVERY_CONTEXT.reset(token)


@dataclass(frozen=True)
class RecoveryPolicy:
    max_attempts: int = 3
    initial_delay: float = 0.05
    max_delay: float = 1
    max_elapsed: float = 30
    failure_threshold: int = 3
    cooldown_seconds: float = 30
    retry_exceptions: tuple = (TimeoutError, ConnectionError)

    def __post_init__(self):
        for name in ("max_attempts", "failure_threshold"):
            integer(getattr(self, name), name, 1)
        for name in ("initial_delay", "max_delay", "max_elapsed", "cooldown_seconds"):
            value = real(getattr(self, name))
            if value < 0 or (name == "max_elapsed" and value == 0):
                raise ValidationError(f"{name} must be nonnegative; max_elapsed must be positive.")
        if self.initial_delay > self.max_delay:
            raise ValidationError("initial_delay cannot exceed max_delay.")
        if not isinstance(self.retry_exceptions, tuple) or any(
            not isinstance(cls, type) or not issubclass(cls, Exception)
            for cls in self.retry_exceptions
        ):
            raise ValidationError("retry_exceptions must contain exception classes.")

    def transient(self, error):
        seen = set()
        for _ in range(8):
            if error is None or id(error) in seen:
                break
            seen.add(id(error))
            response = getattr(error, "response", None)
            status = next(
                (
                    value
                    for source in (error, response)
                    for name in ("status_code", "status", "code")
                    if isinstance(value := getattr(source, name, None), Integral)
                ),
                None,
            )
            # Qiskit/IBM Runtime wait timeouts inherit JobTimeoutError, not
            # Python's TimeoutError. Read the already loaded optional SDK;
            # terminal JobError/RuntimeJobMaxTimeoutError remain non-transient.
            qiskit_timeout = getattr(
                modules.get("qiskit.providers.exceptions"), "JobTimeoutError", ()
            )
            if (
                isinstance(error, self.retry_exceptions)
                or isinstance(error, qiskit_timeout)
                or (isinstance(status, Integral) and status in {429, 500, 502, 503, 504})
            ):
                return True
            error = (
                error.__cause__
                if error.__cause__ is not None or error.__suppress_context__
                else error.__context__
            )
        return False


def _recovery_policy(policy):
    policy = (_RECOVERY_CONTEXT.get() or RecoveryPolicy()) if policy is None else policy
    if not isinstance(policy, RecoveryPolicy):
        raise ValidationError("recovery must be RecoveryPolicy.")
    return policy


class BackendJobError(BackendError):
    """A submitted job failed to return a usable result; its receipt is retained."""

    def __init__(self, message, *, pending=None, retryable=False, stage="result", submitted=None):
        super().__init__(message)
        self.pending, self.retryable, self.stage = pending, retryable, stage
        self.job_id = None if pending is None else pending.job_id
        self.submitted = (
            True if submitted is None and pending is not None and stage != "batch" else submitted
        )

    def resume(self, *, loader=None):
        if self.pending is None:
            raise ValidationError("This failure has no submitted job receipt.")
        return self.pending.result(loader=loader)


class BackendUnavailableError(BackendError):
    """A provider was rejected before submission by its recovery state."""

    submitted = False


def _clone_metadata(value):
    try:
        return copy.deepcopy(value)
    except Exception:
        return copy.copy(value)


class PendingJob:
    """Retain one job, its decoder and metadata; never re-submit quantum work."""

    def __init__(self, job, decoder, *, backend, metadata, policy=None, job_id=None, loader=None):
        if job_id is not None and (not isinstance(job_id, str) or not job_id):
            raise ValidationError("job_id must be a nonempty string.")
        if loader is not None and not callable(loader):
            raise ValidationError("A job loader must be callable.")
        if job is None and (job_id is None or loader is None):
            raise ValidationError("Job recovery requires a job ID and a loader.")
        if job is not None and not callable(getattr(job, "result", None)):
            raise BackendJobError("Provider returned no usable job handle.", stage="submission")
        self.job, self.decoder, self.backend = job, decoder, backend
        self.metadata = _clone_metadata(metadata)
        self._loader = loader
        self.kernel = get_compute_kernel()
        self.policy = _recovery_policy(policy)
        self.job_id = job_id
        if job_id is None and job is not None:
            try:
                identifier = self._identifier(job)
                self.job_id = (str(identifier) or None) if identifier is not None else None
            except Exception:
                self.job_id = None
        self._lock, self._complete, self._value = RLock(), False, None
        self._timeout = None if job is None else self._timeout_mode(job.result)
        self._waiter = None
        self._breaker, self._breaker_ticket, self._breaker_settled = None, None, False
        self._abandon = None

    def _track_breaker(self, breaker, ticket):
        with self._lock:
            if self._complete:
                self._breaker, self._breaker_ticket, self._breaker_settled = breaker, ticket, True
                breaker.success(ticket)
                return
            self._breaker, self._breaker_ticket = breaker, ticket
            self._abandon = finalize(self, breaker.abandon_probe, ticket)

    @staticmethod
    def _identifier(job):
        identifier = getattr(job, "job_id", None)
        return identifier() if callable(identifier) else identifier

    @staticmethod
    def _timeout_mode(result):
        try:
            parameters = signature(result).parameters
        except (TypeError, ValueError):
            return None
        timeout = parameters.get("timeout")
        if timeout is not None:
            if timeout.kind is Parameter.POSITIONAL_ONLY:
                return "positional" if next(iter(parameters)) == "timeout" else None
            if timeout.kind in {Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY}:
                return "keyword"
        if any(p.kind is Parameter.VAR_KEYWORD for p in parameters.values()):
            return "keyword"
        return None

    def to_dict(self):
        with self._lock:
            meta = _clone_metadata(self.metadata)
        return {
            "schema": "openqml.provider_job.v1",
            "job_id": self.job_id,
            "backend": self.backend,
            "metadata": meta,
        }

    def result(self, *, loader=None):
        if loader is not None and not callable(loader):
            raise ValidationError("A job loader must be callable.")
        with self._lock, compute_context(kernel=self.kernel):
            if not self._complete:
                try:
                    self._value = self._result(loader=loader)
                except BaseException as exc:
                    self._settle_breaker(exc)
                    raise
                self._complete = True
                self._settle_breaker()
            return self._value

    def _settle_breaker(self, error=None):
        if self._breaker is None or self._breaker_settled:
            return
        self._breaker_settled = True
        if self._abandon is not None:
            self._abandon.detach()
        if error is None:
            self._breaker.success(self._breaker_ticket)
        elif isinstance(error, BackendJobError) or (
            isinstance(error, Exception) and self.policy.transient(error)
        ):
            self._breaker.failure(self._breaker_ticket)
        else:
            self._breaker.abandon_probe(self._breaker_ticket)

    def _wait_result(self, timeout):
        if timeout <= 0:
            raise TimeoutError("The result wait budget was exhausted.")
        if self._timeout == "keyword":
            return self.job.result(timeout=timeout)
        if self._timeout == "positional":
            return self.job.result(timeout)
        # Provider SDKs can expose result() without a timeout. Keep one owned
        # wait per handle, even when the caller's deadline expires.
        waiter = self._waiter
        if waiter is None:
            waiter, result = Future(), self.job.result

            def read():
                try:
                    waiter.set_result(result())
                except BaseException as error:
                    waiter.set_exception(error)

            Thread(target=copy_context().run, args=(read,), daemon=True).start()
            self._waiter = waiter
        try:
            return waiter.result(timeout=timeout)
        finally:
            if waiter.done():
                self._waiter = None

    def _result(self, *, loader=None):
        if loader is None and self.job is None:
            loader = self._loader
        if loader is not None and self.job_id is None:
            raise ValidationError("Provider did not expose a resumable job ID.")
        started, delay = time.monotonic(), self.policy.initial_delay
        for attempt in range(self.policy.max_attempts):
            try:
                if loader is not None:
                    restored = loader(self.job_id)
                    identifier = self._identifier(restored)
                    if identifier is not None and str(identifier) != self.job_id:
                        raise ValidationError("Retrieved job ID differs from the retained receipt.")
                    result = getattr(restored, "result", None)
                    if not callable(result):
                        raise ValidationError("Retrieved job must provide a callable result().")
                    if restored is not self.job:
                        self._waiter = None
                    self.job, self._timeout = restored, self._timeout_mode(result)
                    loader = None
                remaining = max(0, self.policy.max_elapsed - (time.monotonic() - started))
                result = self._wait_result(remaining)
            except Exception as exc:
                if loader is not None and isinstance(exc, ValidationError):
                    raise
                transient = self.policy.transient(exc)
                remaining = self.policy.max_elapsed - (time.monotonic() - started)
                wait = min(delay, self.policy.max_delay)
                if not transient or attempt + 1 == self.policy.max_attempts or wait >= remaining:
                    raise BackendJobError(
                        f"Provider {self.backend!r} job {self.job_id!r} result failed: {exc}",
                        pending=self,
                        retryable=transient,
                    ) from exc
                if wait:
                    time.sleep(wait)
                delay *= 2
                continue
            try:
                return self.decoder(result, self.metadata)
            except Exception as exc:
                raise BackendJobError(
                    f"Provider {self.backend!r} job {self.job_id!r} returned invalid data: {exc}",
                    pending=self,
                    stage="decode",
                ) from exc
        raise BackendJobError("Provider result retry budget was exhausted.", pending=self)


class PendingBatch:
    """Retain completed chunks and resume only known jobs or unsubmitted chunks."""

    job_id = None

    def __init__(self, calls, combine):
        calls = _as_tuple(calls, "calls")
        if not callable(combine):
            raise ValidationError("Batch combiner must be callable.")
        self.calls, self.combine = calls, combine
        self.values, self.failures = [None] * len(calls), {}
        self.completed = set()
        self.lock = RLock()

    def take(self, index, call):
        try:
            value = call()
        except Exception as exc:
            with self.lock:
                self.failures[index] = exc
        else:
            with self.lock:
                self.values[index] = value
                self.completed.add(index)
                self.failures.pop(index, None)

    def assemble(self):
        with self.lock:
            if self.failures:
                ids = [getattr(exc, "job_id", None) for exc in self.failures.values()]
                recoverable = all(self._retryable(exc) for exc in self.failures.values())
                statuses = [getattr(exc, "submitted", None) for exc in self.failures.values()]
                submitted = (
                    True
                    if self.completed or True in statuses
                    else None
                    if None in statuses
                    else False
                )
                raise BackendJobError(
                    f"Provider batch has {len(self.failures)} unresolved chunks; job IDs: {ids}.",
                    pending=self,
                    retryable=recoverable,
                    stage="batch",
                    submitted=submitted,
                )
            if len(self.completed) != len(self.calls):
                missing = [i for i in range(len(self.calls)) if i not in self.completed]
                raise BackendJobError(
                    f"Provider batch has {len(missing)} unexecuted chunks; "
                    f"missing indices: {missing}.",
                    pending=self,
                    retryable=False,
                    stage="batch",
                    submitted=True if self.completed else False,
                )
            values = list(self.values)
        return self.combine(values)

    def result(self, *, loader=None):
        if loader is not None and not callable(loader):
            raise ValidationError("A job loader must be callable.")
        with self.lock:
            for index, error in tuple(self.failures.items()):
                if not self._retryable(error):
                    continue
                if getattr(error, "submitted", None) is False:
                    self.take(index, self.calls[index])
                else:
                    self.take(index, lambda error=error: error.resume(loader=loader))
                # Hold submissions with unknown status for confirmation.
        return self.assemble()

    @staticmethod
    def _retryable(error):
        return isinstance(error, BackendUnavailableError) or (
            isinstance(error, BackendJobError)
            and error.retryable
            and (error.pending is not None or error.submitted is False)
        )


class CircuitBreaker:
    def __init__(self, policy):
        self.policy, self.lock = policy, RLock()
        self.failures, self.open_until, self.probe_until = 0, 0.0, 0.0
        self._generation = 0

    def __getstate__(self):
        with self.lock:
            now = time.monotonic()
            return (
                self.policy,
                self.failures,
                max(0.0, self.open_until - now),
                time.time(),
                bool(self.open_until),
                max(0.0, self.probe_until - now),
                self._generation,
            )

    def __setstate__(self, state):
        self.__init__(state[0])
        self.failures = state[1]
        now = time.monotonic()
        if len(state) >= 4:
            elapsed = max(0.0, time.time() - state[3])
            remaining = state[2] - elapsed
        else:
            elapsed = 0.0
            remaining = min(self.policy.cooldown_seconds, state[2] - now)
        opened = (
            state[4]
            if len(state) >= 7
            else remaining > 0 or (self.failures >= self.policy.failure_threshold)
        )
        if opened:
            self.open_until = now + max(0.0, remaining)
        if len(state) >= 7:
            self.probe_until = now + state[5] - elapsed if state[5] > elapsed else 0.0
            self._generation = state[6]

    def available(self):
        with self.lock:
            return time.monotonic() >= max(self.open_until, self.probe_until)

    def acquire(self):
        with self.lock:
            now = time.monotonic()
            if now < max(self.open_until, self.probe_until):
                raise BackendUnavailableError("QPU circuit breaker is open; no job was submitted.")
            if self.open_until:
                self._generation += 1
                self.probe_until = now + self.policy.max_elapsed
            return self._generation

    def abandon_probe(self, ticket=None):
        with self.lock:
            if self.probe_until and (ticket is None or ticket == self._generation):
                self.probe_until = 0.0
                self._generation += 1

    def success(self, ticket=None):
        with self.lock:
            if ticket is not None and ticket != self._generation:
                return
            if self.open_until:
                self._generation += 1
            self.failures, self.open_until, self.probe_until = 0, 0.0, 0.0

    def failure(self, ticket=None):
        with self.lock:
            if ticket is not None and ticket != self._generation:
                return
            self.failures += 1
            if self.probe_until or self.failures >= self.policy.failure_threshold:
                self.open_until = time.monotonic() + self.policy.cooldown_seconds
                self._generation += 1
            self.probe_until = 0.0
