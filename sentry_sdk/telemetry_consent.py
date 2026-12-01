import threading

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Callable
    from typing import List
    from typing import Optional
    from typing import Tuple

    from sentry_sdk.client import _Client
    from sentry_sdk.worker import BackgroundWorker


class TelemetryConsent:
    """A revocable consent that allows telemetry data to leave the process.

    A consent is created by :py:meth:`sentry_sdk.Client.new_telemetry_consent`
    and can be bound to (isolation) scopes with
    :py:meth:`sentry_sdk.Scope.set_telemetry_consent`.

    Envelopes captured while a consent is bound to the active isolation scope
    are only sent while the consent is valid (not revoked and still owned by
    the client that sends the data).

    Consent objects and their identity are never serialized: they live entirely
    inside the process.
    """

    __slots__ = (
        "_client",
        "_revoked",
        "_lock",
        "_pending",
    )

    def __init__(self, client):
        # type: (_Client) -> None
        self._client = client
        self._revoked = False  # type: bool
        # Serializes the ordering between :meth:`revoke` and
        # :meth:`acquire_send_eligibility`.
        self._lock = threading.Lock()
        # Holds the (queue, task) tuples of envelopes that are waiting in a
        # transport's background queue and are governed by this consent.
        self._pending = []  # type: List[Tuple[BackgroundWorker, Callable[[], None]]]

    @property
    def client(self):
        # type: () -> _Client
        """The client that created the consent."""
        return self._client

    def is_valid_for(self, client):
        # type: (object) -> bool
        """Return whether data governed by this consent may be sent via ``client``.

        A consent is valid if it has not been revoked and the given client is
        the one that created it.
        """
        return not self._revoked and client is self._client

    def revoke(self):
        # type: () -> None
        """Revoke the consent.

        Calling this more than once is safe. After this returns, no envelope
        governed by this consent can leave the process anymore -- even if it is
        already queued in the transport (unless its HTTP request had already
        become eligible to be sent before the revocation).

        This method does not wait on the network or a flush. Envelopes that are
        still waiting in the transport queue are cancelled immediately and free
        their ``transport_queue_size`` slot right away.
        """
        with self._lock:
            if self._revoked:
                return None
            self._revoked = True
            pending = self._pending
            self._pending = []

        # Remove the waiting envelopes from the transport queues outside of the
        # consent lock so that the queue's own lock can never be held while
        # acquiring eligibility.
        for queue, task in pending:
            queue.cancel(task)

        return None

    def register_pending(self, queue, task):
        # type: (BackgroundWorker, Callable[[], None]) -> None
        """Track a queued envelope governed by this consent."""
        with self._lock:
            if self._revoked:
                queue.cancel(task)
                return
            self._pending.append((queue, task))

    def unregister_pending(self, queue, task):
        # type: (BackgroundWorker, Callable[[], None]) -> None
        """Stop tracking a queued envelope (it is about to be processed)."""
        with self._lock:
            try:
                self._pending.remove((queue, task))
            except ValueError:
                pass

    def acquire_send_eligibility(self, client):
        # type: (object) -> bool
        """Try to obtain the irrevocable qualification to perform a send.

        This must only be called once the final HTTP request body is ready.
        If it returns ``True`` the send may complete even if
        :meth:`revoke` is called afterwards. If it returns ``False`` the
        envelope must be discarded.

        The ordering between this call and :meth:`revoke` is fully defined:
        both acquire the same lock, so either the eligibility is granted first
        (and the request completes) or the revocation happens first (and the
        envelope is dropped).
        """
        with self._lock:
            return self.is_valid_for(client)


def consent_allows_send(consents, client):
    # type: (Optional[Tuple[TelemetryConsent, ...]], object) -> bool
    """Return whether all consents governing an envelope allow a send."""
    if not consents:
        return True

    for consent in consents:
        if not consent.acquire_send_eligibility(client):
            return False

    return True
