import gzip
import io
import threading
import time

import pytest
from werkzeug.wrappers import Request, Response

import sentry_sdk
from sentry_sdk import Client, Scope, get_isolation_scope, isolation_scope
from sentry_sdk.envelope import Envelope
from sentry_sdk.scope import ScopeType
from sentry_sdk.telemetry_consent import TelemetryConsent
from sentry_sdk.transport import Transport


class CustomTransport(Transport):
    def __init__(self, options=None):
        Transport.__init__(self, options)
        self.envelopes = []

    def capture_envelope(self, envelope):
        self.envelopes.append(envelope)


@pytest.fixture
def http_client(capturing_server):
    def inner(**kwargs):
        kwargs.setdefault("shutdown_timeout", 5)
        return Client(
            "http://foobar@{}/132".format(capturing_server.url[len("http://") :]),
            **kwargs
        )

    return inner


@pytest.fixture
def capturing_server(request):
    from pytest_localserver.http import WSGIServer

    block = threading.Event()
    received = []

    def app(environ, start_response):
        request = Request(environ)
        data = request.get_data()
        if block.is_set():
            while block.is_set():
                time.sleep(0.01)
        received.append(data)
        response = Response(status=204)
        return response(environ, start_response)

    server = WSGIServer(application=app)
    server.block = block
    server.received = received
    server.start()
    request.addfinalizer(server.stop)
    return server


def _envelope_messages(server):
    messages = []
    for data in server.received:
        envelope = Envelope.deserialize_from(io.BytesIO(gzip.decompress(data)))
        for item in envelope.items:
            if item.headers.get("type") == "event":
                messages.append(item.payload.json.get("message"))
    return messages


def test_new_telemetry_consent_requires_dsn():
    client = Client(transport=CustomTransport())
    with pytest.raises(RuntimeError):
        client.new_telemetry_consent()


def test_new_telemetry_consent_rejects_custom_transport_instance():
    client = Client("https://123abc@example.com/123", transport=CustomTransport())
    with pytest.raises(RuntimeError):
        client.new_telemetry_consent()


def test_new_telemetry_consent_rejects_custom_transport_class():
    client = Client("https://123abc@example.com/123", transport=CustomTransport)
    with pytest.raises(RuntimeError):
        client.new_telemetry_consent()


def test_new_telemetry_consent_rejects_spotlight():
    client = Client("https://123abc@example.com/123", spotlight=True)
    with pytest.raises(RuntimeError):
        client.new_telemetry_consent()


def test_non_recording_client_cannot_create_consent():
    with pytest.raises(RuntimeError):
        sentry_sdk.client.NonRecordingClient().new_telemetry_consent()


def test_consents_are_independent_and_revoke_is_repeatable(http_client):
    client = http_client()
    first = client.new_telemetry_consent()
    second = client.new_telemetry_consent()

    assert isinstance(first, TelemetryConsent)
    assert first is not second

    assert first.revoke() is None
    assert first.revoke() is None  # revoking again is safe
    assert not first.is_valid_for(client)
    assert second.is_valid_for(client)


def test_set_telemetry_consent_only_accepts_own_consents(http_client):
    first_client = http_client()
    second_client = http_client()

    scope = Scope(ty=ScopeType.ISOLATION, client=first_client)
    Scope.set_isolation_scope(scope)

    own_consent = first_client.new_telemetry_consent()
    scope.set_telemetry_consent(own_consent)
    assert scope.get_telemetry_consent() is own_consent

    foreign_consent = second_client.new_telemetry_consent()
    with pytest.raises(ValueError):
        scope.set_telemetry_consent(foreign_consent)

    own_consent.revoke()
    with pytest.raises(ValueError):
        scope.set_telemetry_consent(own_consent)

    with pytest.raises(ValueError):
        scope.set_telemetry_consent("not a consent")

    scope.set_telemetry_consent(None)
    assert scope.get_telemetry_consent() is None


def test_child_isolation_scope_inherits_binding(http_client):
    client = http_client()
    sentry_sdk.get_global_scope().set_client(client)
    parent = get_isolation_scope()
    consent = client.new_telemetry_consent()
    parent.set_telemetry_consent(consent)

    with isolation_scope() as child:
        assert child.get_telemetry_consent() is consent

        # Rebinding only affects the child scope.
        new_consent = client.new_telemetry_consent()
        child.set_telemetry_consent(new_consent)
        assert child.get_telemetry_consent() is new_consent
        assert parent.get_telemetry_consent() is consent

    assert get_isolation_scope().get_telemetry_consent() is consent


def test_capture_message_respects_isolation_scope_consent(http_client):
    client = http_client()
    sentry_sdk.get_global_scope().set_client(client)
    try:
        consent = client.new_telemetry_consent()
        get_isolation_scope().set_telemetry_consent(consent)

        # An event id is returned even though the send is consent-gated.
        event_id = sentry_sdk.capture_message("gated")
        assert event_id is not None

        consent.revoke()
        assert sentry_sdk.capture_message("revoked") is None

        get_isolation_scope().set_telemetry_consent(None)
        assert sentry_sdk.capture_message("unbound") is not None
    finally:
        client.close()


def test_capture_exception_respects_isolation_scope_consent(http_client):
    client = http_client()
    sentry_sdk.get_global_scope().set_client(client)
    try:
        consent = client.new_telemetry_consent()
        get_isolation_scope().set_telemetry_consent(consent)

        try:
            raise ValueError("boom")
        except ValueError:
            assert sentry_sdk.capture_exception() is not None

        consent.revoke()
        try:
            raise ValueError("boom again")
        except ValueError:
            assert sentry_sdk.capture_exception() is None
    finally:
        client.close()


def test_consent_identity_is_never_serialized(http_client, capturing_server):
    client = http_client()
    sentry_sdk.get_global_scope().set_client(client)
    consent = client.new_telemetry_consent()
    get_isolation_scope().set_telemetry_consent(consent)

    sentry_sdk.capture_message("secret")
    client.flush(timeout=5)

    assert len(capturing_server.received) == 1
    body = gzip.decompress(capturing_server.received[0])
    assert b"_telemetry_consents" not in body
    assert hex(id(consent)).encode() not in body


def test_revoked_consent_drops_envelope_on_flush(http_client, capturing_server):
    client = http_client()
    sentry_sdk.get_global_scope().set_client(client)
    consent = client.new_telemetry_consent()
    get_isolation_scope().set_telemetry_consent(consent)

    sentry_sdk.capture_message("doomed")
    consent.revoke()
    client.flush(timeout=5)

    assert capturing_server.received == []


def test_revoke_cancels_waiting_envelopes_and_frees_queue_slots(
    http_client, capturing_server
):
    client = http_client(transport_queue_size=2)
    sentry_sdk.get_global_scope().set_client(client)
    consent = client.new_telemetry_consent()
    get_isolation_scope().set_telemetry_consent(consent)
    worker = client.transport._worker

    # Block the worker on the first request.
    capturing_server.block.set()
    sentry_sdk.capture_message("in flight")
    deadline = time.time() + 5
    while worker._queue.qsize() > 0 and time.time() < deadline:
        time.sleep(0.01)

    # Fill the queue with envelopes still waiting to be sent.
    sentry_sdk.capture_message("waiting 1")
    sentry_sdk.capture_message("waiting 2")
    deadline = time.time() + 5
    while worker._queue.qsize() < 2 and time.time() < deadline:
        time.sleep(0.01)
    assert worker._queue.qsize() == 2
    assert len(consent._pending) == 2

    # Revoking must cancel the waiting envelopes immediately.
    consent.revoke()
    deadline = time.time() + 5
    while worker._queue.qsize() > 0 and time.time() < deadline:
        time.sleep(0.01)
    assert worker._queue.qsize() == 0
    assert consent._pending == []

    # The freed queue slot is usable right away, while the worker is busy.
    get_isolation_scope().set_telemetry_consent(None)
    assert sentry_sdk.capture_message("fits again") is not None
    assert not worker.full()

    capturing_server.block.clear()
    client.flush(timeout=5)

    assert _envelope_messages(capturing_server) == ["in flight", "fits again"]


def test_send_that_became_eligible_completes_after_revoke(
    http_client, capturing_server
):
    client = http_client()
    sentry_sdk.get_global_scope().set_client(client)
    consent = client.new_telemetry_consent()
    get_isolation_scope().set_telemetry_consent(consent)
    worker = client.transport._worker

    capturing_server.block.set()
    sentry_sdk.capture_message("winner")

    # Wait until the worker has dequeued the envelope and is blocked inside
    # the HTTP request, i.e. after the request body was prepared.
    deadline = time.time() + 5
    while worker._queue.qsize() > 0 and time.time() < deadline:
        time.sleep(0.01)
    time.sleep(0.2)

    # Too late: the send already obtained its irrevocable eligibility.
    consent.revoke()
    capturing_server.block.clear()
    client.flush(timeout=5)

    assert _envelope_messages(capturing_server) == ["winner"]


def test_transaction_constrained_by_start_and_finish_consents(
    http_client, capturing_server
):
    client = http_client(traces_sample_rate=1.0)
    sentry_sdk.get_global_scope().set_client(client)

    start_consent = client.new_telemetry_consent()
    get_isolation_scope().set_telemetry_consent(start_consent)
    transaction = sentry_sdk.start_transaction(name="tx", sampled=True)
    assert transaction._telemetry_consent is start_consent

    finish_consent = client.new_telemetry_consent()
    get_isolation_scope().set_telemetry_consent(finish_consent)
    assert transaction.finish() is not None
    client.flush(timeout=5)
    assert len(capturing_server.received) == 1

    # A consent revoked between start and finish blocks the transaction.
    another = client.new_telemetry_consent()
    get_isolation_scope().set_telemetry_consent(another)
    second = sentry_sdk.start_transaction(name="tx2", sampled=True)
    get_isolation_scope().set_telemetry_consent(None)
    another.revoke()
    assert second.finish() is None

    # A consent revoked only at finish time blocks the transaction.
    start_binding = client.new_telemetry_consent()
    finish_binding = client.new_telemetry_consent()
    get_isolation_scope().set_telemetry_consent(start_binding)
    third = sentry_sdk.start_transaction(name="tx3", sampled=True)
    get_isolation_scope().set_telemetry_consent(finish_binding)
    finish_binding.revoke()
    assert third.finish() is None

    client.flush(timeout=5)
    assert len(capturing_server.received) == 1


def test_foreign_client_consent_blocks_capture(http_client):
    sending_client = http_client()
    other_client = http_client()
    sentry_sdk.get_global_scope().set_client(sending_client)

    foreign_consent = other_client.new_telemetry_consent()
    # Simulate a bound consent whose owning client no longer sends.
    get_isolation_scope()._telemetry_consent = foreign_consent

    # The envelope must be dropped before it reaches the transport.
    assert sentry_sdk.capture_message("foreign") is None
    assert sending_client.transport._worker._queue.qsize() == 0


def test_attachments_are_dropped_with_the_envelope(http_client, capturing_server):
    client = http_client()
    sentry_sdk.get_global_scope().set_client(client)
    consent = client.new_telemetry_consent()

    with isolation_scope() as scope:
        scope.set_telemetry_consent(consent)
        scope.add_attachment(bytes=b"binary", filename="file.txt")
        sentry_sdk.capture_message("with attachment")

    consent.revoke()
    client.flush(timeout=5)
    assert capturing_server.received == []


def test_unbound_captures_are_unaffected(http_client, capturing_server):
    client = http_client()
    sentry_sdk.get_global_scope().set_client(client)

    assert sentry_sdk.capture_message("plain") is not None
    client.flush(timeout=5)
    assert _envelope_messages(capturing_server) == ["plain"]
