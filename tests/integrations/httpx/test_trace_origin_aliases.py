import asyncio
import re

import httpx
import pytest

import sentry_sdk
from sentry_sdk import start_transaction
from sentry_sdk.integrations.httpx import HttpxIntegration
from sentry_sdk.scope import ScopeType
from sentry_sdk.tracing_utils import (
    get_trace_origin_alias_registry,
    normalize_trace_origin,
)

ORIGINAL_TRACE_ID = "01234567890123456789012345678901"
ORIGINAL_SENTRY_TRACE = "00000000000000000000000000000000-0000000000000000-1"

ALIAS_TRACEPARENT_RE = re.compile(r"^[0-9a-f]{32}-[0-9a-f]{16}$")


def _send(is_async, url=None, request=None, follow_redirects=False):
    """Run an HTTPX request through either a sync or async client."""
    if is_async:
        loop = asyncio.new_event_loop()
        try:

            async def _go():
                async with httpx.AsyncClient(
                    follow_redirects=follow_redirects
                ) as client:
                    if request is not None:
                        return await client.send(request)
                    return await client.get(url)

            return loop.run_until_complete(_go())
        finally:
            loop.close()

    with httpx.Client(follow_redirects=follow_redirects) as client:
        if request is not None:
            return client.send(request)
        return client.get(url)


def _expected_alias_traceparent(url, trace_id, span_id):
    client = sentry_sdk.get_client()
    registry = get_trace_origin_alias_registry(client)
    origin = normalize_trace_origin(url)
    alias_trace_id = registry.get_trace_id_alias(origin, trace_id)
    alias_span_id = registry.get_span_id_alias(origin, span_id)
    return "%s-%s" % (alias_trace_id, alias_span_id), alias_trace_id


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
def test_httpx_alias_headers(sentry_init, httpx_mock, is_async):
    httpx_mock.add_response()

    sentry_init(
        trace_origin_aliases=True,
        traces_sample_rate=1.0,
        integrations=[HttpxIntegration()],
    )

    url = "http://example.com/"
    with start_transaction(
        name="/interactions/other-dogs/new-dog",
        op="greeting.sniff",
        trace_id=ORIGINAL_TRACE_ID,
        sampled=True,
    ) as transaction:
        response = _send(is_async, url=url)
        request_span = transaction._span_recorder.spans[-1]

    assert response.status_code == 200

    recorded = httpx_mock.get_request()
    sentry_trace = recorded.headers["sentry-trace"]
    assert ALIAS_TRACEPARENT_RE.match(sentry_trace)

    expected, alias_trace_id = _expected_alias_traceparent(
        url, ORIGINAL_TRACE_ID, request_span.span_id
    )
    assert sentry_trace == expected
    # The alias never carries the sampling bit and is not the original id.
    assert len(sentry_trace.split("-")) == 2
    assert alias_trace_id != ORIGINAL_TRACE_ID
    assert request_span.span_id not in sentry_trace

    assert recorded.headers["baggage"] == "sentry-trace_id=%s" % alias_trace_id


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
def test_httpx_alias_baggage_sanitized_and_original_request_untouched(
    sentry_init, httpx_mock, is_async
):
    httpx_mock.add_response()

    sentry_init(
        trace_origin_aliases=True,
        traces_sample_rate=1.0,
        integrations=[HttpxIntegration()],
    )

    url = "http://example.com/"
    original_request = httpx.Request(
        "GET",
        url,
        headers=[
            ("X-Caller", "keep-me"),
            (
                "baGGage",
                "third=1, sentry-trace_id=old-trace, SENTRY-FOO=bar, "
                "Sentry-Bar=baz, other=2",
            ),
            ("sentry-trace", ORIGINAL_SENTRY_TRACE),
        ],
    )

    with start_transaction(
        name="tx", trace_id=ORIGINAL_TRACE_ID, sampled=True
    ) as transaction:
        _send(is_async, request=original_request)
        request_span = transaction._span_recorder.spans[-1]

    recorded = httpx_mock.get_request()

    # The caller's reusable Request is completely untouched.
    assert original_request.headers["sentry-trace"] == ORIGINAL_SENTRY_TRACE
    assert "old-trace" in original_request.headers["baggage"]
    assert original_request.headers["x-caller"] == "keep-me"
    assert "sentry-foo" in original_request.headers["baggage"].lower()

    # The request that actually went out carries the alias headers.
    expected, alias_trace_id = _expected_alias_traceparent(
        url, ORIGINAL_TRACE_ID, request_span.span_id
    )
    assert recorded.headers["sentry-trace"] == expected

    baggage = recorded.headers["baggage"]
    assert baggage == "third=1,other=2,sentry-trace_id=%s" % alias_trace_id
    assert "old-trace" not in baggage
    assert "sentry-foo" not in baggage.lower()
    assert "sentry-bar" not in baggage.lower()
    assert "third=1" in baggage and "other=2" in baggage

    # Relative order of the caller's headers is preserved.
    names = [name.decode().lower() for name, _ in recorded.headers.raw]
    assert names.index("x-caller") < names.index("baggage")
    assert names.index("baggage") < names.index("sentry-trace")


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
def test_httpx_alias_redirects_get_per_hop_origins(sentry_init, httpx_mock, is_async):
    httpx_mock.add_response(
        url="http://source.example/start",
        status_code=302,
        headers={"location": "http://target.example/end"},
    )
    httpx_mock.add_response(url="http://target.example/end", status_code=200)

    sentry_init(
        trace_origin_aliases=True,
        traces_sample_rate=1.0,
        integrations=[HttpxIntegration()],
    )

    with start_transaction(
        name="tx", trace_id=ORIGINAL_TRACE_ID, sampled=True
    ) as transaction:
        _send(
            is_async,
            url="http://source.example/start",
            follow_redirects=True,
        )
        request_span = transaction._span_recorder.spans[-1]

    requests = httpx_mock.get_requests()
    assert len(requests) == 2
    source_request, target_request = requests

    source_expected, source_alias_trace = _expected_alias_traceparent(
        str(source_request.url), ORIGINAL_TRACE_ID, request_span.span_id
    )
    target_expected, target_alias_trace = _expected_alias_traceparent(
        str(target_request.url), ORIGINAL_TRACE_ID, request_span.span_id
    )

    # Same frozen source span, but each hop's origin gets its own aliases.
    assert source_request.headers["sentry-trace"] == source_expected
    assert target_request.headers["sentry-trace"] == target_expected
    assert source_alias_trace != target_alias_trace
    assert source_expected.split("-")[1] != target_expected.split("-")[1]

    assert source_request.headers["baggage"] == (
        "sentry-trace_id=%s" % source_alias_trace
    )
    assert target_request.headers["baggage"] == (
        "sentry-trace_id=%s" % target_alias_trace
    )


def test_httpx_alias_redirects_respect_trace_propagation_targets_per_hop(
    sentry_init, httpx_mock
):
    httpx_mock.add_response(
        url="http://source.example/start",
        status_code=302,
        headers={"location": "http://target.example/end"},
    )
    httpx_mock.add_response(url="http://target.example/end", status_code=200)

    sentry_init(
        trace_origin_aliases=True,
        traces_sample_rate=1.0,
        trace_propagation_targets=["http://source.example"],
        integrations=[HttpxIntegration()],
    )

    with start_transaction(name="tx", trace_id=ORIGINAL_TRACE_ID, sampled=True):
        _send(False, url="http://source.example/start", follow_redirects=True)

    source_request, target_request = httpx_mock.get_requests()

    assert "sentry-trace" in source_request.headers
    # The second hop's origin does not match the targets: its existing
    # sentry headers are replaced by the empty hop result (removed).
    assert "sentry-trace" not in target_request.headers
    assert "baggage" not in target_request.headers


def test_httpx_alias_source_stays_frozen_when_scope_changes_mid_redirect(
    sentry_init, httpx_mock
):
    def redirect_callback(request):
        # Simulate another component taking over the active scope while the
        # redirect chain is in progress.
        rogue_scope = sentry_sdk.Scope(ty=ScopeType.CURRENT)
        rogue_scope._span = "not-a-real-span"
        sentry_sdk.Scope.set_current_scope(rogue_scope)
        return httpx.Response(
            status_code=302,
            headers={"location": "http://target.example/end"},
        )

    httpx_mock.add_callback(redirect_callback, url="http://source.example/start")
    httpx_mock.add_response(url="http://target.example/end", status_code=200)

    sentry_init(
        trace_origin_aliases=True,
        traces_sample_rate=1.0,
        integrations=[HttpxIntegration()],
    )

    with start_transaction(
        name="tx", trace_id=ORIGINAL_TRACE_ID, sampled=True
    ) as transaction:
        _send(False, url="http://source.example/start", follow_redirects=True)
        request_span = transaction._span_recorder.spans[-1]

    _, target_request = httpx_mock.get_requests()
    expected, _ = _expected_alias_traceparent(
        str(target_request.url), ORIGINAL_TRACE_ID, request_span.span_id
    )

    # The second hop still derives its alias from the span captured before
    # the first hop, not from the swapped-in active scope.
    assert target_request.headers["sentry-trace"] == expected


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
def test_httpx_alias_removes_existing_trace_without_original_source(
    sentry_init, httpx_mock, is_async
):
    httpx_mock.add_response()

    sentry_init(
        trace_origin_aliases=True,
        traces_sample_rate=1.0,
        integrations=[HttpxIntegration()],
    )

    original_request = httpx.Request(
        "GET",
        "http://example.com/",
        headers={
            "sentry-trace": ORIGINAL_SENTRY_TRACE,
            "baggage": "sentry-trace_id=old-trace, third=1",
        },
    )

    # No transaction/span is active, so there is no original sentry-trace
    # to alias. The caller-supplied identifiers must not be forwarded.
    _send(is_async, request=original_request)

    recorded = httpx_mock.get_request()
    assert "sentry-trace" not in recorded.headers
    # Caller's non-sentry baggage member survives, sentry member is gone.
    assert recorded.headers.get("baggage") == "third=1"
    # The original request itself is still untouched.
    assert original_request.headers["sentry-trace"] == ORIGINAL_SENTRY_TRACE


def test_httpx_alias_keeps_local_trace_ids_in_events(
    sentry_init, capture_events, httpx_mock
):
    httpx_mock.add_response()

    sentry_init(
        trace_origin_aliases=True,
        traces_sample_rate=1.0,
        integrations=[HttpxIntegration()],
    )
    events = capture_events()

    url = "http://alias.example/"
    with start_transaction(name="local-tx", trace_id=ORIGINAL_TRACE_ID, sampled=True):
        _send(False, url=url)

    (event,) = events
    assert event["contexts"]["trace"]["trace_id"] == ORIGINAL_TRACE_ID
    assert event["spans"][0]["trace_id"] == ORIGINAL_TRACE_ID

    recorded = httpx_mock.get_request()
    assert recorded.headers["sentry-trace"].split("-")[0] != ORIGINAL_TRACE_ID
