import re
import threading

import pytest

import sentry_sdk
from sentry_sdk.scope import ScopeType
from sentry_sdk.tracing_utils import (
    PropagationContext,
    get_trace_origin_alias_registry,
    normalize_trace_origin,
)

ALIAS_TRACE_RE = re.compile(r"^[0-9a-f]{32}$")
ALIAS_SPAN_RE = re.compile(r"^[0-9a-f]{16}$")
ALIAS_TRACEPARENT_RE = re.compile(r"^([0-9a-f]{32})-([0-9a-f]{16})$")

ORIGINAL_TRACE_ID = "01234567890123456789012345678901"


def test_trace_origin_aliases_defaults_to_false(sentry_init):
    sentry_init()

    client = sentry_sdk.get_client()
    assert client.options["trace_origin_aliases"] is False


@pytest.mark.parametrize("value", [True, False])
def test_trace_origin_aliases_accepts_boolean(sentry_init, value):
    sentry_init(trace_origin_aliases=value)

    assert sentry_sdk.get_client().options["trace_origin_aliases"] is value


@pytest.mark.parametrize(
    "value",
    [1, 0, 1.0, "true", "false", "yes", "no", None, ["True"], {"enabled": True}],
)
def test_trace_origin_aliases_rejects_non_boolean(sentry_init, value):
    with pytest.raises(ValueError):
        sentry_init(trace_origin_aliases=value)


@pytest.mark.parametrize(
    "url,origin",
    [
        ("http://example.com/", "http://example.com:80"),
        ("http://example.com:80/", "http://example.com:80"),
        ("HTTP://EXAMPLE.COM:8080/path", "http://example.com:8080"),
        ("https://example.com/", "https://example.com:443"),
        ("https://example.com:443/", "https://example.com:443"),
        ("HTTPS://Example.COM:8443/x", "https://example.com:8443"),
        ("http://[::1]:8080/", "http://[::1]:8080"),
    ],
)
def test_normalize_trace_origin(url, origin):
    assert normalize_trace_origin(url) == origin


@pytest.mark.parametrize(
    "url",
    [
        "",
        "not-a-url",
        "example.com",
        "ftp://example.com/",
        "file:///tmp/foo",
        "http://",
        "http:///path",
        "https://",
        "http://example.com:notaport/",
        1234,
        None,
    ],
)
def test_normalize_trace_origin_rejects_invalid_url(url):
    with pytest.raises(ValueError):
        normalize_trace_origin(url)


def test_invalid_destination_raises_value_error_eagerly(sentry_init):
    sentry_init(trace_origin_aliases=True, traces_sample_rate=1.0)

    scope = sentry_sdk.get_current_scope()

    # The error is raised when the generator is created, not only on iteration.
    with pytest.raises(ValueError):
        scope.iter_trace_propagation_headers(destination_url="not-a-url")

    with pytest.raises(ValueError):
        list(scope.iter_trace_propagation_headers(destination_url="ftp://x.com/"))


def test_scope_headers_without_destination_keep_original_ids(sentry_init):
    # The option being enabled must not change the no-destination usage
    # (manual calls and other integrations keep the original behavior).
    sentry_init(trace_origin_aliases=True, traces_sample_rate=1.0)

    scope = sentry_sdk.get_current_scope()
    with sentry_sdk.start_transaction(
        name="tx", trace_id=ORIGINAL_TRACE_ID, sampled=True
    ) as transaction:
        headers = dict(scope.iter_trace_propagation_headers())

    assert headers["sentry-trace"] == (
        "%s-%s-1" % (ORIGINAL_TRACE_ID, transaction.span_id)
    )
    assert headers["baggage"].startswith("sentry-trace_id=%s" % ORIGINAL_TRACE_ID)


def test_scope_alias_headers_format_and_difference(sentry_init):
    sentry_init(trace_origin_aliases=True, traces_sample_rate=1.0)

    scope = sentry_sdk.get_current_scope()
    with sentry_sdk.start_transaction(
        name="tx", trace_id=ORIGINAL_TRACE_ID, sampled=True
    ) as transaction:
        headers = dict(
            scope.iter_trace_propagation_headers(destination_url="http://example.com/")
        )

    traceparent = headers["sentry-trace"]
    match = ALIAS_TRACEPARENT_RE.match(traceparent)
    assert match is not None, traceparent

    alias_trace_id, alias_span_id = match.groups()
    assert ALIAS_TRACE_RE.match(alias_trace_id)
    assert ALIAS_SPAN_RE.match(alias_span_id)
    assert int(alias_trace_id, 16) != 0
    assert int(alias_span_id, 16) != 0

    assert alias_trace_id != ORIGINAL_TRACE_ID
    assert alias_span_id != transaction.span_id
    # The sampling bit is omitted.
    assert len(traceparent.split("-")) == 2

    # Baggage carries the aligned alias trace id and nothing else sentry-ish
    # from the original context.
    assert headers["baggage"] == "sentry-trace_id=%s" % alias_trace_id


def test_scope_alias_is_stable_per_origin_and_default_port(sentry_init):
    sentry_init(trace_origin_aliases=True, traces_sample_rate=1.0)

    scope = sentry_sdk.get_current_scope()
    with sentry_sdk.start_transaction(
        name="tx", trace_id=ORIGINAL_TRACE_ID, sampled=True
    ):
        first = dict(
            scope.iter_trace_propagation_headers(destination_url="http://example.com/")
        )["sentry-trace"]
        # Same origin after default-port normalization and a different path.
        second = dict(
            scope.iter_trace_propagation_headers(
                destination_url="http://example.com:80/some/path"
            )
        )["sentry-trace"]
        third = dict(
            scope.iter_trace_propagation_headers(destination_url="http://example.com/")
        )["sentry-trace"]

    assert first == second == third


def test_scope_alias_changes_with_origin(sentry_init):
    sentry_init(trace_origin_aliases=True, traces_sample_rate=1.0)

    scope = sentry_sdk.get_current_scope()
    with sentry_sdk.start_transaction(
        name="tx", trace_id=ORIGINAL_TRACE_ID, sampled=True
    ):
        http_origin = dict(
            scope.iter_trace_propagation_headers(destination_url="http://example.com/")
        )["sentry-trace"]
        https_origin = dict(
            scope.iter_trace_propagation_headers(destination_url="https://example.com/")
        )["sentry-trace"]
        other_host = dict(
            scope.iter_trace_propagation_headers(
                destination_url="http://other.example/"
            )
        )["sentry-trace"]

    assert http_origin != https_origin
    assert http_origin != other_host
    assert https_origin != other_host


def test_scope_alias_distinguishes_trace_ids_within_origin(sentry_init):
    sentry_init(trace_origin_aliases=True, traces_sample_rate=1.0)

    scope = sentry_sdk.get_current_scope()
    with sentry_sdk.start_transaction(
        name="tx-a", trace_id="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", sampled=True
    ):
        alias_a = dict(
            scope.iter_trace_propagation_headers(
                destination_url="http://same-origin.example/"
            )
        )["sentry-trace"].split("-")[0]

    with sentry_sdk.start_transaction(
        name="tx-b", trace_id="bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb", sampled=True
    ):
        alias_b = dict(
            scope.iter_trace_propagation_headers(
                destination_url="http://same-origin.example/"
            )
        )["sentry-trace"].split("-")[0]

    assert ALIAS_TRACE_RE.match(alias_a)
    assert ALIAS_TRACE_RE.match(alias_b)
    assert alias_a != alias_b


def test_scope_alias_registry_is_scoped_to_client(sentry_init):
    sentry_init(trace_origin_aliases=True)
    registry_one = get_trace_origin_alias_registry(sentry_sdk.get_client())

    sentry_init(trace_origin_aliases=True)
    registry_two = get_trace_origin_alias_registry(sentry_sdk.get_client())

    assert registry_one is not registry_two

    # Each registry keeps stable mappings.
    assert registry_one.get_trace_id_alias(
        "http://example.com:80", ORIGINAL_TRACE_ID
    ) == registry_one.get_trace_id_alias("http://example.com:80", ORIGINAL_TRACE_ID)


def test_scope_alias_concurrent_first_lookups_are_consistent(sentry_init):
    sentry_init(trace_origin_aliases=True, traces_sample_rate=1.0)

    # A shared scope with a fixed propagation context (same original ids
    # for every concurrent caller).
    shared_scope = sentry_sdk.Scope(ty=ScopeType.CURRENT)
    shared_scope._propagation_context = PropagationContext(
        trace_id=ORIGINAL_TRACE_ID,
        span_id="0011223344556677",
    )

    results = []
    errors = []

    def worker():
        try:
            headers = dict(
                shared_scope.iter_trace_propagation_headers(
                    destination_url="http://concurrent.example/"
                )
            )
            results.append(headers["sentry-trace"])
        except Exception as exc:  # pragma: no cover - failure reporting
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(32)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert not errors
    assert len(results) == 32
    assert len(set(results)) == 1
    assert ALIAS_TRACEPARENT_RE.match(results[0])


def test_propagate_traces_false_disables_destination_headers(sentry_init):
    sentry_init(
        trace_origin_aliases=True,
        propagate_traces=False,
        traces_sample_rate=1.0,
    )

    scope = sentry_sdk.get_current_scope()
    with sentry_sdk.start_transaction(
        name="tx", trace_id=ORIGINAL_TRACE_ID, sampled=True
    ):
        headers = list(
            scope.iter_trace_propagation_headers(destination_url="http://example.com/")
        )

    assert headers == []


def test_trace_propagation_targets_gate_destination_headers(sentry_init):
    sentry_init(
        trace_origin_aliases=True,
        traces_sample_rate=1.0,
        trace_propagation_targets=["https://allowed.example"],
    )

    scope = sentry_sdk.get_current_scope()
    with sentry_sdk.start_transaction(
        name="tx", trace_id=ORIGINAL_TRACE_ID, sampled=True
    ):
        blocked = list(
            scope.iter_trace_propagation_headers(
                destination_url="http://blocked.example/"
            )
        )
        allowed = dict(
            scope.iter_trace_propagation_headers(
                destination_url="https://allowed.example/path"
            )
        )

    assert blocked == []
    assert ALIAS_TRACEPARENT_RE.match(allowed["sentry-trace"])
    assert (
        allowed["baggage"]
        == "sentry-trace_id=%s" % allowed["sentry-trace"].split("-")[0]
    )


def test_alias_baggage_strips_sentry_members_case_insensitive():
    from sentry_sdk.tracing_utils import build_aliased_baggage

    baggage = "third=1, sentry-trace_id=old, SENTRY-FOO=bar, " "Sentry-Bar=baz, other=2"
    result = build_aliased_baggage(baggage, "a" * 32)

    assert result == "third=1,other=2,sentry-trace_id=%s" % ("a" * 32)
