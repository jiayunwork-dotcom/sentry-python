import sentry_sdk
from sentry_sdk.consts import OP, SPANDATA
from sentry_sdk.integrations import Integration, DidNotEnable
from sentry_sdk.tracing import BAGGAGE_HEADER_NAME
from sentry_sdk.tracing_utils import (
    build_aliased_baggage,
    should_propagate_trace,
    strip_sentry_baggage_members,
)
from sentry_sdk.utils import (
    ContextVar,
    SENSITIVE_DATA_SUBSTITUTE,
    capture_internal_exceptions,
    ensure_integration_enabled,
    logger,
    parse_url,
)

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Any
    from typing import Dict

try:
    from httpx import AsyncClient, Client, Headers, Request, Response  # type: ignore
except ImportError:
    raise DidNotEnable("httpx is not installed")

__all__ = ["HttpxIntegration"]


class HttpxIntegration(Integration):
    identifier = "httpx"
    origin = f"auto.http.{identifier}"

    @staticmethod
    def setup_once():
        # type: () -> None
        """
        httpx has its own transport layer and can be customized when needed,
        so patch Client.send and AsyncClient.send to support both synchronous and async interfaces.
        """
        _install_httpx_client()
        _install_httpx_async_client()


class _HopPropagationState:
    """
    The trace source captured once per ``send`` call, before the first hop.

    Redirects only change the destination URL; even if the active scope
    changes while the request is being followed, every hop keeps using the
    span/scope that was originally resolved.
    """

    __slots__ = ("scope", "span")

    def __init__(self, scope, span):
        # type: (Any, Any) -> None
        self.scope = scope
        self.span = span


# Set for the duration of a single (possibly redirecting) send when
# ``trace_origin_aliases`` is enabled. The per-hop ``_send_single_request``
# patches read it to apply destination-specific aliased headers.
_hop_propagation_state = ContextVar("sentry_httpx_hop_propagation_state", default=None)


def _copy_request_for_sending(request):
    # type: (Request) -> Request
    """
    Return a per-send copy of ``request`` with an independent headers
    mapping, so generated propagation headers never write back to the
    caller's reusable original Request.

    The stream is carried over (the same way httpx builds redirect
    requests) so request bodies keep working. Request extensions are
    copied when the installed httpx supports them.
    """
    try:
        return Request(
            method=request.method,
            url=request.url,
            headers=Headers(request.headers),
            stream=request.stream,
            extensions=request.extensions,
        )
    except TypeError:
        # Older httpx versions (e.g. 0.16) do not accept ``extensions``.
        return Request(
            method=request.method,
            url=request.url,
            headers=Headers(request.headers),
            stream=request.stream,
        )


def _apply_hop_trace_headers(request, state):
    # type: (Request, _HopPropagationState) -> None
    """
    Apply the propagation headers for a single HTTPX hop to ``request``.

    The destination-specific headers come from
    :meth:`sentry_sdk.Scope.iter_trace_propagation_headers` with
    ``destination_url`` set, so the ``propagate_traces`` and
    ``trace_propagation_targets`` gates as well as origin aliasing are
    applied per hop. An existing ``sentry-trace`` header is replaced with
    this hop's result or removed when this hop should not propagate.
    Baggage ``sentry-*`` members are stripped case-insensitively and the
    aligned ``sentry-trace_id`` is re-added only when tracing headers are
    sent for the hop.
    """
    url = str(request.url)

    generated_headers = {}  # type: Dict[str, str]
    for key, value in state.scope.iter_trace_propagation_headers(
        destination_url=url,
        span=state.span,
    ):
        generated_headers[key] = value

    sentry_trace = generated_headers.get("sentry-trace")

    if sentry_trace is not None:
        logger.debug(
            "[Tracing] Adding `sentry-trace` header %s to outgoing request to %s.",
            sentry_trace,
            url,
        )
        # Replacing through Headers keeps the original header position.
        request.headers["sentry-trace"] = sentry_trace
        alias_trace_id = sentry_trace.split("-", 1)[0]
    else:
        # This hop produced no trace header (gates closed or no original
        # trace): remove any pre-existing sentry-trace so the real id never
        # reaches a destination that is not meant to receive it.
        try:
            del request.headers["sentry-trace"]
        except KeyError:
            pass
        alias_trace_id = None

    existing_baggage = request.headers.get(BAGGAGE_HEADER_NAME)

    if alias_trace_id is not None:
        baggage = build_aliased_baggage(existing_baggage, alias_trace_id)
    else:
        baggage = strip_sentry_baggage_members(existing_baggage)

    if baggage:
        request.headers[BAGGAGE_HEADER_NAME] = baggage
    else:
        try:
            del request.headers[BAGGAGE_HEADER_NAME]
        except KeyError:
            pass


def _install_httpx_client():
    # type: () -> None
    real_send = Client.send
    real_send_single_request = Client._send_single_request

    @ensure_integration_enabled(HttpxIntegration, real_send)
    def send(self, request, **kwargs):
        # type: (Client, Request, **Any) -> Response
        parsed_url = None
        with capture_internal_exceptions():
            parsed_url = parse_url(str(request.url), sanitize=False)

        with sentry_sdk.start_span(
            op=OP.HTTP_CLIENT,
            name="%s %s"
            % (
                request.method,
                parsed_url.url if parsed_url else SENSITIVE_DATA_SUBSTITUTE,
            ),
            origin=HttpxIntegration.origin,
        ) as span:
            span.set_data(SPANDATA.HTTP_METHOD, request.method)
            if parsed_url is not None:
                span.set_data("url", parsed_url.url)
                span.set_data(SPANDATA.HTTP_QUERY, parsed_url.query)
                span.set_data(SPANDATA.HTTP_FRAGMENT, parsed_url.fragment)

            client = sentry_sdk.get_client()

            if client.options.get("trace_origin_aliases"):
                # Capture the source exactly where the legacy resolution
                # would have taken it (the span/scope active inside this
                # send's span context), then process every hop of the
                # actual send on a private copy of the request.
                send_request = _copy_request_for_sending(request)
                state = _HopPropagationState(sentry_sdk.get_current_scope(), span)
                token = _hop_propagation_state.set(state)
                try:
                    rv = real_send(self, send_request, **kwargs)
                finally:
                    _hop_propagation_state.reset(token)
            else:
                if should_propagate_trace(client, str(request.url)):
                    for (
                        key,
                        value,
                    ) in (
                        sentry_sdk.get_current_scope().iter_trace_propagation_headers()
                    ):
                        logger.debug(
                            "[Tracing] Adding `{key}` header {value} to outgoing request to {url}.".format(
                                key=key, value=value, url=request.url
                            )
                        )
                        if key == BAGGAGE_HEADER_NAME and request.headers.get(
                            BAGGAGE_HEADER_NAME
                        ):
                            # do not overwrite any existing baggage, just append to it
                            request.headers[key] += "," + value
                        else:
                            request.headers[key] = value

                rv = real_send(self, request, **kwargs)

            span.set_http_status(rv.status_code)
            span.set_data("reason", rv.reason_phrase)

            return rv

    def _sentry_send_single_request(self, request, *args, **kwargs):
        # type: (Client, Request, *Any, **Any) -> Response
        state = _hop_propagation_state.get()
        if state is None:
            return real_send_single_request(self, request, *args, **kwargs)

        with capture_internal_exceptions():
            _apply_hop_trace_headers(request, state)

        return real_send_single_request(self, request, *args, **kwargs)

    Client.send = send
    Client._send_single_request = _sentry_send_single_request


def _install_httpx_async_client():
    # type: () -> None
    real_send = AsyncClient.send
    real_send_single_request = AsyncClient._send_single_request

    async def send(self, request, **kwargs):
        # type: (AsyncClient, Request, **Any) -> Response
        if sentry_sdk.get_client().get_integration(HttpxIntegration) is None:
            return await real_send(self, request, **kwargs)

        parsed_url = None
        with capture_internal_exceptions():
            parsed_url = parse_url(str(request.url), sanitize=False)

        with sentry_sdk.start_span(
            op=OP.HTTP_CLIENT,
            name="%s %s"
            % (
                request.method,
                parsed_url.url if parsed_url else SENSITIVE_DATA_SUBSTITUTE,
            ),
            origin=HttpxIntegration.origin,
        ) as span:
            span.set_data(SPANDATA.HTTP_METHOD, request.method)
            if parsed_url is not None:
                span.set_data("url", parsed_url.url)
                span.set_data(SPANDATA.HTTP_QUERY, parsed_url.query)
                span.set_data(SPANDATA.HTTP_FRAGMENT, parsed_url.fragment)

            client = sentry_sdk.get_client()

            if client.options.get("trace_origin_aliases"):
                send_request = _copy_request_for_sending(request)
                state = _HopPropagationState(sentry_sdk.get_current_scope(), span)
                token = _hop_propagation_state.set(state)
                try:
                    rv = await real_send(self, send_request, **kwargs)
                finally:
                    _hop_propagation_state.reset(token)
            else:
                if should_propagate_trace(client, str(request.url)):
                    for (
                        key,
                        value,
                    ) in (
                        sentry_sdk.get_current_scope().iter_trace_propagation_headers()
                    ):
                        logger.debug(
                            "[Tracing] Adding `{key}` header {value} to outgoing request to {url}.".format(
                                key=key, value=value, url=request.url
                            )
                        )
                        if key == BAGGAGE_HEADER_NAME and request.headers.get(
                            BAGGAGE_HEADER_NAME
                        ):
                            # do not overwrite any existing baggage, just append to it
                            request.headers[key] += "," + value
                        else:
                            request.headers[key] = value

                rv = await real_send(self, request, **kwargs)

            span.set_http_status(rv.status_code)
            span.set_data("reason", rv.reason_phrase)

            return rv

    async def _sentry_send_single_request(self, request, *args, **kwargs):
        # type: (AsyncClient, Request, *Any, **Any) -> Response
        state = _hop_propagation_state.get()
        if state is None:
            return await real_send_single_request(self, request, *args, **kwargs)

        with capture_internal_exceptions():
            _apply_hop_trace_headers(request, state)

        return await real_send_single_request(self, request, *args, **kwargs)

    AsyncClient.send = send
    AsyncClient._send_single_request = _sentry_send_single_request
