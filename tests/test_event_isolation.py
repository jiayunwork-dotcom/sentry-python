"""
Tests for per-capture isolation of event payloads.

Capturing an event (repeatedly or concurrently) must never mutate the
dictionaries/lists handed in by the caller or stored on a scope, while event
processors keep observing their own modifications through every alias of a
container within the same capture.
"""

import copy
import gc
import threading
import tracemalloc

import sentry_sdk
from sentry_sdk import Scope, capture_event
from sentry_sdk.scrubber import EventScrubber


def _snapshot(value):
    return copy.deepcopy(value)


def test_capture_event_does_not_mutate_caller_event(sentry_init, capture_events):
    sentry_init(default_integrations=False)
    events = capture_events()

    event = {
        "message": "hello",
        "extra": {"password": "hunter2", "nested": {"keep": 1}},
        "tags": {"region": "eu"},
    }
    original = _snapshot(event)

    capture_event(event)
    capture_event(event)

    assert event == original
    assert "event_id" not in event

    first, second = events
    assert first["message"] == second["message"] == "hello"
    # Every successful capture gets its own id.
    assert first["event_id"] != second["event_id"]


def test_repeated_capture_each_gets_one_scope_breadcrumb(sentry_init, capture_events):
    sentry_init(default_integrations=False)
    events = capture_events()

    scope = sentry_sdk.get_current_scope()
    scope.add_breadcrumb({"message": "scope crumb"})

    capture_event({"message": "one"})
    capture_event({"message": "two"})

    first, second = events
    assert len(first["breadcrumbs"]["values"]) == 1
    assert len(second["breadcrumbs"]["values"]) == 1
    assert first["breadcrumbs"]["values"][0]["message"] == "scope crumb"
    assert second["breadcrumbs"]["values"][0]["message"] == "scope crumb"

    # The scope's own breadcrumb storage is untouched.
    assert len(scope._breadcrumbs) == 1


def test_scrubbing_marks_filtered_values_without_mutating_input(
    sentry_init, capture_events
):
    sentry_init(
        default_integrations=False,
        event_scrubber=EventScrubber(recursive=True),
    )
    events = capture_events()

    event = {
        "extra": {
            "password": "top secret",
            "nested": {"token": "abc"},
        }
    }
    original = _snapshot(event)

    capture_event(event)
    capture_event(event)

    first, second = events
    assert first["extra"]["password"] == "[Filtered]"
    assert first["extra"]["nested"]["token"] == "[Filtered]"
    assert first["_meta"]["extra"]["password"] == {"": {"rem": [["!config", "s"]]}}
    assert second["extra"]["password"] == "[Filtered]"
    assert second["extra"]["nested"]["token"] == "[Filtered]"

    # The application still holds the unfiltered values.
    assert event == original


def test_provided_event_id_is_reused(sentry_init, capture_events):
    sentry_init(default_integrations=False)
    events = capture_events()

    event = {"message": "with id", "event_id": "fixed-event-id"}
    original = _snapshot(event)

    returned = capture_event(event)

    assert returned == "fixed-event-id"
    assert events[0]["event_id"] == "fixed-event-id"
    assert event == original


def test_scope_containers_are_not_mutated(sentry_init, capture_events):
    sentry_init(
        default_integrations=False,
        event_scrubber=EventScrubber(recursive=True),
    )
    events = capture_events()

    scope = sentry_sdk.get_current_scope()
    user = {"id": 42, "password": "pw"}
    extra = {"secret": "s", "safe": [1, 2, 3]}
    scope.set_user(user)
    scope.set_extra("payload", extra)

    capture_event({"message": "hi"})
    capture_event({"message": "hi again"})

    assert scope._user == {"id": 42, "password": "pw"}
    assert scope._extras == {"payload": {"secret": "s", "safe": [1, 2, 3]}}

    event = events[0]
    assert event["user"]["password"] == "[Filtered]"
    assert event["extra"]["payload"]["secret"] == "[Filtered]"


def test_event_processor_modification_visible_through_aliases(
    sentry_init, capture_events
):
    sentry_init(default_integrations=False)
    events = capture_events()

    scope = sentry_sdk.get_current_scope()

    def processor(event, hint):
        event["extra"]["shared"]["x"] = 999
        event["extra"]["shared_list"].append("z")
        return event

    scope.add_event_processor(processor)

    shared_dict = {"x": 1}
    shared_list = ["a"]
    event = {
        "message": "aliases",
        "extra": {
            "shared": shared_dict,
            "alias": shared_dict,
            "shared_list": shared_list,
            "alias_list": shared_list,
        },
    }

    capture_event(event)

    (captured,) = events
    assert captured["extra"]["shared"]["x"] == 999
    assert captured["extra"]["alias"]["x"] == 999
    assert captured["extra"]["shared_list"] == ["a", "z"]
    assert captured["extra"]["alias_list"] == ["a", "z"]

    # The caller's containers stay as they were.
    assert shared_dict == {"x": 1}
    assert shared_list == ["a"]


def test_event_processor_returning_none_drops_event_and_keeps_data(
    sentry_init, capture_events
):
    sentry_init(default_integrations=False)
    events = capture_events()

    scope = sentry_sdk.get_current_scope()
    scope.add_event_processor(lambda event, hint: None)

    event = {"message": "dropped", "extra": {"nested": {"a": [1, 2]}}}
    original = _snapshot(event)

    assert capture_event(event) is None
    assert events == []
    assert event == original


def test_processor_returning_new_event_still_isolated(sentry_init, capture_events):
    sentry_init(default_integrations=False)
    events = capture_events()

    scope = sentry_sdk.get_current_scope()

    def processor(event, hint):
        new_event = {"message": "rebuilt", "extra": event["extra"]}
        new_event["extra"]["added_by_processor"] = True
        return new_event

    scope.add_event_processor(processor)

    extra = {"original": True}
    event = {"message": "original", "extra": extra}

    capture_event(event)
    capture_event(event)

    assert [e["message"] for e in events] == ["rebuilt", "rebuilt"]
    assert all(e["extra"]["added_by_processor"] is True for e in events)
    assert extra == {"original": True}


def test_concurrent_captures_keep_mutations_independent(sentry_init, capture_envelopes):
    sentry_init(
        default_integrations=False,
        event_scrubber=EventScrubber(recursive=True),
    )
    envelopes = capture_envelopes()

    # The exact same input and scope are read concurrently.
    shared_event = {
        "message": "concurrent",
        "extra": {"password": "secret", "numbers": [1, 2, 3]},
    }
    original = _snapshot(shared_event)

    current_scope = sentry_sdk.get_current_scope()
    barrier = threading.Barrier(8)
    errors = []

    def worker(worker_id):
        try:
            barrier.wait()
            for _ in range(50):

                def processor(captured_event, hint, worker_id=worker_id):
                    captured_event["extra"]["worker"] = worker_id
                    captured_event["extra"]["numbers"].append(worker_id)
                    return captured_event

                # A forked scope keeps the processor local to this thread.
                with sentry_sdk.new_scope() as thread_scope:
                    thread_scope.add_event_processor(processor)
                    current_scope.capture_event(shared_event)
        except Exception as error:  # pragma: no cover - test failure reporting
            errors.append(error)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []

    # Every capture produced an event, with per-capture processor mutations
    # that never leaked into another capture or into the shared input.
    assert len(envelopes) == 8 * 50
    for envelope in envelopes:
        captured = envelope.items[0].payload.json
        assert captured["extra"]["password"] == "[Filtered]"
        assert "worker" in captured["extra"]
        assert captured["extra"]["numbers"][:3] == [1, 2, 3]

    assert shared_event == original
    gc.collect()


def test_custom_values_never_deepcopied(sentry_init, capture_events):
    sentry_init(default_integrations=False)
    events = capture_events()

    class CustomValue:
        def __deepcopy__(self, memo):
            raise AssertionError("capture must not deepcopy custom values")

        def __repr__(self):
            return "custom-value"

    custom = CustomValue()
    event = {"message": "custom", "extra": {"obj": custom}}

    capture_event(event)
    capture_event(event)

    assert len(events) == 2
    assert event["extra"]["obj"] is custom


def test_capture_event_with_explicit_scope_argument(sentry_init, capture_events):
    sentry_init(default_integrations=False)
    events = capture_events()

    client = sentry_sdk.get_client()
    scope = Scope(ty=None, client=client)
    scope.set_tag("scope_tag", "present")

    event = {"message": "explicit scope"}
    original = _snapshot(event)

    returned = client.capture_event(event, scope=scope)
    client.capture_event(event, scope=scope)

    assert returned is not None
    assert all(e["tags"] == {"scope_tag": "present"} for e in events)
    assert event == original


def test_large_extra_list_isolation_stays_within_memory_budget(
    sentry_init, capture_envelopes
):
    sentry_init(default_integrations=False)  # default EventScrubber, no processors
    envelopes = capture_envelopes()

    # 500.000 distinct single-key dictionaries inside one extra list.
    big_list = [{"key_%d" % i: i} for i in range(500_000)]
    event = {"message": "large", "extra": {"items": big_list}}

    gc.collect()
    tracemalloc.start(25)
    try:
        snapshot_before = tracemalloc.take_snapshot()
        returned = capture_event(event)
        snapshot_after = tracemalloc.take_snapshot()
    finally:
        tracemalloc.stop()

    assert returned is not None

    additional_peak = sum(
        stat.size_diff
        for stat in snapshot_after.compare_to(snapshot_before, "lineno")
        if stat.size_diff > 0
    )
    assert additional_peak <= 8 * 1024 * 1024

    (captured,) = envelopes
    sent_event = captured.items[0].payload.json

    # The databag breadth (10) trims the list and records the original length.
    assert len(sent_event["extra"]["items"]) == 10
    assert sent_event["_meta"]["extra"]["items"][""] == {"len": 500_000}

    # The caller's list is untouched.
    assert len(event["extra"]["items"]) == 500_000
    assert event["extra"]["items"][0] == {"key_0": 0}
    assert event["extra"]["items"][-1] == {"key_499999": 499_999}
