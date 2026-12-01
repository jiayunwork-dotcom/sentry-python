"""
Per-capture isolation of event payloads.

Capturing an event must never mutate the dictionaries and lists the caller
passed in (or the ones stored on a ``Scope``).  At the same time, the event
processing pipeline (scope merging, event processors and the
:class:`sentry_sdk.scrubber.EventScrubber`) is written around in-place
modification of plain ``dict``/``list`` objects.

The wrappers in this module bridge that gap: they behave like regular
dictionaries and lists (including ``isinstance`` checks) but keep every
modification in a private, lazily allocated overlay instead of touching the
caller's objects.  Containers that are never modified keep sharing the
caller's objects, so isolating a capture does not copy large, untouched
payloads.

Only ``dict`` and ``list`` are wrapped: those are the only mutable containers
the event pipeline mutates.  Everything else (including custom objects and
their ``__deepcopy__``) is left untouched.
"""

from weakref import ref

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Any
    from typing import Dict
    from typing import List
    from typing import Optional
    from typing import Tuple


def _is_container(value):
    # type: (Any) -> bool
    return type(value) is dict or type(value) is list


class _Isolation:
    """Bookkeeping shared by every wrapper created for one capture."""

    __slots__ = ("wrappers",)

    def __init__(self):
        # type: () -> None
        # Maps the id() of an *original* caller/scope container to a weak
        # reference of the single wrapper representing it within this
        # capture.
        #
        # The registry's only job is alias resolution: repeated lookups of
        # the same container return the same wrapper.  It holds weak
        # references so it never keeps a wrapper alive on its own (which
        # would create wrapper <-> isolation reference cycles).  Wrappers
        # that receive writes stay alive through the strong element caches of
        # their parent wrapper, and the top-level event wrapper is held for
        # the whole capture.
        #
        # Lookups validate both liveness and identity because CPython reuses
        # id() values after garbage collection.
        self.wrappers = {}  # type: Dict[int, Any]

    def wrap(self, value):
        # type: (Any) -> Any
        if isinstance(value, (_IsolatedDict, _IsolatedList)):
            if value._isolation is self:
                return value
            # A wrapper from another capture: treat its current view as raw
            # input.  This does not normally happen.
            value = value._snapshot()

        if not _is_container(value):
            return value

        key = id(value)
        weak = self.wrappers.get(key)
        if weak is not None:
            existing = weak()
            if existing is not None and existing._raw is value:
                return existing

        if type(value) is dict:
            wrapper = _IsolatedDict(value, self)  # type: Any
        elif type(value) is list:
            wrapper = _IsolatedList(value, self)
        else:
            return value

        self.wrappers[key] = ref(wrapper)
        return wrapper

    def flatten(self, value):
        # type: (Any) -> Any
        """Resolve wrappers to plain ``dict``/``list`` containers.

        The serializer and everything after it expects regular containers, so
        the per-capture view is converted once all processing and scrubbing
        has finished.  Cyclic references are rebuilt as real cycles so the
        serializer's own cycle detection emits its ``<cyclic>`` marker.
        """
        return self._flatten(value, {})

    def _flatten(self, value, seen):
        # type: (Any, Dict[int, Any]) -> Any
        if isinstance(value, _IsolatedDict) and value._isolation is self:
            marker = id(value)
            if marker in seen:
                return seen[marker]
            plain_dict = {}  # type: Dict[Any, Any]
            seen[marker] = plain_dict
            for key, item in value._iter_items():
                plain_dict[key] = self._flatten(value._wrap_value(item), seen)
            seen.pop(marker, None)
            return plain_dict

        if isinstance(value, _IsolatedList) and value._isolation is self:
            marker = id(value)
            if marker in seen:
                return seen[marker]
            plain_list = []  # type: List[Any]
            seen[marker] = plain_list
            for index, item in value._iter_store():
                plain_list.append(self._flatten(value._wrap_element(index, item), seen))
            seen.pop(marker, None)
            return plain_list

        return value


class _IsolatedDict(dict):  # type: ignore[type-arg]
    """A dictionary whose writes land in a per-capture overlay."""

    __slots__ = (
        "_raw",
        "_isolation",
        "_writes",
        "_deletions",
        "_cache",
        "__weakref__",
    )

    def __init__(self, raw, isolation):
        # type: (Dict[Any, Any], _Isolation) -> None
        # Deliberately do not call dict.__init__: the inherited storage is
        # unused.  Reads fall through to the caller's raw dict and writes go
        # into the private overlay.
        self._raw = raw
        self._isolation = isolation
        self._writes = None  # type: Optional[Dict[Any, Any]]
        self._deletions = None  # type: Optional[set]  # type: ignore[type-arg]
        # Strong references to wrappers of container values that were
        # accessed (and may have been modified).  Lazily populated, keyed by
        # the id() of the raw container.
        self._cache = {}  # type: Dict[int, Any]

    def _wrap_value(self, value):
        # type: (Any) -> Any
        if _is_container(value):
            cached = self._cache.get(id(value))
            if cached is not None and cached._raw is value:
                return cached
            wrapped = self._isolation.wrap(value)
            self._cache[id(value)] = wrapped
            return wrapped
        return self._isolation.wrap(value)

    def _ensure_writes(self):
        # type: () -> Dict[Any, Any]
        if self._writes is None:
            self._writes = {}
            self._deletions = set()
        return self._writes

    def _lookup(self, key):
        # type: (Any) -> Tuple[bool, Any]
        if self._writes is not None and key in self._writes:
            return True, self._writes[key]
        if self._deletions is not None and key in self._deletions:
            return False, None
        if key in self._raw:
            return True, self._raw[key]
        return False, None

    def _iter_items(self):
        # type: () -> Any
        if self._writes is None:
            for key, value in self._raw.items():
                yield key, value
            return

        emitted = set()  # type: set  # type: ignore[type-arg]
        for key, value in self._writes.items():
            emitted.add(key)
            yield key, value
        deletions = self._deletions or set()
        for key, value in self._raw.items():
            if key not in emitted and key not in deletions:
                yield key, value

    # -- read access -----------------------------------------------------

    def __getitem__(self, key):
        # type: (Any) -> Any
        found, value = self._lookup(key)
        if not found:
            raise KeyError(key)
        return self._wrap_value(value)

    def get(self, key, default=None):
        # type: (Any, Any) -> Any
        found, value = self._lookup(key)
        if found:
            return self._wrap_value(value)
        return default

    def setdefault(self, key, default=None):
        # type: (Any, Any) -> Any
        found, value = self._lookup(key)
        if found:
            return self._wrap_value(value)
        writes = self._ensure_writes()
        writes[key] = default
        return self._wrap_value(default)

    def __contains__(self, key):
        # type: (Any) -> bool
        found, _ = self._lookup(key)
        return found

    def __iter__(self):
        # type: () -> Any
        for key, _ in self._iter_items():
            yield key

    def __reversed__(self):
        # type: () -> Any
        keys = [key for key, _ in self._iter_items()]
        keys.reverse()
        return iter(keys)

    def __len__(self):
        # type: () -> int
        if self._writes is None:
            return len(self._raw)
        return sum(1 for _ in self._iter_items())

    def keys(self):
        # type: () -> Any
        return [key for key, _ in self._iter_items()]

    def values(self):
        # type: () -> Any
        for _, value in self._iter_items():
            yield self._wrap_value(value)

    def items(self):
        # type: () -> Any
        for key, value in self._iter_items():
            yield key, self._wrap_value(value)

    def __eq__(self, other):
        # type: (Any) -> bool
        if isinstance(other, (_IsolatedDict, _IsolatedList)):
            other = other._snapshot()
        if not isinstance(other, dict):
            return False
        if len(other) != len(self):
            return False
        for key, value in self._iter_items():
            if key not in other or self._wrap_value(value) != other[key]:
                return False
        return True

    def __ne__(self, other):
        # type: (Any) -> bool
        return not self.__eq__(other)

    def __repr__(self):
        # type: () -> str
        return repr(self._snapshot())

    def _snapshot(self):
        # type: () -> Dict[Any, Any]
        return {key: self._wrap_value(value) for key, value in self._iter_items()}

    def copy(self):
        # type: () -> Dict[Any, Any]
        # Match dict.copy semantics: a shallow, plain-dict copy.
        return dict(self._iter_items())

    def __copy__(self):
        # type: () -> Dict[Any, Any]
        return self.copy()

    # -- write access ----------------------------------------------------

    def __setitem__(self, key, value):
        # type: (Any, Any) -> None
        writes = self._ensure_writes()
        if self._deletions is not None:
            self._deletions.discard(key)
        writes[key] = value
        self._cache.pop(id(value), None)

    def __delitem__(self, key):
        # type: (Any) -> None
        found, value = self._lookup(key)
        if not found:
            raise KeyError(key)
        writes = self._ensure_writes()
        writes.pop(key, None)
        self._deletions.add(key)  # type: ignore[union-attr]
        self._cache.pop(id(value), None)

    def update(self, *args, **kwargs):
        # type: (*Any, **Any) -> None
        writes = self._ensure_writes()
        if args:
            other = args[0]
            pairs = other.items() if hasattr(other, "items") else other
            for key, value in pairs:
                if self._deletions is not None:
                    self._deletions.discard(key)
                writes[key] = value
        for key, value in kwargs.items():
            if self._deletions is not None:
                self._deletions.discard(key)
            writes[key] = value

    def pop(self, key, *args):
        # type: (Any, *Any) -> Any
        found, value = self._lookup(key)
        if found:
            writes = self._ensure_writes()
            writes.pop(key, None)
            if self._deletions is not None:
                self._deletions.add(key)
            self._cache.pop(id(value), None)
            return self._wrap_value(value)
        if args:
            return args[0]
        raise KeyError(key)

    def popitem(self):
        # type: () -> Any
        for key, _ in self._iter_items():
            return key, self.pop(key)
        raise KeyError("dictionary is empty")

    def clear(self):
        # type: () -> None
        self._writes = {}
        self._deletions = set(self._raw.keys())
        self._cache.clear()


class _IsolatedList(list):  # type: ignore[type-arg]
    """A list whose writes land in a per-capture overlay."""

    __slots__ = ("_raw", "_isolation", "_writes", "_cache", "__weakref__")

    def __init__(self, raw, isolation):
        # type: (List[Any], _Isolation) -> None
        self._raw = raw
        self._isolation = isolation
        self._writes = None  # type: Optional[List[Any]]
        # Strong references to wrappers of container elements that were
        # accessed (and may have been modified).  Lazily populated, keyed by
        # position.
        self._cache = {}  # type: Dict[int, Any]

    def _wrap_element(self, index, value):
        # type: (int, Any) -> Any
        if _is_container(value):
            cached = self._cache.get(index)
            if cached is not None and cached._raw is value:
                return cached
            wrapped = self._isolation.wrap(value)
            self._cache[index] = wrapped
            return wrapped
        return self._isolation.wrap(value)

    def _ensure_writes(self):
        # type: () -> List[Any]
        if self._writes is None:
            # Lists are positional: an overlay cannot merge cheaply the way a
            # dictionary can, so the first write takes a shallow copy of the
            # raw sequence.  Elements stay raw here and are resolved through
            # _wrap_element() on read (via the registry and position cache).
            self._writes = list(self._raw)
        return self._writes

    def _iter_store(self):
        # type: () -> Any
        store = self._writes if self._writes is not None else self._raw
        for index, value in enumerate(store):
            yield index, value

    def _snapshot(self):
        # type: () -> List[Any]
        return [self._wrap_element(index, value) for index, value in self._iter_store()]

    # -- read access -----------------------------------------------------

    def __getitem__(self, index):
        # type: (Any) -> Any
        store = self._writes if self._writes is not None else self._raw
        if isinstance(index, slice):
            return [self._isolation.wrap(value) for value in store[index]]
        return self._wrap_element(index, store[index])

    def __iter__(self):
        # type: () -> Any
        for index, value in self._iter_store():
            yield self._wrap_element(index, value)

    def __reversed__(self):
        # type: () -> Any
        snapshot = self._snapshot()
        snapshot.reverse()
        return iter(snapshot)

    def __len__(self):
        # type: () -> int
        store = self._writes if self._writes is not None else self._raw
        return len(store)

    def __contains__(self, value):
        # type: (Any) -> bool
        store = self._writes if self._writes is not None else self._raw
        return value in store

    def __add__(self, other):
        # type: (Any) -> List[Any]
        return self._snapshot() + other

    def __radd__(self, other):
        # type: (Any) -> List[Any]
        return other + self._snapshot()

    def __mul__(self, count):  # type: ignore[override]
        # type: (int) -> List[Any]
        return self._snapshot() * count

    __rmul__ = __mul__  # type: ignore[assignment]

    def __eq__(self, other):
        # type: (Any) -> bool
        if isinstance(other, (_IsolatedDict, _IsolatedList)):
            other = other._snapshot()
        if not isinstance(other, list):
            return False
        snapshot = self._snapshot()
        if len(snapshot) != len(other):
            return False
        for left, right in zip(snapshot, other):
            if left != right:
                return False
        return True

    def __ne__(self, other):
        # type: (Any) -> bool
        return not self.__eq__(other)

    def __repr__(self):
        # type: () -> str
        return repr(self._snapshot())

    def index(self, value, *args):
        # type: (Any, *Any) -> int
        store = self._writes if self._writes is not None else self._raw
        return store.index(value, *args)

    def count(self, value):
        # type: (Any) -> int
        store = self._writes if self._writes is not None else self._raw
        return store.count(value)

    def copy(self):
        # type: () -> List[Any]
        return list(self._snapshot())

    def __copy__(self):
        # type: () -> List[Any]
        return self.copy()

    # -- write access ----------------------------------------------------

    def __setitem__(self, index, value):
        # type: (Any, Any) -> None
        writes = self._ensure_writes()
        if isinstance(index, slice):
            writes[index] = list(value)
            self._cache.clear()
        else:
            writes[index] = value
            self._cache.pop(index, None)

    def __delitem__(self, index):
        # type: (Any) -> None
        del self._ensure_writes()[index]
        self._cache.clear()

    def append(self, value):
        # type: (Any) -> None
        self._ensure_writes().append(value)

    def extend(self, iterable):
        # type: (Any) -> None
        self._ensure_writes().extend(iterable)

    def insert(self, index, value):  # type: ignore[override]
        # type: (int, Any) -> None
        self._ensure_writes().insert(index, value)
        self._cache.clear()

    def remove(self, value):
        # type: (Any) -> None
        self._ensure_writes().remove(value)
        self._cache.clear()

    def pop(self, index=-1):  # type: ignore[override]
        # type: (int) -> Any
        value = self._ensure_writes().pop(index)
        self._cache.clear()
        return self._isolation.wrap(value)

    def clear(self):
        # type: () -> None
        self._writes = []
        self._cache.clear()

    def sort(self, *args, **kwargs):
        # type: (*Any, **Any) -> None
        # Sort the wrapped view so key functions see per-capture
        # modifications, then keep the raw overlay and position cache in the
        # same order (the wrappers -- including their modifications -- stay
        # alive through the cache).
        wrapped = self._snapshot()
        wrapped.sort(*args, **kwargs)
        writes = self._ensure_writes()
        writes[:] = [
            item._raw if isinstance(item, (_IsolatedDict, _IsolatedList)) else item
            for item in wrapped
        ]
        self._cache = {
            index: item
            for index, item in enumerate(wrapped)
            if isinstance(item, (_IsolatedDict, _IsolatedList))
        }

    def reverse(self):
        # type: () -> None
        self._ensure_writes().reverse()
        self._cache.clear()

    def __iadd__(self, other):
        # type: (Any) -> "_IsolatedList"
        self._ensure_writes().__iadd__(list(other))
        return self

    def __imul__(self, count):  # type: ignore[override]
        # type: (int) -> "_IsolatedList"
        self._ensure_writes().__imul__(count)
        self._cache.clear()
        return self


def isolate_event(event):
    # type: (Dict[str, Any]) -> _IsolatedDict
    """Return a per-capture isolated view of ``event``.

    The returned object is a ``dict`` subclass, so all existing ``isinstance``
    checks keep working.  Writes only affect the isolated view; reads traverse
    into nested dictionaries and lists lazily.
    """
    isolation = _Isolation()
    return isolation.wrap(event)
