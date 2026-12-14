"""Pareto dominance, bounded archives and diversity-preserving selection.

Objectives can be maximised or minimised. Every function takes `senses`, one "max" or "min" per objective
(default: all "max"), and stores/returns vectors exactly as given, so a minimised objective such as a rare-codon
count never has to be negated by the caller.

Conventions
    * a dominates b: a is at least as good in every objective and strictly better in at least one;
    * values within TOL are treated as equal; NaN objectives are rejected;
    * equal vectors do not dominate each other. Archives keep only the first of them by default (compact), or
      all of them with keep_equal=True, which preserves alternative candidates that tie on every objective;
    * when an archive is over its limit it drops the most crowded entries (NSGA-II crowding distance), so the
      extremes and the spread of the front survive, and flags `truncated`: the result is then approximate.
"""
from __future__ import annotations

import math
from typing import Callable, Generic, Hashable, Iterator, Optional, Sequence, TypeVar

T = TypeVar("T")
K = TypeVar("K", bound=Hashable)
Objectives = tuple[float, ...]
TOL = 1e-12
MAX, MIN = "max", "min"
Senses = Optional[Sequence[str]]


def check_senses(senses: Senses, n: Optional[int] = None) -> Optional[tuple[str, ...]]:
    if senses is None:
        return None
    s = tuple(senses)
    bad = [x for x in s if x not in (MAX, MIN)]
    if bad:
        raise ValueError(f"senses must each be 'max' or 'min', got {bad}")
    if n is not None and len(s) != n:
        raise ValueError(f"expected {n} senses, got {len(s)}")
    return s


def to_max_form(obj: Sequence[float], senses: Senses = None) -> Objectives:
    """The vector with minimised objectives negated, so that larger is always better."""
    if senses is None:
        return tuple(obj)
    if len(senses) != len(obj):
        raise ValueError(f"expected {len(senses)} objective values, got {len(obj)}")
    return tuple(-x if s == MIN else x for x, s in zip(obj, senses))


def _check_vector(obj: Sequence[float], senses: Senses) -> None:
    if any(x != x for x in obj):
        raise ValueError("objective values must not be NaN")
    if senses is not None and len(senses) != len(obj):
        raise ValueError(f"expected {len(senses)} objective values, got {len(obj)}")


def dominates(a: Sequence[float], b: Sequence[float], senses: Senses = None) -> bool:
    """True if `a` is at least as good everywhere and strictly better somewhere."""
    if len(a) != len(b):
        raise ValueError("objective vectors differ in length")
    if senses is not None and len(senses) != len(a):
        raise ValueError(f"expected {len(senses)} objective values, got {len(a)}")
    better = False
    for k, (x, y) in enumerate(zip(a, b)):
        if x != x or y != y:
            raise ValueError("objective values must not be NaN")
        if senses is not None and senses[k] == MIN:
            x, y = -x, -y
        if x < y - TOL:
            return False
        if x > y + TOL:
            better = True
    return better


def weakly_dominates(a: Sequence[float], b: Sequence[float], senses: Senses = None) -> bool:
    """True if `a` is at least as good as `b` in every objective (equal vectors qualify)."""
    return dominates(a, b, senses) or equivalent(a, b)


def equivalent(a: Sequence[float], b: Sequence[float]) -> bool:
    """Equal in every objective, within TOL."""
    if len(a) != len(b):
        raise ValueError("objective vectors differ in length")
    return all(abs(x - y) <= TOL for x, y in zip(a, b))


def crowding_distances(points: Sequence[Sequence[float]]) -> list[float]:
    """NSGA-II crowding distance; boundary points get +inf. Unchanged by flipping an objective's sign."""
    n = len(points)
    if n <= 2:
        return [math.inf] * n
    dist = [0.0] * n
    for k in range(len(points[0])):
        order = sorted(range(n), key=lambda i: points[i][k])
        dist[order[0]] = dist[order[-1]] = math.inf
        span = points[order[-1]][k] - points[order[0]][k]
        if span <= 0:
            continue
        for j in range(1, n - 1):
            dist[order[j]] += (points[order[j + 1]][k] - points[order[j - 1]][k]) / span
    return dist


def _most_diverse(points: Sequence[Sequence[float]], k: int) -> list[int]:
    """Indices of the k most spread-out points (max-form), dropping the most crowded one at a time."""
    idx = list(range(len(points)))
    while len(idx) > k:
        d = crowding_distances([points[i] for i in idx])
        drop = min(range(len(idx)), key=lambda j: (d[j], tuple(points[idx[j]])))
        del idx[drop]
    return idx


def pareto_front(
    items: Sequence[T],
    key: Callable[[T], Sequence[float]],
    senses: Senses = None,
    keep_equal: bool = False,
) -> list[T]:
    """The non-dominated items. Equal vectors keep only the first unless keep_equal."""
    front: list[tuple[tuple[float, ...], T]] = []
    for item in items:
        o = tuple(key(item))
        _check_vector(o, senses)
        if any(dominates(f, o, senses) or (not keep_equal and equivalent(f, o)) for f, _ in front):
            continue
        front = [(f, x) for f, x in front if not dominates(o, f, senses)]
        front.append((o, item))
    return [x for _, x in front]


def non_dominated_sort(
    items: Sequence[T], key: Callable[[T], Sequence[float]], senses: Senses = None
) -> list[list[T]]:
    """Successive Pareto fronts (rank 0 first); equal vectors share a front. O(n^2) per front."""
    remaining = [(tuple(key(x)), x) for x in items]
    for o, _ in remaining:
        _check_vector(o, senses)
    fronts: list[list[T]] = []
    while remaining:
        front = [
            (o, x) for o, x in remaining
            if not any(dominates(p, o, senses) for p, _ in remaining)
        ]
        fronts.append([x for _, x in front])
        ids = {id(x) for _, x in front}
        remaining = [(o, x) for o, x in remaining if id(x) not in ids]
    return fronts


def select_diverse(
    items: Sequence[T],
    k: int,
    key: Callable[[T], Sequence[float]],
    senses: Senses = None,
) -> tuple[list[T], bool]:
    """Pick up to k items by Pareto rank, breaking the last front by crowding distance.

    Returns (selected, truncated).
    """
    if k <= 0:
        raise ValueError("k must be positive")
    if len(items) <= k:
        return list(items), False
    selected: list[T] = []
    for front in non_dominated_sort(items, key, senses):
        room = k - len(selected)
        if len(front) <= room:
            selected.extend(front)
        else:
            keep = _most_diverse([to_max_form(key(x), senses) for x in front], room)
            selected.extend(front[i] for i in keep)
        if len(selected) >= k:
            break
    return selected, True


class ParetoArchive(Generic[T]):
    """Non-dominated set with an optional size limit. `truncated` flags an approximation.

    With prune_dominated=False every entry is kept (still subject to `limit`); used to enumerate the full
    candidate space for verification, which grows exponentially.
    """

    def __init__(
        self,
        limit: Optional[int] = None,
        prune_dominated: bool = True,
        senses: Senses = None,
        keep_equal: bool = False,
    ):
        if limit is not None and limit < 1:
            raise ValueError("limit must be >= 1 or None")
        self.limit = limit
        self.prune_dominated = prune_dominated
        self.senses = check_senses(senses)
        self.keep_equal = keep_equal
        self._entries: list[tuple[Objectives, T]] = []
        self.truncated = False  # True once any non-dominated entry was dropped to respect `limit`
        self.truncated_count = 0  # how many entries the limit dropped
        self.dominated_discarded = 0  # entries rejected or evicted because they were dominated

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def entries(self) -> list[tuple[Objectives, T]]:
        return self._entries

    @property
    def approximate(self) -> bool:
        return self.truncated

    def _enforce_limit(self, entries: list[tuple[Objectives, T]]) -> list[tuple[Objectives, T]]:
        if self.limit is None or len(entries) <= self.limit:
            return entries
        keep = _most_diverse([to_max_form(o, self.senses) for o, _ in entries], self.limit)
        self.truncated = True
        self.truncated_count += len(entries) - len(keep)
        return [entries[i] for i in keep]

    def add(self, objectives: Sequence[float], item: T) -> bool:
        """Insert unless dominated (or equal, without keep_equal). Returns True if inserted."""
        obj = tuple(objectives)
        _check_vector(obj, self.senses)
        if not self.prune_dominated:
            self._entries = self._enforce_limit(self._entries + [(obj, item)])
            return True
        for existing, _ in self._entries:
            if dominates(existing, obj, self.senses) or (not self.keep_equal and equivalent(existing, obj)):
                self.dominated_discarded += 1
                return False
        kept = [(o, x) for o, x in self._entries if not dominates(obj, o, self.senses)]
        self.dominated_discarded += len(self._entries) - len(kept)
        kept.append((obj, item))
        self._entries = self._enforce_limit(kept)
        return True


class ArchiveMap(Generic[K, T]):
    """One ParetoArchive per key, e.g. per DP state key, so candidates are only compared within a state.

    Non-dominated candidates that share a state key are retained together; candidates under different keys
    never compete, because their futures differ.
    """

    def __init__(
        self,
        limit: Optional[int] = None,
        prune_dominated: bool = True,
        senses: Senses = None,
        keep_equal: bool = False,
    ):
        self._params = (limit, prune_dominated, senses, keep_equal)
        self._archives: dict[K, ParetoArchive[T]] = {}

    def __len__(self) -> int:
        return len(self._archives)

    def __contains__(self, key: K) -> bool:
        return key in self._archives

    def __getitem__(self, key: K) -> ParetoArchive[T]:
        return self._archives[key]

    def items(self) -> Iterator[tuple[K, ParetoArchive[T]]]:
        return iter(self._archives.items())

    def get_or_create(self, key: K) -> tuple[ParetoArchive[T], bool]:
        """(archive, created): created is False when the key already existed (the state is reused)."""
        archive = self._archives.get(key)
        if archive is not None:
            return archive, False
        archive = self._archives[key] = ParetoArchive(*self._params)
        return archive, True

    def add(self, key: K, objectives: Sequence[float], item: T) -> bool:
        return self.get_or_create(key)[0].add(objectives, item)

    def records(self) -> list[T]:
        """Every retained item across all keys."""
        return [item for archive in self._archives.values() for _, item in archive.entries]

    @property
    def dominated_discarded(self) -> int:
        return sum(a.dominated_discarded for a in self._archives.values())

    @property
    def truncated_states(self) -> int:
        """Number of keys whose archive had to drop entries to respect the limit."""
        return sum(a.truncated for a in self._archives.values())

    @property
    def approximate(self) -> bool:
        """True if any archive truncation makes the overall search approximate."""
        return self.truncated_states > 0
