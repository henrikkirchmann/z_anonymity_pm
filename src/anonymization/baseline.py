import copy
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from typing import List, NamedTuple, Sequence, Set, Tuple

from pm4py.objects.log.obj import EventLog


class Match(NamedTuple):
    """One occurrence of a behavior, with positions in the original case trace."""
    completion: datetime
    case_id: str
    positions: Sequence[int]


def extract_ngrams_from_trace(trace_activity_list, n):
    """
    Return list of tuples: (ngram_string, start_pos, end_pos_inclusive)
    """
    if len(trace_activity_list) < n:
        return []
    ngrams = []
    for i in range(len(trace_activity_list) - n + 1):
        ngram = ">".join(trace_activity_list[i : i + n])
        # positions [i, i+n-1]
        ngrams.append((ngram, i, i + n - 1))
    return ngrams


def apply_baseline(
    original_log: EventLog,
    z: int,
    window,  # ignored: the baseline uses Δt = ∞ by design
    mode: str,
    ngram_size: int,
    explicit: bool,
) -> Tuple[EventLog, int]:
    """
    Centralized baseline anonymization.

    Corresponds to running the same operators on the collapsed (single-stream)
    log with Δt = ∞, i.e. without any source partition and without a time
    window. Matches of the chosen behavior B are processed in completion-time
    order across the whole log; ties at the exact same completion time are
    handled in arrival order, matching the streaming convention of the
    per-source filters (and of the original z-anonymity algorithm of
    Jha et al., 2020).

    mode: "single"  -> B^a (single activity occurrences).
          "ngram"   -> B^w (consecutive n-grams over the trace).

    explicit=False (zanon with Δt = ∞):
        A match (c, τ, E) is released iff, after adding c to the set of cases
        that have shown behavior B by completion time τ, the total number of
        distinct contributing cases is ≥ z. The first z-1 distinct cases to
        exhibit B are therefore suppressed; everything from the z-th case
        onward is released.

    explicit=True  (ezanon with Δt = ∞):
        Once at least z distinct cases have ever exhibited behavior B, every
        match of B is released, including those from the first z-1 cases that
        completed before the threshold was reached.
    """
    if mode not in {"single", "ngram"}:
        raise ValueError(f"Unknown mode '{mode}'; expected 'single' or 'ngram'")
    if mode == "ngram" and ngram_size <= 0:
        raise ValueError("ngram_size must be >=1 for ngram mode")

    # Collect, per behavior key, the list of matches.
    behavior_matches: defaultdict[str, List[Match]] = defaultdict(list)

    if mode == "single":
        for trace in original_log:
            case_id = trace.attributes["concept:name"]
            for pos, ev in enumerate(trace):
                act = ev["concept:name"]
                ts = ev["time:timestamp"]
                # singleton match: positions tuple has one element
                behavior_matches[act].append(Match(ts, case_id, (pos,)))
    else:  # mode == "ngram"
        for trace in original_log:
            case_id = trace.attributes["concept:name"]
            activities = [ev["concept:name"] for ev in trace]
            timestamps = [ev["time:timestamp"] for ev in trace]
            if len(activities) < ngram_size:
                continue
            for i in range(0, len(activities) - ngram_size + 1):
                ngram = ">".join(activities[i : i + ngram_size])
                completion_ts = timestamps[i + ngram_size - 1]
                positions = tuple(range(i, i + ngram_size))
                behavior_matches[ngram].append(Match(completion_ts, case_id, positions))

    return _filter_matches(original_log, behavior_matches, z, explicit, window=None)


def apply_centralized_finite(
    original_log: EventLog,
    z: int,
    window: int,
    mode: str,
    ngram_size: int,
    explicit: bool,
) -> Tuple[EventLog, int]:
    """Merge sources before matching, with an inclusive window in seconds."""
    if window is None or window < 0:
        raise ValueError("A finite, nonnegative window is required")
    matches = _collect_matches(original_log, mode, ngram_size, source_attribute=None)
    return _filter_matches(original_log, matches, z, explicit, window=timedelta(seconds=window))


def apply_distributed_infinite(
    original_log: EventLog,
    z: int,
    mode: str,
    ngram_size: int,
    explicit: bool,
    source_attribute: str,
) -> Tuple[EventLog, int]:
    """Apply the original unbounded release rule independently at each source."""
    if source_attribute is None:
        raise ValueError("Distributed filtering requires a source attribute")
    matches = _collect_matches(original_log, mode, ngram_size, source_attribute)
    return _filter_matches(original_log, matches, z, explicit, window=None)


def _collect_matches(log: EventLog, mode: str, ngram_size: int, source_attribute: str | None):
    """Build timestamp-ordered case projections for the two new controls."""
    if mode not in {"single", "ngram"}:
        raise ValueError(f"Unknown mode '{mode}'")
    n = 1 if mode == "single" else ngram_size
    if n < 1:
        raise ValueError("ngram_size must be positive")

    behavior_matches = defaultdict(list)
    for trace in log:
        case_id = trace.attributes["concept:name"]
        projections = defaultdict(list)
        for pos, event in enumerate(trace):
            source = "central" if source_attribute is None else event[source_attribute]
            projections[source].append(pos)

        # Form n-grams only after projection. Adjacent positions at one
        # source can be separated by other sources in the original trace.
        for source, projection in projections.items():
            projection.sort(key=lambda pos: trace[pos]["time:timestamp"])
            for start in range(len(projection) - n + 1):
                positions = projection[start:start + n]
                behavior = tuple(trace[pos]["concept:name"] for pos in positions)
                completion = trace[positions[-1]]["time:timestamp"]
                behavior_matches[source, behavior].append(Match(completion, case_id, positions))
    return behavior_matches


def _finite_releases(
    matches: Sequence[Match], z: int, window: timedelta, explicit: bool
) -> Set[Tuple[str, int]]:
    """Return the set of released (case, position) pairs for one time-ordered behavior."""
    released_events = set()
    counts = Counter()
    left = 0
    first_unreleased = 0
    for i, current in enumerate(matches):
        counts[current.case_id] += 1
        # Count a case until its last occurrence leaves [completion - Δt, completion].
        while current.completion - matches[left].completion > window:
            expired_case = matches[left].case_id
            counts[expired_case] -= 1
            if counts[expired_case] == 0:
                del counts[expired_case]
            left += 1

        if len(counts) < z:
            continue
        if not explicit:
            for pos in current.positions:
                released_events.add((current.case_id, pos))
        else:
            # Earlier qualifying windows already released their witnesses.
            for j in range(max(left, first_unreleased), i + 1):
                witness = matches[j]
                for pos in witness.positions:
                    released_events.add((witness.case_id, pos))
            first_unreleased = i + 1

    return released_events


def _filter_matches(
    original_log: EventLog,
    behavior_matches: dict,
    z: int,
    explicit: bool,
    window: timedelta | None,
) -> Tuple[EventLog, int]:
    """Apply the release rule per behavior and reconstruct traces in input order."""
    # Per-behavior release computation.
    events_to_release: Set[Tuple[str, int]] = set()

    for matches in behavior_matches.values():
        # Sort by completion timestamp; Python's sort is stable, so ties at
        # the same timestamp are processed in their original (arrival) order.
        matches.sort(key=lambda match: match.completion)

        # Quick rejection: behaviors that never reach z distinct cases in the
        # whole log cannot qualify under either operator.
        distinct_cases = {match.case_id for match in matches}
        if len(distinct_cases) < z:
            continue

        if window is not None:
            events_to_release.update(_finite_releases(matches, z, window, explicit))
        elif explicit:
            # ezanon, Δt = ∞: once the threshold is met, every match of this
            # behavior is released, in every case.
            for match in matches:
                for pos in match.positions:
                    events_to_release.add((match.case_id, pos))
        else:
            # zanon, Δt = ∞: sweep matches in completion-time order, release
            # only those processed after the running set of distinct cases has
            # reached z.
            seen_cases: Set[str] = set()
            for match in matches:
                seen_cases.add(match.case_id)
                if len(seen_cases) >= z:
                    for pos in match.positions:
                        events_to_release.add((match.case_id, pos))

    anonymized_log = copy.deepcopy(original_log)
    edited_traces: Set[int] = set()

    # Apply filtering: keep only events whose (case_id, pos) is in the
    # release set; drop now-empty traces.
    traces_to_delete: List[int] = []
    for trace_idx, trace in enumerate(anonymized_log):
        case_id = trace.attributes["concept:name"]
        kept = []
        for pos, ev in enumerate(trace):
            if (case_id, pos) in events_to_release:
                kept.append(ev)
            else:
                edited_traces.add(trace_idx)
        trace._list = kept
        if not kept:
            traces_to_delete.append(trace_idx)
    for ti in sorted(traces_to_delete, reverse=True):
        del anonymized_log._list[ti]

    return anonymized_log, len(edited_traces)
