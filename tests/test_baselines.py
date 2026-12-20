"""Synthetic filtering checks. No datasets, model discovery or risk evaluation."""
import unittest
from datetime import datetime, timedelta
from itertools import product
from unittest.mock import patch

from pm4py.objects.log.obj import Event, EventLog, Trace

from src import test_z_anonymity as runner
from src.anonymization.baseline import (
    apply_baseline,
    apply_centralized_finite,
    apply_distributed_infinite,
)
from src.anonymization.ngram_z_anonymity import apply_ngram_z_anonymity


def make_log(*cases):
    log = EventLog()
    for case_id, events in enumerate(cases):
        trace = Trace(attributes={"concept:name": str(case_id)})
        for activity, source, seconds in events:
            trace.append(Event({
                "concept:name": activity,
                "time:timestamp": datetime(2026, 1, 1) + timedelta(seconds=seconds),
                "source": source,
                "merged": "one stream",
                "id": (case_id, len(trace)),
            }))
        log.append(trace)
    return log


def event_ids(log):
    return [event["id"] for trace in log for event in trace]


class BaselineTests(unittest.TestCase):
    def test_runner_separates_all_four_configurations(self):
        # Cases 0 and 1 are close in time. Cases 0 and 2 share a source.
        log = make_log([("A", "X", 0)], [("A", "Y", 1)], [("A", "X", 10)])
        for mode, explicit in product(("single", "ngram"), (False, True)):
            with self.subTest(mode=mode, explicit=explicit), patch.multiple(
                runner, load_event_log=lambda path: log, get_output_path=lambda *_: None,
                _flush_results=lambda *_: None,
                get_event_log_stats=lambda _, filtered, edited: event_ids(filtered),
                get_ratio_of_remaining_directly_follows=lambda *_: None,
                compute_quality_metrics=lambda *_: (None,) * 4,
                calculate_reidentification_risk=lambda *a, **kw: {"risk_metrics": {"mean": 0}},
            ), patch("builtins.print"):
                rows = runner.test_different_z_values_with_pool(
                    "synthetic", [1, 10, None], [2], mode=mode, ngram_size=1, explicit=explicit,
                    source_attribute="source", task_internal_multi_processing=True,
                )
                actual = {}
                for row in rows:
                    params = row["parameters"]
                    actual[params["anom_alg"], params["time_window"]] = row["anonymized_log_stats"]
                first = [(0, 0)] if explicit else []
                self.assertEqual(len(rows), 6)
                self.assertEqual(actual, {
                    ("z-anonymity", 1): [],
                    ("baseline-centralized-finite", 1): first + [(1, 0)],
                    ("baseline-distributed-infinite", None): first + [(2, 0)],
                    ("baseline", None): first + [(1, 0), (2, 0)],
                    ("z-anonymity", 10): first + [(2, 0)],
                    ("baseline-centralized-finite", 10): first + [(1, 0), (2, 0)],
                })

    def test_projection_precedes_ngram_extraction(self):
        log = make_log([("A", "X", 0), ("B", "Y", 1), ("C", "X", 2)],
                       [("A", "X", 3), ("C", "X", 4)])
        # Only the source-local case projections both contain A,C.
        merged, edited = apply_centralized_finite(log, 2, 10, "ngram", 2, True)
        self.assertEqual((event_ids(merged), edited), ([], 2))
        local, edited = apply_distributed_infinite(log, 2, "ngram", 2, True, "source")
        self.assertEqual(event_ids(local), [(0, 0), (0, 2), (1, 0), (1, 1)])
        self.assertEqual(edited, 1)
        self.assertEqual(len(event_ids(log)), 5)

    def test_centralized_window_compares_completion_times(self):
        # Both A,B pairs cross sources. They finish one second apart even
        # though the first starts much earlier and is stored out of order.
        log = make_log([("B", "Y", 10), ("A", "X", 0)],
                       [("A", "X", 9), ("B", "Y", 11)])
        merged, edited = apply_centralized_finite(log, 2, 1, "ngram", 2, True)
        self.assertEqual(event_ids(merged), [(0, 0), (0, 1), (1, 0), (1, 1)])
        self.assertEqual(edited, 0)
        local, _ = apply_distributed_infinite(log, 2, "ngram", 2, True, "source")
        self.assertEqual(event_ids(local), [])

    def test_expiry_counts_cases_and_releases_only_active_witnesses(self):
        log = make_log([("A", "X", 0), ("A", "X", 4), ("A", "X", 5)],
                       [("A", "Y", 6)], [("A", "Y", 12)])
        for explicit in (False, True):
            filtered, edited = apply_centralized_finite(log, 2, 2, "single", 1, explicit)
            self.assertEqual(event_ids(filtered), [(0, 1), (0, 2), (1, 0)] if explicit else [(1, 0)])
            self.assertEqual(edited, 2)

    def test_zero_seconds_and_legacy_infinity_are_distinct(self):
        log = make_log([("A", "X", 1)], [("A", "Y", 1)], [("A", "Y", 2)])
        finite, _ = apply_centralized_finite(log, 2, 0, "single", 1, False)
        legacy, _ = apply_baseline(log, 2, 0, "single", 1, False)
        self.assertEqual(event_ids(finite), [(1, 0)])
        self.assertEqual(event_ids(legacy), [(1, 0), (2, 0)])

    def test_against_original_distributed_filter(self):
        # A constant source merges the streams. A window spanning this entire
        # synthetic log is equivalent to infinity for this comparison.
        log = make_log([("A", "X", 0), ("B", "Y", 2), ("A", "X", 2), ("A", "X", 3)],
                       [("A", "X", 1), ("B", "Y", 2), ("A", "X", 3), ("A", "X", 4)],
                       [("A", "X", 7), ("A", "X", 8), ("A", "X", 9)])
        for n, explicit, z in product((1, 2, 3), (False, True), (1, 2, 3)):
            with self.subTest(n=n, explicit=explicit, z=z):
                comparisons = [
                    (apply_centralized_finite(log, z, 2, "ngram", n, explicit), "merged", 2),
                    (apply_distributed_infinite(log, z, "ngram", n, explicit, "source"), "source", 9),
                    (apply_baseline(log, z, None, "ngram", n, explicit), "merged", 9),
                ]
                for (filtered, edited), source, window in comparisons:
                    reference, count = apply_ngram_z_anonymity(log, z, window, n, explicit, source)
                    self.assertEqual((event_ids(filtered), edited), (event_ids(reference), count))
