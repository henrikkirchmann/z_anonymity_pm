"""
analyze_logs.py
===============
Standalone script: loads every .xes.gz file from data/input/, computes a
comprehensive set of descriptive log characteristics, and writes

  data/output/<LogName>/log_profile.json   – full detail per log
  data/output/log_profiles_summary.csv     – one row per log, all metrics flat

Run from the project root:
    python analyze_logs.py [--source-attr org:resource]

Source attribute defaults:
    Sepsis  → org:group
    others  → org:resource
"""

import seaborn as sns
import matplotlib.ticker as mticker
import matplotlib.pyplot as plt
import argparse
import csv
import json
import math
import os
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
import pandas as pd

import pm4py
from pm4py.objects.log.obj import EventLog

# ── Project paths ────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).resolve().parent.parent
INPUT_DIR = SCRIPT_DIR / "data" / "input"
OUTPUT_DIR = SCRIPT_DIR / "data" / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _load(path: Path) -> EventLog:
    log = pm4py.read_xes(str(path))
    if not isinstance(log, EventLog):
        log = pm4py.convert_to_event_log(log)
    return log


def _ts(event) -> Optional[datetime]:
    """Return a tz-aware datetime or None."""
    ts = event.get("time:timestamp")
    if ts is None:
        return None
    if isinstance(ts, datetime):
        return ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)
    return None


def _safe_mean(lst):
    return statistics.mean(lst) if lst else None


def _safe_stdev(lst):
    return statistics.stdev(lst) if len(lst) > 1 else 0.0


def _safe_var(lst):
    return statistics.variance(lst) if len(lst) > 1 else 0.0


def _safe_median(lst):
    return statistics.median(lst) if lst else None


def _gini(values: list) -> float | None:
    """Gini coefficient of a list of non-negative numbers (0 = equal, 1 = fully concentrated)."""
    if not values or sum(values) == 0:
        return None
    n = len(values)
    sv = sorted(values)
    total = sum(sv)
    return (2 * sum((i + 1) * v for i, v in enumerate(sv)) - (n + 1) * total) / (n * total)


# ── Core profiling ────────────────────────────────────────────────────────────

def profile_log(log: EventLog, log_name: str, source_attribute: str) -> dict:
    """Compute all descriptive characteristics of *log*."""

    # ── BASICS ────────────────────────────────────────────────────────────────
    event_count = sum(len(t) for t in log)
    case_count = len(log)

    activity_set = set()
    trace_lengths: list[int] = []
    unique_traces: set[tuple] = set()
    start_acts: list[str] = []
    end_acts:   list[str] = []
    variant_counter: Counter = Counter()   # variant → count (for entropy)

    for trace in log:
        acts = [ev.get("concept:name")
                for ev in trace if ev.get("concept:name")]
        activity_set.update(acts)
        trace_lengths.append(len(acts))
        if acts:
            start_acts.append(acts[0])
            end_acts.append(acts[-1])
        key = tuple(acts)
        unique_traces.add(key)
        variant_counter[key] += 1

    start_ctr = Counter(start_acts)
    end_ctr = Counter(end_acts)

    # Trace-length stats
    tl_min = min(trace_lengths) if trace_lengths else None
    tl_max = max(trace_lengths) if trace_lengths else None
    tl_mean = _safe_mean(trace_lengths)
    tl_median = _safe_median(trace_lengths)
    tl_stdev = _safe_stdev(trace_lengths)
    tl_var = _safe_var(trace_lengths)

    # Variant coverage: what fraction of cases are covered by the top-10 variants?
    total_cases = case_count
    top10_cases = sum(c for _, c in variant_counter.most_common(10))
    top10_coverage = top10_cases / total_cases if total_cases else None

    # Variant entropy (Shannon, in bits) – measures diversity
    variant_entropy = None
    if total_cases > 0:
        variant_entropy = -sum(
            (cnt / total_cases) * math.log2(cnt / total_cases)
            for cnt in variant_counter.values()
        )

    # ── TIME ──────────────────────────────────────────────────────────────────
    all_ts: list[datetime] = []
    throughput_times: list[float] = []   # per-trace, seconds
    inter_event_deltas: list[float] = []  # per consecutive pair, seconds
    # time between first events of consecutive cases
    inter_case_arrivals: list[float] = []

    case_first_ts: list[datetime] = []
    case_duration: list[float] = []

    for trace in log:
        tss = [_ts(ev) for ev in trace]
        tss = [t for t in tss if t is not None]
        all_ts.extend(tss)
        if tss:
            tss_sorted = sorted(tss)
            case_first_ts.append(tss_sorted[0])
            case_last_ts = tss[-1]
            if len(tss_sorted) >= 2:
                throughput_times.append(
                    (tss_sorted[-1] - tss_sorted[0]).total_seconds()
                )
                for a, b in zip(tss_sorted, tss_sorted[1:]):
                    if a == case_last_ts:
                        break
                    inter_event_deltas.append((b - a).total_seconds())
            case_duration.append((tss[-1] - tss[0]).total_seconds())
    if all_ts:
        log_start = min(all_ts)
        log_end = max(all_ts)
        time_span_secs = (log_end - log_start).total_seconds()
    else:
        log_start = log_end = time_span_secs = None

    # Inter-case arrival rate (sorted by first event of each case)
    if len(case_first_ts) > 1:
        sorted_first = sorted(case_first_ts)
        inter_case_arrivals = [
            (b - a).total_seconds()
            for a, b in zip(sorted_first, sorted_first[1:])
        ]

    # ── ATTRIBUTE SPARSITY + SOURCE ANALYSIS ─────────────────────────────────
    # Single pass: fill-rate, workload distribution, activity overlap, start/end sources
    events_with_src: int = 0
    src_values: set = set()
    source_event_counts: Counter = Counter()          # source → event count
    source_case_sets: defaultdict = defaultdict(set)  # source → {case indices}
    source_activity_sets: defaultdict = defaultdict(
        set)  # source → {activities}
    start_src_ctr: Counter = Counter()
    end_src_ctr:   Counter = Counter()

    if source_attribute:
        for case_idx, trace in enumerate(log):
            src_seq = []
            for ev in trace:
                src = ev.get(source_attribute)
                act = ev.get("concept:name")
                if src is not None:
                    events_with_src += 1
                    src_values.add(src)
                    source_event_counts[src] += 1
                    source_case_sets[src].add(case_idx)
                    if act:
                        source_activity_sets[src].add(act)
                if act:
                    src_seq.append(src)  # may be None
            filtered_src = [s for s in src_seq if s is not None]
            if filtered_src:
                start_src_ctr[filtered_src[0]] += 1
                end_src_ctr[filtered_src[-1]] += 1

    fill_rate = (events_with_src /
                 event_count) if (source_attribute and event_count) else None

    # Source workload distribution
    src_event_vals = list(source_event_counts.values())
    src_case_counts_lst = [len(v) for v in source_case_sets.values()]
    src_event_gini = _gini(src_event_vals)

    total_src_events = sum(src_event_vals)
    src_event_entropy = (
        -sum((c / total_src_events) * math.log2(c / total_src_events)
             for c in src_event_vals if c > 0)
        if total_src_events > 0 and src_event_vals else None
    )

    # Mean Jaccard activity overlap between all source pairs (inter-source similarity)
    src_keys = list(source_activity_sets.keys())
    jaccard_vals: list[float] = []
    for ii in range(len(src_keys)):
        for jj in range(ii + 1, len(src_keys)):
            a_set = source_activity_sets[src_keys[ii]]
            b_set = source_activity_sets[src_keys[jj]]
            u = len(a_set | b_set)
            if u > 0:
                jaccard_vals.append(len(a_set & b_set) / u)
    mean_activity_jaccard = _safe_mean(jaccard_vals)

    # Case coverage: fraction of all cases each source appears in
    case_coverage_vals = (
        [len(s) / case_count for s in source_case_sets.values()]
        if case_count else []
    )

    # ── CASE RESOURCE PERSPECTIVE ─────────────────────────────────────────────
    resources_per_case:         list[int] = []
    resource_switches_per_case: list[int] = []
    resource_switch_rates:      list[float] = []
    total_switch_pairs = 0
    total_continuous_pairs = 0
    total_src_count = len(src_values)

    if source_attribute:
        for trace in log:
            src_seq = [
                ev.get(source_attribute)
                for ev in trace if ev.get("concept:name")
            ]
            filtered = [s for s in src_seq if s is not None]
            resources_per_case.append(len(set(filtered)))
            sw = sum(1 for a, b in zip(filtered, filtered[1:]) if a != b)
            cnt = sum(1 for a, b in zip(filtered, filtered[1:]) if a == b)
            resource_switches_per_case.append(sw)
            total_switch_pairs += sw
            total_continuous_pairs += cnt
            n_pairs = len(filtered) - 1
            if n_pairs > 0:
                resource_switch_rates.append(sw / n_pairs)

    all_pairs = total_switch_pairs + total_continuous_pairs
    continuous_resource_usage_rate = (
        total_continuous_pairs / all_pairs if all_pairs > 0 else None
    )
    resources_per_case_ratio_mean = (
        _safe_mean([r / total_src_count for r in resources_per_case])
        if resources_per_case and total_src_count > 0 else None
    )

    # ── LOOP / REPETITION RATE ───────────────────────────────────────────────
    traces_with_loops = sum(
        1 for trace in log
        if len({ev.get("concept:name") for ev in trace if ev.get("concept:name")})
        < len([ev.get("concept:name") for ev in trace if ev.get("concept:name")])
    )
    loop_rate = traces_with_loops / case_count if case_count else None

    # ── CONCURRENCY PROXY ─────────────────────────────────────────────────────
    zero_delta_pairs = sum(1 for d in inter_event_deltas if d == 0)
    concurrent_pair_rate = (
        zero_delta_pairs / len(inter_event_deltas)
        if inter_event_deltas else None
    )

    # --- Build case and event count per source ---------------------------------
    rows = []
    outliers = []
    event_sum = 0
    case_sum = 0
    for source in source_event_counts.keys():
        events = source_event_counts.get(source)
        cases = len(source_case_sets.get(source))
        if events < 40000:
            rows.append({
                "events": events,
                "cases": cases,
            })
        else:
            outliers.append({
                "events": events,
                "cases": cases,
            })
    source_df = pd.DataFrame(rows)
    source_outliers_df = pd.DataFrame(outliers)
    ied_df = pd.DataFrame(inter_event_deltas)
    case_duration_df = pd.DataFrame(case_duration)
    # ── ASSEMBLE ─────────────────────────────────────────────────────────────
    result = {
        "log_name": log_name,

        "basics": {
            "event_count":              event_count,
            "case_count":               case_count,
            "activity_count":           len(activity_set),
            "unique_variants_count":    len(unique_traces),
            "events_per_case_mean":     round(tl_mean,   4) if tl_mean is not None else None,
            "events_per_case_median":   round(tl_median, 4) if tl_median is not None else None,
            "events_per_case_stdev":    round(tl_stdev,  4),
            "events_per_case_variance": round(tl_var,    4),
            "events_per_case_min":      tl_min,
            "events_per_case_max":      tl_max,
            "unique_start_activity_count": len(start_ctr),
            "unique_end_activity_count":   len(end_ctr),
            "most_common_start_activity":  start_ctr.most_common(1)[0][0] if start_ctr else None,
            "most_common_end_activity":    end_ctr.most_common(1)[0][0] if end_ctr else None,
            "top10_variant_coverage":      round(top10_coverage, 4) if top10_coverage is not None else None,
            "variant_entropy_bits":        round(variant_entropy, 4) if variant_entropy is not None else None,
            "loop_rate":                   round(loop_rate, 4) if loop_rate is not None else None,
        },
        "time": {
            "log_start":                     log_start.isoformat() if log_start else None,
            "log_end":                        log_end.isoformat() if log_end else None,
            "time_span_seconds":              time_span_secs,
            "time_span_days":                 round(time_span_secs / 86400, 2) if time_span_secs else None,
            "throughput_time_seconds": {
                "mean":   round(_safe_mean(throughput_times),   2) if throughput_times else None,
                "median": round(_safe_median(throughput_times), 2) if throughput_times else None,
                "stdev":  round(_safe_stdev(throughput_times),  2),
                "min":    round(min(throughput_times), 2) if throughput_times else None,
                "max":    round(max(throughput_times), 2) if throughput_times else None,
            },
            "inter_event_delta_seconds": {
                "mean":     round(_safe_mean(inter_event_deltas),   2) if inter_event_deltas else None,
                "median":   round(_safe_median(inter_event_deltas), 2) if inter_event_deltas else None,
                "stdev":    round(_safe_stdev(inter_event_deltas),  2) if inter_event_deltas else None,
                "variance": round(_safe_var(inter_event_deltas),    2) if inter_event_deltas else None,
            },
            "inter_case_arrival_seconds": {
                "mean":   round(_safe_mean(inter_case_arrivals),   2) if inter_case_arrivals else None,
                "median": round(_safe_median(inter_case_arrivals), 2) if inter_case_arrivals else None,
                "stdev":  round(_safe_stdev(inter_case_arrivals),  2) if inter_case_arrivals else None,
            },
            "concurrent_pair_rate": round(concurrent_pair_rate, 4) if concurrent_pair_rate is not None else None,
        },

        "attributes": {
            "source_attribute":            source_attribute,
            "events_with_attribute":       events_with_src if source_attribute else None,
            "events_without_attribute":    (event_count - events_with_src) if source_attribute else None,
            "fill_rate":                   round(fill_rate, 4) if fill_rate is not None else None,
            "sparsity":                    round(1 - fill_rate, 4) if fill_rate is not None else None,
            "source_count":                len(src_values),
        },

        "sources": {
            "events_per_source": {
                "mean":   round(_safe_mean(src_event_vals),   2) if src_event_vals else None,
                "median": round(_safe_median(src_event_vals), 2) if src_event_vals else None,
                "stdev":  round(_safe_stdev(src_event_vals),  2),
                "min":    min(src_event_vals) if src_event_vals else None,
                "max":    max(src_event_vals) if src_event_vals else None,
            },
            "events_per_source_gini":       round(src_event_gini, 4) if src_event_gini is not None else None,
            "source_event_entropy_bits":    round(src_event_entropy, 4) if src_event_entropy is not None else None,
            "cases_per_source": {
                "mean":   round(_safe_mean(src_case_counts_lst),   2) if src_case_counts_lst else None,
                "median": round(_safe_median(src_case_counts_lst), 2) if src_case_counts_lst else None,
                "stdev":  round(_safe_stdev(src_case_counts_lst),  2),
                "min":    min(src_case_counts_lst) if src_case_counts_lst else None,
                "max":    max(src_case_counts_lst) if src_case_counts_lst else None,
            },
            "case_coverage_per_source_mean":  round(_safe_mean(case_coverage_vals), 4) if case_coverage_vals else None,
            "activity_overlap_jaccard_mean":  round(mean_activity_jaccard, 4) if mean_activity_jaccard is not None else None,
            "most_common_start_source":       start_src_ctr.most_common(1)[0][0] if start_src_ctr else None,
            "most_common_end_source":         end_src_ctr.most_common(1)[0][0] if end_src_ctr else None,
        } if source_attribute else None,

        "case_resources": {
            "resources_per_case": {
                "mean":   round(_safe_mean(resources_per_case),   4) if resources_per_case else None,
                "median": round(_safe_median(resources_per_case), 2) if resources_per_case else None,
                "stdev":  round(_safe_stdev(resources_per_case),  4),
                "min":    min(resources_per_case) if resources_per_case else None,
                "max":    max(resources_per_case) if resources_per_case else None,
            },
            "resources_per_case_ratio_mean":   round(resources_per_case_ratio_mean, 4) if resources_per_case_ratio_mean is not None else None,
            "resource_switches_per_case": {
                "mean":   round(_safe_mean(resource_switches_per_case),   4) if resource_switches_per_case else None,
                "median": round(_safe_median(resource_switches_per_case), 2) if resource_switches_per_case else None,
                "stdev":  round(_safe_stdev(resource_switches_per_case),  4),
            },
            "resource_switch_rate_mean":        round(_safe_mean(resource_switch_rates), 4) if resource_switch_rates else None,
            "continuous_resource_usage_rate":   round(continuous_resource_usage_rate, 4) if continuous_resource_usage_rate is not None else None,
        } if source_attribute else None,
    }

    return result, source_df, source_outliers_df, ied_df, case_duration_df


# ── Flattening for CSV ────────────────────────────────────────────────────────

def _flatten(d: dict, prefix: str = "") -> dict:
    """Recursively flatten a nested dict to a single-level dict."""
    out = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            out.update(_flatten(v, key))
        else:
            out[key] = v
    return out


def active_traces_dataframe(log: EventLog) -> pd.DataFrame:
    """
    Return a DataFrame with the number of active traces over time.

    Columns:
        time_days
        active_traces
    """
    changes = []

    for trace in log:
        tss = sorted(t for t in (_ts(ev) for ev in trace) if t is not None)
        if not tss:
            continue

        changes.append((tss[0], +1))
        changes.append((tss[-1], -1))

    if not changes:
        return pd.DataFrame(columns=["time_days", "active_traces"])

    # End events before start events at identical timestamps
    changes.sort(key=lambda x: (x[0], x[1]))

    t0 = changes[0][0]

    active = 0
    rows = []

    for ts, delta in changes:
        active += delta
        rows.append({
            "time_days": (ts - t0).total_seconds() / 86400,
            "active_traces": active,
        })

    return pd.DataFrame(rows)


def calculate_inter_event_times(
    event_log,
    log_name
) -> pd.DataFrame:
    """
    Convert a PM4Py EventLog to a DataFrame and calculate the time
    between consecutive events within each case.
    """
    case_id_col = "concept:name"
    timestamp_col = "time:timestamp"

    df = pm4py.convert_to_dataframe(event_log).copy()

    required_columns = {case_id_col, timestamp_col}
    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}. "
            f"Available columns: {list(df.columns)}"
        )

    df[timestamp_col] = pd.to_datetime(
        df[timestamp_col],
        errors="coerce",
        utc=True,
    )

    df = df.dropna(subset=[case_id_col, timestamp_col])

    # Sorting is essential before calculating consecutive differences.
    df = df.sort_values(
        [case_id_col, timestamp_col],
        kind="stable",
    )

    df["inter_event_seconds"] = (
        df.groupby(case_id_col, sort=False)[timestamp_col]
        .diff()
        .dt.total_seconds()
    )

    df["inter_event_hours"] = df["inter_event_seconds"] / 3600
    df["log_name"] = log_name

    # First event of every case has NaN.
    # Zero cannot be displayed on a logarithmic axis.
    df = df[
        df["inter_event_hours"].notna()
        & (df["inter_event_hours"] > 0)
    ].copy()

    return df
# ── Main ──────────────────────────────────────────────────────────────────────


SOURCE_ATTR_MAP = {
    "Sepsis": "org:group",
}
DEFAULT_SOURCE_ATTR = "org:resource"


def main():
    parser = argparse.ArgumentParser(
        description="Profile all event logs in data/input/")
    parser.add_argument(
        "--source-attr", default=None,
        help="Default source attribute (overrides per-log defaults)."
    )
    args = parser.parse_args()

    log_files = sorted(
        p for p in INPUT_DIR.iterdir()
        if p.suffix in {".gz", ".xes"} and "xes" in p.name
    )

    if not log_files:
        print(f"No .xes / .xes.gz files found in {INPUT_DIR}")
        sys.exit(1)

    all_flat: list[dict] = []
    all_profiles: list[dict] = []

    for log_path in log_files:
        # Derive log name (strip .xes.gz or .xes)
        name = log_path.name
        for ext in (".xes.gz", ".xes"):
            if name.endswith(ext):
                name = name[: -len(ext)]
                break

        src_attr = (
            args.source_attr
            or SOURCE_ATTR_MAP.get(name, DEFAULT_SOURCE_ATTR)
        )

        print(f"\n{'─'*60}")
        print(f"  Log     : {name}")
        print(f"  File    : {log_path.name}")
        print(f"  Src-Attr: {src_attr}")
        print(f"{'─'*60}")
        print("  Loading …", end=" ", flush=True)

        try:
            log = _load(log_path)
        except Exception as exc:
            print(f"FAILED ({exc})")
            continue

        print(f"done  ({len(log)} cases)")
        print("  Profiling …", end=" ", flush=True)

        profile, source_df, source_outliers_df, inter_event_deltas, case_duration_df = profile_log(
            log, name, src_attr)

        print("done")

        # Pretty-print key numbers
        b = profile["basics"]
        t = profile["time"]
        print(f"    Events            : {b['event_count']:,}")
        print(f"    Cases             : {b['case_count']:,}")
        print(f"    Activities        : {b['activity_count']}")
        print(f"    Unique variants   : {b['unique_variants_count']:,}")
        print(f"    Trace length      : min={b['events_per_case_min']}  "
              f"mean={b['events_per_case_mean']}  "
              f"max={b['events_per_case_max']}")
        print(f"    Variant entropy   : {b['variant_entropy_bits']} bits")
        print(f"    Loop rate         : {b['loop_rate']}")
        if t["time_span_days"] is not None:
            print(f"    Log time span     : {t['time_span_days']} days")
        tp = t["throughput_time_seconds"]
        if tp["mean"] is not None:
            print(
                f"    Throughput time   : mean={tp['mean']}s  median={tp['median']}s")
        print(f"    Src-attr fill-rate: {profile['attributes']['fill_rate']}")

        # Write per-log JSON
        df = active_traces_dataframe(log)
        log_out_dir = OUTPUT_DIR / name
        log_out_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(log_out_dir / "active_traces.csv", index=False)
        inter_event_deltas.to_csv(
            log_out_dir / "inter_event_times.csv", index=False)
        source_df.to_csv(log_out_dir / "source_events_cases.csv", index=False)
        case_duration_df.to_csv(log_out_dir / "case_duration.csv", index=False)
        source_outliers_df.to_csv(
            log_out_dir / "source_outliers.csv", index=False)
        json_path = log_out_dir / "log_profile.json"
        with open(json_path, "w", encoding="utf-8") as fh:
            json.dump(profile, fh, indent=2, default=str)
        print(f"  → {json_path}")

        all_flat.append(_flatten(profile))
        all_profiles.append(profile)

    # Write combined CSV
    if all_flat:
        csv_path = OUTPUT_DIR / "log_profiles_summary.csv"
        all_keys = sorted({k for row in all_flat for k in row})
        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(
                fh, fieldnames=all_keys, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(all_flat)

        json_summary_path = OUTPUT_DIR / "log_profiles_summary.json"
        with open(json_summary_path, "w", encoding="utf-8") as fh:
            json.dump(all_profiles, fh, indent=2, default=str)

        print(f"\n{'═'*60}")
        print(f"  Summary CSV  → {csv_path}")
        print(f"  Summary JSON → {json_summary_path}")
        print(f"{'═'*60}")


if __name__ == "__main__":
    main()
