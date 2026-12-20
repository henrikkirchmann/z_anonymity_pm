import argparse
import json
import os
import sys
from math import sqrt
from statistics import mean, stdev
from tempfile import NamedTemporaryFile
from typing import Literal
from pathlib import Path
import multiprocessing
from multiprocessing import Pool

import numpy as np
from pm4py.algo.evaluation.replay_fitness.variants import alignment_based
from scipy.stats import t

if __package__ in (None, ""):  # Allow python src/test_z_anonymity.py from the project root.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation.metrics import compute_quality_metrics
from src.utils.log_utils import load_event_log
from src.definitions import DATA_DIR, get_output_path
from src.anonymization.z_anonymity import apply_z_anonymity
from src.anonymization.ngram_z_anonymity import apply_ngram_z_anonymity
from src.anonymization.baseline import (
    apply_baseline,
    apply_centralized_finite,
    apply_distributed_infinite,
)
from src.evaluation.metrics import get_ratio_of_remaining_directly_follows, compute_fitness
from src.evaluation.event_log_stats import get_event_log_stats
from src.evaluation.reidentification_risk import calculate_reidentification_risk

# Constants
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
EVENT_LOG_PATH = Path(os.path.join(SCRIPT_DIR, '../data/input/')).resolve()
CENTRALIZED_FINITE = 'baseline-centralized-finite'
DISTRIBUTED_INFINITE = 'baseline-distributed-infinite'

# Globals for worker caching
_worker_original_log = None
_worker_log_path = None
_worker_source_attribute = None


def anonymize_log(original_log, z, time_window, mode='single', ngram_size=1, explicit=False, source_attribute=None):
    if mode == 'single':
        return apply_z_anonymity(original_log, z, time_window, explicit, source_attribute)
    else:  # mode == 'ngram'
        return apply_ngram_z_anonymity(original_log, z, time_window, ngram_size, explicit, source_attribute)


def convert_to_serializable(obj):
    """Convert numpy types to Python native types for JSON serialization."""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: convert_to_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_serializable(item) for item in obj]
    return obj


def _worker_init(log_path: str, source_attribute: str):
    """Initializer for Pool workers: load the log once per worker."""
    global _worker_original_log, _worker_log_path, _worker_source_attribute
    if _worker_log_path != log_path:
        _worker_original_log = load_event_log(log_path)
        _worker_log_path = log_path
        _worker_source_attribute = source_attribute


def _run_single_task(args):
    """
    Task executed in worker (Pool mode). Expects a dict with keys:
      z, time_window, mode, ngram_size, explicit, log_name, algorithm, seed
    Uses cached original log loaded in initializer.
    """
    z = args['z']
    time_window = args['time_window']
    mode = args['mode']
    ngram_size = args['ngram_size']
    explicit = args['explicit']
    log_name = args['log_name']
    algorithm = args['algorithm']
    seed = args.get('seed', None)

    # alignment based fitness and precision computation
    alignment_based = args.get('alignment_based', False)

    # In Pool mode multiprocessing is always False (outer parallelism used instead)
    use_multiprocessing = False
    global _worker_original_log, _worker_source_attribute
    original_log = _worker_original_log
    source_attribute = _worker_source_attribute

    return _execute_task(
        original_log, source_attribute,
        z, time_window, mode, ngram_size, explicit,
        log_name, algorithm, seed, alignment_based, use_multiprocessing
    )


def _filter_log(original_log, source_attribute, z, time_window, mode, ngram_size, explicit, algorithm):
    """Use the same filter for fresh experiments and saved configurations."""
    if algorithm == 'baseline':
        anonymized_log, number_of_edited_traces = apply_baseline(
            original_log, z, time_window, mode, ngram_size, explicit
        )
    elif algorithm == CENTRALIZED_FINITE:
        anonymized_log, number_of_edited_traces = apply_centralized_finite(
            original_log, z, time_window, mode, ngram_size, explicit
        )
    elif algorithm == DISTRIBUTED_INFINITE:
        anonymized_log, number_of_edited_traces = apply_distributed_infinite(
            original_log, z, mode, ngram_size, explicit, source_attribute
        )
    elif algorithm == 'z-anonymity':
        anonymized_log, number_of_edited_traces = anonymize_log(
            original_log, z, time_window, mode, ngram_size, explicit, source_attribute
        )
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    return anonymized_log, number_of_edited_traces


def _protection_metrics(anonymized_log, seed=42, n_jobs=1):
    """Repeat the existing five-point draw on the same released log."""
    by_seed = {}
    average = interval = None
    if len(anonymized_log) > 0:
        # A_list* computes one draw per call, regardless of its repetitions argument.
        first_seed = 42 if seed is None else seed
        for run_seed in range(first_seed, first_seed + 10):
            risk = calculate_reidentification_risk(
                anonymized_log, projection='A_list*', number_points=5,
                repetitions=1, seed=run_seed, n_jobs=n_jobs,
            )['risk_metrics']['mean']
            by_seed[str(run_seed)] = 1 - risk

        n = len(by_seed)
        average = mean(by_seed.values())
        margin = t.ppf(0.975, df=n - 1) * stdev(by_seed.values()) / sqrt(n)
        interval = [max(0.0, average - margin), min(1.0, average + margin)]

    return {
        'reidentification_protection': average,
        'reidentification_protection_ci95': interval,
        'reidentification_protection_by_seed': by_seed,
    }


def _execute_task(
    original_log, source_attribute,
    z, time_window, mode, ngram_size, explicit,
    log_name, algorithm, seed, alignment_based, use_multiprocessing
):
    """Core computation shared between Pool-worker and sequential execution paths."""
    anonymized_log, number_of_edited_traces = _filter_log(
        original_log, source_attribute, z, time_window, mode, ngram_size, explicit, algorithm
    )

    anonymized_log_stats = get_event_log_stats(
        original_log, anonymized_log, number_of_edited_traces)
    ratio_of_remaining_directly_follows = get_ratio_of_remaining_directly_follows(
        original_log, anonymized_log)
    fitness, precision, generalization, simplicity = compute_quality_metrics(
        original_log, anonymized_log, alignment_based, use_multiprocessing)
    n_jobs_risk = multiprocessing.cpu_count() if use_multiprocessing else 1

    result = {
        'parameters': {
            'anom_alg': algorithm,
            'z': z,
            'time_window': time_window,
            'mode': mode,
            'ngram_size': ngram_size if mode == 'ngram' else None,
            'explicit': explicit
        },
        'anonymized_log_stats': anonymized_log_stats,
        'ratio_of_remaining_directly_follows': ratio_of_remaining_directly_follows,
        'fitness': fitness,
        'precision': precision,
        'generalization': generalization,
        'simplicity': simplicity,
        **_protection_metrics(anonymized_log, seed, n_jobs_risk),
    }
    return result


def _flush_results(results: list, output_path: Path) -> None:
    """Replace the last checkpoint only after the new JSON is fully written."""
    tmp = NamedTemporaryFile(mode="w", encoding="utf-8", dir=output_path.parent, delete=False)
    try:
        with tmp:
            json.dump(convert_to_serializable(results), tmp, indent=2)
        os.replace(tmp.name, output_path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def _update_protection(log_path, source_attribute, log_dir):
    """Reconstruct each saved release once, without rerunning utility metrics."""
    original_log = None
    for path in sorted(log_dir.glob('results_*.json')):
        results = json.loads(path.read_text(encoding='utf-8'))
        for i, row in enumerate(results, 1):
            if 'reidentification_protection_by_seed' in row:
                continue  # Completed rows are checkpointed after all ten draws.
            if original_log is None:
                original_log = load_event_log(log_path)

            print(f"{path} [{i}/{len(results)}] updating protection")
            p = row['parameters']
            filtered, _ = _filter_log(
                original_log, source_attribute, p['z'], p['time_window'], p['mode'],
                p['ngram_size'], p['explicit'], p['anom_alg'],
            )
            stats = row['anonymized_log_stats']
            if (sum(map(len, filtered)) != stats['anom_number_of_remaining_events']
                    or len(filtered) != round(stats['trace_removal_rate'] * len(original_log))):
                raise ValueError(f"Released event or trace count differs in {path}, row {i}")

            row['reidentification_protection_original'] = row['reidentification_protection']
            row.update(_protection_metrics(filtered))
            _flush_results(results, path)


def _run_key(algorithm: str, params: dict) -> tuple:
    """Match the six parameters stored in a result, including null n for single mode."""
    n = params['ngram_size'] if params['mode'] == 'ngram' else None
    return algorithm, params['z'], params['time_window'], params['mode'], n, params['explicit']


def _pending_baselines(tasks: list, results: list) -> list:
    """Skip saved configurations and duplicate requests within this run."""
    seen = set()
    for row in results:
        params = row['parameters']
        seen.add(_run_key(params['anom_alg'], params))

    pending = []
    for task in tasks:
        if task['algorithm'] not in (CENTRALIZED_FINITE, DISTRIBUTED_INFINITE):
            continue
        key = _run_key(task['algorithm'], task)
        if key not in seen:
            pending.append(task)
            seen.add(key)
    return pending


def test_different_z_values_with_pool(
    log_path: str,
    time_windows: list,
    z_values: list,
    mode: Literal['single', 'ngram'] = 'single',
    ngram_size: int = 3,
    explicit: bool = False,
    source_attribute: str = None,
    log_name: str = None,
    cores_to_use: int = 4,
    seed: int | None = None,
    alignment_based: bool = False,
    task_internal_multi_processing: bool = False,  # mind that
    only_new_baselines: bool = False,
    results_dir: Path | None = None,
):
    mode_suffix = f"_{mode}"
    if mode == 'ngram':
        mode_suffix += f"_ngram{ngram_size}"
    if explicit:
        mode_suffix += "_explicit"
    output_filename = f'results{mode_suffix}.json'
    if results_dir is not None:
        output_path = Path(results_dir) / log_name / output_filename
        output_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        output_path = get_output_path(output_filename, log_name)
        # The checked-in experiments live in data/output, while fresh runs use output_f.
        if only_new_baselines and not output_path.exists():
            saved_path = DATA_DIR / 'output' / log_name / output_filename
            if saved_path.is_file():
                output_path = saved_path

    if source_attribute is None:
        raise ValueError("Distributed filtering requires a source attribute")

    tasks = []

    # Distributed filtering with each finite window
    for z in z_values:
        for window in time_windows:
            if window is None:  # Both unbounded runs are scheduled separately.
                continue
            tasks.append({
                'log_path': log_path,
                'z': z,
                'time_window': window,
                'mode': mode,
                'ngram_size': ngram_size,
                'explicit': explicit,
                'source_attribute': source_attribute,
                'log_name': log_name,
                'algorithm': 'z-anonymity',
                'seed': seed,
                'alignment_based': alignment_based,
            })

    # Baseline 1: Centralized filtering with an infinite window
    for z in z_values:
        tasks.append({
            'log_path': log_path,
            'z': z,
            'time_window': None,
            'mode': mode,
            'ngram_size': ngram_size,
            'explicit': explicit,
            'source_attribute': source_attribute,
            'log_name': log_name,
            'algorithm': 'baseline',
            'seed': seed,
            'alignment_based': alignment_based,
        })

    # Baseline 2: Centralized filtering with each finite window
    for z in z_values:
        for window in time_windows:
            if window is None:
                continue
            tasks.append({
                'log_path': log_path,
                'z': z,
                'time_window': window,
                'mode': mode,
                'ngram_size': ngram_size,
                'explicit': explicit,
                'source_attribute': source_attribute,
                'log_name': log_name,
                'algorithm': CENTRALIZED_FINITE,
                'seed': seed,
                'alignment_based': alignment_based,
            })

    # Baseline 3: Distributed filtering with an infinite window
    for z in z_values:
        tasks.append({
            'log_path': log_path,
            'z': z,
            'time_window': None,
            'mode': mode,
            'ngram_size': ngram_size,
            'explicit': explicit,
            'source_attribute': source_attribute,
            'log_name': log_name,
            'algorithm': DISTRIBUTED_INFINITE,
            'seed': seed,
            'alignment_based': alignment_based,
        })

    results = []
    if only_new_baselines:
        if output_path.exists():
            with output_path.open(encoding="utf-8") as file:
                results = json.load(file)
            if not isinstance(results, list):
                raise ValueError(f"Expected a JSON array of results in {output_path}")
        tasks = _pending_baselines(tasks, results)
        print(f"{output_path}: {len(results)} existing rows, {len(tasks)} new baseline runs pending")
        if not tasks:
            return results

    if task_internal_multi_processing:
        # -------------------------------------------------------
        # Sequential outer loop so pm4py's internal parallelism
        # (alignment computation, process discovery) can utilise
        # all available cores without contention.
        # -------------------------------------------------------
        original_log = load_event_log(log_path)
        for i, task in enumerate(tasks, 1):
            print(
                f"  [{i}/{len(tasks)}] alg={task['algorithm']} "
                f"z={task['z']} window={task['time_window']}"
            )
            result = _execute_task(
                original_log, source_attribute,
                task['z'], task['time_window'], task['mode'],
                task['ngram_size'], task['explicit'],
                task['log_name'], task['algorithm'],
                task['seed'], task['alignment_based'],
                use_multiprocessing=True,          # enable pm4py-internal MP
            )
            results.append(result)
            # Write results after every completed task
            _flush_results(results, output_path)
            print(f"     -> result written to {output_path}")
    else:
        # -------------------------------------------------------
        # Parallel outer loop: spawn one process per task,
        # pm4py internal parallelism disabled inside workers.
        # -------------------------------------------------------
        total_cores = multiprocessing.cpu_count()
        cores_to_use = max(1, int(total_cores * 0.8))
        print(
            f"[multi_processing=False] Running {len(tasks)} tasks in Pool "
            f"with {cores_to_use} workers."
        )
        with Pool(
            processes=cores_to_use,
            initializer=_worker_init,
            initargs=(log_path, source_attribute)
        ) as pool:
            for result in pool.imap_unordered(_run_single_task, tasks):
                results.append(result)
                # Write results after every completed task
                _flush_results(results, output_path)

    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run z-anonymity experiments.")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--only-new-baselines", action="store_true",
        help="Extend existing JSON files with missing centralized-finite and distributed-infinite runs.",
    )
    mode_group.add_argument(
        "--update-protection", action="store_true",
        help="Update protection in saved rows using seeds 42–51. Defaults to data/output.",
    )
    parser.add_argument(
        "--results-dir", type=Path,
        help="Results root containing one subdirectory per event log. Overrides automatic path selection.",
    )
    args = parser.parse_args(argv)

    # ── Runtime flags ────────────────────────────────────────────────────────
    # True  : alignment-based fitness/precision (accurate, slow)
    # False : token-based replay (fast, approximate)
    ALIGNMENT_BASED: bool = True

    # True  : sequential outer loop, pm4py internal parallelism enabled
    #         (recommended when ALIGNMENT_BASED=True)
    # False : outer multiprocessing.Pool (one process per task),
    #         pm4py internal parallelism disabled inside workers
    #         (recommended when ALIGNMENT_BASED=False / token-based)
    TASK_INTERNAL_MULTI_PROCESSING: bool = True
    # ─────────────────────────────────────────────────────────────────────────

    raw_logs = [f for f in os.listdir(EVENT_LOG_PATH) if f.endswith(".xes.gz")]
    for raw_log in raw_logs:
        log_name = os.path.splitext(os.path.splitext(raw_log)[0])[0]
        if log_name == 'Sepsis' or log_name.__contains__("Hospital"):
            source_attribute = 'org:group'
        else:
            source_attribute = 'org:resource'

        alignment_based_for_log = False if log_name == 'BPIC17' else ALIGNMENT_BASED

        full_path = os.path.join(EVENT_LOG_PATH, raw_log)
        if args.update_protection:
            log_dir = (args.results_dir or DATA_DIR / 'output') / log_name
            _update_protection(full_path, source_attribute, log_dir)
            continue

        h = 3600  # 1 hour in seconds
        TIME_WINDOWS = [4*h, 24*h, 48*h, 72*h]  # 72h in seconds
        Z_VALUES = list(range(1, 31))
        for mode in ['ngram']:  # you can add 'single' if desired
            for ngram_size in [1, 2, 3]:
                for explicit in [False, True]:
                    print(
                        f"\nTesting z-anonymity for {log_name} | "
                        f"mode={mode} | ngram_size={ngram_size} | explicit={explicit}"
                    )
                    test_different_z_values_with_pool(
                        full_path,
                        TIME_WINDOWS,
                        Z_VALUES,
                        mode=mode,
                        ngram_size=ngram_size,
                        explicit=explicit,
                        source_attribute=source_attribute,
                        log_name=log_name,
                        cores_to_use=4,  # adjust for your machine
                        seed=42,
                        alignment_based=alignment_based_for_log,
                        task_internal_multi_processing=TASK_INTERNAL_MULTI_PROCESSING,
                        only_new_baselines=args.only_new_baselines,
                        results_dir=args.results_dir,
                    )


if __name__ == '__main__':
    main()
