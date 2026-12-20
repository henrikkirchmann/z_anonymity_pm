"""
Visualize a process-mining event log as a scatter plot.

Supported formats:
    - XES (.xes)
    - CSV (.csv)

Required event attributes:
    - time:timestamp
    - concept:name
    - org:resource

Install dependencies:
    pip install pm4py pandas matplotlib
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pm4py


TIMESTAMP_COLUMN = "time:timestamp"
ACTIVITY_COLUMN = "concept:name"
RESOURCE_COLUMN = "org:group"


def load_event_log(file_path: str | Path) -> pd.DataFrame:
    """Load an XES or CSV event log into a pandas DataFrame."""
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Event log not found: {path}")

    suffix = path.suffix.lower()

    if suffix == ".xes":
        event_log = pm4py.read_xes(str(path))
        dataframe = pm4py.convert_to_dataframe(event_log)

    elif suffix == ".csv":
        dataframe = pd.read_csv(path)

    else:
        raise ValueError(
            f"Unsupported file format '{suffix}'. "
            "Use an .xes or .csv event log."
        )

    return dataframe


def prepare_event_data(dataframe: pd.DataFrame, reference_timestamp=None):
    ...
    data = dataframe.copy()

    data[TIMESTAMP_COLUMN] = pd.to_datetime(
        data[TIMESTAMP_COLUMN],
        errors="coerce",
        utc=True,
    )

    data = data.dropna(subset=[TIMESTAMP_COLUMN])

    data[ACTIVITY_COLUMN] = (
        data[ACTIVITY_COLUMN].fillna("Unknown activity").astype(str)
    )
    data[RESOURCE_COLUMN] = (
        data[RESOURCE_COLUMN].fillna("Unknown resource").astype(str)
    )

    data = data.sort_values(TIMESTAMP_COLUMN).reset_index(drop=True)

    if reference_timestamp is None:
        reference_timestamp = data[TIMESTAMP_COLUMN].min()

    data["elapsed_days"] = (
        data[TIMESTAMP_COLUMN] - reference_timestamp
    ).dt.total_seconds() / 86400
    data["resource_activity"] = (
        data[RESOURCE_COLUMN]
        + " — "
        + data[ACTIVITY_COLUMN]
    )

    return data, reference_timestamp


def plot_event_logs(
    data1: pd.DataFrame,
    data2: pd.DataFrame,
    output_path: str | Path | None = None,
) -> None:
    # Build a table of all unique resource/activity pairs
    categories_df = pd.concat([
        data1[[RESOURCE_COLUMN, ACTIVITY_COLUMN]],
        data2[[RESOURCE_COLUMN, ACTIVITY_COLUMN]]
    ]).drop_duplicates()

    # Sort by resource, then activity
    categories_df = categories_df.sort_values(
        by=[RESOURCE_COLUMN, ACTIVITY_COLUMN],
        ascending=[False, False],   # descending resource, descending activity
    )

    # Create labels
    categories_df["resource_activity"] = (
        categories_df[RESOURCE_COLUMN]
        + " — "
        + categories_df[ACTIVITY_COLUMN]
    )

    categories = categories_df["resource_activity"].tolist()

    category_positions = {
        cat: idx
        for idx, cat in enumerate(categories)
    }

    data1["y_position"] = data1["resource_activity"].map(category_positions)
    data2["y_position"] = data2["resource_activity"].map(category_positions)

    figure_height = max(6, len(categories) * 0.35)

    figure, axis = plt.subplots(
        figsize=(14, figure_height),
        constrained_layout=True,
    )

    axis.scatter(
        data1["elapsed_days"],
        data1["y_position"],
        color="tab:gray",
        alpha=0.3,
        s=35,
        label="All Events",
    )

    axis.scatter(
        data2["elapsed_days"],
        data2["y_position"],
        color="red",
        alpha=0.7,
        s=35,
        label="Remaining Events",
    )

    axis.set_yticks(range(len(categories)))
    axis.set_yticklabels(categories)

    axis.set_xlabel("Elapsed time since first event (days)")
    axis.set_ylabel("Resource — Activity")
    axis.set_title("Z Anonymous Filtering")
    axis.grid(axis="x", linestyle="--", alpha=0.4)
    axis.legend()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight',
                pad_inches=0.2, format='pdf')

    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Overlay two process-mining event logs by elapsed time "
            "and resource/activity."
        )
    )

    parser.add_argument(
        "event_log_1",
        help="Path to the first XES or CSV event log.",
    )

    parser.add_argument(
        "event_log_2",
        help="Path to the second XES or CSV event log.",
    )

    parser.add_argument(
        "--output",
        help="Optional output path, for example event_log_comparison.png.",
    )

    args = parser.parse_args()

    dataframe_1 = load_event_log(args.event_log_1)
    dataframe_2 = load_event_log(args.event_log_2)

    # Log 1 determines time zero.
    log_1, reference_timestamp = prepare_event_data(dataframe_1)

    # Log 2 uses the same time origin.
    log_2, _ = prepare_event_data(
        dataframe_2,
        reference_timestamp=reference_timestamp,
    )

    plot_event_logs(
        log_1,
        log_2,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
