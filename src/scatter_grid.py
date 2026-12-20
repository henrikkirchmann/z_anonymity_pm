"""
Visualize four process-mining event logs as scatter plots in a 2 × 2 grid.

Each resource spans one row per activity. Only the resource is labelled.

All plots use:
    - the same time origin
    - the same x-axis limits
    - the same y-axis positions
    - the same selected org:group subset

Use --max-groups to restrict the visualization to the first N org:group
values encountered chronologically in the first event log.

Supported formats:
    - XES (.xes)
    - CSV (.csv)

Required event attributes:
    - time:timestamp
    - concept:name
    - org:group

Install dependencies:
    pip install pm4py pandas matplotlib
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import pandas as pd
import pm4py
from matplotlib.axes import Axes
import matplotlib as mpl
import seaborn as sns


mpl.rcParams.update({
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
})

TIMESTAMP_COLUMN = "time:timestamp"
ACTIVITY_COLUMN = "concept:name"
RESOURCE_COLUMN = "org:resource"


def verify_event_difference(
    first_only: pd.DataFrame,
    second_only: pd.DataFrame,
    first_log: pd.DataFrame,
    second_log: pd.DataFrame,
) -> None:
    """Raise an error if an only-event also exists in the other log."""
    columns = [
        TIMESTAMP_COLUMN,
        RESOURCE_COLUMN,
        ACTIVITY_COLUMN,
    ]

    first_only_keys = pd.MultiIndex.from_frame(
        first_only[columns]
    )

    second_only_keys = pd.MultiIndex.from_frame(
        second_only[columns]
    )

    first_log_keys = pd.MultiIndex.from_frame(
        first_log[columns]
    )

    second_log_keys = pd.MultiIndex.from_frame(
        second_log[columns]
    )

    assert not first_only_keys.isin(second_log_keys).any(), (
        "A first-only event also exists in the second log."
    )

    assert not second_only_keys.isin(first_log_keys).any(), (
        "A second-only event also exists in the first log."
    )


def split_common_and_different_events(
    first_log: pd.DataFrame,
    second_log: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Return:
        - events shared by both logs
        - events only in the first log
        - events only in the second log

    Events are matched by timestamp, resource, and activity.
    Duplicate identical events are matched individually.
    """
    comparison_columns = [
        TIMESTAMP_COLUMN,
        RESOURCE_COLUMN,
        ACTIVITY_COLUMN,
    ]

    first = first_log.copy()
    second = second_log.copy()

    first["_occurrence"] = first.groupby(
        comparison_columns,
        dropna=False,
    ).cumcount()

    second["_occurrence"] = second.groupby(
        comparison_columns,
        dropna=False,
    ).cumcount()

    matching_columns = comparison_columns + ["_occurrence"]

    second_keys = second[matching_columns].assign(
        _is_common=True
    )

    first_matches = first.merge(
        second_keys,
        on=matching_columns,
        how="left",
    )

    first_common_mask = (
        first_matches["_is_common"]
        .fillna(False)
        .to_numpy()
    )

    common_events = first.loc[first_common_mask].copy()
    first_only = first.loc[~first_common_mask].copy()

    first_keys = first[matching_columns].assign(
        _is_common=True
    )

    second_matches = second.merge(
        first_keys,
        on=matching_columns,
        how="left",
    )

    second_common_mask = (
        second_matches["_is_common"]
        .fillna(False)
        .to_numpy()
    )

    second_only = second.loc[~second_common_mask].copy()

    return common_events, first_only, second_only


def add_resource_aggregates(
    axis: Axes,
    event_log: pd.DataFrame,
    resource_positions: Sequence[tuple[str, float]],
) -> None:
    """
    Add a compact event-count bar column to the right of a subplot.

    Only resources with at least one event are displayed.
    """
    event_counts = (
        event_log.groupby(RESOURCE_COLUMN)
        .size()
        .to_dict()
    )

    positive_counts = [
        (
            resource,
            y_position,
            int(event_counts.get(resource, 0)),
        )
        for resource, y_position in resource_positions
        if int(event_counts.get(resource, 0)) > 0
    ]

    # Do not draw an aggregate column if every count is zero.
    if not positive_counts:
        return

    # Create a small axis immediately to the right of the scatter plot.
    aggregate_axis = axis.inset_axes(
        [1.02, 0.0, 0.15, 1.0],
        transform=axis.transAxes,
    )

    y_positions = [
        y_position
        for _, y_position, _ in positive_counts
    ]

    counts = [
        count
        for _, _, count in positive_counts
    ]

    maximum_count = max(counts)

    aggregate_axis.barh(
        y_positions,
        counts,
        height=0.55,
        color="tab:orange",
        alpha=0.28,
        edgecolor="tab:orange",
        linewidth=0.8,
    )

    label_offset = max(maximum_count * 0.04, 0.5)

    for y_position, count in zip(y_positions, counts):
        aggregate_axis.text(
            count + label_offset,
            y_position,
            f"{count:,}",
            horizontalalignment="left",
            verticalalignment="center",
            fontsize=9,
            fontweight="bold",
            color="0.25",
        )

    aggregate_axis.set_title(
        "Events left",
        fontsize=9,
        fontweight="bold",
        pad=8,
    )

    # Match the resource positions of the main plot.
    aggregate_axis.set_ylim(
        axis.get_ylim()
    )

    aggregate_axis.set_xlim(
        0,
        maximum_count * 1.35,
    )

    aggregate_axis.set_xticks([])
    aggregate_axis.set_yticks([])

    aggregate_axis.tick_params(
        left=False,
        bottom=False,
    )

    for spine in aggregate_axis.spines.values():
        spine.set_visible(False)

    aggregate_axis.set_facecolor("none")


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


def validate_event_log(
    dataframe: pd.DataFrame,
    log_name: str,
) -> None:
    """Check that an event log contains all required columns."""
    required_columns = {
        TIMESTAMP_COLUMN,
        ACTIVITY_COLUMN,
        RESOURCE_COLUMN,
    }

    missing_columns = required_columns.difference(dataframe.columns)

    if missing_columns:
        missing_text = ", ".join(sorted(missing_columns))

        raise ValueError(
            f"Event log '{log_name}' is missing required columns: "
            f"{missing_text}"
        )


def get_reference_timestamp(
    dataframes: Sequence[pd.DataFrame],
) -> pd.Timestamp:
    """Return the earliest valid timestamp across all four logs."""
    earliest_timestamps: list[pd.Timestamp] = []

    for dataframe in dataframes:
        timestamps = pd.to_datetime(
            dataframe[TIMESTAMP_COLUMN],
            errors="coerce",
            utc=True,
        ).dropna()

        if not timestamps.empty:
            earliest_timestamps.append(timestamps.min())

    if not earliest_timestamps:
        raise ValueError(
            "None of the event logs contains a valid timestamp."
        )

    return min(earliest_timestamps)


def prepare_event_data(
    dataframe: pd.DataFrame,
    reference_timestamp: pd.Timestamp,
) -> pd.DataFrame:
    """Clean an event log and calculate elapsed time."""
    data = dataframe.copy()

    data[TIMESTAMP_COLUMN] = pd.to_datetime(
        data[TIMESTAMP_COLUMN],
        errors="coerce",
        utc=True,
    )

    data = data.dropna(subset=[TIMESTAMP_COLUMN])

    if data.empty:
        raise ValueError(
            "The event log contains no valid timestamp values."
        )

    data[ACTIVITY_COLUMN] = (
        data[ACTIVITY_COLUMN]
        .fillna("Unknown activity")
        .astype(str)
    )

    data[RESOURCE_COLUMN] = (
        data[RESOURCE_COLUMN]
        .fillna("Unknown resource")
        .astype(str)
    )

    data = data.sort_values(
        TIMESTAMP_COLUMN
    ).reset_index(drop=True)

    data["elapsed_days"] = (
        data[TIMESTAMP_COLUMN] - reference_timestamp
    ).dt.total_seconds() / 86400

    # Tuple keys avoid ambiguity if names contain separator characters.
    data["category_key"] = list(
        zip(
            data[RESOURCE_COLUMN],
            data[ACTIVITY_COLUMN],
        )
    )

    return data


def select_shared_groups(
    event_logs: Sequence[pd.DataFrame],
    max_groups: int | None,
) -> list[str]:
    """
    Select the first N org:group values from the first event log.

    Because the first log has already been sorted by timestamp, this follows
    the chronological order in which groups first appear.
    """
    if not event_logs:
        raise ValueError("No event logs were provided.")

    first_log = event_logs[0]

    groups = (
        first_log[RESOURCE_COLUMN]
        .drop_duplicates()
        .tolist()
    )

    if max_groups is not None:
        if max_groups < 1:
            raise ValueError("--max-groups must be at least 1.")

        groups = groups[:max_groups]

    if not groups:
        raise ValueError(
            "The first event log contains no usable org:group values."
        )

    return groups


def filter_event_logs_by_group(
    event_logs: Sequence[pd.DataFrame],
    selected_groups: Sequence[str],
) -> list[pd.DataFrame]:
    """Filter every event log using the same org:group subset."""
    selected_group_set = set(selected_groups)

    filtered_logs: list[pd.DataFrame] = []

    for index, event_log in enumerate(event_logs, start=1):
        filtered_log = event_log[
            event_log[RESOURCE_COLUMN].isin(selected_group_set)
        ].copy()

        if filtered_log.empty:
            raise ValueError(
                f"Event log {index} contains no events belonging to "
                "the selected org:group subset."
            )

        filtered_logs.append(filtered_log)

    return filtered_logs


def build_axis_layout(
    event_logs: Sequence[pd.DataFrame],
    selected_groups: Sequence[str],
) -> tuple[
    list[str],
    dict[tuple[str, str], int],
    list[tuple[str, float]],
    list[float],
]:
    """
    Build a hierarchical y-axis layout with one row per resource/activity
    pair and one centered label per resource.

    Returns:
        activity_labels:
            Activity labels displayed at each y-axis position.

        category_positions:
            Mapping from (resource, activity) to numeric y position.

        resource_positions:
            Resource names and their vertically centered y positions.

        separator_positions:
            Horizontal separator positions between resource groups.
    """
    all_pairs = pd.concat(
        [
            event_log[[RESOURCE_COLUMN, ACTIVITY_COLUMN]]
            for event_log in event_logs
        ],
        ignore_index=True,
    ).drop_duplicates()

    activity_labels: list[str] = []
    category_positions: dict[tuple[str, str], int] = {}
    resource_positions: list[tuple[str, float]] = []
    separator_positions: list[float] = []

    groups_with_activities: list[tuple[str, list[str]]] = []

    for group in selected_groups:
        activities = (
            all_pairs.loc[
                all_pairs[RESOURCE_COLUMN] == group,
                ACTIVITY_COLUMN,
            ]
            .drop_duplicates()
            .sort_values(
                key=lambda values: values.str.casefold()
            )
            .tolist()
        )

        if activities:
            groups_with_activities.append(
                (group, activities)
            )

    current_position = 0

    for group_index, (group, activities) in enumerate(
        groups_with_activities
    ):
        first_position = current_position

        for activity in activities:
            activity_labels.append(activity)

            category_positions[
                (group, activity)
            ] = current_position

            current_position += 1

        last_position = current_position - 1

        # Center the resource label beside its activity rows.
        resource_center = (
            first_position + last_position
        ) / 2

        resource_positions.append(
            (group, resource_center)
        )

        if group_index < len(groups_with_activities) - 1:
            separator_positions.append(
                current_position - 0.5
            )

    if not category_positions:
        raise ValueError(
            "No resource/activity categories remain after filtering."
        )

    return (
        activity_labels,
        category_positions,
        resource_positions,
        separator_positions,
    )


def add_y_positions(
    event_logs: Sequence[pd.DataFrame],
    category_positions: dict[tuple[str, str], int],
) -> list[pd.DataFrame]:
    """Add shared numeric y-axis positions to each event log."""
    positioned_logs: list[pd.DataFrame] = []

    for event_log in event_logs:
        positioned_log = event_log.copy()

        positioned_log["y_position"] = positioned_log[
            "category_key"
        ].map(category_positions)

        positioned_log = positioned_log.dropna(
            subset=["y_position"]
        )

        positioned_logs.append(positioned_log)

    return positioned_logs


def configure_y_axis(
    axis: Axes,
    activity_labels: Sequence[str],
    resource_positions: Sequence[tuple[str, float]],
    separator_positions: Sequence[float],
    show_labels: bool,
) -> None:
    """Keep the activity rows but label only the resource groups."""
    axis.set_yticks([])

    if show_labels:
        for resource, y_position in resource_positions:
            axis.text(
                -0.02,
                y_position,
                resource,
                transform=axis.get_yaxis_transform(),
                horizontalalignment="right",
                verticalalignment="center",
                fontsize=10,
                fontweight="bold",
                clip_on=False,
            )

        axis.text(
            -0.02,
            1.02,
            "Resource",
            transform=axis.transAxes,
            horizontalalignment="right",
            verticalalignment="bottom",
            fontsize=10,
            fontweight="bold",
            clip_on=False,
        )

    # Place the first resource/activity at the top.
    axis.set_ylim(
        len(activity_labels) - 0.5,
        -0.5,
    )

    # Draw separators between resources.
    for separator_position in separator_positions:
        axis.axhline(
            y=separator_position,
            color="0.75",
            linewidth=0.8,
            linestyle="-",
            zorder=0,
        )


def plot_event_logs(
    event_logs: Sequence[pd.DataFrame],
    titles: Sequence[str],
    selected_groups: Sequence[str],
    output_path: str | Path | None = None,
) -> None:
    """
    Plot four event logs in a 2 × 2 comparison grid.

    Layout:
        Top left:
            Log 1 in grey
            Log 2 in blue on top

        Top right:
            Log 2 in grey
            Log 3 in orange on top

        Bottom left:
            Log 2 in grey
            Log 4 in green on top

        Bottom right:
            Log 3 in orange
            Log 4 in green

    All plots share the same axes and category positions.
    """
    if len(event_logs) != 4:
        raise ValueError("Exactly four event logs are required.")

    if len(titles) != 4:
        raise ValueError("Exactly four plot titles are required.")

    (
        activity_labels,
        category_positions,
        resource_positions,
        separator_positions,
    ) = build_axis_layout(
        event_logs,
        selected_groups,
    )

    positioned_logs = add_y_positions(
        event_logs,
        category_positions,
    )

    figure_height = max(
        10,
        len(activity_labels) * 0.28,
    )

    figure, axes = plt.subplots(
        nrows=2,
        ncols=2,
        figsize=(22, figure_height),
        sharex=True,
        sharey=True,
    )

    top_left = axes[0, 0]
    top_right = axes[0, 1]
    bottom_left = axes[1, 0]
    bottom_right = axes[1, 1]

    # Colorblind-friendly colors.
    reference_color = "0.70"
    log_2_color = "#0072B2"  # blue
    log_3_color = "#E69F00"  # orange
    log_4_color = "#009E73"  # green

    reference_alpha = 0.35
    colored_alpha = 0.78
    point_size = 35

    def draw_log(
        axis: Axes,
        event_log: pd.DataFrame,
        color: str,
        label: str,
        alpha: float,
        zorder: int,
    ) -> None:
        """Draw one event log on a subplot."""
        axis.scatter(
            event_log["elapsed_days"],
            event_log["y_position"],
            color=color,
            alpha=alpha,
            s=point_size,
            edgecolors="none",
            label=label,
            zorder=zorder,
        )

    # ------------------------------------------------------------
    # Top left: log 1 in grey, log 2 in blue.
    # ------------------------------------------------------------
    draw_log(
        axis=top_left,
        event_log=positioned_logs[0],
        color=reference_color,
        label="Unfiltered",
        alpha=reference_alpha,
        zorder=1,
    )

    draw_log(
        axis=top_left,
        event_log=positioned_logs[1],
        color=log_2_color,
        label="Baseline (z=5)",
        alpha=colored_alpha,
        zorder=2,
    )

    top_left.set_title(
        f"Unfiltered vs Baseline",
        fontsize=12,
    )

    # ------------------------------------------------------------
    # Top right: log 2 in grey, log 3 in orange.
    # ------------------------------------------------------------
    draw_log(
        axis=top_right,
        event_log=positioned_logs[1],
        color=reference_color,
        label="Baseline (z=5)",
        alpha=reference_alpha,
        zorder=1,
    )

    draw_log(
        axis=top_right,
        event_log=positioned_logs[2],
        color=log_3_color,
        label="ngram_size = 3",
        alpha=colored_alpha,
        zorder=2,
    )

    top_right.set_title(
        f"Larger Ngram_size ",
        fontsize=12,
    )

    # ------------------------------------------------------------
    # Bottom left: log 2 in grey, log 4 in green.
    # ------------------------------------------------------------
    draw_log(
        axis=bottom_left,
        event_log=positioned_logs[1],
        color=reference_color,
        label="Baseline (z=5)",
        alpha=reference_alpha,
        zorder=1,
    )

    draw_log(
        axis=bottom_left,
        event_log=positioned_logs[3],
        color=log_4_color,
        label="time window = 1 day",
        alpha=colored_alpha,
        zorder=2,
    )

    bottom_left.set_title(
        f"Smaller Time Window",
        fontsize=12,
    )

    # ------------------------------------------------------------
    # Bottom right: log 3 in orange, log 4 in green.
    # Both logs remain colored.
    # ------------------------------------------------------------

    (
        shared_log_3_log_4,
        log_3_only,
        log_4_only,
    ) = split_common_and_different_events(
        positioned_logs[2],
        positioned_logs[3],
    )

    verify_event_difference(log_3_only, log_4_only,
                            positioned_logs[2], positioned_logs[3])
    # Shared events: hollow circles.
    bottom_right.scatter(
        shared_log_3_log_4["elapsed_days"],
        shared_log_3_log_4["y_position"],
        facecolors=reference_color,
        alpha=reference_alpha,
        label="Shared events",
        zorder=3,
    )

    # Events only in log 4: filled green underneath.
    bottom_right.scatter(
        log_4_only["elapsed_days"],
        log_4_only["y_position"],
        facecolors=log_4_color,
        edgecolors=log_4_color,
        linewidths=0.8,
        alpha=0.9,
        s=44,
        label=f"time window (4 hours)",
        zorder=1,
    )

    # Events only in log 3: filled orange above green.
    bottom_right.scatter(
        log_3_only["elapsed_days"],
        log_3_only["y_position"],
        facecolors=log_3_color,
        edgecolors=log_3_color,
        linewidths=0.8,
        alpha=0.95,
        s=46,
        label=f"ngram_size = 3",
        zorder=2,
    )

    bottom_right.set_title(
        f"Comparison between Smaller Time Window and Larger Ngram_size",
        fontsize=12,
    )

    # ------------------------------------------------------------
    # Shared axis configuration.
    # ------------------------------------------------------------
    for index, axis in enumerate(axes.flat):
        axis.grid(
            axis="x",
            linestyle="--",
            linewidth=0.8,
            alpha=0.3,
            zorder=0,
        )

        show_y_labels = index in (0, 2)

        configure_y_axis(
            axis=axis,
            activity_labels=activity_labels,
            resource_positions=resource_positions,
            separator_positions=separator_positions,
            show_labels=show_y_labels,
        )

        axis.legend(
            loc="upper right",
            fontsize=8,
            frameon=True,
            framealpha=0.9,
            markerscale=0.8,
        )

    # The upper row shares the x-axis with the lower row.
    top_left.tick_params(
        axis="x",
        labelbottom=False,
    )

    top_right.tick_params(
        axis="x",
        labelbottom=False,
    )

    bottom_left.set_xlabel(
        "Elapsed time since first event (days)"
    )

    bottom_right.set_xlabel(
        "Elapsed time since first event (days)"
    )

    figure.suptitle(
        "Process-Mining Event Log Comparison",
        fontsize=16,
    )

    figure.subplots_adjust(
        left=0.22,
        right=0.97,
        top=0.93,
        bottom=0.08,
        hspace=0.12,
        wspace=0.12,
    )

    if output_path:
        output = Path(output_path)

        output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        figure.savefig(
            output,
            dpi=300,
            bbox_inches="tight",
            pad_inches=0.25,
        )

    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Display four process-mining event logs in a "
            "2 × 2 scatter-plot grid with shared axes."
        )
    )

    parser.add_argument(
        "event_logs",
        nargs=4,
        metavar="EVENT_LOG",
        help="Paths to exactly four XES or CSV event logs.",
    )

    parser.add_argument(
        "--titles",
        nargs=4,
        metavar="TITLE",
        help=(
            "Optional titles for the four plots. "
            "By default, the event-log filenames are used."
        ),
    )

    parser.add_argument(
        "--max-groups",
        type=int,
        default=None,
        help=(
            "Only include the first N org:group values encountered "
            "chronologically in the first event log. The same groups "
            "are used for all four plots."
        ),
    )

    parser.add_argument(
        "--output",
        help=(
            "Optional output path, such as "
            "'event_log_grid.pdf' or 'event_log_grid.png'."
        ),
    )

    args = parser.parse_args()

    event_log_paths = [
        Path(file_path)
        for file_path in args.event_logs
    ]

    raw_dataframes = [
        load_event_log(path)
        for path in event_log_paths
    ]

    for dataframe, path in zip(
        raw_dataframes,
        event_log_paths,
    ):
        validate_event_log(
            dataframe,
            path.name,
        )

    reference_timestamp = get_reference_timestamp(
        raw_dataframes
    )

    prepared_event_logs = [
        prepare_event_data(
            dataframe,
            reference_timestamp=reference_timestamp,
        )
        for dataframe in raw_dataframes
    ]

    selected_groups = select_shared_groups(
        prepared_event_logs,
        max_groups=args.max_groups,
    )

    filtered_event_logs = filter_event_logs_by_group(
        prepared_event_logs,
        selected_groups,
    )

    titles = args.titles or [
        path.stem
        for path in event_log_paths
    ]

    print(
        f"Selected {len(selected_groups)} org:group values:"
    )

    for group in selected_groups:
        print(f"  - {group}")

    plot_event_logs(
        filtered_event_logs,
        titles=titles,
        selected_groups=selected_groups,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
