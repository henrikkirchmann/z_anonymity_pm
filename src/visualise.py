#!/usr/bin/env python3
import argparse
import pathlib
import json
import os
import sys

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerTuple
import math
from dataclasses import dataclass
import matplotlib as mpl

mpl.rcParams.update({
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
})

sns.set_theme(
    style="whitegrid",
    rc={
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
    },
)


# === configuration, hardcoded ===
LOG_NAMES = ["env_permit", "Sepsis", "BPIC_2012_O",
             "BPIC_2020",
             # "BPIC17"
             ]


TIME_WINDOWS = [14400, 86400, 172800, 259200]
PRETTY_TIME_WINDOWS = ["4h", "1d", "2d", "3d"]
# override if needed
RESULT_DIR = "./data/output/"
SAVE_PNG = False  # set True to get PNG as well
NGRAMS = [1, 2, 3]
DEFAULT_WINDOW = 259200
DEFAULT_NGRAM = 1
DEFAULT_MIN_EVENT_RETENTION = 0.10
SEPSIS_COLORS = sns.color_palette("colorblind", n_colors=4)
EXPLICIT = [False, True]

metrics = [
    'removal',
    'ratio_of_remaining_directly_follows',
    'fitness',
    'precision',
    'f1',
    'reidentification_protection',
    # 'PUTradeoff'
]
display_names = {
    'event_removal_rate': 'Ratio of remaining events',
    'trace_removal_rate': 'Ratio of remaining traces',
    'removal': 'Ratio of remaining traces and events',
    'ratio_of_remaining_directly_follows': 'Ratio of remaining directly follows',
    'fitness': 'Fitness',
    'precision': 'Precision',
    'f1': 'F1 Score',
    'PUTradeoff': 'Privacy-Utility Tradeoff',
    'reidentification_protection': 'Reidentification protection'
}


@dataclass
class line:
    algo: str  # 'z-anonymity', 'baseline'
    explicit: bool  # True, False
    ngram: str  # 1,2,3
    time_window: str  # [14400, 86400, 172800, 259200]
    # ['event_removal_rate','trace_removal_rate','ratio_of_remaining_directly_follows',
    metric: str
    # 'fitness','precision','f1', 'tradeoff', 'generalization', 'simplicity',
    # 'reidentification_protection'
    # ["env_permit", "Sepsis", "BPI_Challenge_2012_O","BPIC20_PrepaidTravelCost"]
    log: str
    linestyle: str  # None, None, None, None
    alpha: float
    marker: str
    color: str


def set_line_defaults(line: line, log_color):
    if line.color == None:
        line.color = log_color[line.log]

    if line.explicit & (line.log != "Sepsis"):
        line.marker = 'x'
    else:
        line.marker = None

    if line.alpha == None:
        if line.time_window == 14400:
            line.alpha = 0.1
        if line.time_window == 86400:
            line.alpha = 0.4
        if line.time_window == 172800:
            line.alpha = 0.7
        if line.time_window == 259200:
            line.alpha = 1.0

    if line.linestyle == None:
        if line.ngram == 1:
            line.linestyle = '-'
        if line.ngram == 2:
            line.linestyle = '--'
        if line.ngram == 3:
            line.linestyle = '-.'
    return line


# Try to import canonical OUTPUT_DIR from your definitions; fallback if not available.
try:
    from src.definitions import OUTPUT_DIR
except Exception:  # pragma: no cover
    def find_project_root(current_path: pathlib.Path = None) -> pathlib.Path:
        if current_path is None:
            current_path = pathlib.Path(__file__).resolve().parent
        indicators = ['src', '.git', 'requirements.txt']
        if any((current_path / i).exists() for i in indicators):
            return current_path
        if current_path.parent == current_path:
            raise RuntimeError("Could not find project root.")
        return find_project_root(current_path.parent)
    PROJECT_ROOT = find_project_root(pathlib.Path(__file__).resolve())
    OUTPUT_DIR = PROJECT_ROOT / 'data' / 'output'
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def get_figure_output_path(aggregate_name: str, filename: str) -> pathlib.Path:
    fig_dir = OUTPUT_DIR / "figures" / aggregate_name
    fig_dir.mkdir(parents=True, exist_ok=True)
    return fig_dir / filename


def f1(fitness: float, precision: float):
    total = fitness + precision
    return 2 * (fitness * precision) / total if total else 0.0


def load_and_flatten_results(json_paths, log_name):
    rows = []
    for p in json_paths:
        with open(p, 'r') as f:
            raw = json.load(f)
        for r in raw:
            base = {
                'anom_alg': r['parameters']['anom_alg'],
                'z': r['parameters']['z'],
                'time_window': r['parameters'].get('time_window'),
                'mode': r['parameters'].get('mode'),
                'ngram_size': r['parameters'].get('ngram_size'),
                'explicit': r['parameters'].get('explicit'),
                'source_file': os.path.basename(p),
                'log_name': log_name,
            }
            base['ratio_of_remaining_directly_follows'] = r.get(
                'ratio_of_remaining_directly_follows')
            base['fitness'] = r.get('fitness')
            base['precision'] = r.get('precision')
            base['generalization'] = r.get('generalization')
            base['simplicity'] = r.get('simplicity')
            if 'reidentification_protection' in r:
                base['reidentification_protection'] = r.get(
                    'reidentification_protection')
            elif 'reidentification_risk' in r:
                base['reidentification_protection'] = r.get(
                    'reidentification_risk')
            else:
                base['reidentification_protection'] = None

            stats = r.get('anonymized_log_stats', {}) or {}
            base['event_removal_rate'] = stats.get('event_removal_rate')
            base['trace_removal_rate'] = stats.get('trace_removal_rate')
            fitness: float = base['fitness']
            precision: float = base['precision']
            if fitness is None or precision is None:
                base['f1'] = None
            else:
                base['f1'] = f1(fitness, precision)

            f1_score = base['f1']
            rip = base['reidentification_protection']

            if f1_score is None or rip is None or f1_score < 0.000000001 or rip < 0.000000001:
                base['tradeoff'] = None
            else:
                base['tradeoff'] = f1(f1_score, rip)
            rows.append(base)
    return pd.DataFrame(rows)


def _wrap_label(text, max_len=16):
    if len(text) <= max_len:
        return text
    parts = text.split(' ')
    if len(parts) == 1:
        return text
    for i in range(1, len(parts)):
        left = ' '.join(parts[:i])
        right = ' '.join(parts[i:])
        if abs(len(left) - len(right)) <= max_len / 2:
            return f"{left}\n{right}"
    mid = len(parts) // 2
    return f"{' '.join(parts[:mid])}\n{' '.join(parts[mid:])}"


def plot_z_vs_baseline_and_save(df, aggregate_name, save_png=False, time_window=86400):
    df = df[df['anom_alg'].isin(['z-anonymity', 'baseline'])].copy()
    ngram_sizes = sorted(df['ngram_size'].dropna().unique())
    if not ngram_sizes:
        raise ValueError(
            f"No ngram_size values found in the dataframe for '{aggregate_name}'.")

    # preserve insertion order of logs by not sorting
    log_names = list(dict.fromkeys(df['log_name'].tolist()))
    n_metrics = len(metrics)
    n_cols = len(ngram_sizes)
    fig, axes = plt.subplots(
        n_metrics,
        n_cols,
        figsize=(4 * n_cols, 3 * n_metrics),
        sharey='row',
    )
    if n_metrics == 1:
        axes = np.expand_dims(axes, 0)
    if n_cols == 1:
        axes = np.expand_dims(axes, 1)

    # color per log
    palette = sns.color_palette(n_colors=len(log_names))
    log_color = {log: palette[i] for i, log in enumerate(log_names)}

    for i, metric in enumerate(metrics):
        for j, ngram in enumerate(ngram_sizes):
            ax = axes[i][j]
            subset_ngram = df[df['ngram_size'] == ngram]

            for log in log_names:
                subset_log = subset_ngram[subset_ngram['log_name'] == log]
                if subset_log.empty:
                    continue

                color = log_color[log]

                # implicit z-anonymity: solid full-intensity
                subset_z = subset_log[
                    (subset_log['anom_alg'] == 'z-anonymity') &
                    ((subset_log['explicit'] == False)
                     | (subset_log['explicit'].isna())) &
                    (subset_log['time_window'] == time_window)
                ].sort_values('z')
                if not subset_z.empty:
                    ax.plot(
                        subset_z['z'],
                        subset_z[metric],
                        linestyle='-',
                        alpha=1.0,
                        marker=None,
                        color=color,
                    )

                # baseline implicit only: solid, faded
                subset_baseline = subset_log[
                    (subset_log['anom_alg'] == 'baseline') &
                    ((subset_log['explicit'] == False)
                     | (subset_log['explicit'].isna())) &
                    (subset_log['time_window'] == time_window)
                ].sort_values('z')
                if not subset_baseline.empty:
                    ax.plot(
                        subset_baseline['z'],
                        subset_baseline[metric],
                        linestyle='-',
                        alpha=0.3,
                        marker=None,
                        color=color,
                    )

                # explicit z-anonymity: dashed
                subset_z_explicit = subset_log[
                    (subset_log['anom_alg'] == 'z-anonymity') &
                    (subset_log['explicit'] == True) &
                    (subset_log['time_window'] == time_window)
                ].sort_values('z')
                if not subset_z_explicit.empty:
                    ax.plot(
                        subset_z_explicit['z'],
                        subset_z_explicit[metric],
                        linestyle='--',
                        alpha=1.0,
                        marker=None,
                        color=color,
                    )

            ax.set_ylim(-0.02, 1.02)

            if i == 0:
                ax.set_title(f"ngram_size={ngram}", fontsize=10)
            if j == 0:
                label = display_names.get(metric, metric)
                wrapped = _wrap_label(label, max_len=22)
                ax.set_ylabel(wrapped, fontsize=13)
            else:
                ax.set_ylabel('')
            ax.set_xlabel('z', fontsize=10)
            ax.grid(True, linestyle=':', linewidth=0.5)

    # --- single compact legend: one row per log (z-anonymity, explicit z-anonymity, baseline) ---
    fig.subplots_adjust(top=0.92)  # keep legend close to plots

    legend_handles = []
    legend_labels = []
    for log in log_names:
        color = log_color[log]
        # add in exact order per log
        handle_z = Line2D([0], [0], color=color,
                          linestyle='-', linewidth=2, alpha=1.0)
        handle_explicit_z = Line2D(
            [0], [0], color=color, linestyle='--', linewidth=2, alpha=1.0)
        handle_baseline = Line2D(
            [0], [0], color=color, linestyle='-', linewidth=2, alpha=0.3)
        legend_handles.extend([handle_z, handle_explicit_z, handle_baseline])
        legend_labels.extend([
            f"{log}: z-anonymity",
            f"{log}: explicit z-anonymity",
            f"{log}: baseline",
        ])

    fig.legend(
        legend_handles,
        legend_labels,
        loc='upper center',
        bbox_to_anchor=(0.5, 0.97),
        ncol=3,
        fontsize=12,
        frameon=True,
        handlelength=2.5,
        handletextpad=0.5,
        labelspacing=0.3,
        columnspacing=0.8,
        fancybox=False,
        edgecolor='black',
        borderpad=0.3,
    )

    plt.tight_layout(rect=[0, 0, 1, 0.90])

    base_name = f"{'_'.join(log_names)}_tw_{time_window}_comparison"
    pdf_path = get_figure_output_path(base_name, f"{base_name}.pdf")
    fig.savefig(pdf_path, dpi=300, bbox_inches='tight',
                pad_inches=0.2, format='pdf')
    print(f"[INFO] Saved comparison PDF to: {pdf_path}")
    if save_png:
        png_path = get_figure_output_path(base_name, f"{base_name}.png")
        fig.savefig(png_path, dpi=300, bbox_inches='tight',
                    pad_inches=0.2, format='png')
        print(f"[INFO] Saved comparison PNG to: {png_path}")
    return fig


def plot_figure_and_save(df, name, figures, n_cols=3, save_png=False):
    df = df[df['anom_alg'].isin(['z-anonymity', 'baseline'])].copy()
    ngram_sizes = sorted(df['ngram_size'].dropna().unique())
    if not ngram_sizes:
        raise ValueError(
            f"No ngram_size values found in the dataframe.")

    # preserve insertion order of logs by not sorting
    log_names = list(dict.fromkeys(df['log_name'].tolist()))
    fig, axes = plt.subplots(
        1,
        n_cols,
        figsize=(4 * n_cols, 3),
        sharey='row',
    )
    axes = np.expand_dims(axes, 0)
    if n_cols == 1:
        axes = np.expand_dims(axes, 1)

    # color per log
    palette = sns.color_palette(n_colors=len(log_names))
    log_color = {log: palette[i] for i, log in enumerate(log_names)}

    for i, figure in enumerate(figures):
        ax = axes[0][i % n_cols]
        for line in figure:
            if line.algo == "baseline":
                subset = df[(df['ngram_size'] == line.ngram) &
                            (df['log_name'] == line.log) &
                            (df['anom_alg'] == line.algo)
                            ]
            else:
                subset = df[(df['ngram_size'] == line.ngram) &
                            (df['log_name'] == line.log) &
                            (df['anom_alg'] == line.algo) &
                            (df['time_window'] == line.time_window) &
                            (df['explicit'] == line.explicit |
                             df['explicit'].isna())
                            ]
            if subset.empty:
                print("Empty Subset!")
                continue
            if line.color == None:
                line.color = log_color[line.log]

            if line.explicit & (line.log != "Sepsis"):
                line.marker = 'x'
            else:
                line.marker = None

            if line.time_window == 14400:
                line.alpha = 0.1
            if line.time_window == 86400:
                line.alpha = 0.4
            if line.time_window == 172800:
                line.alpha = 0.7
            if line.time_window == 259200:
                line.alpha = 1.0

            if line.linestyle == None:
                if line.ngram == 1:
                    line.linestyle = '-'
                if line.ngram == 2:
                    line.linestyle = '--'
                if line.ngram == 3:
                    line.linestyle = '-.'

            subset.sort_values('z')
            ax.plot(
                subset['z'],
                subset[line.metric],
                linestyle=line.linestyle,
                alpha=line.alpha,
                marker=line.marker,
                color=line.color,
            )

            ax.set_ylim(-0.02, 1.02)

            # if i == 0:
            #    ax.set_title(f"ngram_size={ngram}", fontsize=10)
            # if i % row 0:
            #    label = display_names.get(metric, metric)
            #    wrapped = _wrap_label(label, max_len=22)
            #    ax.set_ylabel(wrapped, fontsize=13)

        ax.set_ylabel('')
        ax.set_xlabel('z', fontsize=10)
        ax.grid(True, linestyle=':', linewidth=0.5)
        # --- single compact legend: one row per log (z-anonymity, explicit z-anonymity, baseline) ---
        fig.subplots_adjust(top=0.92)  # keep legend close to plots

        legend_handles = []
        legend_labels = []
        for log in log_names:
            color = log_color[log]
            # add in exact order per log
            handle_z = Line2D([0], [0], color=color,
                              linestyle='-', linewidth=2, alpha=1.0)
            handle_explicit_z = Line2D(
                [0], [0], color=color, linestyle='--', linewidth=2, alpha=1.0)
            handle_baseline = Line2D(
                [0], [0], color=color, linestyle='-', linewidth=2, alpha=0.3)
            legend_handles.extend(
                [handle_z, handle_explicit_z, handle_baseline])
            legend_labels.extend([
                f"{log}: z-anonymity",
                f"{log}: explicit z-anonymity",
                f"{log}: baseline",
            ])

        fig.legend(
            legend_handles,
            legend_labels,
            loc='upper center',
            bbox_to_anchor=(0.5, 1.2),
            ncol=3,
            fontsize=12,
            frameon=True,
            handlelength=2.5,
            handletextpad=0.5,
            labelspacing=0.3,
            columnspacing=0.8,
            fancybox=False,
            edgecolor='black',
            borderpad=0.3,
        )

        plt.tight_layout(rect=[0, 0, 1, 0.90])

    base_name = f"{name}"
    pdf_path = get_figure_output_path(base_name, f"{base_name}.pdf")
    fig.savefig(pdf_path, dpi=300, bbox_inches='tight',
                pad_inches=0.2, format='pdf')
    print(f"[INFO] Saved comparison PDF to: {pdf_path}")
    if save_png:
        png_path = get_figure_output_path(base_name, f"{base_name}.png")
        fig.savefig(png_path, dpi=300, bbox_inches='tight',
                    pad_inches=0.2, format='png')
        print(f"[INFO] Saved comparison PNG to: {png_path}")
    return fig


def plot_figures_and_save(df, name, figures, columnNames, rowNames, save_png=False):

    df = df[df['anom_alg'].isin(['z-anonymity', 'baseline'])].copy()
    n_rows = len(figures)
    n_cols = len(columnNames)
    sns.set_theme(
        style="whitegrid",
        rc={
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
        },
    )

    # preserve insertion order of logs by not sorting
    log_names = list(dict.fromkeys(df['log_name'].tolist()))
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(4 * n_cols, 3 * n_rows),
        sharey='row',
    )
    if n_rows == 1:

        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(4 * n_cols, 5 * n_rows),
            sharey='row',
        )
        axes = np.expand_dims(axes, 0)
    if n_cols == 1:
        axes = np.expand_dims(axes, 1)

    # color per log
    palette = sns.color_palette(n_colors=len(log_names))
    log_color = {log: palette[i] for i, log in enumerate(log_names)}

    for j, figure in enumerate(figures):
        for i, subfigure in enumerate(figure):
            ax = axes[j % n_rows][i % n_cols]
            for line in subfigure:
                if line.algo == "baseline":
                    subset = df[(df['ngram_size'] == line.ngram) &
                                (df['log_name'] == line.log) &
                                (df['anom_alg'] == line.algo) &
                                (df['explicit'] == False)
                                ]
                else:
                    subset = df[(df['ngram_size'] == line.ngram) &
                                (df['log_name'] == line.log) &
                                (df['anom_alg'] == line.algo) &
                                (df['time_window'] == line.time_window) &
                                (df['explicit'] == line.explicit |
                                df['explicit'].isna())
                                ]
                if subset.empty:
                    print("Empty Subset!")
                    continue
                line = set_line_defaults(line, log_color)

                subset.sort_values('z')
                ax.plot(
                    subset['z'],
                    subset[line.metric],
                    linestyle=line.linestyle,
                    alpha=line.alpha,
                    marker=line.marker,
                    color=line.color,
                )

                ax.set_ylim(-0.02, 1.02)

            if j == 0:
                if name != "Sepsis":
                    ax.set_title(f"{columnNames[i]}", fontsize=10)
                if name == "LogsOverview":
                    ax.set_title(f"{columnNames[i]}", fontsize=12)
            if i == 0 and rowNames:
                label = rowNames[j]
                wrapped = _wrap_label(label, max_len=22)
                ax.set_ylabel(wrapped, fontsize=13)
            else:
                ax.set_ylabel('')
            ax.set_xlabel('z', fontsize=10)
            ax.grid(True, linestyle=':', linewidth=0.5)
            # --- single compact legend: one row per log (z-anonymity, explicit z-anonymity, baseline) ---

        match name:
            case "Sepsis":
                y_position_legend = 0.735
                x_windows = 0.09
                x_ngrams = 0.43
                x_explicit = 0.73
                # Timewindows first
                fig.subplots_adjust(top=0.9)  # keep legend close to plots

                legend_handles = []
                legend_labels = []
                # add in exact order per log
                for i, window in enumerate(PRETTY_TIME_WINDOWS):
                    window_l = Line2D([0], [0], color=SEPSIS_COLORS[i],
                                      linestyle='-', linewidth=2, alpha=1.0)
                    legend_handles.append(window_l)
                    legend_labels.extend([
                        f"$\Delta$t: {window}",
                    ])
                legend_handles.append(Line2D([0], [0], color='gray',
                                             linestyle='-', linewidth=2, alpha=1.0))
                legend_labels.append("baseline")
                fig.legend(
                    legend_handles,
                    legend_labels,
                    loc='upper left',
                    bbox_to_anchor=(x_windows, y_position_legend),
                    ncol=3,
                    title="Time Windows",
                    title_fontsize=14,
                    fontsize=12,
                    frameon=False,
                    handlelength=1.5,
                    handletextpad=0.5,
                    labelspacing=0.3,
                    columnspacing=0.8,
                    fancybox=False,
                )
                legend_handles = []
                legend_labels = []
                # add in exact order per log
                for i, ngram_size in enumerate(NGRAMS):
                    window_l = Line2D([0], [0], color=SEPSIS_COLORS[i],
                                      linestyle='-', linewidth=2, alpha=1.0)
                    legend_handles.append(window_l)
                    legend_labels.extend([
                        f"size: {ngram_size}",
                    ])
                legend_handles.append(Line2D([0], [0], color='gray',
                                             linestyle='-', linewidth=2, alpha=0.3))
                legend_labels.append("baseline")
                fig.legend(
                    legend_handles,
                    legend_labels,
                    loc='upper left',
                    bbox_to_anchor=(x_ngrams, y_position_legend),
                    ncol=2,
                    title="Ngrams",
                    title_fontsize=14,
                    fontsize=12,
                    frameon=False,
                    handlelength=1.5,
                    handletextpad=0.5,
                    labelspacing=0.3,
                    columnspacing=0.8,
                    fancybox=False,
                    edgecolor='black',
                    borderpad=0.3,
                )
                legend_handles = []
                legend_labels = []
                # add in exact order per log

                legend_handles.extend([Line2D([0], [0], color=SEPSIS_COLORS[0],
                                              linestyle='-', linewidth=2, alpha=1.0),
                                       Line2D([0], [0], color=SEPSIS_COLORS[1],
                                              linestyle='-', linewidth=2, alpha=1.0)], )
                legend_labels.extend([
                    "Z-Anon", "Explicit"
                ])
                legend_handles.append(Line2D([0], [0], color='gray',
                                             linestyle='-', linewidth=2, alpha=0.3))
                legend_labels.append("baseline")
                fig.legend(
                    legend_handles,
                    legend_labels,
                    loc='upper left',
                    bbox_to_anchor=(x_explicit, y_position_legend),
                    ncol=2,
                    title="Explicit",
                    title_fontsize=14,
                    fontsize=12,
                    frameon=False,
                    handlelength=1.5,
                    handletextpad=0.5,
                    labelspacing=0.3,
                    columnspacing=0.8,
                    fancybox=False,
                    edgecolor='black',
                    borderpad=0.3,
                )

                legend_handles = []
                legend_labels = []
                # add in exact order per log

                legend_handles.extend([Line2D([0], [0], color='black',
                                              linestyle='-', linewidth=2, alpha=1.0),
                                       Line2D([0], [0], color='black',
                                              linestyle='--', linewidth=2, alpha=1.0)])
                legend_labels.extend([
                    "traces", "events"
                ])
                for x_pos in [0.281, 0.59, 0.90]:
                    fig.legend(
                        legend_handles,
                        legend_labels,
                        loc='upper left',
                        bbox_to_anchor=(x_pos, 0.677),
                        ncol=1,
                        fontsize=9,
                        frameon=False,
                        handlelength=2.0,
                        handletextpad=0.5,
                        labelspacing=0.3,
                        columnspacing=0.8,
                        fancybox=False,
                    )

                plt.tight_layout(rect=[0, 0, 1, 0.70])
            case "LogsOverview":
                fig.subplots_adjust(top=0.92)  # keep legend close to plots

                legend_handles = []
                legend_labels = []
                for log in log_names:
                    color = log_color[log]
                    # add in exact order per log
                    handle_z = Line2D([0], [0], color=color,
                                      linestyle='-', linewidth=2, alpha=1.0)
                    # handle_explicit_z = Line2D(
                    #    [0], [0], color=color, linestyle='--', linewidth=2, alpha=1.0)
                    # handle_baseline = Line2D(
                    #    [0], [0], color=color, linestyle='-', linewidth=2, alpha=0.3)
                    legend_handles.extend(
                        # handle_explicit_z, ])  # handle_baseline])
                        [handle_z])
                    legend_labels.extend([
                        f"{log}: z-anonymity",
                        # f"{log}: explicit z-anonymity",
                        # f"{log}: baseline",
                    ])

                fig.legend(
                    legend_handles,
                    legend_labels,
                    loc='upper center',
                    bbox_to_anchor=(0.5, 0.73),
                    ncol=4,
                    title_fontsize=14,
                    fontsize=12,
                    frameon=False,
                    handlelength=2.5,
                    handletextpad=0.5,
                    labelspacing=0.3,
                    columnspacing=0.8,
                    fancybox=False,
                    edgecolor='black',
                    borderpad=0.3,
                    title="Event Logs"
                )

                legend_handles = []
                legend_labels = []
                # add in exact order per log

                legend_handles.extend([Line2D([0], [0], color='black',
                                              linestyle='-', linewidth=2, alpha=1.0),
                                       Line2D([0], [0], color='black',
                                              linestyle='--', linewidth=2, alpha=1.0)])
                legend_labels.extend([
                    "traces", "events"
                ])

                fig.legend(
                    legend_handles,
                    legend_labels,
                    loc='upper left',
                    bbox_to_anchor=(0.27, 0.5380),
                    ncol=1,
                    fontsize=9,
                    frameon=False,
                    handlelength=2.0,
                    handletextpad=0.5,
                    labelspacing=0.3,
                    columnspacing=0.8,
                    fancybox=False,
                )

                # plt.tight_layout(rect=[0, 0, 1, 0.90])
                plt.tight_layout(rect=[0, 0, 1, 0.61])
            case _:
                fig.subplots_adjust(top=0.92)  # keep legend close to plots

                legend_handles = []
                legend_labels = []
                for log in log_names:
                    color = log_color[log]
                    # add in exact order per log
                    handle_z = Line2D([0], [0], color=color,
                                      linestyle='-', linewidth=2, alpha=1.0)
                    # handle_explicit_z = Line2D(
                    #    [0], [0], color=color, linestyle='--', linewidth=2, alpha=1.0)
                    # handle_baseline = Line2D(
                    #    [0], [0], color=color, linestyle='-', linewidth=2, alpha=0.3)
                    legend_handles.extend(
                        # handle_explicit_z, ])  # handle_baseline])
                        [handle_z])
                    legend_labels.extend([
                        f"{log}: z-anonymity",
                        # f"{log}: explicit z-anonymity",
                        # f"{log}: baseline",
                    ])

                fig.legend(
                    legend_handles,
                    legend_labels,
                    loc='upper center',
                    bbox_to_anchor=(0.5, 0.73),
                    ncol=4,
                    title_fontsize=14,
                    fontsize=12,
                    frameon=False,
                    handlelength=2.5,
                    handletextpad=0.5,
                    labelspacing=0.3,
                    columnspacing=0.8,
                    fancybox=False,
                    edgecolor='black',
                    borderpad=0.3,
                    title="Event Logs"
                )

                # plt.tight_layout(rect=[0, 0, 1, 0.90])
                plt.tight_layout(rect=[0, 0, 1, 0.70])

    base_name = f"{name}"
    pdf_path = get_figure_output_path(base_name, f"{base_name}.pdf")
    fig.savefig(pdf_path, dpi=300, bbox_inches='tight',
                pad_inches=0.2, format='pdf')
    print(f"[INFO] Saved comparison PDF to: {pdf_path}")
    if save_png:
        png_path = get_figure_output_path(base_name, f"{base_name}.png")
        fig.savefig(png_path, dpi=300, bbox_inches='tight',
                    pad_inches=0.2, format='png')
        print(f"[INFO] Saved comparison PNG to: {png_path}")
    return fig


def visualize_multiple_logs(log_names, result_dir=None, save_png=False):
    all_dfs = []
    for log_name in log_names:
        if result_dir:
            json_dir = pathlib.Path(result_dir) / log_name
        else:
            json_dir = OUTPUT_DIR / log_name
        print(f"[DEBUG] Looking for result JSONs in: {json_dir}")
        json_paths = sorted([str(p) for p in json_dir.glob("results*.json")])
        if not json_paths:
            existing = list(json_dir.iterdir()) if json_dir.exists() else []
            if existing:
                print(
                    f"[DEBUG] Files present in {json_dir}: {[p.name for p in existing][:30]}")
            else:
                print(f"[DEBUG] Directory missing or empty: {json_dir}")
                raise FileNotFoundError(
                    f"No result JSONs found for log '{log_name}' at {json_dir}")
        df_log = load_and_flatten_results(json_paths, log_name)
        all_dfs.append(df_log)

    combined = pd.concat(all_dfs, ignore_index=True)

    return combined


# Timewindows
fitnessSepsis = [[
    line('z-anonymity', False, 1, 14400, 'fitness',
         'Sepsis', None, None, None, None),
    line('z-anonymity', False, 1, 86400, 'fitness',
         'Sepsis', None, None, None, None),
    line('z-anonymity', False, 1, 172800, 'fitness',
         'Sepsis', None, None, None, None),
    line('z-anonymity', False, 1, 259200, 'fitness',
         'Sepsis', None, None, None, None),
    line('z-anonymity', False, 1, 14400, 'fitness',
         'env_permit', None, None, None, None),
    line('z-anonymity', False, 1, 86400, 'fitness',
         'env_permit', None, None, None, None),
    line('z-anonymity', False, 1, 172800, 'fitness',
         'env_permit', None, None, None, None),
    line('z-anonymity', False, 1, 259200, 'fitness',
         'env_permit', None, None, None, None)
],
    [
    line('z-anonymity', False, 1, 259200, 'fitness',
         'Sepsis', None, None, None, None),
    line('z-anonymity', False, 2, 259200, 'fitness',
         'Sepsis', None, None, None, None),
    line('z-anonymity', False, 3, 259200, 'fitness',
         'Sepsis', None, None, None, None),
    line('z-anonymity', False, 1, 259200, 'fitness',
         'env_permit', None, None, None, None),
    line('z-anonymity', False, 2, 259200, 'fitness',
         'env_permit', None, None, None, None),
    line('z-anonymity', False, 3, 259200, 'fitness',
         'env_permit', None, None, None, None)
],
    [
    line('z-anonymity', False, 1, 259200, 'fitness',
         'Sepsis', None, None, None, None),
    line('z-anonymity', True, 1, 259200, 'fitness',
         'Sepsis', None, None, None, None),
]]


# Timewindows
def visualize_sepsis(df):
    sepsis_colors = sns.color_palette("colorblind", n_colors=4)
    removal = []
    timewindowFig = []
    for i, window in enumerate(TIME_WINDOWS):
        timewindowFig.append(line('z-anonymity', False, 1, window,
                                  'trace_removal_rate', 'Sepsis', '-', 1.0, None, color=sepsis_colors[i]))
        timewindowFig.append(line('z-anonymity', False, 1, window,
                                  'event_removal_rate', 'Sepsis', '--', 1.0, None, color=sepsis_colors[i]))
    timewindowFig.append(line('baseline', False, 1, window,
                              'event_removal_rate', 'Sepsis', '--', 1.0, None, color='gray'))
    timewindowFig.append(line('baseline', False, 1, window,
                              'trace_removal_rate', 'Sepsis', '-', 1.0, None, color='gray'))
    ngramsFig = []
    for i, ngram in enumerate(NGRAMS):
        ngramsFig.append(line('z-anonymity', False, ngram, window,
                              'trace_removal_rate', 'Sepsis', '-', 1.0, None, color=sepsis_colors[i]))
        ngramsFig.append(line('z-anonymity', False, ngram, window,
                              'event_removal_rate', 'Sepsis', '--', 1.0, None, color=sepsis_colors[i]))
        ngramsFig.append(line('baseline', False, ngram, window,
                              'event_removal_rate', 'Sepsis', '--', 0.3, None, color=sepsis_colors[i]))
        ngramsFig.append(line('baseline', False, ngram, window,
                              'trace_removal_rate', 'Sepsis', '-', 0.3, None, color=sepsis_colors[i]))

    explicitFig = []
    for i, explicit in enumerate(EXPLICIT):
        explicitFig.append(line('z-anonymity', explicit, 1, window,
                                'trace_removal_rate', 'Sepsis', '-', 1.0, None, color=sepsis_colors[i]))
        explicitFig.append(line('z-anonymity', explicit, 1, window,
                                'event_removal_rate', 'Sepsis', '--', 1.0, None, color=sepsis_colors[i]))
    explicitFig.append(line('baseline', False, 1, window,
                            'event_removal_rate', 'Sepsis', '--', 1.0, None, color='gray'))
    explicitFig.append(line('baseline', False, 1, window,
                            'trace_removal_rate', 'Sepsis', '-', 1.0, None, color='gray'))
    removalSepsis = [timewindowFig, ngramsFig, explicitFig]

    timewindowFig = []
    for i, window in enumerate(TIME_WINDOWS):
        timewindowFig.append(line('z-anonymity', False, 1, window,
                                  'fitness', 'Sepsis', '-', 1.0, None, color=sepsis_colors[i]))
    timewindowFig.append(line('baseline', False, 1, window,
                              'fitness', 'Sepsis', '-', 1.0, None, color='gray'))
    ngramsFig = []
    for i, ngram in enumerate(NGRAMS):
        ngramsFig.append(line('z-anonymity', False, ngram, window,
                              'fitness', 'Sepsis', '-', 1.0, None, color=sepsis_colors[i]))
        ngramsFig.append(line('baseline', False, ngram, window,
                              'fitness', 'Sepsis', '-', 0.3, None, color=sepsis_colors[i]))

    explicitFig = []
    for i, explicit in enumerate(EXPLICIT):
        explicitFig.append(line('z-anonymity', explicit, 1, window,
                                'fitness', 'Sepsis', '-', 1.0, None, color=sepsis_colors[i]))
    explicitFig.append(line('baseline', False, 1, window,
                            'fitness', 'Sepsis', '-', 1.0, None, color='gray'))
    fitnessSepsis = [timewindowFig, ngramsFig, explicitFig]

    timewindowFig = []
    for i, window in enumerate(TIME_WINDOWS):
        timewindowFig.append(line('z-anonymity', False, 1, window,
                                  'ratio_of_remaining_directly_follows', 'Sepsis', '-', 1.0, None, color=sepsis_colors[i]))
    timewindowFig.append(line('baseline', False, 1, window,
                              'ratio_of_remaining_directly_follows', 'Sepsis', '-', 1.0, None, color='gray'))
    ngramsFig = []
    for i, ngram in enumerate(NGRAMS):
        ngramsFig.append(line('z-anonymity', False, ngram, window,
                              'ratio_of_remaining_directly_follows', 'Sepsis', '-', 1.0, None, color=sepsis_colors[i]))
        ngramsFig.append(line('baseline', False, ngram, window,
                              'ratio_of_remaining_directly_follows', 'Sepsis', '-', 0.3, None, color=sepsis_colors[i]))

    explicitFig = []
    for i, explicit in enumerate(EXPLICIT):
        explicitFig.append(line('z-anonymity', explicit, 1, window,
                                'ratio_of_remaining_directly_follows', 'Sepsis', '-', 1.0, None, color=sepsis_colors[i]))
    explicitFig.append(line('baseline', False, 1, window,
                            'ratio_of_remaining_directly_follows', 'Sepsis', '-', 1.0, None, color='gray'))
    dfrSepsis = [timewindowFig, ngramsFig, explicitFig]

    timewindowFig = []
    for i, window in enumerate(TIME_WINDOWS):
        timewindowFig.append(line('z-anonymity', False, 1, window,
                                  'precision', 'Sepsis', '-', 1.0, None, color=sepsis_colors[i]))
    timewindowFig.append(line('baseline', False, 1, window,
                              'precision', 'Sepsis', '-', 1.0, None, color='gray'))
    ngramsFig = []
    for i, ngram in enumerate(NGRAMS):
        ngramsFig.append(line('z-anonymity', False, ngram, window,
                              'precision', 'Sepsis', '-', 1.0, None, color=sepsis_colors[i]))
        ngramsFig.append(line('baseline', False, ngram, window,
                              'precision', 'Sepsis', '-', 0.3, None, color=sepsis_colors[i]))

    explicitFig = []
    for i, explicit in enumerate(EXPLICIT):
        explicitFig.append(line('z-anonymity', explicit, 1, window,
                                'precision', 'Sepsis', '-', 1.0, None, color=sepsis_colors[i]))
    explicitFig.append(line('baseline', False, 1, window,
                            'precision', 'Sepsis', '-', 1.0, None, color='gray'))
    precisionSepsis = [timewindowFig, ngramsFig, explicitFig]

    timewindowFig = []
    for i, window in enumerate(TIME_WINDOWS):
        timewindowFig.append(line('z-anonymity', False, 1, window,
                                  'f1', 'Sepsis', '-', 1.0, None, color=sepsis_colors[i]))
    timewindowFig.append(line('baseline', False, 1, window,
                              'f1', 'Sepsis', '-', 1.0, None, color='gray'))
    ngramsFig = []
    for i, ngram in enumerate(NGRAMS):
        ngramsFig.append(line('z-anonymity', False, ngram, window,
                              'f1', 'Sepsis', '-', 1.0, None, color=sepsis_colors[i]))
        ngramsFig.append(line('baseline', False, ngram, window,
                              'f1', 'Sepsis', '-', 0.3, None, color=sepsis_colors[i]))

    explicitFig = []
    for i, explicit in enumerate(EXPLICIT):
        explicitFig.append(line('z-anonymity', explicit, 1, window,
                                'f1', 'Sepsis', '-', 1.0, None, color=sepsis_colors[i]))
    explicitFig.append(line('baseline', False, 1, window,
                            'f1', 'Sepsis', '-', 1.0, None, color='gray'))
    f1Sepsis = [timewindowFig, ngramsFig, explicitFig]

    timewindowFig = []
    for i, window in enumerate(TIME_WINDOWS):
        timewindowFig.append(line('z-anonymity', False, 1, window,
                                  'reidentification_protection', 'Sepsis', '-', 1.0, None, color=sepsis_colors[i]))
    timewindowFig.append(line('baseline', False, 1, window,
                              'reidentification_protection', 'Sepsis', '-', 1.0, None, color='gray'))
    ngramsFig = []
    for i, ngram in enumerate(NGRAMS):
        ngramsFig.append(line('z-anonymity', False, ngram, window,
                              'reidentification_protection', 'Sepsis', '-', 1.0, None, color=sepsis_colors[i]))
        ngramsFig.append(line('baseline', False, ngram, window,
                              'reidentification_protection', 'Sepsis', '-', 0.3, None, color=sepsis_colors[i]))

    explicitFig = []
    for i, explicit in enumerate(EXPLICIT):
        explicitFig.append(line('z-anonymity', explicit, 1, window,
                                'reidentification_protection', 'Sepsis', '-', 1.0, None, color=sepsis_colors[i]))
    explicitFig.append(line('baseline', False, 1, window,
                            'reidentification_protection', 'Sepsis', '-', 1.0, None, color='gray'))
    protectionSepsis = [timewindowFig, ngramsFig, explicitFig]

    timewindowFig = []
    for i, window in enumerate(TIME_WINDOWS):
        timewindowFig.append(line('z-anonymity', False, 1, window,
                                  'reidentification_protection', 'Sepsis', '-', 1.0, None, color=sepsis_colors[i]))
        timewindowFig.append(line('z-anonymity', False, 1, window,
                                  'f1', 'Sepsis', '--', 1.0, None, color=sepsis_colors[i]))
    # timewindowFig.append(line('baseline', False, 1, window,
    #                          'reidentification_protection', 'Sepsis', '-', 1.0, None, color='gray'))
    # timewindowFig.append(line('baseline', False, 1, window,
    #                          'f1', 'Sepsis', '--', 1.0, None, color='gray'))
    ngramsFig = []
    for i, ngram in enumerate(NGRAMS):
        ngramsFig.append(line('z-anonymity', False, ngram, window,
                              'reidentification_protection', 'Sepsis', '-', 1.0, None, color=sepsis_colors[i]))
        ngramsFig.append(line('z-anonymity', False, ngram, window,
                              'f1', 'Sepsis', '--', 1.0, None, color=sepsis_colors[i]))

    explicitFig = []
    for i, explicit in enumerate(EXPLICIT):
        explicitFig.append(line('z-anonymity', explicit, 1, window,
                                'reidentification_protection', 'Sepsis', '-', 1.0, None, color=sepsis_colors[i]))
        explicitFig.append(line('z-anonymity', explicit, 1, window,
                                'f1', 'Sepsis', '--', 1.0, None, color=sepsis_colors[i]))
    # explicitFig.append(line('baseline', False, 1, window,
    #                        'reidentification_protection', 'Sepsis', '-', 1.0, None, color='gray'))
    # explicitFig.append(line('baseline', False, 1, window,
    #                        'f1', 'Sepsis', '--', 1.0, None, color='gray'))
    f1AndProtSepsis = [timewindowFig, ngramsFig, explicitFig]
    plot_figures_and_save(
        df, "Sepsis", [removalSepsis, fitnessSepsis, dfrSepsis, precisionSepsis, f1Sepsis, protectionSepsis], ["Time Windows", "Ngrams", "Explizit Z"], ["Events and Traces retained", "Fitness", "Remaining Directly Follows Relations", "Precision", "F1", "Re-Identification Protection"], save_png=False)


def visualize_logs_ngrams(df):
    ngramsFig = []
    plot = []
    row_headers = []
    log_names = list(dict.fromkeys(df['log_name'].tolist()))
    ngram_sizes = sorted(df['ngram_size'].dropna().unique())
    if not ngram_sizes:
        raise ValueError(
            f"No ngram_size values found in the dataframe")
    n_metrics = len(metrics)
    n_cols = len(ngram_sizes)

    fig, axes = plt.subplots(
        n_metrics,
        n_cols,
        figsize=(4 * n_cols, 3 * n_metrics),
        sharey='row',
    )
    if n_metrics == 1:
        axes = np.expand_dims(axes, 0)
    if n_cols == 1:
        axes = np.expand_dims(axes, 1)

    # color per log
    palette = sns.color_palette(n_colors=len(log_names))
    log_color = {log: palette[i] for i, log in enumerate(log_names)}

    for i, metric in enumerate(metrics):
        row = []
        for j, ngram in enumerate(ngram_sizes):
            ax = axes[i][j]
            ngramsFig = []
            for log in log_names:
                match metric:
                    case 'removal':
                        ngramsFig.append(line('z-anonymity', False, ngram, DEFAULT_WINDOW,
                                              'trace_removal_rate', log, '-', 1.0, None, color=log_color[log]))
                        ngramsFig.append(line('z-anonymity', False, ngram, DEFAULT_WINDOW,
                                              'event_removal_rate', log, '--', 1.0, None, color=log_color[log]))
                    case 'PUTradeoff':
                        ngramsFig.append(line('z-anonymity', False, ngram, DEFAULT_WINDOW,
                                              'reidentification_protection', log, '-', 1.0, None, color=log_color[log]))
                        ngramsFig.append(line('z-anonymity', False, ngram, DEFAULT_WINDOW,
                                              'f1', log, '--', 1.0, None, color=log_color[log]))
                    case _:
                        ngramsFig.append(line('z-anonymity', False, ngram, DEFAULT_WINDOW,
                                              metric, log, '-', 1.0, None, color=log_color[log]))
            row.append(ngramsFig)
        plot.append(row)
        row_headers.append(display_names.get(metric, metric))
    column_header = list(
        map(lambda ngram: f"ngram_size={ngram}", ngram_sizes))

    plot_figures_and_save(
        df, "AllLogsNgram", plot, column_header, row_headers, save_png=False)


def visualize_logs_overview(df):
    plot = []
    row_headers = []
    column_headers = []
    log_names = list(dict.fromkeys(df['log_name'].tolist()))
    overview_metrics = ['removal', 'fitness', 'precision']
    n_rows = 1
    n_cols = len(overview_metrics)

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(4 * n_cols, 3 * n_rows),
    )
    axes = np.expand_dims(axes, 0)

    # color per log
    palette = sns.color_palette(n_colors=len(log_names))
    log_color = {log: palette[i] for i, log in enumerate(log_names)}

    row = []
    for j, metric in enumerate(overview_metrics):
        ax = axes[0][j]
        figure = []
        for log in log_names:
            match metric:
                case 'removal':
                    figure.append(line('z-anonymity', False, DEFAULT_NGRAM, DEFAULT_WINDOW,
                                       'trace_removal_rate', log, '-', 1.0, None, color=log_color[log]))
                    figure.append(line('z-anonymity', False, DEFAULT_NGRAM, DEFAULT_WINDOW,
                                       'event_removal_rate', log, '--', 1.0, None, color=log_color[log]))
                case _:
                    figure.append(line('z-anonymity', False, DEFAULT_NGRAM, DEFAULT_WINDOW,
                                       metric, log, '-', 1.0, None, color=log_color[log]))
        row.append(figure)
        column_headers.append(display_names.get(metric))
    plot.append(row)
    print(column_headers)

    plot_figures_and_save(
        df, "LogsOverview", plot, column_headers, row_headers, save_png=False)


def visualize_logs_timewindows(df):
    plot = []
    row_headers = []
    log_names = list(dict.fromkeys(df['log_name'].tolist()))
    timewindows = sorted(df['time_window'].dropna().unique())
    if not timewindows:
        raise ValueError(
            f"No time_window values found in the dataframe")
    n_metrics = len(metrics)
    n_cols = len(timewindows)

    fig, axes = plt.subplots(
        n_metrics,
        n_cols,
        figsize=(4 * n_cols, 3 * n_metrics),
        sharey='row',
    )
    if n_metrics == 1:
        axes = np.expand_dims(axes, 0)
    if n_cols == 1:
        axes = np.expand_dims(axes, 1)

    # color per log
    palette = sns.color_palette(n_colors=len(log_names))
    log_color = {log: palette[i] for i, log in enumerate(log_names)}

    for i, metric in enumerate(metrics):
        row = []
        for j, window in enumerate(timewindows):
            ax = axes[i][j]
            windowFig = []
            for log in log_names:
                match metric:
                    case 'removal':
                        windowFig.append(line('z-anonymity', False, DEFAULT_NGRAM, window,
                                              'trace_removal_rate', log, '-', 1.0, None, color=log_color[log]))
                        windowFig.append(line('z-anonymity', False, DEFAULT_NGRAM, window,
                                              'event_removal_rate', log, '--', 1.0, None, color=log_color[log]))
                    case 'PUTradeoff':
                        windowFig.append(line('z-anonymity', False, DEFAULT_NGRAM, window,
                                              'reidentification_protection', log, '-', 1.0, None, color=log_color[log]))
                        windowFig.append(line('z-anonymity', False, DEFAULT_NGRAM, window,
                                              'f1', log, '--', 1.0, None, color=log_color[log]))
                    case _:
                        windowFig.append(line('z-anonymity', False, DEFAULT_NGRAM, window,
                                              metric, log, '-', 1.0, None, color=log_color[log]))
            row.append(windowFig)
        plot.append(row)
        row_headers.append(display_names.get(metric, metric))
    column_header = list(
        map(lambda window: f"Delta t={window}", timewindows))

    plot_figures_and_save(
        df, "AllLogsTimeWIndow", plot, column_header, row_headers, save_png=False)


def visualize_logs_ngram_and_window(df):
    plot = []
    row_headers = []
    log_names = list(dict.fromkeys(df['log_name'].tolist()))
    timewindows = sorted(df['time_window'].dropna().unique())
    if not timewindows:
        raise ValueError(
            f"No time_window values found in the dataframe")
    ngram_sizes = sorted(df['ngram_size'].dropna().unique())
    if not ngram_sizes:
        raise ValueError(
            f"No ngram_size values found in the dataframe")

    n_rows = len(timewindows)
    n_cols = len(ngram_sizes)

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(4 * n_cols, 3 * n_rows),
        sharey='row',
    )
    if n_rows == 1:
        axes = np.expand_dims(axes, 0)
    if n_cols == 1:
        axes = np.expand_dims(axes, 1)

    # color per log
    palette = sns.color_palette(n_colors=len(log_names))
    log_color = {log: palette[i] for i, log in enumerate(log_names)}

    for i, window in enumerate(timewindows):
        row = []
        for j, ngram in enumerate(ngram_sizes):
            ax = axes[i][j]
            windowFig = []
            for log in log_names:
                windowFig.append(line('z-anonymity', False, ngram, window,
                                      'reidentification_protection', log, '-', 1.0, None, color=log_color[log]))
                windowFig.append(line('z-anonymity', False, ngram, window,
                                      'fitness', log, '--', 1.0, None, color=log_color[log]))
            row.append(windowFig)
        plot.append(row)
        row_headers.append(f"{window}")
    column_header = list(
        map(lambda ngram: f"ngram_size={ngram}", ngram_sizes))

    plot_figures_and_save(
        df, "AllLogsNgramTimeWIndow", plot, column_header, row_headers, save_png=False)


def visualize_active_traces(log_names, result_dir):
    dfs = []
    for log_name in log_names:
        if result_dir:
            json_dir = pathlib.Path(result_dir) / log_name
        else:
            json_dir = OUTPUT_DIR / log_name

    for csv_path in OUTPUT_DIR.glob("*/active_traces.csv"):
        log_name = csv_path.parent.name

        df = pd.read_csv(csv_path)
        df["log"] = log_name

        dfs.append(df)

    all_df = pd.concat(dfs, ignore_index=True)
    return all_df


def visualize_source_events_and_cases(log_names, result_dir):
    dfs = []
    for log_name in log_names:
        if result_dir:
            json_dir = pathlib.Path(result_dir) / log_name
        else:
            json_dir = OUTPUT_DIR / log_name

    for csv_path in OUTPUT_DIR.glob("*/source_events_cases.csv"):
        log_name = csv_path.parent.name
        if log_name not in log_names:
            continue
        df = pd.read_csv(csv_path)
        df["log"] = log_name

        dfs.append(df)

    all_df = pd.concat(dfs, ignore_index=True)
    return all_df


def visualize_inter_event_time(log_names, result_dir):
    dfs = []
    for log_name in log_names:
        if result_dir:
            json_dir = pathlib.Path(result_dir) / log_name
        else:
            json_dir = OUTPUT_DIR / log_name

    for csv_path in OUTPUT_DIR.glob("*/inter_event_times.csv"):
        log_name = csv_path.parent.name
        if log_name not in log_names:
            continue
        df = pd.read_csv(csv_path, names=["time"])
        df["log"] = log_name

        dfs.append(df)

    all_df = pd.concat(dfs, ignore_index=True)
    return all_df


def visualize_attribute(log_names, result_dir, filename, names):
    dfs = []
    for log_name in log_names:
        if result_dir:
            json_dir = pathlib.Path(result_dir) / log_name
        else:
            json_dir = OUTPUT_DIR / log_name

    for csv_path in OUTPUT_DIR.glob("*/" + filename):
        log_name = csv_path.parent.name
        if log_name not in log_names:
            continue
        df = pd.read_csv(csv_path, names=names)
        df["log"] = log_name

        dfs.append(df)

    all_df = pd.concat(dfs, ignore_index=True)
    return all_df


def plot_active_traces(df):
    palette = sns.color_palette(n_colors=len(LOG_NAMES))
    log_color = {log: palette[i] for i, log in enumerate(LOG_NAMES)}
    plt.figure(figsize=(12, 4))

    sns.lineplot(
        data=df,
        x="time_days",
        y="active_traces",
        hue="log",
        palette=log_color,
        drawstyle="steps-post",
    )

    plt.xlabel("Days since first event")
    plt.ylabel("Number of active cases")
    plt.legend(title='Event Log')
    plt.grid(True)
    plt.tight_layout()
    base_name = "active_traces"
    pdf_path = get_figure_output_path(
        base_name, f"{base_name}.pdf")
    plt.savefig(pdf_path, dpi=300, bbox_inches='tight',
                pad_inches=0.2, format='pdf')


def plot_sources(df):
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(12, 4))
    palette = sns.color_palette(n_colors=len(LOG_NAMES))
    log_color = {log: palette[i] for i, log in enumerate(LOG_NAMES)}
    sns.scatterplot(
        data=df,
        x="events",
        y="cases",
        hue="log",      # color by event log
        s=80,
        style="log",
        alpha=0.8,
        palette=log_color,
    )

    plt.xlabel("Number of cases")
    plt.ylabel("Number of events")
    plt.title("Resource workload across event logs")
    plt.legend(title='Event Log')
    plt.tight_layout()
    base_name = "sources"
    pdf_path = get_figure_output_path(
        base_name, f"{base_name}_with_BPIC17.pdf")
    plt.savefig(pdf_path, dpi=300, bbox_inches='tight',
                pad_inches=0.2, format='pdf')


def plot_case_duration(df):
    sns.set_theme(
        style="whitegrid",
        rc={
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
        },
    )

    plt.figure(figsize=(6, 4))
    palette = sns.color_palette(n_colors=len(LOG_NAMES))
    log_color = {log: palette[i] for i, log in enumerate(LOG_NAMES)}

    g = sns.ecdfplot(
        data=df,
        x="time",
        hue="log",      # color by event log
        log_scale=[True, False],
        palette=log_color,
    )

    plt.xlabel("Case Duration")
    g.legend_.set_title("Event Log")
    plt.tight_layout()

    plt.xticks([60, 3600, 86400, 604800, 2592000, 7776000, 15552000],
               ["1m", "1h", "1d", "1w", "1m", "3m", "6m"])
    base_name = "case_duration"
    pdf_path = get_figure_output_path(
        base_name, f"{base_name}.pdf")
    plt.savefig(pdf_path, dpi=300, bbox_inches='tight',
                pad_inches=0.2, format='pdf')


def plot_ie(df):
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(6, 4))
    sns.set_theme(
        style="whitegrid",
        rc={
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
        },
    )

    palette = sns.color_palette(n_colors=len(LOG_NAMES))
    log_color = {log: palette[i] for i, log in enumerate(LOG_NAMES)}
    g = sns.ecdfplot(
        data=df,
        x="time",
        hue="log",      # color by event log
        log_scale=[True, False],
        palette=log_color,
    )

    plt.xlabel("Time till the next event in the case occurs")
    # plt.ylabel("Number of events")

    plt.tight_layout()
    g.legend_.set_title("Event Log")
    plt.xticks([0.001, 1, 60, 3600, 86400,  604800],
               ["1ms", "1s", "1m", "1h", "1d",  "1w"])
    base_name = "ied"
    pdf_path = get_figure_output_path(
        base_name, f"{base_name}.pdf")
    plt.savefig(pdf_path, dpi=300, bbox_inches='tight',
                pad_inches=0.2, format='pdf')


def get_pareto_optimum(df):
    """Keep configurations nondominated in measured protection and F1.

    Both objectives are maximized. Comparisons use unrounded measurements;
    equal objective pairs retain their distinct parameter configurations.
    """
    measured = df.dropna(subset=["f1", "reidentification_protection"])
    dominated = []
    for _, candidate in measured.iterrows():
        no_worse = (
            (measured["f1"] >= candidate["f1"])
            & (measured["reidentification_protection"]
               >= candidate["reidentification_protection"])
        )
        better = (
            (measured["f1"] > candidate["f1"])
            | (measured["reidentification_protection"]
               > candidate["reidentification_protection"])
        )
        dominated.append((no_worse & better).any())
    return measured.loc[~np.asarray(dominated, dtype=bool)].drop_duplicates().copy()


def visualize_tradeoff(
    df, minimal_f1=0.0, minimal_priv=0.0, minimal_time_window=None,
    minimal_ngram=0, minimal_z=0, minimal_fitness=None,
    output_dir=None, save_png=True, min_event_retention=DEFAULT_MIN_EVENT_RETENTION,
):
    """Export per-log measured privacy--utility fronts for plain z-anonymity.

    Gray points and pareto_candidates.csv include all measured configurations.
    The front requires z > 1 and positive F1 and protection. Additional
    minimum constraints are inclusive and apply only to the front.
    min_event_retention is the fraction of original events retained (0 to 1).
    Zero disables the filter. A positive minimum excludes unknown retention.
    Missing time-window metadata is allowed unless a window minimum is set.
    """
    if not 0 <= min_event_retention <= 1:
        raise ValueError("min_event_retention must be between 0 and 1.")
    present_logs = list(df["log_name"].dropna().unique())
    log_names = [name for name in LOG_NAMES if name in present_logs]
    log_names.extend(name for name in present_logs if name not in LOG_NAMES)
    if not log_names:
        log_names = list(LOG_NAMES)
    palette = sns.color_palette(n_colors=len(log_names))
    all_fronts = []
    all_candidates = []
    summaries = []
    columns = ["log_name", "z", "ngram_size", "time_window",
               "f1", "reidentification_protection"]
    minimums = {
        "f1": minimal_f1,
        "reidentification_protection": minimal_priv,
        "time_window": minimal_time_window,
        "ngram_size": minimal_ngram,
        "z": minimal_z,
        "fitness": minimal_fitness,
    }
    retention_label = ""
    retention_caption = ""
    if min_event_retention > 0:
        # Despite its name, event_log_stats stores remaining / original here.
        minimums["event_removal_rate"] = min_event_retention
        percent = f"{min_event_retention * 100:g}"
        retention_label = f", at least {percent}% of events retained"
        retention_caption = rf" Each configuration retains at least {percent}\% of the original events."
    sns.set_theme(
        style="whitegrid",
        rc={
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
        },
    )

    titles = {
        "env_permit": "Environmental Permit",
        "BPIC_2012_O": "BPIC 2012 O",
        "BPIC_2020": "BPIC 2020",
    }
    ncols = min(2, len(log_names))
    nrows = math.ceil(len(log_names) / ncols)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(5 * ncols, 3.6 * nrows + 1.1),
        sharex=True, sharey=True, squeeze=False,
    )
    ticks = np.linspace(0, 1, 6)
    for i, (ax, log_name, color) in enumerate(zip(axes.flat, log_names, palette)):
        selected = df.loc[
            df["anom_alg"].eq("z-anonymity")
            & df["explicit"].eq(False)
            & df["log_name"].eq(log_name)
        ]
        measured = selected.dropna(subset=["f1", "reidentification_protection"])
        candidates = measured[columns].drop_duplicates()
        eligible = measured.loc[
            measured["z"].gt(1)
            & measured["f1"].gt(0)
            & measured["reidentification_protection"].gt(0)
        ]
        for column, minimum in minimums.items():
            if minimum is not None:
                eligible = eligible.loc[eligible[column] >= minimum]
        eligible = eligible[columns].drop_duplicates()
        pareto_df = get_pareto_optimum(eligible)
        if candidates.empty:
            ax.text(0.5, 0.5, "No measured configurations",
                    ha="center", va="center", transform=ax.transAxes)
        else:
            ax.scatter(
                candidates["reidentification_protection"], candidates["f1"],
                color="gray", s=18, alpha=0.3, edgecolors="none", zorder=1,
            )
            ax.scatter(
                pareto_df["reidentification_protection"], pareto_df["f1"],
                color=color, marker="D", s=45, edgecolors="white",
                linewidths=0.6, zorder=2,
            )
        ax.set_title(f"({chr(97 + i)}) {titles.get(log_name, log_name)}", pad=8)
        ax.set_axisbelow(True)
        ax.grid(color="#E5E5E5", linewidth=0.5)
        sns.despine(ax=ax)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.tick_params(labelbottom=i + ncols >= len(log_names))
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        all_fronts.append(pareto_df)
        all_candidates.append(candidates)
        summaries.append({
            "log_name": log_name,
            "plain_configurations": len(selected),
            "missing_objectives": len(selected) - len(measured),
            "plotted_configurations": len(candidates),
            "eligible_configurations": len(eligible),
            "pareto_configurations": len(pareto_df),
            "pareto_points": len(pareto_df.drop_duplicates(
                subset=["f1", "reidentification_protection"])),
        })
    for ax in list(axes.flat)[len(log_names):]:
        ax.set_visible(False)

    # Reserve a fixed-height footer even when plotting just one row.
    height = fig.get_figheight()
    fig.tight_layout(rect=(0.35 / fig.get_figwidth(), 1.0 / height, 1, 1))
    fig.supylabel(r"F1 score", x=0.1 / fig.get_figwidth(),
                  y=0.5 + 0.5 / height, fontsize=13)
    fig.supxlabel(r"Re-identification protection",
                  y=0.77 / height, fontsize=13)
    circle = Line2D([], [], linestyle="none", marker="o", markersize=5,
                    color="gray", markeredgecolor="none", alpha=0.5)
    diamonds = tuple(
        Line2D([], [], linestyle="none", marker="D", markersize=6,
               color=color, markeredgecolor="white", markeredgewidth=0.6)
        for color in palette
    )
    fig.legend(
        [circle, diamonds], ["Evaluated configurations",
                             rf"Pareto front ($z > 1$, positive F1 and protection{retention_label})"],
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0.15)},
        loc="center", bbox_to_anchor=(0.5, 0.52 / height), frameon=False,
        ncol=2, fontsize=10, handlelength=len(palette), handletextpad=0.5,
    )
    if output_dir is None:
        output_dir = get_figure_output_path("pareto", "pareto.pdf").parent
    output_dir = pathlib.Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "pareto.pdf", bbox_inches="tight", pad_inches=0.2)
    if save_png:
        fig.savefig(output_dir / "pareto.png", dpi=300,
                    bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)

    pareto = pd.concat(all_fronts, ignore_index=True).sort_values(
        ["log_name", "reidentification_protection", "f1", "z",
         "ngram_size", "time_window"], kind="stable")
    for filename, rows in (
        ("pareto.csv", pareto),
        ("pareto_candidates.csv", pd.concat(all_candidates, ignore_index=True)),
    ):
        rows.assign(
            f1=rows["f1"].map("{:.3f}".format),
            reidentification_protection=rows["reidentification_protection"].map("{:.3f}".format),
        ).to_csv(output_dir / filename, index=False)
    pd.DataFrame(summaries).to_csv(output_dir / "pareto_summary.csv", index=False)

    table = pareto.copy()
    table["time_window"] = table["time_window"].astype(object).replace({
        86400.0: "1d",
        172800.0: "2d",
        259200.0: "3d",
        14400.0: "4h",
    })
    table = table.rename(columns={
        "log_name": "Log", "z": "z", "ngram_size": "n",
        "time_window": "Window", "f1": "F1",
        "reidentification_protection": "Protection",
    })
    latex_table = table.to_latex(
        index=False, float_format="%.3f", na_rep="--",
        caption=("Pareto-optimal plain z-anonymity configurations for $z > 1$ "
                 f"with positive protection and F1.{retention_caption} "
                 "Distinct configurations with equal objective values are retained."),
        label="tab:pareto", escape=True,
    )
    (output_dir / "pareto.tex").write_text(latex_table, encoding="utf-8")
    print(f"Saved Pareto figure, table, and candidate summary to {output_dir}")
    return pareto


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate evaluation figures from saved results.")
    parser.add_argument("--pareto-only", action="store_true",
                        help="Regenerate only the measured protection/F1 figure and table.")
    parser.add_argument("--min-event-retention", type=float, default=DEFAULT_MIN_EVENT_RETENTION,
                        metavar="FRACTION",
                        help="Minimum fraction of original events retained for the Pareto "
                             "front (0 to 1, default %(default)s). Use 0 to disable.")
    arguments = parser.parse_args()
    if not 0 <= arguments.min_event_retention <= 1:
        parser.error("--min-event-retention must be between 0 and 1")
    df = visualize_multiple_logs(LOG_NAMES, result_dir=RESULT_DIR)
    visualize_tradeoff(df, min_event_retention=arguments.min_event_retention)
    if arguments.pareto_only:
        sys.exit(0)
    active_traces_df = visualize_active_traces(
        LOG_NAMES, result_dir=RESULT_DIR)
    plot_active_traces(active_traces_df)
    sources_df = visualize_source_events_and_cases(
        LOG_NAMES, result_dir=RESULT_DIR)
    plot_sources(sources_df)
    ie_df = visualize_attribute(
        LOG_NAMES, RESULT_DIR, "inter_event_times.csv", ["time"])
    plot_ie(ie_df)
    case_duration_df = visualize_attribute(
        LOG_NAMES, RESULT_DIR, "case_duration.csv", ["time"])
    plot_case_duration(case_duration_df)
    # for time_window in TIME_WINDOWS:
    #    fig = plot_z_vs_baseline_and_save(
    #        df, aggregate_name="_".join(LOG_NAMES), save_png=SAVE_PNG, time_window=time_window)

    # plot_figure_and_save(
    #   df, "fitness", fitnessSepsis, save_png=False)
    # plot_figure_and_save(
    #    df, "RemovalSepsis", removalSepsis, save_png=False)
    # plot_figure_and_save(
    #   df, "FitnessSepsis", fitnessSepsis, save_png=False)
    visualize_sepsis(df)
    visualize_logs_ngrams(df)
    visualize_logs_timewindows(df)
    visualize_logs_overview(df)
    # visualize_logs_ngram_and_window(df)
    # plt.show()
