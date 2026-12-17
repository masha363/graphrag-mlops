import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from graphrag_mlops.theme import (
    TIFFANY, PINK, LAVENDER, WHITE, MUTED,
    GRID, METHOD_COLORS, METHOD_LABELS,
    apply_matplotlib_theme,
)

RESULTS = Path("reports/results")
OUTPUT = Path("reports/figures")
OUTPUT.mkdir(parents=True, exist_ok=True)

apply_matplotlib_theme()

summary = pd.read_csv(
    RESULTS / "final_test_summary.csv"
)

by_type = pd.read_csv(
    RESULTS / "final_test_by_type.csv"
)

top5 = summary[summary["k"] == 5].copy()

MAIN_METHODS = [
    "vector", "bm25", "graph",
    "hybrid_rag", "hybrid_graph",
    "optimized_graphrag",
]


def save(fig, name):
    fig.tight_layout(pad=2)
    fig.savefig(OUTPUT / f"{name}.png",
                bbox_inches="tight")
    fig.savefig(OUTPUT / f"{name}.svg",
                bbox_inches="tight")
    plt.close(fig)
    print("Saved:", name)


def quality_comparison():
    data = top5[
        top5["method"].isin(MAIN_METHODS)
    ].sort_values("recall")

    fig, ax = plt.subplots(figsize=(11, 6))

    bars = ax.barh(
        data["method"].map(METHOD_LABELS),
        data["recall"] * 100,
        color=data["method"].map(METHOD_COLORS),
        height=0.6,
    )

    ax.bar_label(
        bars, fmt="%.2f%%",
        padding=7, color=WHITE,
    )

    ax.set_xlim(0, 85)
    ax.set_xlabel("Recall@5, %")
    ax.set_title("Retrieval quality comparison", loc="left")
    ax.grid(axis="x")
    ax.set_axisbelow(True)

    save(fig, "01_quality_comparison")


def pareto_front(data, quality):
    ordered = data.sort_values(
        ["context_tokens", quality],
        ascending=[True, False],
    )

    best = -float("inf")
    frontier = []

    for _, row in ordered.iterrows():
        if row[quality] > best:
            frontier.append(row)
            best = row[quality]

    return pd.DataFrame(frontier)


def plot_pareto(quality, title, filename):
    data = summary.dropna(subset=[quality]).copy()
    frontier = pareto_front(data, quality)

    fig, ax = plt.subplots(figsize=(12, 7))

    for method, group in data.groupby("method"):
        ax.scatter(
            group["context_tokens"],
            group[quality] * 100,
            color=METHOD_COLORS[method],
            label=METHOD_LABELS[method],
            s=55,
            alpha=0.8,
        )

    ax.plot(
        frontier["context_tokens"],
        frontier[quality] * 100,
        color=TIFFANY,
        linestyle="--",
        linewidth=2,
        label="Pareto frontier",
    )

    ax.scatter(
        frontier["context_tokens"],
        frontier[quality] * 100,
        facecolors="none",
        edgecolors=WHITE,
        s=130,
        linewidths=1.2,
    )

    selected = top5[
        top5["method"] == "optimized_graphrag"
    ].iloc[0]

    ax.annotate(
        "Optimized GraphRAG @5",
        (selected["context_tokens"],
         selected[quality] * 100),
        xytext=(35, -30),
        textcoords="offset points",
        color=TIFFANY,
        arrowprops={"arrowstyle": "->",
                    "color": TIFFANY},
    )

    ax.set_title(title, loc="left")
    ax.set_xlabel("Average context tokens")
    ax.set_ylabel(f"{quality.replace('_', ' ').title()}, %")
    ax.grid(True)
    ax.legend(fontsize=8, ncol=2)

    save(fig, filename)


def recall_by_type():
    data = by_type[
        (by_type["k"] == 5)
        & (by_type["method"].isin(MAIN_METHODS))
        & (by_type["question_type"] != "null_query")
    ]

    types = [
        "inference_query",
        "comparison_query",
        "temporal_query",
    ]

    x = np.arange(len(types))
    width = 0.12

    fig, ax = plt.subplots(figsize=(12, 6))

    for i, method in enumerate(MAIN_METHODS):
        values = (
            data[data["method"] == method]
            .set_index("question_type")
            .reindex(types)["recall"] * 100
        )

        ax.bar(
            x + (i - 2.5) * width,
            values,
            width,
            label=METHOD_LABELS[method],
            color=METHOD_COLORS[method],
        )

    ax.set_xticks(x, ["Inference", "Comparison", "Temporal"])
    ax.set_ylabel("Recall@5, %")
    ax.set_title("Quality by question type", loc="left")
    ax.legend(fontsize=9, ncol=3)
    ax.grid(axis="y")
    ax.set_axisbelow(True)

    save(fig, "04_question_types")


def compression_tradeoff():
    methods = [
        "hybrid_graph_c64",
        "hybrid_graph_c96",
        "hybrid_graph_c128",
        "hybrid_graph_c192",
        "hybrid_graph",
    ]

    data = (
        top5.set_index("method")
        .loc[methods]
    )

    x = np.arange(len(methods))

    fig, ax = plt.subplots(figsize=(11, 6))

    bars = ax.bar(
        x, data["context_tokens"],
        color=[METHOD_COLORS[m] for m in methods],
        alpha=0.85,
        width=0.55,
    )

    ax.bar_label(bars, fmt="%.0f", padding=4)
    ax.set_xticks(x, ["64", "96", "128", "192", "Full"])
    ax.set_xlabel("Compression budget per chunk")
    ax.set_ylabel("Average context tokens")

    second = ax.twinx()

    second.plot(
        x, data["fact_coverage"] * 100,
        color=WHITE,
        marker="o",
        linewidth=2.5,
        label="Fact coverage",
    )

    second.set_ylabel("Fact coverage, %")
    second.set_ylim(0, 50)
    second.legend(loc="upper left")

    ax.set_title(
        "Compression: cost vs evidence preservation",
        loc="left",
    )

    save(fig, "05_compression_tradeoff")


def null_confusion():
    stats = json.loads(
        (RESULTS / "final_null_metrics.json").read_text()
    )

    matrix = [
        [stats["tn"], stats["fp"]],
        [stats["fn"], stats["tp"]],
    ]

    fig, ax = plt.subplots(figsize=(7, 6))

    for i in range(2):
        for j in range(2):
            ax.add_patch(
                plt.Rectangle(
                    (j, i), 1, 1,
                    color=TIFFANY if i == j else PINK,
                    ec=GRID,
                    linewidth=3,
                )
            )

            ax.text(
                j + 0.5, i + 0.5,
                str(matrix[i][j]),
                ha="center", va="center",
                color="#101316",
                fontsize=30,
                fontweight="bold",
            )

    ax.set_xlim(0, 2)
    ax.set_ylim(2, 0)
    ax.set_aspect("equal")
    ax.set_xticks([0.5, 1.5], ["Answerable", "Null"])
    ax.set_yticks([0.5, 1.5], ["Answerable", "Null"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

    ax.set_title(
        f"Null detection | F1 = {stats['f1']:.3f}",
        loc="left",
    )

    save(fig, "06_null_confusion")


def api_usage():
    data = pd.DataFrame(json.loads(
        (RESULTS / "demo_results.json").read_text()
    ))

    pivot = data.pivot(
        index="question_type",
        columns="method",
        values="total_tokens",
    ).reindex([
        "inference_query",
        "comparison_query",
        "temporal_query",
        "null_query",
    ])

    x = np.arange(len(pivot))

    fig, ax = plt.subplots(figsize=(11, 6))

    for method, offset, color in [
        ("vector", -0.18, PINK),
        ("optimized_graphrag", 0.18, TIFFANY),
    ]:
        bars = ax.bar(
            x + offset, pivot[method],
            width=0.34,
            color=color,
            label=METHOD_LABELS[method],
        )
        ax.bar_label(bars, fmt="%.0f", padding=4)

    ax.set_xticks(
        x, ["Inference", "Comparison", "Temporal", "Null"]
    )
    ax.set_ylabel("Actual API tokens")
    ax.set_title("Live demo: LLM token usage", loc="left")
    ax.legend()
    ax.grid(axis="y")
    ax.set_axisbelow(True)

    save(fig, "07_api_token_usage")


if __name__ == "__main__":
    quality_comparison()

    plot_pareto(
        "recall",
        "Pareto frontier: retrieval quality vs cost",
        "02_pareto_recall",
    )

    plot_pareto(
        "fact_coverage",
        "Pareto frontier: evidence coverage vs cost",
        "03_pareto_evidence",
    )

    recall_by_type()
    compression_tradeoff()
    null_confusion()
    api_usage()

    print("\nAll figures generated successfully.")
