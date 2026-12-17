import json
from pathlib import Path
from time import perf_counter

from graphrag_mlops.dataset import load_processed
from graphrag_mlops.knowledge_graph import (
    GRAPH_PATH,
    build_graph,
    graph_statistics,
    save_graph,
)


def main():
    documents = load_processed("documents")

    print("Documents:", len(documents))

    started = perf_counter()

    graph = build_graph(documents)

    elapsed = perf_counter() - started

    save_graph(graph)

    stats = graph_statistics(graph)

    stats["build_time_seconds"] = elapsed
    stats["llm_indexing_tokens"] = 0
    stats["file_size_mb"] = (
        GRAPH_PATH.stat().st_size / 1024**2
    )

    output = Path("reports/results")
    output.mkdir(parents=True, exist_ok=True)

    with (output / "graph_statistics.json").open("w") as f:
        json.dump(stats, f, indent=2)

    print("\nKNOWLEDGE GRAPH STATISTICS")
    print(json.dumps(stats, indent=2))

    print("\nMost connected entities:")

    entities = [
        (node, degree)
        for node, degree in graph.degree()
        if node.startswith("entity:")
    ]

    for node, degree in sorted(
        entities,
        key=lambda item: item[1],
        reverse=True,
    )[:15]:
        print(
            graph.nodes[node]["label"],
            "|",
            graph.nodes[node]["node_type"],
            "| degree:",
            degree,
        )

    print("\nSaved to:", GRAPH_PATH)


if __name__ == "__main__":
    main()
