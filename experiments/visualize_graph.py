from pathlib import Path

from graphrag_mlops.knowledge_graph import load_graph

from graphrag_mlops.visualization import (
    find_entities,
    create_subgraph,
    render_graph,
)


def main():
    graph = load_graph()

    matches = find_entities(graph, "Google")

    if not matches:
        raise RuntimeError("Google entity not found")

    seed = matches[0]

    subgraph = create_subgraph(
        graph,
        seeds=[seed],
        max_neighbors=35,
        max_nodes=60,
    )

    output = Path("reports/figures/08_knowledge_graph.html")

    output.parent.mkdir(parents=True, exist_ok=True)

    output.write_text(
        render_graph(subgraph),
        encoding="utf-8",
    )

    print("Central entity:", seed)
    print("Nodes:", subgraph.number_of_nodes())
    print("Edges:", subgraph.number_of_edges())
    print("Saved:", output)


if __name__ == "__main__":
    main()
