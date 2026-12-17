import math
import html

from pyvis.network import Network

from graphrag_mlops.theme import (
    BACKGROUND,
    TIFFANY,
    PINK,
    LAVENDER,
    WHITE,
    MUTED,
)

from graphrag_mlops.knowledge_graph import normalize_entity


NODE_COLORS = {
    "Document": TIFFANY,
    "PERSON": PINK,
    "ORG": PINK,
    "PRODUCT": PINK,
    "EVENT": LAVENDER,
    "DATE": LAVENDER,
    "PublicationDate": LAVENDER,
    "Source": "#A5B4FC",
    "GPE": "#F5CBA7",
    "LOC": "#F5CBA7",
}


def find_entities(graph, query):
    normalized = normalize_entity(query)

    if not normalized:
        return []

    matches = [
        node
        for node, data in graph.nodes(data=True)
        if node.startswith("entity:")
        and normalized in data.get("normalized", "")
    ]

    return sorted(
        matches,
        key=lambda node: (
            graph.nodes[node].get("normalized") != normalized,
            -graph.degree(node),
            node,
        ),
    )


def create_subgraph(
    graph,
    seeds,
    max_neighbors=15,
    max_nodes=80,
):
    selected = set(seeds[:max_nodes])

    for seed in seeds:
        if seed not in graph:
            continue

        neighbors = sorted(
            graph.neighbors(seed),
            key=lambda node: (
                -graph[seed][node].get("weight", 1),
                graph.degree(node),
                node,
            ),
        )

        for neighbor in neighbors[:max_neighbors]:
            if len(selected) >= max_nodes:
                break

            selected.add(neighbor)

    return graph.subgraph(selected).copy()


def render_graph(graph):
    network = Network(
        height="650px",
        width="100%",
        bgcolor=BACKGROUND,
        font_color=WHITE,
        directed=False,
        cdn_resources="in_line",
    )

    for node, data in graph.nodes(data=True):
        node_type = data.get("node_type", "Unknown")
        label = str(data.get("label", node))

        color = NODE_COLORS.get(node_type, MUTED)

        tooltip = (
            f"<b>{html.escape(label)}</b><br>"
            f"Type: {html.escape(node_type)}<br>"
            f"Connections: {graph.degree(node)}"
        )

        if data.get("published_at"):
            tooltip += (
                "<br>Published: "
                + html.escape(str(data["published_at"]))
            )

        network.add_node(
            node,
            label=label[:42],
            title=tooltip,
            color=color,
            shape="box" if node_type == "Document" else "dot",
            size=18 + 6 * math.log1p(graph.degree(node)),
            font={"size": 18, "color": WHITE},
        )

    for left, right, data in graph.edges(data=True):
        relation = data.get("relation", "")
        weight = data.get("weight", 1)

        color = {
            "MENTIONS": TIFFANY,
            "CO_OCCURS": PINK,
            "PUBLISHED_ON": LAVENDER,
            "PUBLISHED_BY": "#A5B4FC",
        }.get(relation, MUTED)

        network.add_edge(
            left,
            right,
            title=f"{relation} | weight={weight}",
            color=color,
            width=0.4 + 0.3 * math.log1p(weight),
        )

    network.barnes_hut(
        gravity=-7000,
        central_gravity=0.1,
        spring_length=240,
        spring_strength=0.04,
        damping=0.15,
    )

    return network.generate_html()
