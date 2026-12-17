import re
from collections import Counter
from itertools import combinations
from pathlib import Path

import networkx as nx
import spacy
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
GRAPH_PATH = ROOT / "artifacts/graphs/knowledge_graph.graphml"

ENTITY_TYPES = {
    "PERSON", "ORG", "GPE", "LOC",
    "EVENT", "PRODUCT", "FAC", "DATE",
    "WORK_OF_ART", "NORP",
}


def normalize_entity(text):
    text = text.casefold().strip()
    text = re.sub(r"[^\w\s-]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def entity_id(text, label):
    return f"entity:{label}:{normalize_entity(text)}"


def add_relation(graph, source, target, relation):
    if source == target:
        return

    if graph.has_edge(source, target):
        graph[source][target]["weight"] += 1
    else:
        graph.add_edge(
            source,
            target,
            relation=relation,
            weight=1,
        )


def build_graph(documents):
    graph = nx.Graph()

    nlp = spacy.load(
        "en_core_web_sm",
        disable=["lemmatizer"],
    )

    texts = [
        d["title"] + "\n" + (d["body"] or "")
        for d in documents
    ]

    parsed = nlp.pipe(texts, batch_size=8)

    for document, parsed_doc in tqdm(
        zip(documents, parsed),
        total=len(documents),
        desc="Extracting knowledge graph",
    ):
        doc_id = document["doc_id"]

        graph.add_node(
            doc_id,
            node_type="Document",
            label=document["title"],
            url=document["url"],
            category=document["category"] or "",
            published_at=document["published_at"],
        )

        source = document["source"]

        if source:
            source_id = f"source:{normalize_entity(source)}"

            graph.add_node(
                source_id,
                node_type="Source",
                label=source,
            )

            add_relation(
                graph, doc_id, source_id, "PUBLISHED_BY"
            )

        date = document["published_at"][:10]

        if date and date != "None":
            date_id = f"publication_date:{date}"

            graph.add_node(
                date_id,
                node_type="PublicationDate",
                label=date,
            )

            add_relation(
                graph, doc_id, date_id, "PUBLISHED_ON"
            )

        for sentence in parsed_doc.sents:
            sentence_entities = set()

            for entity in sentence.ents:
                if entity.label_ not in ENTITY_TYPES:
                    continue

                normalized = normalize_entity(entity.text)

                if len(normalized) < 2:
                    continue

                node_id = entity_id(
                    entity.text, entity.label_
                )

                graph.add_node(
                    node_id,
                    node_type=entity.label_,
                    label=entity.text,
                    normalized=normalized,
                )

                add_relation(
                    graph, doc_id, node_id, "MENTIONS"
                )

                sentence_entities.add(node_id)

            for left, right in combinations(
                sorted(sentence_entities), 2
            ):
                add_relation(
                    graph, left, right, "CO_OCCURS"
                )

    return graph


def graph_statistics(graph):
    return {
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "density": nx.density(graph),
        "components": nx.number_connected_components(graph),
        "node_types": dict(Counter(
            data["node_type"]
            for _, data in graph.nodes(data=True)
        )),
        "edge_types": dict(Counter(
            data["relation"]
            for _, _, data in graph.edges(data=True)
        )),
    }


def save_graph(graph):
    GRAPH_PATH.parent.mkdir(parents=True, exist_ok=True)
    nx.write_graphml(graph, GRAPH_PATH)


def load_graph():
    return nx.read_graphml(GRAPH_PATH)
