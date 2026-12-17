import json
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from graphrag_mlops.pipeline import GraphRAGPipeline
from graphrag_mlops.dataset import load_processed
from graphrag_mlops.visualization import (
    find_entities,
    create_subgraph,
    render_graph,
)
from graphrag_mlops.theme import METHOD_LABELS


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "reports/results"
FIGURES = ROOT / "reports/figures"

st.set_page_config(
    page_title="GraphRAG Studio",
    page_icon="📊",
    layout="wide",
)

st.markdown("""
<style>
.block-container {
    padding-top: 2rem;
    max-width: 1450px;
}
h1, h2, h3 {
    color: #81D8D0 !important;
}
[data-testid="stMetric"] {
    background: #1C2228;
    border: 1px solid #39434A;
    border-radius: 16px;
    padding: 18px;
}
[data-testid="stMetricValue"] {
    color: #81D8D0;
}
.stButton > button {
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_pipeline():
    return GraphRAGPipeline()


@st.cache_data
def get_questions():
    return load_processed("validation")


@st.cache_data
def get_summary():
    return pd.read_csv(
        RESULTS / "final_test_summary.csv"
    )


stats = json.loads(
    (RESULTS / "graph_statistics.json").read_text()
)

st.title("GraphRAG Studio")
st.caption(
    "Knowledge Graph Retrieval and Token Efficiency · MultiHopRAG"
)

a, b, c, d = st.columns(4)

a.metric("Articles", 609)
b.metric("Graph nodes", f"{stats['nodes']:,}")
c.metric("Graph edges", f"{stats['edges']:,}")
d.metric("Test queries", "2,045")

st.divider()

with st.sidebar:
    st.header("GraphRAG Studio")


    st.markdown("### Configuration")

    k = st.slider(
        "Retrieved documents",
        min_value=1,
        max_value=20,
        value=5,
    )

    st.markdown("### Technology")
    st.write("• BGE-small embeddings")
    st.write("• spaCy NER")
    st.write("• NetworkX / GraphML")
    st.write("• BM25 + Weighted RRF")
    st.write("• Bonsai2-27B")

    st.divider()



playground, knowledge, analytics, architecture = st.tabs([
    "Playground",
    "Knowledge Graph",
    "Analytics",
    "Architecture",
])


with playground:
    st.header("Ask the knowledge base")

    questions = get_questions()

    question_type = st.selectbox(
        "Question category",
        [
            "inference_query",
            "comparison_query",
            "temporal_query",
            "null_query",
        ],
    )

    examples = [
        q for q in questions
        if q["question_type"] == question_type
    ]

    example = st.selectbox(
        "Dataset example",
        examples,
        format_func=lambda q: q["query"],
    )

    query = st.text_area(
        "Your question",
        value=example["query"],
        height=130,
        key=f"query_{example['query_id']}",
    )

    with st.expander("Dataset reference answer"):
        st.write(example["answer"])

    methods = st.multiselect(
        "Retrieval methods",
        [
            "vector",
            "bm25",
            "graph",
            "hybrid_rag",
            "hybrid_graph",
            "optimized_graphrag",
        ],
        default=["vector", "optimized_graphrag"],
        format_func=lambda m: METHOD_LABELS[m],
    )

    generate = st.toggle(
        "Generate answer with LLM",
        value=True,
    )

    if st.button(
        "Run experiment",
        type="primary",
        use_container_width=True,
    ):
        if not query.strip() or not methods:
            st.warning("Enter a question and select a method.")
        else:
            outputs = []

            try:
                with st.spinner("Loading retrieval indexes..."):
                    pipeline = get_pipeline()

                for method in methods:
                    with st.spinner(
                        f"Running {METHOD_LABELS[method]}..."
                    ):
                        if generate:
                            result = pipeline.answer(
                                query, method=method, k=k
                            )
                        else:
                            result = pipeline.retrieve(
                                query, method=method, k=k
                            )

                        outputs.append(result)

                st.session_state["outputs"] = outputs

            except Exception as error:
                st.error(f"Experiment failed: {error}")

    outputs = st.session_state.get("outputs", [])

    if outputs:
        st.caption(
            "Results for: " + outputs[0]["query"]
        )

        columns = st.columns(min(len(outputs), 2))

        for i, result in enumerate(outputs):
            with columns[i % len(columns)]:
                st.subheader(
                    METHOD_LABELS[result["method"]]
                )

                m1, m2 = st.columns(2)

                m1.metric(
                    "Context tokens",
                    result["context_tokens"],
                )

                m2.metric(
                    "API tokens",
                    result.get("total_tokens", "—"),
                )

                st.caption(
                    f"Retrieval: "
                    f"{result['retrieval_ms']:.1f} ms"
                )

                if result["rejected"]:
                    st.info(
                        "Early null rejection. "
                        "No LLM request was required."
                    )

                if result.get("confidence") is not None:
                    st.caption(
                        f"Vector similarity: "
                        f"{result['confidence']:.4f}"
                    )

                if "answer" in result:
                    st.markdown("#### Generated answer")
                    st.write(result["answer"])

                st.markdown("#### Retrieved evidence")

                for rank, doc in enumerate(
                    result["results"], 1
                ):
                    with st.expander(
                        f"{rank}. {doc['title']}"
                    ):
                        st.caption(
                            f"{doc['doc_id']} · "
                            f"{doc.get('source', '')} · "
                            f"{doc.get('published_at', '')}"
                        )

                        st.write(doc["text"])

                        if doc.get("url"):
                            st.markdown(
                                f"[Original article]({doc['url']})"
                            )

                        if doc.get("retrieval_sources"):
                            st.write(
                                "Retrieval sources:",
                                doc["retrieval_sources"],
                            )


with knowledge:
    st.header("Explore the knowledge graph")

    st.caption(
        "Turquoise: documents · Pink: entities · "
        "Lavender: dates and events"
    )

    entity = st.text_input(
        "Search entity",
        value="Google",
    )

    neighbors = st.slider(
        "Neighborhood size",
        5, 50, 20,
    )

    if st.button("Explore graph", type="primary"):
        with st.spinner("Building local subgraph..."):
            graph = get_pipeline().graph
            matches = find_entities(graph, entity)

            if matches:
                subgraph = create_subgraph(
                    graph,
                    seeds=matches[:1],
                    max_neighbors=neighbors,
                    max_nodes=60,
                )

                st.session_state["graph_html"] = (
                    render_graph(subgraph)
                )

                st.session_state["graph_info"] = {
                    "entity": graph.nodes[
                        matches[0]
                    ]["label"],
                    "nodes": subgraph.number_of_nodes(),
                    "edges": subgraph.number_of_edges(),
                }
            else:
                st.session_state.pop("graph_html", None)
                st.session_state.pop("graph_info", None)
                st.warning("Entity not found.")

    if "graph_html" in st.session_state:
        info = st.session_state["graph_info"]

        a, b, c = st.columns(3)
        a.metric("Entity", info["entity"])
        b.metric("Local nodes", info["nodes"])
        c.metric("Local edges", info["edges"])

        components.html(
            st.session_state["graph_html"],
            height=680,
        )

    else:
        default_graph = (
            FIGURES / "08_knowledge_graph.html"
        )

        if default_graph.exists():
            components.html(
                default_graph.read_text(),
                height=680,
            )

    st.markdown("### Graph relationships")

    st.table(pd.DataFrame([
        ["MENTIONS", "Document — Entity"],
        ["CO_OCCURS", "Entity — Entity"],
        ["PUBLISHED_ON", "Document — Date"],
        ["PUBLISHED_BY", "Document — Source"],
    ], columns=["Relationship", "Connection"]))


with analytics:
    st.header("Experimental results")

    summary = get_summary()

    selected = summary[
        (summary["method"] == "optimized_graphrag")
        & (summary["k"] == 5)
    ].iloc[0]

    baseline = summary[
        (summary["method"] == "vector")
        & (summary["k"] == 5)
    ].iloc[0]

    savings = 100 * (
        1 - selected["context_tokens"]
        / baseline["context_tokens"]
    )

    a, b, c = st.columns(3)

    a.metric(
        "Recall@5",
        f"{selected['recall']:.2%}",
        f"{100 * (selected['recall'] - baseline['recall']):.2f} pp",
    )

    b.metric(
        "Context savings",
        f"{savings:.2f}%",
    )

    c.metric(
        "Hit@5",
        f"{selected['hit']:.2%}",
    )

    st.caption(
        "Context tokens count retrieved titles and text, "
        "not the complete API prompt."
    )

    selected_k = st.select_slider(
        "Evaluation cutoff",
        options=[1, 3, 5, 10, 20],
        value=5,
    )

    table = summary[
        summary["k"] == selected_k
    ].copy()

    table["method"] = table["method"].map(
        METHOD_LABELS
    )

    st.dataframe(
        table.round(4),
        use_container_width=True,
        hide_index=True,
    )

    figures = [
        ("Retrieval quality", "01_quality_comparison"),
        ("Pareto · Recall", "02_pareto_recall"),
        ("Pareto · Evidence", "03_pareto_evidence"),
        ("Question types", "04_question_types"),
        ("Context compression", "05_compression_tradeoff"),
        ("Null detection", "06_null_confusion"),
        ("API token usage", "07_api_token_usage"),
    ]

    for title, filename in figures:
        st.subheader(title)
        path = FIGURES / f"{filename}.png"

        if path.exists():
            st.image(str(path), use_container_width=True)


with architecture:
    st.header("System architecture")

    st.graphviz_chart("""
    digraph Pipeline {
        graph [bgcolor="#101316", rankdir=TB];
        node [shape=box, style="rounded,filled",
              fillcolor="#81D8D0",
              fontcolor="#101316",
              color="#81D8D0"];
        edge [color="#89939C", fontcolor="#F5F5F5"];

        Question -> Vector;
        Vector -> NullDetection;
        NullDetection [shape=diamond,
                       fillcolor="#C4B5FD"];
        NullDetection -> Reject [label="Low similarity"];
        NullDetection -> BM25 [label="Continue"];
        NullDetection -> Graph;
        Vector -> RRF;
        BM25 -> RRF;
        Graph -> RRF;
        Graph [fillcolor="#F4A6C8"];
        RRF -> Compression;
        Compression -> LLM;
        LLM -> Answer;
        Reject [fillcolor="#F4A6C8"];
    }
    """)

    st.subheader("Indexing")

    st.write(
        "609 articles are split into overlapping chunks. "
        "BGE embeddings support semantic search, BM25 "
        "supports lexical search, and spaCy extracts "
        "entities for the knowledge graph."
    )

    st.subheader("Retrieval and optimization")

    st.write(
        "Weighted reciprocal rank fusion combines "
        "lexical, vector and graph rankings. "
        "Sentence selection reduces context size. "
        "Early null detection avoids unnecessary "
        "generation requests."
    )

    st.subheader("Limitations")

    st.write(
        "Co-occurrence edges do not necessarily represent "
        "semantic facts. Document recall does not guarantee "
        "answer correctness. Fact coverage is an approximate "
        "lexical metric, and early rejection may discard "
        "answerable questions."
    )

st.divider()

