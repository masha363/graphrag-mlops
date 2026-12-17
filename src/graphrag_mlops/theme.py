BACKGROUND = "#101316"
SURFACE = "#1C2228"
TIFFANY = "#81D8D0"
PINK = "#F4A6C8"
LAVENDER = "#C4B5FD"
WHITE = "#F5F5F5"
MUTED = "#89939C"
GRID = "#39434A"

METHOD_COLORS = {
    "vector": MUTED,
    "bm25": LAVENDER,
    "graph": PINK,
    "hybrid_rag": "#A5B4FC",
    "hybrid_graph": PINK,
    "hybrid_graph_c64": "#DB649E",
    "hybrid_graph_c96": "#E98BB6",
    "hybrid_graph_c128": "#A6E5DF",
    "hybrid_graph_c192": "#B8A1E3",
    "optimized_graphrag": TIFFANY,
}

METHOD_LABELS = {
    "vector": "Vector RAG",
    "bm25": "BM25",
    "graph": "Pure GraphRAG",
    "hybrid_rag": "Hybrid RAG",
    "hybrid_graph": "Hybrid GraphRAG",
    "hybrid_graph_c64": "GraphRAG C64",
    "hybrid_graph_c96": "GraphRAG C96",
    "hybrid_graph_c128": "GraphRAG C128",
    "hybrid_graph_c192": "GraphRAG C192",
    "optimized_graphrag": "Optimized GraphRAG",
}


def apply_matplotlib_theme():
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.facecolor": BACKGROUND,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": GRID,
        "axes.labelcolor": WHITE,
        "axes.titlecolor": TIFFANY,
        "text.color": WHITE,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "grid.color": GRID,
        "grid.alpha": 0.5,
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 17,
        "axes.titleweight": "bold",
        "legend.facecolor": SURFACE,
        "legend.edgecolor": GRID,
        "savefig.facecolor": BACKGROUND,
        "savefig.dpi": 200,
    })
