
import json
from pathlib import Path

import networkx as nx
import numpy as np
import ollama


EMBED_MODEL = "nomic-embed-text"


def get_embedding(text):
    response = ollama.embed(
        model=EMBED_MODEL,
        input=text
    )
    return response["embeddings"][0]


def create_vector_index(chunks):
    texts = [chunk["text"] for chunk in chunks]

    if not texts:
        raise ValueError("No chunks available for indexing.")

    response = ollama.embed(
        model=EMBED_MODEL,
        input=texts
    )

    vectors = np.asarray(
        response["embeddings"],
        dtype=np.float32
    )

    # Normalize vectors for cosine similarity.
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = vectors / np.maximum(norms, 1e-12)

    return vectors


def save_vector_index(vectors, chunks, directory="data/index"):
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)

    np.save(path / "vectors.npy", vectors)

    (path / "chunks.json").write_text(
        json.dumps(chunks, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )


def hybrid_search(question, top_k=3, graph_depth=1):
    directory = Path("data/index")

    vectors = np.load(directory / "vectors.npy")

    chunks = json.loads(
        (directory / "chunks.json").read_text(encoding="utf-8")
    )

    graph_data = json.loads(
        (directory / "graph.json").read_text(encoding="utf-8")
    )

    graph = nx.node_link_graph(graph_data, directed=True, multigraph=True)

    query_vector = np.asarray(
        get_embedding(question),
        dtype=np.float32
    )

    query_vector /= max(np.linalg.norm(query_vector), 1e-12)

    scores = vectors @ query_vector

    ranked_indices = np.argsort(scores)[::-1][:top_k]

    selected = {
        chunks[int(i)]["chunk_id"]: {
            **chunks[int(i)],
            "score": float(scores[i])
        }
        for i in ranked_indices
    }

    # Find graph entities mentioned in the retrieved chunks.
    retrieved_text = " ".join(
        item["text"] for item in selected.values()
    ).casefold()

    starting_nodes = [
        node for node, data in graph.nodes(data=True)
        if data.get("name", "").casefold() in retrieved_text
    ]

    # Expand through graph relationships.
    visited = set(starting_nodes)
    frontier = set(starting_nodes)

    for _ in range(graph_depth):
        next_frontier = set()

        for node in frontier:
            neighbors = (
                set(graph.successors(node))
                | set(graph.predecessors(node))
            )

            next_frontier.update(neighbors - visited)

        visited.update(next_frontier)
        frontier = next_frontier

    # Add source chunks associated with connected entities.
    for node in visited:
        for source in graph.nodes[node].get("sources", []):
            chunk_id = source["chunk_id"]

            matching_chunk = next(
                (c for c in chunks if c["chunk_id"] == chunk_id),
                None
            )

            if matching_chunk:
                selected.setdefault(chunk_id, matching_chunk)

    relationships = []

    for source, target, data in graph.edges(data=True):
        if source in visited and target in visited:
            relationships.append({
                "source": graph.nodes[source]["name"],
                "target": graph.nodes[target]["name"],
                "relation": data.get("relation", "RELATED_TO")
            })

    return list(selected.values()), relationships
