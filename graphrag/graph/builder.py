
import json
from pathlib import Path

import networkx as nx

from graphrag.extraction.extractor import extract_knowledge


def build_graph(chunks):
    graph = nx.MultiDiGraph()

    for chunk in chunks:
        result = extract_knowledge(chunk["text"])

        for entity in result.entities:
            key = entity.name.strip().casefold()

            if not key:
                continue

            if not graph.has_node(key):
                graph.add_node(
                    key,
                    name=entity.name.strip(),
                    entity_type=entity.entity_type,
                    description=entity.description,
                    sources=[]
                )

            source = {
                "document_id": chunk["document_id"],
                "page_number": chunk["page_number"],
                "chunk_id": chunk["chunk_id"]
            }

            if source not in graph.nodes[key]["sources"]:
                graph.nodes[key]["sources"].append(source)

        for relation in result.relationships:
            source_key = relation.source.strip().casefold()
            target_key = relation.target.strip().casefold()

            if not graph.has_node(source_key) or not graph.has_node(target_key):
                continue

            graph.add_edge(
                source_key,
                target_key,
                relation=relation.relation,
                description=relation.description,
                chunk_id=chunk["chunk_id"],
                document_id=chunk["document_id"],
                page_number=chunk["page_number"]
            )

    return graph


def save_graph(graph, output_path="data/index/graph.json"):
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    data = nx.node_link_data(graph)

    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    return path
