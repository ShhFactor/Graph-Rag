
import json
from pathlib import Path

from graphrag.retrieval.search import hybrid_search
from graphrag.generation.answer import generate_answer

QUESTIONS = [
    "What are the main concepts discussed in the documents?",
    "What are the important entities and how are they related?",
    "Explain the key technologies discussed in the documents.",
    "What relationships exist between the major concepts?",
    "Summarize the most important findings from the documents."
]

results = []

print("Preparing GraphRAG demonstration data...\n")

for i, question in enumerate(QUESTIONS, 1):
    print(f"Generating answer {i}/{len(QUESTIONS)}...")

    chunks, relationships = hybrid_search(question)

    answer = generate_answer(
        question,
        chunks,
        relationships
    )

    sources = [
        {
            "filename": chunk.get("filename", "Unknown"),
            "page": chunk.get("page_number", "Unknown")
        }
        for chunk in chunks
    ]

    results.append({
        "question": question,
        "answer": answer,
        "sources": sources,
        "relationships": relationships
    })

Path("demo_data.json").write_text(
    json.dumps(results, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("\nDemo data successfully saved to demo_data.json")
