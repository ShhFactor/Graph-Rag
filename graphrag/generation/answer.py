
import ollama


def generate_answer(question, chunks, relationships):

    if not chunks:
        return "No relevant information was found."

    context = "\n\n".join(
        f"Source: {chunk['filename']}, "
        f"Page: {chunk['page_number']}\n"
        f"Text: {chunk['text']}"
        for chunk in chunks
    )

    graph_context = "\n".join(
        f"{r['source']} --{r['relation']}--> {r['target']}"
        for r in relationships
    )

    prompt = f"""
Answer the question using only the supplied evidence.

If the evidence is insufficient, clearly say so.
Do not invent facts or relationships.
Cite the document name and page number for your claims.

QUESTION:
{question}

DOCUMENT EVIDENCE:
{context}

KNOWLEDGE GRAPH RELATIONSHIPS:
{graph_context}

Provide a clear, structured answer with source references.
"""

    response = ollama.chat(
        model="qwen2.5:3b",
        messages=[
            {"role": "user", "content": prompt}
        ],
        options={"temperature": 0}
    )

    return response["message"]["content"]
