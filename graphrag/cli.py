
import json
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from graphrag.ingestion.pdf_loader import load_pdf
from graphrag.ingestion.chunker import create_chunks
from graphrag.ingestion.storage import save_processed_document

from graphrag.graph.builder import build_graph, save_graph

from graphrag.retrieval.search import (
    create_vector_index,
    save_vector_index,
    hybrid_search
)

from graphrag.generation.answer import generate_answer


app = typer.Typer(
    help="GraphRAG-CLI: A hybrid graph and vector retrieval system."
)

console = Console()


# --------------------------------------------------
# 1. HELLO COMMAND
# --------------------------------------------------

@app.command()
def hello():
    """Check whether the application is running."""

    console.print(
        "[bold green]Welcome to GraphRAG-CLI![/bold green]"
    )
    console.print("Application is running successfully.")


# --------------------------------------------------
# 2. INGEST COMMAND
# --------------------------------------------------

@app.command()
def ingest(
    pdf_path: str,
    chunk_size: int = 400,
    overlap: int = 60
):
    """Extract text and create chunks from a PDF."""

    try:
        console.print("\n[cyan]Processing PDF...[/cyan]")

        document = load_pdf(pdf_path)

        chunks = create_chunks(
            document,
            chunk_size=chunk_size,
            overlap=overlap
        )

        output_file = save_processed_document(
            document,
            chunks
        )

        table = Table(title="PDF Ingestion Results")

        table.add_column("Property", style="cyan")
        table.add_column("Value", style="green")

        table.add_row("Filename", document.filename)
        table.add_row("Document ID", document.document_id[:16])
        table.add_row("Total Pages", str(document.total_pages))
        table.add_row("Total Chunks", str(len(chunks)))
        table.add_row("Chunk Size", str(chunk_size))
        table.add_row("Overlap", str(overlap))
        table.add_row("Saved To", str(output_file))

        console.print(table)

        console.print(
            "\n[bold green]PDF ingestion completed![/bold green]"
        )

    except Exception as error:
        console.print(f"[bold red]Error: {error}[/bold red]")
        raise typer.Exit(code=1)


# --------------------------------------------------
# 3. BUILD COMMAND
# --------------------------------------------------

@app.command()
def build():
    """Build the knowledge graph and vector index."""

    try:
        processed_dir = Path("data/processed")

        files = list(processed_dir.glob("*.json"))

        if not files:
            console.print(
                "[red]No processed documents found. "
                "Run the ingest command first.[/red]"
            )
            raise typer.Exit(code=1)

        chunks = []

        console.print("[cyan]Loading processed documents...[/cyan]")

        for file in files:

            data = json.loads(
                file.read_text(encoding="utf-8")
            )

            document = data["document"]

            for chunk in data["chunks"]:
                chunk["filename"] = document["filename"]
                chunks.append(chunk)

        if not chunks:
            console.print("[red]No text chunks found.[/red]")
            raise typer.Exit(code=1)

        console.print(
            f"[cyan]Loaded {len(chunks)} chunks.[/cyan]"
        )

        # Build knowledge graph
        console.print("[cyan]Extracting entities and relationships...[/cyan]")

        graph = build_graph(chunks)

        graph_path = save_graph(graph)

        # Build vector index
        console.print("[cyan]Generating embeddings...[/cyan]")

        vectors = create_vector_index(chunks)

        save_vector_index(vectors, chunks)

        # Display results
        table = Table(title="GraphRAG Index Statistics")

        table.add_column("Component", style="cyan")
        table.add_column("Count", style="green")

        table.add_row(
            "Documents",
            str(len(files))
        )

        table.add_row(
            "Chunks",
            str(len(chunks))
        )

        table.add_row(
            "Entities",
            str(graph.number_of_nodes())
        )

        table.add_row(
            "Relationships",
            str(graph.number_of_edges())
        )

        table.add_row(
            "Graph File",
            str(graph_path)
        )

        console.print(table)

        console.print(
            "\n[bold green]GraphRAG index built successfully![/bold green]"
        )

    except typer.Exit:
        raise

    except Exception as error:
        console.print(f"[bold red]Build failed: {error}[/bold red]")
        raise typer.Exit(code=1)


# --------------------------------------------------
# 4. ASK COMMAND
# --------------------------------------------------

@app.command()
def ask(
    question: str,
    top_k: int = 3,
    graph_depth: int = 1
):
    """Ask a question using hybrid graph and vector retrieval."""

    try:
        console.print(
            "\n[cyan]Searching vector index and knowledge graph...[/cyan]"
        )

        chunks, relationships = hybrid_search(
            question,
            top_k=top_k,
            graph_depth=graph_depth
        )

        if not chunks:
            console.print(
                "[yellow]No relevant information found.[/yellow]"
            )
            raise typer.Exit(code=1)

        console.print(
            "[cyan]Generating answer using Qwen...[/cyan]"
        )

        answer = generate_answer(
            question,
            chunks,
            relationships
        )

        console.print("\n[bold green]ANSWER[/bold green]\n")
        console.print(answer)

        # Display graph relationships
        table = Table(title="Retrieved Graph Relationships")

        table.add_column("Source", style="cyan")
        table.add_column("Relationship", style="yellow")
        table.add_column("Target", style="green")

        for relation in relationships:
            table.add_row(
                relation["source"],
                relation["relation"],
                relation["target"]
            )

        console.print(table)

        # Display document sources
        source_table = Table(title="Retrieved Document Sources")

        source_table.add_column("Document", style="cyan")
        source_table.add_column("Page", style="green")
        source_table.add_column("Chunk ID", style="dim")

        seen_sources = set()

        for chunk in chunks:

            source = (
                chunk["filename"],
                chunk["page_number"],
                chunk["chunk_id"]
            )

            if source in seen_sources:
                continue

            seen_sources.add(source)

            source_table.add_row(
                str(source[0]),
                str(source[1]),
                str(source[2])[:12]
            )

        console.print(source_table)

    except typer.Exit:
        raise

    except Exception as error:
        console.print(f"[bold red]Query failed: {error}[/bold red]")
        raise typer.Exit(code=1)


# --------------------------------------------------
# APPLICATION ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":
    app()
