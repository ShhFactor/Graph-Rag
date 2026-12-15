
import json
import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.prompt import IntPrompt
from rich.table import Table

console = Console()


def get_data_path():
    if getattr(sys, "frozen", False):
        base = Path(sys._MEIPASS)
    else:
        base = Path(__file__).parent

    return base / "demo_data.json"


def main():
    data_path = get_data_path()

    if not data_path.exists():
        console.print("[red]Demo data not found![/red]")
        return

    data = json.loads(data_path.read_text(encoding="utf-8"))

    while True:
        console.clear()

        console.print(
            Panel(
                "[bold cyan]GraphRAG Document Intelligence[/bold cyan]\n"
                "Hybrid Vector Search + Knowledge Graph Retrieval",
                title="Research Project Demo"
            )
        )

        table = Table(title="Available Questions")
        table.add_column("No.", style="cyan")
        table.add_column("Question", style="white")

        for i, item in enumerate(data, 1):
            table.add_row(str(i), item["question"])

        table.add_row("0", "Exit")

        console.print(table)

        choice = IntPrompt.ask(
            "Select a question",
            choices=[str(i) for i in range(len(data) + 1)]
        )

        if choice == 0:
            break

        item = data[choice - 1]

        console.print(
            Panel(
                item["question"],
                title="Question",
                border_style="blue"
            )
        )

        console.print(
            Panel(
                item["answer"],
                title="GraphRAG Answer",
                border_style="green"
            )
        )

        sources = Table(title="Retrieved Sources")
        sources.add_column("Document")
        sources.add_column("Page")

        for source in item["sources"]:
            sources.add_row(
                str(source["filename"]),
                str(source["page"])
            )

        console.print(sources)

        if item["relationships"]:
            rel_table = Table(title="Knowledge Graph Relationships")
            rel_table.add_column("Source")
            rel_table.add_column("Relationship")
            rel_table.add_column("Target")

            for rel in item["relationships"]:
                rel_table.add_row(
                    str(rel["source"]),
                    str(rel["relation"]),
                    str(rel["target"])
                )

            console.print(rel_table)

        console.input("\nPress Enter to continue...")


if __name__ == "__main__":
    main()
