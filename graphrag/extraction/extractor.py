
import json
import ollama

from graphrag.extraction.models import ExtractionResult

MODEL_NAME = "qwen2.5:3b"

EXTRACTION_PROMPT = """
Extract important entities and relationships from this text.

Rules:
- Extract at most 8 entities.
- Extract at most 8 relationships.
- Keep names and descriptions short.
- Only extract explicitly supported relationships.
- Do not invent facts.
- Return valid JSON matching the required schema.

TEXT:
{text}
"""


def extract_knowledge(text: str) -> ExtractionResult:

    for attempt in range(3):

        try:
            response = ollama.chat(
                model=MODEL_NAME,
                messages=[
                    {
                        "role": "user",
                        "content": EXTRACTION_PROMPT.format(
                            text=text[:1000]
                        )
                    }
                ],
                format=ExtractionResult.model_json_schema(),
                options={
                    "temperature": 0,
                    "num_predict": 2048
                }
            )

            raw_output = response["message"]["content"]

            data = json.loads(raw_output)
            result = ExtractionResult.model_validate(data)

            entity_names = {
                entity.name.strip().casefold()
                for entity in result.entities
            }

            result.relationships = [
                relation
                for relation in result.relationships
                if relation.source.strip().casefold() in entity_names
                and relation.target.strip().casefold() in entity_names
            ]

            return result

        except (json.JSONDecodeError, ValueError) as error:
            print(f"Extraction attempt {attempt + 1} failed: {error}")

    raise RuntimeError(
        "Extraction failed after 3 attempts. "
        "Try a smaller chunk or inspect the Ollama response."
    )
