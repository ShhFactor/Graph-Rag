
from graphrag.extraction.extractor import extract_knowledge


text = """
Deep learning is a subset of machine learning.
Convolutional neural networks are used in medical image classification.
"""

result = extract_knowledge(text)

print("\nENTITIES")

for entity in result.entities:
    print(entity.model_dump())

print("\nRELATIONSHIPS")

for relationship in result.relationships:
    print(relationship.model_dump())
