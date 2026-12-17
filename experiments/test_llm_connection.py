import json

from graphrag_mlops.llm import LLMClient


client = LLMClient()

result = client.generate(
    "Which company develops the iPhone?",
    [
        {
            "doc_id": "demo_001",
            "title": "Apple products",
            "text": "Apple develops and sells the iPhone.",
        }
    ],
)

print(json.dumps(result, indent=2, ensure_ascii=False))
