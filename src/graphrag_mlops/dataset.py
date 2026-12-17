import json
from collections import Counter
from pathlib import Path

from datasets import load_dataset
from sklearn.model_selection import train_test_split

DATASET_NAME = "yixuantt/MultiHopRAG"
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed"
SEED = 42


def prepare_dataset():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    corpus = load_dataset(
        DATASET_NAME, "corpus", split="train"
    )
    questions = load_dataset(
        DATASET_NAME, "MultiHopRAG", split="train"
    )

    documents = []
    url_to_id = {}

    for idx, row in enumerate(corpus):
        doc_id = f"doc_{idx:04d}"

        document = {
            "doc_id": doc_id,
            "title": row["title"],
            "body": row["body"],
            "url": row["url"],
            "source": row["source"],
            "author": row["author"],
            "category": row["category"],
            "published_at": str(row["published_at"]),
        }

        documents.append(document)
        if row["url"] in url_to_id:
            raise ValueError(f"Duplicate URL: {row['url']}")
        url_to_id[row["url"]] = doc_id

    records = []
    missing_urls = set()

    for idx, row in enumerate(questions):
        gold_ids = set()

        for evidence in row["evidence_list"] or []:
            url = evidence["url"]

            if url in url_to_id:
                gold_ids.add(url_to_id[url])
            else:
                missing_urls.add(url)

        records.append({
            "query_id": f"q_{idx:04d}",
            "query": row["query"],
            "answer": row["answer"],
            "question_type": row["question_type"],
            "gold_doc_ids": sorted(gold_ids),
            "evidence_list": row["evidence_list"],
        })

    if missing_urls:
        print("Unmatched evidence URLs:", sorted(missing_urls))
        raise ValueError("Evidence mapping must be checked")

    validation, test = train_test_split(
        records,
        test_size=0.8,
        random_state=SEED,
        stratify=[r["question_type"] for r in records],
    )

    for name, data in [
        ("documents", documents),
        ("validation", validation),
        ("test", test),
    ]:
        path = DATA_DIR / f"{name}.json"

        with path.open("w", encoding="utf-8") as file:
            json.dump(
                data, file,
                ensure_ascii=False,
                indent=2,
                default=str,
            )

    print("\nDATASET PREPARATION COMPLETE")
    print("Documents:", len(documents))
    print("Questions:", len(records))
    print("Validation:", len(validation))
    print("Test:", len(test))
    print("Missing evidence URLs:", len(missing_urls))

    print("\nValidation distribution:")
    print(Counter(r["question_type"] for r in validation))

    print("\nTest distribution:")
    print(Counter(r["question_type"] for r in test))

    print("\nEvidence count distribution:")
    print(Counter(len(r["gold_doc_ids"]) for r in records))

    print("\nQuestions without evidence by type:")
    print(Counter(
        r["question_type"]
        for r in records
        if not r["gold_doc_ids"]
    ))


def load_processed(name):
    with (DATA_DIR / f"{name}.json").open(
        encoding="utf-8"
    ) as file:
        return json.load(file)


if __name__ == "__main__":
    prepare_dataset()
