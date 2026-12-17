from pprint import pprint

from datasets import get_dataset_config_names, load_dataset

DATASET_NAME = "yixuantt/MultiHopRAG"


def main():
    configs = get_dataset_config_names(DATASET_NAME)

    print("\nDATASET CONFIGURATIONS")
    print(configs)

    for config in configs:
        print("\n" + "=" * 70)
        print(f"CONFIG: {config}")

        dataset = load_dataset(DATASET_NAME, config)

        for split_name, split in dataset.items():
            print(f"\nSPLIT: {split_name}")
            print(f"Number of records: {len(split)}")
            print(f"Columns: {split.column_names}")

            print("\nFeatures:")
            pprint(split.features)

            if len(split) == 0:
                continue

            print("\nFirst record:")
            pprint(split[0])

            if "question_type" in split.column_names:
                from collections import Counter

                print("\nQuestion types:")
                pprint(Counter(split["question_type"]))


if __name__ == "__main__":
    main()
