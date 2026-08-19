import json
from pathlib import Path


# =========================
# Configuration
# =========================

BASE_DIR = Path(r"data\AI_QA_DS\AI_QA")  # Change this if needed

INPUT_FOLDERS = [
    BASE_DIR / "by_source",
    BASE_DIR / "hama_yassen",
    BASE_DIR / "Ready DS",
]

OUTPUT_JSON = BASE_DIR / "combined_questions.json"
OUTPUT_JSONL = BASE_DIR / "combined_questions.jsonl"


# =========================
# Helpers
# =========================

def load_json_file(file_path: Path):
    """
    Load a JSON file.

    Supports:
    1. A JSON array:
       [
           {...},
           {...}
       ]

    2. A single JSON object:
       {
           "id": "...",
           "question": "...",
           ...
       }
    """
    with file_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list):
        return data

    if isinstance(data, dict):
        return [data]

    raise ValueError(
        f"Unsupported JSON structure in {file_path}. "
        f"Expected list or object, got {type(data).__name__}"
    )


# =========================
# Main
# =========================

def main():
    all_questions = []

    total_files = 0
    failed_files = 0

    for folder in INPUT_FOLDERS:
        if not folder.exists():
            print(f"[WARNING] Folder does not exist: {folder}")
            continue

        print(f"\nProcessing: {folder}")

        # rglob also finds JSON files inside nested subdirectories.
        for file_path in folder.rglob("*.json"):
            total_files += 1

            try:
                questions = load_json_file(file_path)
                all_questions.extend(questions)

                print(
                    f"[OK] {file_path} "
                    f"-> {len(questions)} questions"
                )

            except Exception as e:
                failed_files += 1
                print(f"[ERROR] {file_path}: {e}")

    # -------------------------
    # Save JSON
    # -------------------------

    with OUTPUT_JSON.open("w", encoding="utf-8") as f:
        json.dump(
            all_questions,
            f,
            ensure_ascii=False,
            indent=2,
        )

    # -------------------------
    # Save JSONL
    # -------------------------

    with OUTPUT_JSONL.open("w", encoding="utf-8") as f:
        for question in all_questions:
            f.write(
                json.dumps(
                    question,
                    ensure_ascii=False,
                )
                + "\n"
            )

    # -------------------------
    # Summary
    # -------------------------

    print("\n=========================")
    print("COMBINATION COMPLETE")
    print("=========================")
    print(f"Files processed : {total_files}")
    print(f"Failed files    : {failed_files}")
    print(f"Total questions: {len(all_questions)}")
    print(f"JSON output     : {OUTPUT_JSON}")
    print(f"JSONL output    : {OUTPUT_JSONL}")


if __name__ == "__main__":
    main()