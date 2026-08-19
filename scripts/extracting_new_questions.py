import json
import re
from pathlib import Path


OLD_FILE = r"data\AI_QA_DS\AI_QA\ai_interview_questions_free.json"
NEW_FILE = r"data\AI_QA_DS\AI_QA\ai_interview_questions_free (2).json"
OUTPUT_FILE = r"missing_questions.json"

def normalize_question(text: str) -> str:
    """
    Normalize question text so small formatting differences
    do not cause false mismatches.
    """
    if not text:
        return ""

    text = text.lower().strip()

    # Collapse multiple spaces/newlines/tabs
    text = re.sub(r"\s+", " ", text)

    # Optional: remove surrounding punctuation differences
    text = text.rstrip(" ?.!")

    return text


def get_questions(data):
    """
    Flatten questions from:
        subcategories -> questions

    Also retain subcategory information.
    """
    questions = []

    for subcategory in data.get("subcategories", []):
        subcategory_name = subcategory.get("subcategory_name")
        subcategory_url = subcategory.get("url")

        for question in subcategory.get("questions", []):
            questions.append({
                "subcategory_name": subcategory_name,
                "subcategory_url": subcategory_url,
                **question
            })

    return questions


def main():
    with open(OLD_FILE, "r", encoding="utf-8") as f:
        old_data = json.load(f)

    with open(NEW_FILE, "r", encoding="utf-8") as f:
        new_data = json.load(f)

    old_questions = get_questions(old_data)
    new_questions = get_questions(new_data)

    print(f"Old questions: {len(old_questions)}")
    print(f"New questions: {len(new_questions)}")

    # Create a set for O(1) lookup
    old_question_texts = {
        normalize_question(q["question"])
        for q in old_questions
        if q.get("question")
    }

    missing_questions = [
        q
        for q in new_questions
        if normalize_question(q.get("question", "")) not in old_question_texts
    ]

    print(f"Missing questions found: {len(missing_questions)}")

    output = {
        "total_missing_questions": len(missing_questions),
        "questions": missing_questions
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(
            output,
            f,
            ensure_ascii=False,
            indent=2
        )

    print(f"Saved to: {Path(OUTPUT_FILE).resolve()}")


if __name__ == "__main__":
    main()