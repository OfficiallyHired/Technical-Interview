import json
from collections import Counter


def verify():
    with open("data/evaluation_test.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    with open("data/ai_interview_questions_free.json", "r", encoding="utf-8") as f:
        orig = json.load(f)

    orig_topics = [s["subcategory_name"] for s in orig["subcategories"]]

    assert len(data) == 67, f"Expected 67 items, got {len(data)}"
    topics = [x["topic"] for x in data]
    assert set(topics) == set(orig_topics), "Topics mismatch!"

    all_categories = []
    ans3_categories = []
    for item in data:
        assert len(item["mock_answers"]) == 3, (
            f"Expected 3 mock answers in {item['topic']}, got {len(item['mock_answers'])}"
        )
        assert item["question"], f"Missing question in {item['topic']}"
        assert item["ground_truth"], f"Missing ground_truth in {item['topic']}"

        ans_ids = [ans["id"] for ans in item["mock_answers"]]
        assert ans_ids == ["Ans 1", "Ans 2", "Ans 3"], (
            f"Incorrect answer IDs in {item['topic']}: {ans_ids}"
        )

        for ans in item["mock_answers"]:
            assert ans["id"] and ans["category"] and ans["text"], (
                f"Invalid answer in {item['topic']}"
            )
            all_categories.append(ans["category"])

        ans3 = item["mock_answers"][2]
        ans3_categories.append(ans3["category"])

    criteria = ["Depth", "Coherence", "Clarity", "Correctness", "Completeness"]
    for criterion in criteria:
        for level in range(1, 6):
            target = f"{criterion} Level {level}"
            matches = [c for c in ans3_categories if c.startswith(target)]
            assert len(matches) >= 2, (
                f"Missing or insufficient coverage for '{target}': found {len(matches)}"
            )

    print("SUCCESS: All assertions passed!")
    print(f"Total topics: {len(data)}")
    print(f"Total mock answers: {len(all_categories)} (exactly 3 per topic)")
    print(f"Ans 3 coverage: 5 criteria x 5 levels verified (at least 2-3 questions per level)")

    print("\nAns 3 Criteria & Level Distribution:")
    for cat, count in sorted(Counter(ans3_categories).items()):
        print(f"  - {cat}: {count}")


if __name__ == "__main__":
    verify()

