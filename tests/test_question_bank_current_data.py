from __future__ import annotations

from collections import Counter

from question_bank.configuration import DeduplicationConfig
from question_bank.grouping import build_duplicate_groups
from question_bank.ingestion import prepare_dataset


def test_current_dataset_acceptance_counts() -> None:
    config = DeduplicationConfig()
    dataset = prepare_dataset(config, write=False)
    assert dataset.source_manifest["source_file_count"] == 137
    assert dataset.source_manifest["question_file_count"] == 136
    assert len(dataset.records) == 6_662
    assert dataset.validation_report["duplicate_ids"] == []
    assert dataset.validation_report["publication_ineligible_records"] == 28

    result = build_duplicate_groups(dataset.records, {}, config)
    sizes = Counter(len(group.member_record_keys) for group in result.groups)
    assert sum(size > 1 for size in sizes.elements()) == 791
    assert len(dataset.records) - len(result.groups) == 795
    canonical = {
        group.canonical_record_key for group in result.groups
    }
    by_key = {record.record_key: record for record in dataset.records}
    assert sum(not by_key[key].publication_eligible for key in canonical) == 25
    assert sum(by_key[key].publication_eligible for key in canonical) == 5_842
