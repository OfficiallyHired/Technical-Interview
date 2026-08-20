from __future__ import annotations

import random
from collections import Counter, defaultdict, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from question_bank.candidates import pair_id
from question_bank.configuration import BenchmarkStrata
from question_bank.models import CandidateSource, PairEvidence, PreparedRecord

BENCHMARK_SELECTION_POLICY = "informative-stratified-v3"

_LEXICAL_PREFIXES = ("fuzzy_", "tfidf_")
_SEMANTIC_PREFIXES = ("embedding_",)
_BOUNDARY_BANDS = ("very_high", "high", "middle", "low", "very_low")


@dataclass(frozen=True, slots=True)
class BenchmarkPair:
    pair_id: str
    left_record_key: str
    right_record_key: str
    stratum: str
    selection_reason: str = ""


def _sources(item: PairEvidence, prefixes: tuple[str, ...]) -> list[CandidateSource]:
    return [
        source
        for source in item.candidate_sources
        if source.method.startswith(prefixes)
    ]


def _rrf_score(item: PairEvidence, *, rrf_k: int = 60) -> float:
    return sum(1.0 / (rrf_k + source.rank) for source in item.candidate_sources)


def _family_rank_strength(item: PairEvidence, prefixes: tuple[str, ...]) -> float:
    values = [1.0 / source.rank for source in _sources(item, prefixes)]
    return max(values, default=0.0)


def _question_signal(item: PairEvidence) -> float:
    values = [
        float(value)
        for name, value in item.features.items()
        if value is not None
        and (
            name in {"fuzzy_ratio", "token_sort_ratio", "token_jaccard"}
            or name.startswith(_LEXICAL_PREFIXES + _SEMANTIC_PREFIXES)
        )
    ]
    return max(values, default=0.0)


def _topic_key(record: PreparedRecord) -> str:
    primary = record.raw.get("primary_topic")
    if isinstance(primary, str) and primary.strip():
        return primary.strip().casefold()
    topics = record.raw.get("topics")
    if isinstance(topics, list):
        values = sorted(
            value.strip().casefold()
            for value in topics
            if isinstance(value, str) and value.strip()
        )
        if values:
            return values[0]
    return "<missing-topic>"


def _diversity_key(
    item: PairEvidence,
    records_by_key: Mapping[str, PreparedRecord],
) -> tuple[tuple[str, str], tuple[str, str]]:
    left = records_by_key[item.left_record_key]
    right = records_by_key[item.right_record_key]
    topics = tuple(sorted((_topic_key(left), _topic_key(right))))
    sources = tuple(sorted((left.source_directory, right.source_directory)))
    return topics, sources


def _select_diverse(
    candidates: Sequence[tuple[PairEvidence, str]],
    *,
    count: int,
    stratum: str,
    records_by_key: Mapping[str, PreparedRecord],
    used_pair_ids: set[str],
    record_counts: Counter[str],
    max_pairs_per_record: int,
) -> list[BenchmarkPair]:
    if count == 0:
        return []
    reason_buckets: dict[
        str,
        dict[tuple[tuple[str, str], tuple[str, str]], deque[tuple[PairEvidence, str]]],
    ] = {}
    for item, reason in candidates:
        if item.pair_id in used_pair_ids:
            continue
        key = _diversity_key(item, records_by_key)
        reason_buckets.setdefault(reason, {}).setdefault(key, deque()).append((item, reason))

    selected: list[BenchmarkPair] = []
    queues_by_reason = {
        reason: deque(buckets.values())
        for reason, buckets in sorted(reason_buckets.items())
    }
    while len(selected) < count:
        progressed = False
        for reason, reason_queues in queues_by_reason.items():
            queue_count = len(reason_queues)
            for _ in range(queue_count):
                queue = reason_queues.popleft()
                chosen: PairEvidence | None = None
                while queue:
                    item, _ = queue.popleft()
                    if item.pair_id in used_pair_ids:
                        continue
                    if (
                        record_counts[item.left_record_key] >= max_pairs_per_record
                        or record_counts[item.right_record_key] >= max_pairs_per_record
                    ):
                        continue
                    chosen = item
                    break
                if queue:
                    reason_queues.append(queue)
                if chosen is None:
                    continue
                selected.append(
                    BenchmarkPair(
                        chosen.pair_id,
                        chosen.left_record_key,
                        chosen.right_record_key,
                        stratum,
                        reason,
                    )
                )
                used_pair_ids.add(chosen.pair_id)
                record_counts[chosen.left_record_key] += 1
                record_counts[chosen.right_record_key] += 1
                progressed = True
                break
            if len(selected) == count:
                break
        if not progressed:
            break
    if len(selected) != count:
        raise ValueError(
            f"Not enough diverse pairs to fill benchmark stratum {stratum}: "
            f"needed {count}, selected {len(selected)} with a "
            f"{max_pairs_per_record}-pairs-per-record cap"
        )
    return selected


def _exact_candidates(evidence: Sequence[PairEvidence]) -> list[tuple[PairEvidence, str]]:
    return [
        (item, "normalized_exact_control")
        for item in sorted(
            (value for value in evidence if value.exact_match),
            key=lambda value: value.pair_id,
        )
    ]


def _is_high_consensus(item: PairEvidence) -> bool:
    return (
        not item.exact_match
        and not item.guards
        and len(_sources(item, _LEXICAL_PREFIXES)) >= 2
        and len(_sources(item, _SEMANTIC_PREFIXES)) >= 2
    )


def _high_consensus_candidates(
    evidence: Sequence[PairEvidence],
) -> list[tuple[PairEvidence, str]]:
    values = [item for item in evidence if _is_high_consensus(item)]
    values.sort(
        key=lambda item: (
            -len(item.candidate_sources),
            -_rrf_score(item),
            -float(item.features.get("answer_similarity") or 0.0),
            item.pair_id,
        )
    )
    return [(item, "lexical_and_semantic_multi_method_agreement") for item in values]


def _semantic_only_candidates(
    evidence: Sequence[PairEvidence],
) -> list[tuple[PairEvidence, str]]:
    values = [
        item
        for item in evidence
        if not item.exact_match
        and not item.guards
        and _sources(item, _SEMANTIC_PREFIXES)
        and not _sources(item, _LEXICAL_PREFIXES)
    ]
    values.sort(
        key=lambda item: (
            -len(_sources(item, _SEMANTIC_PREFIXES)),
            -_rrf_score(item),
            -_question_signal(item),
            item.pair_id,
        )
    )
    return [(item, "semantic_retrieval_without_lexical_nomination") for item in values]


def _lexical_only_candidates(
    evidence: Sequence[PairEvidence],
) -> list[tuple[PairEvidence, str]]:
    values = [
        item
        for item in evidence
        if not item.exact_match
        and not item.guards
        and _sources(item, _LEXICAL_PREFIXES)
        and not _sources(item, _SEMANTIC_PREFIXES)
    ]
    values.sort(
        key=lambda item: (
            -len(_sources(item, _LEXICAL_PREFIXES)),
            -_rrf_score(item),
            -_question_signal(item),
            item.pair_id,
        )
    )
    return [(item, "lexical_retrieval_without_semantic_nomination") for item in values]


def _guarded_candidates(evidence: Sequence[PairEvidence]) -> list[tuple[PairEvidence, str]]:
    values = [item for item in evidence if not item.exact_match and item.guards]
    values.sort(
        key=lambda item: (
            -len(item.candidate_sources),
            -_rrf_score(item),
            -_question_signal(item),
            item.pair_id,
        )
    )
    return [(item, f"guard:{guard}") for guard in sorted({g for item in values for g in item.guards}) for item in values if guard in item.guards]


def _boundary_candidates(evidence: Sequence[PairEvidence]) -> list[tuple[PairEvidence, str]]:
    eligible = [
        item
        for item in evidence
        if not item.exact_match
        and not item.guards
        and _sources(item, _LEXICAL_PREFIXES)
        and _sources(item, _SEMANTIC_PREFIXES)
        and not _is_high_consensus(item)
    ]
    by_retrieval_strength = sorted(eligible, key=lambda item: (-_rrf_score(item), item.pair_id))
    band_by_pair: dict[str, str] = {}
    for index, item in enumerate(by_retrieval_strength):
        band_index = min(
            len(_BOUNDARY_BANDS) - 1,
            index * len(_BOUNDARY_BANDS) // max(1, len(by_retrieval_strength)),
        )
        band_by_pair[item.pair_id] = _BOUNDARY_BANDS[band_index]

    def disagreements(item: PairEvidence) -> tuple[float, float]:
        lexical = _family_rank_strength(item, _LEXICAL_PREFIXES)
        semantic = _family_rank_strength(item, _SEMANTIC_PREFIXES)
        answer = float(item.features.get("answer_similarity") or 0.0)
        return abs(lexical - semantic), abs(_question_signal(item) - answer)

    rank_gap_values = sorted(
        eligible,
        key=lambda item: (
            -disagreements(item)[0],
            -len(item.candidate_sources),
            item.pair_id,
        ),
    )
    answer_gap_values = sorted(
        eligible,
        key=lambda item: (
            -disagreements(item)[1],
            -len(item.candidate_sources),
            item.pair_id,
        ),
    )
    result: list[tuple[PairEvidence, str]] = []
    for reason, values in (
        ("lexical_semantic_rank_disagreement", rank_gap_values),
        ("question_answer_disagreement", answer_gap_values),
    ):
        result.extend(
            (item, f"{reason}:{band_by_pair[item.pair_id]}")
            for item in values
        )
    return result


def _random_negative_pairs(
    records: Sequence[PreparedRecord],
    *,
    count: int,
    seed: int,
    excluded_pair_ids: set[str],
    used_pair_ids: set[str],
    record_counts: Counter[str],
    max_pairs_per_record: int,
) -> list[BenchmarkPair]:
    if count == 0:
        return []
    keys = sorted(record.record_key for record in records)
    rng = random.Random(seed)
    selected: list[BenchmarkPair] = []
    attempts = 0
    maximum_attempts = max(10_000, count * 10_000)
    while len(selected) < count:
        attempts += 1
        if attempts > maximum_attempts:
            raise RuntimeError(
                "Could not sample enough random-negative pairs outside the candidate pool "
                f"with a {max_pairs_per_record}-pairs-per-record cap"
            )
        left, right = sorted(rng.sample(keys, 2))
        identifier = pair_id(left, right)
        if identifier in excluded_pair_ids or identifier in used_pair_ids:
            continue
        if record_counts[left] >= max_pairs_per_record or record_counts[right] >= max_pairs_per_record:
            continue
        used_pair_ids.add(identifier)
        record_counts[left] += 1
        record_counts[right] += 1
        selected.append(
            BenchmarkPair(
                identifier,
                left,
                right,
                "random_negative",
                "uniform_pair_outside_candidate_pool",
            )
        )
    return selected


def build_benchmark_pool(
    evidence: Sequence[PairEvidence],
    records: Sequence[PreparedRecord],
    strata: BenchmarkStrata,
    *,
    seed: int,
    max_pairs_per_record: int = 5,
) -> list[BenchmarkPair]:
    records_by_key = {record.record_key: record for record in records}
    evidence_pair_ids = {item.pair_id for item in evidence}
    used_pair_ids: set[str] = set()
    record_counts: Counter[str] = Counter()
    selected: list[BenchmarkPair] = []
    candidate_sets = (
        ("exact_control", strata.exact_control, _exact_candidates(evidence)),
        ("high_consensus", strata.high_consensus, _high_consensus_candidates(evidence)),
        ("semantic_only", strata.semantic_only, _semantic_only_candidates(evidence)),
        ("lexical_only", strata.lexical_only, _lexical_only_candidates(evidence)),
        (
            "guarded_hard_negative",
            strata.guarded_hard_negative,
            _guarded_candidates(evidence),
        ),
        (
            "boundary_disagreement",
            strata.boundary_disagreement,
            _boundary_candidates(evidence),
        ),
    )
    for stratum, count, candidates in candidate_sets:
        selected.extend(
            _select_diverse(
                candidates,
                count=count,
                stratum=stratum,
                records_by_key=records_by_key,
                used_pair_ids=used_pair_ids,
                record_counts=record_counts,
                max_pairs_per_record=max_pairs_per_record,
            )
        )
    selected.extend(
        _random_negative_pairs(
            records,
            count=strata.random_negative,
            seed=seed,
            excluded_pair_ids=evidence_pair_ids,
            used_pair_ids=used_pair_ids,
            record_counts=record_counts,
            max_pairs_per_record=max_pairs_per_record,
        )
    )
    if len(selected) != strata.total:
        raise AssertionError(
            f"Benchmark selection produced {len(selected)} pairs; expected {strata.total}"
        )
    return selected


class _DSU:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, value: str) -> str:
        self.parent.setdefault(value, value)
        if self.parent[value] != value:
            self.parent[value] = self.find(self.parent[value])
        return self.parent[value]

    def union(self, left: str, right: str) -> None:
        left_root, right_root = self.find(left), self.find(right)
        if left_root != right_root:
            self.parent[max(left_root, right_root)] = min(left_root, right_root)


def component_split(
    pairs: Sequence[BenchmarkPair], *, development_fraction: float = 0.4, seed: int
) -> dict[str, str]:
    dsu = _DSU()
    for item in pairs:
        dsu.union(item.left_record_key, item.right_record_key)
    components: dict[str, list[BenchmarkPair]] = defaultdict(list)
    for item in pairs:
        components[dsu.find(item.left_record_key)].append(item)
    ordered = list(components.values())
    random.Random(seed).shuffle(ordered)
    target = round(len(pairs) * development_fraction)
    development: set[str] = set()
    count = 0
    for component in ordered:
        if count < target:
            development.update(item.pair_id for item in component)
            count += len(component)
    return {item.pair_id: ("development" if item.pair_id in development else "test") for item in pairs}


def double_review_pair_ids(
    pairs: Sequence[BenchmarkPair],
    *,
    fraction: float,
    seed: int,
    force_pair_ids: set[str] | None = None,
) -> set[str]:
    rng = random.Random(seed)
    by_stratum: dict[str, list[str]] = defaultdict(list)
    for item in pairs:
        by_stratum[item.stratum].append(item.pair_id)
    result = set(force_pair_ids or ())
    for stratum in sorted(by_stratum):
        values = sorted(by_stratum[stratum])
        rng.shuffle(values)
        result.update(values[: round(len(values) * fraction)])
    return result


__all__ = [
    "BENCHMARK_SELECTION_POLICY",
    "BenchmarkPair",
    "build_benchmark_pool",
    "component_split",
    "double_review_pair_ids",
]
