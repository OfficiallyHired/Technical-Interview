from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from question_bank.candidates import pair_id
from question_bank.configuration import DeduplicationConfig
from question_bank.io import sha256_json
from question_bank.models import (
    AdjudicatedDecision,
    DuplicateGroup,
    PreparedRecord,
    ReviewDecision,
    ReviewLabel,
)
from question_bank.normalization import exact_matching_text
from question_bank.representatives import select_representative

FinalDecision = ReviewDecision | AdjudicatedDecision


class _DSU:
    def __init__(self, values: Sequence[str]) -> None:
        self.parent = {value: value for value in values}

    def find(self, value: str) -> str:
        if self.parent[value] != value:
            self.parent[value] = self.find(self.parent[value])
        return self.parent[value]

    def union(self, left: str, right: str) -> None:
        left_root, right_root = self.find(left), self.find(right)
        if left_root != right_root:
            self.parent[max(left_root, right_root)] = min(left_root, right_root)


@dataclass(frozen=True, slots=True)
class GroupingResult:
    groups: tuple[DuplicateGroup, ...]
    pending_semantic_groups: tuple[DuplicateGroup, ...]
    closure_pair_ids: tuple[str, ...]
    blocked_pair_ids: tuple[str, ...]


def _components(dsu: _DSU, keys: Sequence[str]) -> list[list[str]]:
    values: dict[str, list[str]] = defaultdict(list)
    for key in keys:
        values[dsu.find(key)].append(key)
    return [sorted(members) for _, members in sorted(values.items())]


def _make_group(
    members: Sequence[str],
    records_by_key: Mapping[str, PreparedRecord],
    config: DeduplicationConfig,
    *,
    preferred: Sequence[str] = (),
    decision_sources: Sequence[str] = (),
    pending: Sequence[str] = (),
    blocked: Sequence[str] = (),
    finalized: bool = True,
) -> DuplicateGroup:
    representative = select_representative(
        [records_by_key[key] for key in members],
        human_preferred_keys=preferred,
        source_priority=config.source_priority,
        answer_min_chars=config.answer_min_chars,
        answer_max_chars=config.answer_max_chars,
    )
    ordered = sorted(members)
    return DuplicateGroup(
        group_id=sha256_json({"members": ordered}),
        canonical_record_key=representative.record_key,
        member_record_keys=ordered,
        decision_sources=sorted(set(decision_sources)),
        pending_closure_pair_ids=sorted(set(pending)),
        blocked_pair_ids=sorted(set(blocked)),
        finalized=finalized,
    )


def build_duplicate_groups(
    records: Sequence[PreparedRecord],
    decisions: Mapping[str, FinalDecision],
    config: DeduplicationConfig,
    *,
    pair_endpoints: Mapping[str, tuple[str, str]] | None = None,
) -> GroupingResult:
    keys = sorted(record.record_key for record in records)
    by_key = {record.record_key: record for record in records}
    exact = _DSU(keys)
    by_matching: dict[str, list[str]] = defaultdict(list)
    for record in records:
        by_matching[exact_matching_text(record.display_question)].append(record.record_key)
    for matching_keys in by_matching.values():
        for key in matching_keys[1:]:
            exact.union(matching_keys[0], key)
    exact_components = _components(exact, keys)
    exact_root = {key: exact.find(key) for key in keys}

    semantic = _DSU(sorted({exact.find(key) for key in keys}))
    duplicate_decisions: list[FinalDecision] = []
    for decision in decisions.values():
        if decision.label is not ReviewLabel.DUPLICATE:
            continue
        # Pair IDs are resolved back to endpoints through the deterministic catalog below.
        duplicate_decisions.append(decision)
    endpoints = dict(pair_endpoints or {})
    missing = set(decisions) - set(endpoints)
    if missing:
        raise ValueError(
            "Final decisions require their pair-evidence endpoints; missing: "
            + ", ".join(sorted(missing)[:5])
        )
    for decision in duplicate_decisions:
        left, right = endpoints.get(decision.pair_id, (None, None))
        if left is None or right is None:
            raise ValueError(f"Decision references an unknown pair: {decision.pair_id}")
        semantic.union(exact_root[left], exact_root[right])

    proposed_super: dict[str, set[str]] = defaultdict(set)
    for root in sorted(set(exact_root.values())):
        proposed_super[semantic.find(root)].add(root)

    finalized: list[DuplicateGroup] = []
    pending_groups: list[DuplicateGroup] = []
    all_pending: set[str] = set()
    all_blocked: set[str] = set()
    consumed_exact_roots: set[str] = set()
    exact_members_by_root = {exact.find(group[0]): group for group in exact_components}

    for super_roots in proposed_super.values():
        if len(super_roots) == 1:
            continue
        members = sorted(
            key for root in super_roots for key in exact_members_by_root[root]
        )
        preferred = sorted(
            {
                decision.preferred_record_key
                for decision in decisions.values()
                if decision.label is ReviewLabel.DUPLICATE
                and decision.pair_id in endpoints
                and endpoints[decision.pair_id][0] in members
                and endpoints[decision.pair_id][1] in members
                and decision.preferred_record_key is not None
            }
        )
        provisional = select_representative(
            [by_key[key] for key in members],
            source_priority=config.source_priority,
            answer_min_chars=config.answer_min_chars,
            answer_max_chars=config.answer_max_chars,
        )
        pending: set[str] = set()
        blocked: set[str] = set()
        sources: set[str] = set()
        for member in members:
            if member == provisional.record_key:
                continue
            if exact_matching_text(by_key[member].display_question) == exact_matching_text(
                provisional.display_question
            ):
                sources.add("normalized_exact")
                continue
            identifier = pair_id(provisional.record_key, member)
            current_decision = decisions.get(identifier)
            if current_decision is None or current_decision.label is ReviewLabel.UNCERTAIN:
                pending.add(identifier)
            elif current_decision.label is ReviewLabel.NOT_DUPLICATE:
                blocked.add(identifier)
            else:
                sources.add(f"human:{identifier}")
        for identifier, decision in decisions.items():
            candidate_endpoints = endpoints.get(identifier)
            if (
                candidate_endpoints
                and candidate_endpoints[0] in members
                and candidate_endpoints[1] in members
                and decision.label is ReviewLabel.NOT_DUPLICATE
            ):
                blocked.add(identifier)
        if pending or blocked:
            pending_groups.append(
                _make_group(
                    members,
                    by_key,
                    config,
                    decision_sources=sorted(sources),
                    pending=sorted(pending),
                    blocked=sorted(blocked),
                    finalized=False,
                )
            )
            all_pending.update(pending)
            all_blocked.update(blocked)
            continue
        finalized.append(
            _make_group(
                members,
                by_key,
                config,
                preferred=preferred,
                decision_sources=sorted(sources),
            )
        )
        consumed_exact_roots.update(super_roots)

    for root, members in sorted(exact_members_by_root.items()):
        if root in consumed_exact_roots:
            continue
        finalized.append(
            _make_group(
                members,
                by_key,
                config,
                decision_sources=["normalized_exact"] if len(members) > 1 else ["singleton"],
            )
        )
    finalized.sort(key=lambda group: group.canonical_record_key)
    pending_groups.sort(key=lambda group: group.group_id)
    return GroupingResult(
        groups=tuple(finalized),
        pending_semantic_groups=tuple(pending_groups),
        closure_pair_ids=tuple(sorted(all_pending)),
        blocked_pair_ids=tuple(sorted(all_blocked)),
    )


__all__ = ["FinalDecision", "GroupingResult", "build_duplicate_groups"]
