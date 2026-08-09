from __future__ import annotations

from core import RetrievedQuestion, SeniorityLevel, TopicSource
from retrieval.search.queries import QueryIntent
from retrieval.database.repository import RepositoryHit


class QuestionSelector:
    def select(
        self,
        intents: list[QueryIntent],
        groups: list[list[RepositoryHit]],
        *,
        limit: int,
    ) -> tuple[list[RetrievedQuestion], list[str], list[str]]:
        if not intents or limit == 0:
            focuses = [intent.focus_topic for intent in intents]
            return [], [], focuses
        selected: list[RepositoryHit] = []
        selected_ids: set[str] = set()
        offsets = [0] * len(groups)
        while len(selected) < limit:
            progressed = False
            for group_index, group in enumerate(groups):
                while offsets[group_index] < len(group):
                    hit = group[offsets[group_index]]
                    offsets[group_index] += 1
                    if hit.id in selected_ids:
                        continue
                    selected.append(hit)
                    selected_ids.add(hit.id)
                    progressed = True
                    break
                if len(selected) == limit:
                    break
            if not progressed:
                break

        associations: dict[str, tuple[list[str], list[TopicSource]]] = {
            hit.id: ([], []) for hit in selected
        }
        for intent, group in zip(intents, groups, strict=True):
            for hit in group:
                if hit.id not in associations:
                    continue
                topics, sources = associations[hit.id]
                if intent.focus_topic not in topics:
                    topics.append(intent.focus_topic)
                if intent.source not in sources:
                    sources.append(intent.source)

        questions: list[RetrievedQuestion] = []
        for rank, hit in enumerate(selected, start=1):
            topics, sources = associations[hit.id]
            questions.append(
                RetrievedQuestion(
                    rank=rank,
                    id=hit.id,
                    question=hit.question,
                    answer=hit.answer,
                    primary_topic=hit.primary_topic,
                    topics=list(hit.topics),
                    seniority=[SeniorityLevel(value) for value in hit.seniority],
                    matched_focus_topics=topics,
                    focus_sources=sources,
                    selection_reason=(
                        "Selected by deterministic focus-order round robin from "
                        f"hybrid candidates for {', '.join(topics)}."
                    ),
                    source_title=hit.source_title,
                    source_url=hit.source_url,
                    section=hit.section,
                    score=hit.score,
                )
            )
        covered = [
            intent.focus_topic
            for intent in intents
            if any(
                intent.focus_topic in item.matched_focus_topics for item in questions
            )
        ]
        covered = list(dict.fromkeys(covered))
        uncovered = [
            intent.focus_topic
            for intent in intents
            if intent.focus_topic not in set(covered)
        ]
        return questions, covered, list(dict.fromkeys(uncovered))


__all__ = ["QuestionSelector"]
