from __future__ import annotations

from core import SeniorityLevel, TopicSource
from retrieval.queries import QueryIntent
from retrieval.repository import RepositoryHit
from retrieval.selector import QuestionSelector


def intent(position: int, topic: str, source: TopicSource) -> QueryIntent:
    return QueryIntent(
        position=position,
        focus_topic=topic,
        node_id=None,
        source=source,
        priority=1.0,
        query=f"query {topic}",
        target_seniority=SeniorityLevel.JUNIOR,
    )


def hit(identifier: str, score: float) -> RepositoryHit:
    return RepositoryHit(
        id=identifier,
        question=f"Question {identifier}",
        answer="Answer",
        primary_topic="python",
        topics=("python",),
        seniority=("junior",),
        source_title="Source",
        source_url="https://example.test",
        section="",
        score=score,
    )


def test_selector_round_robins_deduplicates_and_merges_attribution() -> None:
    intents = [
        intent(0, "Python", TopicSource.PARTIAL_REQ),
        intent(1, "APIs", TopicSource.GAP_REQ),
    ]
    groups = [
        [hit("shared", 0.9), hit("python", 0.8)],
        [hit("shared", 0.7), hit("api", 0.6)],
    ]
    questions, covered, uncovered = QuestionSelector().select(intents, groups, limit=3)
    assert [question.id for question in questions] == ["shared", "api", "python"]
    assert questions[0].matched_focus_topics == ["Python", "APIs"]
    assert questions[0].focus_sources == [
        TopicSource.PARTIAL_REQ,
        TopicSource.GAP_REQ,
    ]
    assert covered == ["Python", "APIs"]
    assert uncovered == []


def test_selector_empty_focus_is_successful() -> None:
    assert QuestionSelector().select([], [], limit=10) == ([], [], [])
