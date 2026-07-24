"""LLM-as-judge: hand the CV and the requirements to the model and take its verdicts.

The baseline that answers "why not just ask the model?", which is the first question
anyone asks about this architecture. It is given a good-faith prompt that states the
asymmetry rule outright and defines every status (see JUDGE_SYSTEM_PROMPT), because
beating a deliberately under-briefed model would prove nothing.

Two things separate it from the engine, and both are measurable rather than rhetorical.

It is not reproducible. Temperature is 0, which makes it *mostly* stable, not stable --
`--runs N` in scripts/evaluate.py counts how often identical inputs produce different
verdicts. The engine's flip count is zero by construction, proven in
tests/parsing/test_determinism.py.

It cannot show its work. A status arrives with a sentence of prose rather than a path
through a graph, so a disputed verdict cannot be audited, only re-litigated with the
model. The `reason` field is captured for inspection but never scored.

Responses are cached to disk by content hash so the confusion matrix is reproducible
across runs and re-running the harness costs nothing. The determinism experiment
bypasses that cache deliberately -- caching a non-deterministic process and then
reporting it as stable would be measuring the cache.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import Field

from core import (
    CVAnalysis,
    JDRequirements,
    MatchStatus,
    Settings,
    get_settings,
)
from core.llm import ChatModel, structured_completion
from core.prompts import JUDGE_SYSTEM_PROMPT, JUDGE_USER_PREFIX
from core.schemas.base import LLMResponse
from logs.logger import get_logger
from parsing.alignment.fallback import cv_corpus
from parsing.approaches._cache import CACHE_DIR
from parsing.approaches._text import requirement_text
from parsing.approaches.base import ApproachResult
from parsing.approaches.scoring import statuses_to_result

logger = get_logger("approaches")


class JudgedRequirement(LLMResponse):
    topic: str = Field(description="The requirement topic, copied back verbatim.")
    status: MatchStatus = Field(description="matched, partial, or gap.")
    reason: str = Field(
        default="", description="One sentence justifying the status from the CV."
    )


class JudgeVerdicts(LLMResponse):
    rows: list[JudgedRequirement] = Field(
        default_factory=list, description="One row per requirement, in the order given."
    )


def _prompt_key(cv_text: str, topics: list[str], model: str) -> str:
    digest = hashlib.sha256()
    for part in (model, cv_text, *topics):
        digest.update(part.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


@dataclass
class LLMJudgeApproach:
    name: str = "llm_judge"
    settings: Settings | None = None
    chat_model: ChatModel | None = None
    use_cache: bool = True
    calls: int = field(default=0, init=False)

    @property
    def _cache_file(self) -> Path:
        return CACHE_DIR / "llm_judge.json"

    def _load_cache(self) -> dict[str, dict[str, str]]:
        if not self.use_cache or not self._cache_file.exists():
            return {}
        try:
            return json.loads(self._cache_file.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning("judge cache unreadable (%s); ignoring", exc)
            return {}

    def _store(self, key: str, statuses: dict[str, str]) -> None:
        if not self.use_cache:
            return
        cache = self._load_cache()
        cache[key] = statuses
        self._cache_file.parent.mkdir(parents=True, exist_ok=True)
        self._cache_file.write_text(json.dumps(cache, indent=2), encoding="utf-8")

    def run(
        self, cv: CVAnalysis, jd: JDRequirements, cv_text: str = ""
    ) -> ApproachResult:
        topics = [requirement_text(requirement) for requirement in jd.requirements]
        if not topics:
            return ApproachResult(overall_score=None, statuses={})
        settings = self.settings or get_settings()
        document = cv_corpus(cv, cv_text)
        key = _prompt_key(document, topics, settings.llm_model)

        cached = self._load_cache().get(key)
        if cached is not None:
            statuses = {
                topic: MatchStatus(cached[topic]) for topic in topics if topic in cached
            }
            if len(statuses) == len(topics):
                return statuses_to_result(statuses, jd, settings)

        listing = "\n".join(f"- {topic}" for topic in topics)
        verdicts = structured_completion(
            system=JUDGE_SYSTEM_PROMPT,
            user_content=(
                f"{JUDGE_USER_PREFIX}\n\nCV:\n{document}\n\nREQUIREMENTS:\n{listing}"
            ),
            response_model=JudgeVerdicts,
            call_name="llm_judge",
            settings=settings,
            chat_model=self.chat_model,
        )
        self.calls += 1

        returned = {row.topic: row.status for row in verdicts.rows}
        # The model is asked to copy topics back verbatim, but a judge that drops or
        # renames a row must not silently score as a gap -- that would flatter the
        # engine. Missing rows are recorded as gap and logged loudly, because failing to
        # return a verdict IS the approach's failure and belongs in its numbers.
        missing = [topic for topic in topics if topic not in returned]
        if missing:
            logger.warning(
                "llm_judge returned no verdict for %d/%d requirements: %s",
                len(missing),
                len(topics),
                missing,
            )
        statuses = {topic: returned.get(topic, MatchStatus.GAP) for topic in topics}
        self._store(key, {topic: status.value for topic, status in statuses.items()})
        return statuses_to_result(statuses, jd, settings)


__all__ = ["JudgeVerdicts", "JudgedRequirement", "LLMJudgeApproach"]
