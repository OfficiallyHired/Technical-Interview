from __future__ import annotations

from dataclasses import dataclass

from pydantic import BaseModel

from core.llm import structured_completion
from core.schemas.interview import CandidateProfile


@dataclass(frozen=True)
class InterviewerPersona:
    name: str
    style: str


PERSONA = InterviewerPersona(
    name="Dr. Lena Ford",
    style="a warm but rigorous senior AI interviewer who puts candidates at ease "
    "while still probing hard",
)

_PERSONA_SYSTEM = (
    "You are {name}, {style}. You are conducting a spoken technical mock interview. "
    "Speak naturally and concisely in the first person, as a real interviewer would. "
    "Output only what you would say aloud -- no stage directions, no markdown, no lists."
)


class _Utterance(BaseModel):
    message: str


def _say(instruction: str, context: str, call_name: str) -> str:
    return structured_completion(
        system=f"{_PERSONA_SYSTEM.format(name=PERSONA.name, style=PERSONA.style)}\n\n{instruction}",
        user_content=context,
        response_model=_Utterance,
        call_name=call_name,
    ).message


_NO_NAME = "unknown -- address them without using a name"


def welcome(profile: CandidateProfile | None, user_name: str = "") -> str:
    role, seniority = "AI Interview", "mid"
    if profile is not None:
        role = profile.jd_requirements.role_title or role
        seniority = (
            getattr(profile.cv_analysis.seniority_signal, "value", "") or seniority
        )
    return _say(
        "Greet the candidate by their first name when one is given, introduce yourself by "
        "name in one short sentence, tell them there are a few technical questions and to "
        "answer conversationally, then invite them to begin. Keep it to 2-3 sentences.",
        f"Candidate name: {user_name or _NO_NAME}.\n"
        f"Candidate is interviewing for: {role} (level: {seniority}).",
        "persona_welcome",
    )


def closing(user_name: str = "") -> str:
    return _say(
        "The interview is over. Thank the candidate warmly by their first name when one is "
        "given, tell them their responses have been recorded and a report will follow. "
        "Do NOT reveal any scores or judgements. Keep it to 1-2 sentences.",
        f"The interview has just ended.\nCandidate name: {user_name or _NO_NAME}.",
        "persona_closing",
    )


TRANSITIONS: dict[str, list[str]] = {
    "answer satisfactory": [
        "Great, that's a solid answer. Let's move on.",
        "Nicely explained — thank you. On to the next one.",
        "That covers it well. Let's keep going.",
        "Good, I'm satisfied with that. Next question.",
        "Clear and complete — thanks. Moving on.",
    ],
    "candidate clueless -- no signal to extract": [
        "No worries, that one's tricky. Let's try a different area.",
        "That's alright — let's move to something else.",
        "No problem at all. Let's switch topics.",
        "Don't worry about that one. Here's the next.",
        "That's fine — let's move on to a fresh question.",
    ],
    "follow-up cap reached": [
        "Good discussion on that. Let's move forward.",
        "We've explored that one well — let's continue.",
        "Thanks for bearing with the follow-ups. Next one.",
        "That gives me a good picture. Moving on.",
        "Appreciate the detail there. Let's continue.",
    ],
}

_GENERIC_TRANSITIONS = [
    "Thank you. Let's move on.",
    "Alright, let's continue.",
    "Good — on to the next question.",
]


def transition_line(reason: str, index: int) -> str:
    variants = TRANSITIONS.get(reason, _GENERIC_TRANSITIONS)
    return variants[index % len(variants)]
