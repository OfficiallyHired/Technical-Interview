"""B2 — QA-based factuality (QAGS/QuestEval-style).

Generate questions from each ground-truth claim, answer them against both
ground truth and candidate answer, compare. Agreement rate ≈ correctness,
coverage rate ≈ completeness.
"""

from __future__ import annotations

import logging
import re
import sys
import time
from pathlib import Path
from typing import Any

from eval_engine.experiments.methods.base import BaseMethod, MethodResult, normalize_score

logger = logging.getLogger("experiments.methods.B2")

_MODELS_DIR = Path("D:/models")
_QG_MODEL_PATH = _MODELS_DIR / "t5-base-qg-hl"
_QA_MODEL_PATH = _MODELS_DIR / "roberta-base-squad2"


def _f1_token_overlap(pred: str, gold: str) -> float:
    """Token-level F1 between two answer strings."""
    pred_tokens = set(pred.lower().split())
    gold_tokens = set(gold.lower().split())
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = pred_tokens & gold_tokens
    if not common:
        return 0.0
    precision = len(common) / len(pred_tokens)
    recall = len(common) / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


class QAFactualityMethod(BaseMethod):
    method_id = "B2"
    applicable_criteria = ["correctness", "completeness"]

    def __init__(
        self,
        qg_model_path: str | Path = _QG_MODEL_PATH,
        qa_model_path: str | Path = _QA_MODEL_PATH,
        decompose_llm: Any = None,
        answer_agreement_threshold: float = 0.4,
    ) -> None:
        self._qg_model_path = str(qg_model_path)
        self._qa_model_path = str(qa_model_path)
        self._decompose_llm = decompose_llm
        self._answer_agreement_threshold = answer_agreement_threshold
        self._qg_pipeline = None
        self._qa_pipeline = None

    def _ensure_models(self) -> None:
        if self._qg_pipeline is not None:
            return
        from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM, AutoModelForQuestionAnswering

        logger.info("Loading QG model from %s", self._qg_model_path)
        qg_tokenizer = AutoTokenizer.from_pretrained(self._qg_model_path, use_fast=False)
        qg_model = AutoModelForSeq2SeqLM.from_pretrained(self._qg_model_path)
        self._qg_pipeline = pipeline("text2text-generation", model=qg_model, tokenizer=qg_tokenizer)

        logger.info("Loading QA model from %s", self._qa_model_path)
        self._qa_pipeline = pipeline("question-answering", model=self._qa_model_path)

    async def _decompose_text(self, text: str) -> list[dict[str, str]]:
        """Decompose text into claims using the production pipeline."""
        repo_root = Path(__file__).resolve().parents[3]
        src_path = str(repo_root / "src")
        if src_path not in sys.path:
            sys.path.insert(0, src_path)

        from evaluation.claims import decompose

        if self._decompose_llm is not None:
            claims = await decompose(text, self._decompose_llm)
        else:
            claims = await decompose(text)
        return [{"id": c.id, "text": c.text} for c in claims]

    def _generate_question(self, claim_text: str) -> str:
        """Generate a question from a claim using the QG model.

        The t5-base-qg-hl model expects input like:
        "The capital of France is <hl> Paris <hl>."
        We highlight the last noun-phrase-like segment as the answer.
        """
        assert self._qg_pipeline is not None

        # Simple heuristic: highlight the last significant phrase (after last verb-like word)
        words = claim_text.split()
        if len(words) <= 3:
            highlighted = f"<hl> {claim_text} <hl>"
        else:
            # Highlight roughly the last third of the claim
            split_point = max(1, len(words) * 2 // 3)
            prefix = " ".join(words[:split_point])
            suffix = " ".join(words[split_point:])
            highlighted = f"{prefix} <hl> {suffix} <hl>"

        result = self._qg_pipeline(highlighted, max_length=64, num_beams=4)
        question = result[0]["generated_text"].strip()
        return question

    def _answer_question(self, question: str, context: str) -> dict[str, Any]:
        """Answer a question given a context using the QA model."""
        assert self._qa_pipeline is not None

        if not context.strip():
            return {"answer": "", "score": 0.0, "answerable": False}

        try:
            result = self._qa_pipeline(question=question, context=context)
            answer = result["answer"].strip()
            qa_score = float(result["score"])
            # RoBERTa-base-squad2 returns "" or low score for unanswerable
            answerable = bool(answer) and qa_score > 0.01
            return {"answer": answer, "score": qa_score, "answerable": answerable}
        except Exception as e:
            logger.warning("QA failed for question '%s': %s", question[:50], e)
            return {"answer": "", "score": 0.0, "answerable": False}

    async def score(
        self,
        question: str,
        ground_truth: str,
        answer: str,
        criterion: str,
        **kwargs: Any,
    ) -> MethodResult:
        self._ensure_models()
        start = time.perf_counter()

        gt_claims = kwargs.get("gt_claims")
        
        # Step 1: Decompose ground truth into claims if not provided
        if gt_claims is None:
            try:
                gt_claims = await self._decompose_text(ground_truth)
            except Exception as e:
                elapsed_ms = (time.perf_counter() - start) * 1000
                return MethodResult(
                    error=f"GT decomposition failed: {e}",
                    latency_ms=round(elapsed_ms, 2),
                    model_name="t5-base-qg-hl + roberta-base-squad2",
                )

        if not gt_claims:
            elapsed_ms = (time.perf_counter() - start) * 1000
            return MethodResult(
                score_raw=0.0,
                score_normalized=0.0,
                raw_output="No claims extracted from ground truth",
                latency_ms=round(elapsed_ms, 2),
                model_name="t5-base-qg-hl + roberta-base-squad2",
            )

        # Step 2: Generate questions from GT claims
        qa_results = []
        for claim in gt_claims:
            gen_question = self._generate_question(claim["text"])

            # Step 3: Answer using ground truth context
            gt_answer = self._answer_question(gen_question, ground_truth)

            # Step 4: Answer using candidate answer context
            cand_answer = self._answer_question(gen_question, answer)

            # Step 5: Compare answers
            if gt_answer["answerable"] and cand_answer["answerable"]:
                f1 = _f1_token_overlap(cand_answer["answer"], gt_answer["answer"])
                agrees = f1 >= self._answer_agreement_threshold
            elif not gt_answer["answerable"] and not cand_answer["answerable"]:
                f1 = 1.0
                agrees = True
            else:
                f1 = 0.0
                agrees = False

            qa_results.append({
                "claim_id": claim["id"],
                "claim_text": claim["text"],
                "generated_question": gen_question,
                "gt_answer": gt_answer,
                "cand_answer": cand_answer,
                "f1": round(f1, 4),
                "agrees": agrees,
                "cand_answerable": cand_answer["answerable"],
            })

        elapsed_ms = (time.perf_counter() - start) * 1000

        # Compute scores
        total_questions = len(qa_results)
        agreeing = sum(1 for r in qa_results if r["agrees"])
        answerable_from_cand = sum(1 for r in qa_results if r["cand_answerable"])

        if criterion == "correctness":
            # Agreement rate among answerable questions
            answerable_pairs = [r for r in qa_results if r["gt_answer"]["answerable"] and r["cand_answer"]["answerable"]]
            if answerable_pairs:
                ratio = sum(1 for r in answerable_pairs if r["agrees"]) / len(answerable_pairs)
            else:
                ratio = 0.0
            raw = round(ratio * 5.0, 4)
        elif criterion == "completeness":
            # Coverage: fraction of GT questions answerable from candidate
            ratio = answerable_from_cand / total_questions if total_questions > 0 else 0.0
            raw = round(ratio * 5.0, 4)
        else:
            raw = 0.0

        return MethodResult(
            score_raw=raw,
            score_normalized=round(normalize_score(raw, 0.0, 5.0), 4),
            raw_output=(
                f"QAGS: {agreeing}/{total_questions} agree, "
                f"{answerable_from_cand}/{total_questions} answerable from candidate"
            ),
            intermediate={
                "gt_claims": gt_claims,
                "qa_results": qa_results,
                "total_questions": total_questions,
                "agreeing": agreeing,
                "answerable_from_candidate": answerable_from_cand,
            },
            model_name="t5-base-qg-hl + roberta-base-squad2",
            temperature=0.0,
            prompt_tokens=None,
            completion_tokens=None,
            estimated_cost_usd=None,
            latency_ms=round(elapsed_ms, 2),
        )
