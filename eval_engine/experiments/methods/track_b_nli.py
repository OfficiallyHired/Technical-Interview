"""B1 — NLI-based claim verifier.

Reuses the existing claim-decomposition step from the production pipeline, but
replaces the LLM intersect() with a pretrained NLI cross-encoder classifying
each candidate claim against each ground-truth claim.
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path
from typing import Any

from eval_engine.experiments.methods.base import BaseMethod, MethodResult, normalize_score

logger = logging.getLogger("experiments.methods.B1")

_MODELS_DIR = Path("D:/models")
_NLI_MODEL_PATH = _MODELS_DIR / "nli-deberta-v3-base"


class NLIVerifierMethod(BaseMethod):
    method_id = "B1"
    applicable_criteria = ["correctness", "completeness"]

    def __init__(
        self,
        nli_model_path: str | Path = _NLI_MODEL_PATH,
        decompose_llm: Any = None,
        entailment_threshold: float = 0.7,
        contradiction_threshold: float = 0.5,
    ) -> None:
        self._nli_model_path = str(nli_model_path)
        self._decompose_llm = decompose_llm
        self._entailment_threshold = entailment_threshold
        self._contradiction_threshold = contradiction_threshold
        self._nli_model = None

    def _ensure_nli_model(self) -> None:
        if self._nli_model is not None:
            return
        from sentence_transformers import CrossEncoder
        logger.info("Loading NLI cross-encoder from %s", self._nli_model_path)
        self._nli_model = CrossEncoder(self._nli_model_path)

    async def _decompose_text(self, text: str) -> list[dict[str, str]]:
        """Decompose text into atomic claims using the production decompose function."""
        # Add src to path so we can import the production code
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

    def _classify_pairs(
        self, candidate_claims: list[dict], gt_claims: list[dict]
    ) -> list[dict[str, Any]]:
        """Classify each candidate claim against each GT claim using NLI.

        NLI model outputs [contradiction, entailment, neutral] logits.
        """
        self._ensure_nli_model()
        assert self._nli_model is not None

        assessments = []
        matched_gt_ids: set[str] = set()

        for c_claim in candidate_claims:
            if not gt_claims:
                assessments.append({
                    "answer_claim_id": c_claim["id"],
                    "category": "unverified",
                    "matched_reference_claim_id": None,
                    "nli_scores": {},
                })
                continue

            # Build pairs: (gt_claim, candidate_claim) — NLI convention: premise, hypothesis
            pairs = [(gt["text"], c_claim["text"]) for gt in gt_claims]
            scores = self._nli_model.predict(pairs)  # shape: (n_gt, 3)

            best_entailment_score = -1.0
            best_entailment_idx = -1
            best_contradiction_score = -1.0
            best_contradiction_idx = -1

            pair_scores = {}
            for i, (gt, score_triple) in enumerate(zip(gt_claims, scores)):
                # score_triple: [contradiction, entailment, neutral]
                contra, entail, neutral = float(score_triple[0]), float(score_triple[1]), float(score_triple[2])
                pair_scores[gt["id"]] = {
                    "contradiction": round(contra, 4),
                    "entailment": round(entail, 4),
                    "neutral": round(neutral, 4),
                }
                if entail > best_entailment_score:
                    best_entailment_score = entail
                    best_entailment_idx = i
                if contra > best_contradiction_score:
                    best_contradiction_score = contra
                    best_contradiction_idx = i

            # Decision logic
            if (
                best_entailment_score >= self._entailment_threshold
                and gt_claims[best_entailment_idx]["id"] not in matched_gt_ids
            ):
                category = "matched"
                ref_id = gt_claims[best_entailment_idx]["id"]
                matched_gt_ids.add(ref_id)
            elif best_contradiction_score >= self._contradiction_threshold:
                category = "contradicted"
                ref_id = gt_claims[best_contradiction_idx]["id"]
            elif best_entailment_score < 0.3 and best_contradiction_score < 0.3:
                # Low relevance across all GT claims — likely irrelevant
                category = "irrelevant"
                ref_id = None
            else:
                category = "unverified"
                ref_id = None

            assessments.append({
                "answer_claim_id": c_claim["id"],
                "category": category,
                "matched_reference_claim_id": ref_id,
                "nli_scores": pair_scores,
            })

        return assessments

    async def score(
        self,
        question: str,
        ground_truth: str,
        answer: str,
        criterion: str,
        **kwargs: Any,
    ) -> MethodResult:
        start = time.perf_counter()

        gt_claims = kwargs.get("gt_claims")
        answer_claims = kwargs.get("answer_claims")
        
        # Step 1: Decompose both texts into claims (reuses production code) if not provided
        if gt_claims is None or answer_claims is None:
            try:
                gt_claims = await self._decompose_text(ground_truth)
                answer_claims = await self._decompose_text(answer)
            except Exception as e:
                elapsed_ms = (time.perf_counter() - start) * 1000
                return MethodResult(
                    error=f"Decomposition failed: {e}",
                    latency_ms=round(elapsed_ms, 2),
                    model_name=f"nli-deberta-v3-base + decompose_llm",
                )

        # Step 2: NLI classification
        assessments = self._classify_pairs(answer_claims, gt_claims)

        elapsed_ms = (time.perf_counter() - start) * 1000

        # Step 3: Compute precision (correctness) and recall (completeness)
        matched = sum(1 for a in assessments if a["category"] == "matched")
        contradicted = sum(1 for a in assessments if a["category"] == "contradicted")
        irrelevant = sum(1 for a in assessments if a["category"] == "irrelevant")
        unverified = sum(1 for a in assessments if a["category"] == "unverified")

        if criterion == "correctness":
            # Precision: matched / (matched + contradicted), excluding unverified & irrelevant
            denom = matched + contradicted
            ratio = matched / denom if denom > 0 else 0.0
            raw = round(ratio * 5.0, 4)
        elif criterion == "completeness":
            # Recall: fraction of GT claims matched
            matched_gt_ids = {
                a["matched_reference_claim_id"]
                for a in assessments
                if a["category"] == "matched" and a["matched_reference_claim_id"]
            }
            total_gt = len(gt_claims)
            covered = sum(1 for c in gt_claims if c["id"] in matched_gt_ids)
            ratio = covered / total_gt if total_gt > 0 else 0.0
            raw = round(ratio * 5.0, 4)
        else:
            raw = 0.0

        return MethodResult(
            score_raw=raw,
            score_normalized=round(normalize_score(raw, 0.0, 5.0), 4),
            raw_output=(
                f"NLI verifier: {matched} matched, {contradicted} contradicted, "
                f"{irrelevant} irrelevant, {unverified} unverified"
            ),
            intermediate={
                "gt_claims": gt_claims,
                "answer_claims": answer_claims,
                "assessments": assessments,
                "matched": matched,
                "contradicted": contradicted,
                "irrelevant": irrelevant,
                "unverified": unverified,
            },
            model_name="cross-encoder/nli-deberta-v3-base",
            temperature=0.0,
            prompt_tokens=None,
            completion_tokens=None,
            estimated_cost_usd=None,
            latency_ms=round(elapsed_ms, 2),
        )
