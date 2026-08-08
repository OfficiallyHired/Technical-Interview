from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np

from retrieval.dedup.catalog import CatalogError, RecordCatalog
from retrieval.dedup.config import DedupConfig, DedupPaths, FEATURE_NAMES
from retrieval.dedup.models import CandidatePair, Decision


class CalibrationPending(CatalogError):
    def __init__(self, message: str, *, selected: int) -> None:
        super().__init__(message)
        self.selected = selected


@dataclass(frozen=True, slots=True)
class CalibrationResult:
    version: int
    threshold: float
    recall: float
    precision: float
    training_size: int
    positives: int
    negatives: int
    review_size: int


class DuplicateCalibrator:
    def __init__(
        self,
        catalog: RecordCatalog,
        paths: DedupPaths,
        config: DedupConfig,
    ) -> None:
        self.catalog = catalog
        self.paths = paths
        self.config = config

    def ensure_calibration_queue(self, batch_id: str) -> int:
        selected = self.catalog.candidates(batch_id, calibration=True)
        all_pairs = self.catalog.candidates(batch_id)
        decisions = self.catalog.decisions_for_batch(batch_id)
        selected_ids = {pair.pair_id for pair in selected}
        decided_selected = selected_ids & decisions.keys()
        pending_selected = selected_ids - decisions.keys()
        if not selected:
            target = self.config.calibration_initial_size
        elif pending_selected:
            # Do not make the visible queue grow while it still contains work.
            # This also trims queues created by older versions of the pipeline.
            target = max(
                self.config.calibration_initial_size,
                len(decided_selected),
            )
        else:
            target = len(selected) + self.config.calibration_extension_size
        target = min(target, self.config.calibration_max_size, len(all_pairs))
        chosen = set(decided_selected)

        def take(items: list[CandidatePair], count: int) -> None:
            added_here = 0
            for pair in items:
                if pair.pair_id in chosen:
                    continue
                chosen.add(pair.pair_id)
                added_here += 1
                if len(chosen) >= target or added_here >= count:
                    return

        forced = [pair for pair in all_pairs if pair.forced_reason]
        take(forced, target)
        take(all_pairs[: max(target // 2, 1)], max(target // 2, 1))
        hard_negatives = [
            pair
            for pair in all_pairs
            if pair.question_cosine >= 0.65
            and not pair.primary_topic_same
            and pair.topic_jaccard == 0.0
        ]
        take(hard_negatives, max(target // 4, 1))

        # Deterministic coverage of the whole score distribution.
        remaining = [pair for pair in all_pairs if pair.pair_id not in chosen]
        slots = target - len(chosen)
        if slots > 0 and remaining:
            positions = np.linspace(0, len(remaining) - 1, num=slots, dtype=int)
            take([remaining[int(position)] for position in positions], slots)

        self.catalog.replace_candidate_queue(
            batch_id,
            chosen,
            queue="calibration",
        )
        return len(chosen)

    def train(
        self,
        batch_id: str,
        *,
        force: bool = False,
        apply_to_batch: bool = True,
    ) -> CalibrationResult:
        incomplete = self.catalog.incomplete_lexical_feature_count()
        if incomplete:
            raise CatalogError(
                f"{incomplete} candidate pairs are missing lexical features; "
                "run `refresh-features` before calibration."
            )
        rows = self.catalog.connection.execute(
            """
            SELECT p.*, d.decision
            FROM candidate_pairs AS p
            JOIN decisions AS d ON d.pair_id = p.pair_id
            WHERE d.decision != 'unsure'
            ORDER BY p.batch_id, p.pair_id
            """
        ).fetchall()
        pairs = [self.catalog._candidate_from_row(row) for row in rows]
        labels = np.asarray(
            [1 if row["decision"] == Decision.DUPLICATE else 0 for row in rows],
            dtype=np.int64,
        )
        positives = int(labels.sum())
        negatives = int(len(labels) - positives)
        if not force and (
            positives < self.config.min_calibration_class
            or negatives < self.config.min_calibration_class
        ):
            selected = self.ensure_calibration_queue(batch_id)
            raise CalibrationPending(
                "Calibration needs at least "
                f"{self.config.min_calibration_class} duplicate and "
                f"{self.config.min_calibration_class} nonduplicate labels; "
                f"currently {positives} and {negatives}. Review the calibration "
                "queue, then run calibrate again.",
                selected=selected,
            )
        if positives < 2 or negatives < 2:
            raise CatalogError(
                "Calibration requires at least two duplicate and two nonduplicate labels"
            )

        try:
            import joblib
            from sklearn.linear_model import LogisticRegression
            from sklearn.model_selection import StratifiedKFold, cross_val_predict
            from sklearn.pipeline import Pipeline
            from sklearn.preprocessing import StandardScaler
        except ImportError as exc:
            raise RuntimeError(
                "scikit-learn and joblib are required for calibration. Run `uv sync`."
            ) from exc

        features = np.asarray([pair.features() for pair in pairs], dtype=np.float64)
        folds = min(5, positives, negatives)
        classifier = Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=1_000,
                        random_state=42,
                    ),
                ),
            ]
        )
        cross_validation = StratifiedKFold(
            n_splits=folds, shuffle=True, random_state=42
        )
        probabilities = cross_val_predict(
            classifier,
            features,
            labels,
            cv=cross_validation,
            method="predict_proba",
        )[:, 1]
        threshold, recall, precision = self._select_threshold(labels, probabilities)
        classifier.fit(features, labels)

        version = self._next_version()
        joblib.dump(classifier, self.paths.classifier)
        self._write_manifest(
            {
                "version": version,
                "feature_names": list(FEATURE_NAMES),
                "threshold": threshold,
                "recall": recall,
                "precision": precision,
                "training_size": len(labels),
                "positives": positives,
                "negatives": negatives,
                "model_name": self.config.model_name,
                "preprocessing_version": self.config.preprocessing_version,
            }
        )
        review_size = self.apply(batch_id) if apply_to_batch else 0
        self.catalog.set_metadata("classifier_training_size", str(len(labels)))
        return CalibrationResult(
            version=version,
            threshold=threshold,
            recall=recall,
            precision=precision,
            training_size=len(labels),
            positives=positives,
            negatives=negatives,
            review_size=review_size,
        )

    def apply(self, batch_id: str) -> int:
        incomplete = self.catalog.incomplete_lexical_feature_count(batch_id)
        if incomplete:
            raise CatalogError(
                f"{incomplete} candidate pairs are missing lexical features; "
                "run `refresh-features --batch {batch_id}` first."
            )
        classifier, manifest = self.load()
        threshold = float(manifest["threshold"])
        version = int(manifest["version"])
        pairs = self.catalog.candidates(batch_id)
        if not pairs:
            return 0
        features = np.asarray([pair.features() for pair in pairs], dtype=np.float64)
        probabilities = classifier.predict_proba(features)[:, 1]
        ordering = np.argsort(-probabilities)
        updates = [
            (
                float(probabilities[position]),
                rank,
                version,
                pairs[int(position)].pair_id,
            )
            for rank, position in enumerate(ordering, start=1)
        ]
        self.catalog.update_probabilities(updates)

        selected = {
            pair.pair_id
            for pair, probability in zip(pairs, probabilities, strict=True)
            if probability >= threshold or pair.forced_reason
        }
        # There is deliberately no fixed-size floor. Only classifier-positive
        # or deterministic exact-collision pairs become manual work.
        self.catalog.replace_candidate_queue(batch_id, selected, queue="review")
        return len(selected)

    def select_uncalibrated_review(self, batch_id: str) -> int:
        """Fallback queue used until a trained classifier exists."""
        pairs = self.catalog.candidates(batch_id)
        forced = [pair for pair in pairs if pair.forced_reason]
        chosen = {pair.pair_id for pair in forced}
        for pair in pairs:
            chosen.add(pair.pair_id)
            if len(chosen) >= min(self.config.initial_review_target, len(pairs)):
                break
        self.catalog.mark_candidate_flags(chosen, review=True)
        return len(chosen)

    def maybe_retrain(self, batch_id: str) -> CalibrationResult | None:
        current_size = int(self.catalog.get_metadata("classifier_training_size") or "0")
        row = self.catalog.connection.execute(
            "SELECT COUNT(*) AS count FROM decisions WHERE decision != 'unsure'"
        ).fetchone()
        available = int(row["count"])
        if available - current_size < self.config.retrain_label_increment:
            return None
        return self.train(batch_id, apply_to_batch=False)

    def load(self) -> tuple[Any, dict[str, Any]]:
        if (
            not self.paths.classifier.exists()
            or not self.paths.classifier_manifest.exists()
        ):
            raise CatalogError(
                "No calibrated duplicate classifier exists. Review the calibration "
                "queue and run `calibrate` first."
            )
        try:
            import joblib
        except ImportError as exc:
            raise RuntimeError("joblib is required to load the classifier") from exc
        classifier = joblib.load(self.paths.classifier)
        manifest = json.loads(
            self.paths.classifier_manifest.read_text(encoding="utf-8")
        )
        if manifest.get("feature_names") != list(FEATURE_NAMES):
            raise CatalogError(
                "The stored classifier feature schema is incompatible; recalibrate."
            )
        if (
            manifest.get("model_name") != self.config.model_name
            or manifest.get("preprocessing_version")
            != self.config.preprocessing_version
        ):
            raise CatalogError(
                "The stored classifier was trained with a different embedding or "
                "preprocessing version; recalibrate."
            )
        return classifier, manifest

    def exists(self) -> bool:
        return (
            self.paths.classifier.exists() and self.paths.classifier_manifest.exists()
        )

    def _next_version(self) -> int:
        if not self.paths.classifier_manifest.exists():
            return 1
        manifest = json.loads(
            self.paths.classifier_manifest.read_text(encoding="utf-8")
        )
        return int(manifest.get("version", 0)) + 1

    def _write_manifest(self, manifest: dict[str, Any]) -> None:
        temporary = self.paths.classifier_manifest.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        temporary.replace(self.paths.classifier_manifest)

    def _select_threshold(
        self, labels: np.ndarray, probabilities: np.ndarray
    ) -> tuple[float, float, float]:
        best: tuple[float, float, float] | None = None
        for threshold in sorted(set(float(value) for value in probabilities)):
            predicted = probabilities >= threshold
            true_positive = int(np.logical_and(predicted, labels == 1).sum())
            false_positive = int(np.logical_and(predicted, labels == 0).sum())
            false_negative = int(np.logical_and(~predicted, labels == 1).sum())
            recall = true_positive / max(true_positive + false_negative, 1)
            precision = true_positive / max(true_positive + false_positive, 1)
            if recall + 1e-12 < self.config.target_duplicate_recall:
                continue
            candidate = (precision, threshold, recall)
            if best is None or candidate > best:
                best = candidate
        if best is None:
            threshold = float(np.min(probabilities))
            return threshold, 1.0, float(labels.mean())
        precision, threshold, recall = best
        return threshold, recall, precision
