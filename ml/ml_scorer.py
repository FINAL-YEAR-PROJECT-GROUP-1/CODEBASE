"""Scoring complete candidate sequences with the trained model.

ML scores only complete, reconstructed candidates, after the DP and the hard-constraint evaluation. It takes no
part in choosing codons: the DP never imports this package (a test enforces that).

What a prediction carries
    candidate_id, the predicted target (in the units and meaning stored in the model metadata), the host,
    whether the host was in the training data, whether every feature lay inside the training range, the
    model version, and warnings. `usable` is True only for a prediction that is safe to feed ranking:
    the host was trained on and (unless allowed) every feature is in range. Only usable predictions are
    written to `candidate.scores['ml_score']`, which is the ranking objective; the raw prediction is always
    kept in `ml_score_raw` so nothing is hidden. Candidates that failed a hard constraint are never scored.

Missing or unusable models are reported, not raised, by `load_scorer` and `model_status`: the optimizer
works without ML and the UI can show why ML is unavailable.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional, Union

import pandas as pd

from core.candidate_manager import Candidate
from core.validator import STOP, normalize_sequence
from ml import model_validator as mv
from ml.feature_extractor import FeatureError, FeatureExtractor, align_frame


@dataclass(frozen=True)
class ModelStatus:
    available: bool
    message: str
    model_version: Optional[str] = None
    model_type: Optional[str] = None
    target_semantics: Optional[str] = None
    trained_hosts: tuple[str, ...] = ()
    biological_validation_complete: bool = False
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class MLApplicabilityReport:
    """Pre-run ML applicability summary derived from saved model metadata without scoring."""

    model_exists: bool
    model_message: str
    supported_hosts: tuple[str, ...]
    host: str
    host_supported: bool
    protein_length_aa: int
    domain_min_aa: Optional[int]
    domain_max_aa: Optional[int]
    length_in_domain: Optional[bool]
    will_execute: bool
    will_affect_ranking: bool
    action: str  # "execute" | "execute_raw_only_out_of_domain" | "skip"
    reason: str


@dataclass(frozen=True)
class MLPrediction:
    candidate_id: str
    score: Optional[float]  # the model's predicted target; None if the candidate was not scored
    host: str
    supported_host: bool  # the host appeared in the training data
    in_domain: bool  # supported host and every feature inside the training range
    usable: bool  # safe to feed ranking (see module docstring)
    target_semantics: str
    model_version: str
    higher_is_better: bool = True
    warnings: tuple[str, ...] = ()
    std: Optional[float] = None  # ensemble tree disagreement (e.g. RandomForest std across trees)
    confidence: Optional[float] = None  # 1 / (1 + std) in (0, 1] when ensemble uncertainty is available

    @property
    def ranking_score(self) -> Optional[float]:
        """The prediction oriented so that larger is better, as ranking expects."""
        if self.score is None:
            return None
        return self.score if self.higher_is_better else -self.score


def model_status(
    model_path: Union[str, Path, None] = None, metadata_path: Union[str, Path, None] = None
) -> ModelStatus:
    """Is a valid model on disk? Reads the metadata and checks the file hash; never unpickles the model."""
    model_path = Path(model_path) if model_path else mv.DEFAULT_MODEL_PATH
    try:
        meta = mv.load_metadata(metadata_path)
    except mv.ModelError as exc:
        return ModelStatus(False, f"{exc}; ML scoring is unavailable (the optimizer works without it)")
    if not model_path.is_file():
        return ModelStatus(False, f"model file not found: {model_path}; ML scoring is unavailable")
    if mv.sha256_file(model_path) != meta.model_sha256:
        return ModelStatus(False, f"{model_path.name} does not match its metadata hash; it will not be loaded")
    notes = [] if meta.biological_validation_complete else ["biological validation is incomplete"]
    return ModelStatus(
        True, f"model {meta.model_version} ({meta.model_type}) available", meta.model_version, meta.model_type,
        meta.target_semantics, tuple(sorted(meta.trained_hosts)), meta.biological_validation_complete, tuple(notes),
    )


def check_ml_applicability(
    protein_or_length: Union[str, int],
    host: str,
    ml_enabled: bool = True,
    allow_out_of_domain: bool = False,
    model_path: Union[str, Path, None] = None,
    metadata_path: Union[str, Path, None] = None,
) -> MLApplicabilityReport:
    """Determine before running optimization whether ML will execute, run raw-only, or be skipped."""
    if isinstance(protein_or_length, int):
        length_aa = max(0, protein_or_length)
    else:
        length_aa = len(normalize_sequence(str(protein_or_length)).rstrip(STOP))

    disk = model_status(model_path, metadata_path)
    if not disk.available:
        return MLApplicabilityReport(
            model_exists=False,
            model_message=disk.message,
            supported_hosts=(),
            host=host,
            host_supported=False,
            protein_length_aa=length_aa,
            domain_min_aa=None,
            domain_max_aa=None,
            length_in_domain=None,
            will_execute=False,
            will_affect_ranking=False,
            action="skip",
            reason=disk.message,
        )

    meta = mv.load_metadata(metadata_path)
    supported_hosts = tuple(sorted(meta.trained_hosts))
    host_supported = host in meta.trained_hosts

    ranges = meta.training_domain.get("feature_ranges", {}) if isinstance(meta.training_domain, dict) else {}
    codon_range = ranges.get("length_codons")
    if isinstance(codon_range, (list, tuple)) and len(codon_range) == 2:
        min_aa: Optional[int] = int(round(float(codon_range[0])))
        max_aa: Optional[int] = int(round(float(codon_range[1])))
    else:
        nt_range = ranges.get("length_nt")
        if isinstance(nt_range, (list, tuple)) and len(nt_range) == 2:
            min_aa = int(round(float(nt_range[0]) / 3.0))
            max_aa = int(round(float(nt_range[1]) / 3.0))
        else:
            min_aa, max_aa = None, None

    length_in_domain: Optional[bool] = (
        (min_aa <= length_aa <= max_aa) if (min_aa is not None and max_aa is not None) else None
    )

    if not ml_enabled:
        return MLApplicabilityReport(
            model_exists=True,
            model_message=disk.message,
            supported_hosts=supported_hosts,
            host=host,
            host_supported=host_supported,
            protein_length_aa=length_aa,
            domain_min_aa=min_aa,
            domain_max_aa=max_aa,
            length_in_domain=length_in_domain,
            will_execute=False,
            will_affect_ranking=False,
            action="skip",
            reason="ML scoring disabled in optimization settings.",
        )

    if not host_supported:
        return MLApplicabilityReport(
            model_exists=True,
            model_message=disk.message,
            supported_hosts=supported_hosts,
            host=host,
            host_supported=False,
            protein_length_aa=length_aa,
            domain_min_aa=min_aa,
            domain_max_aa=max_aa,
            length_in_domain=length_in_domain,
            will_execute=False,
            will_affect_ranking=False,
            action="skip",
            reason=f"Host {host!r} is outside the ML model's trained hosts {list(supported_hosts)}.",
        )

    if length_in_domain is False and not allow_out_of_domain:
        return MLApplicabilityReport(
            model_exists=True,
            model_message=disk.message,
            supported_hosts=supported_hosts,
            host=host,
            host_supported=True,
            protein_length_aa=length_aa,
            domain_min_aa=min_aa,
            domain_max_aa=max_aa,
            length_in_domain=False,
            will_execute=True,
            will_affect_ranking=False,
            action="execute_raw_only_out_of_domain",
            reason=(
                f"Protein length ({length_aa} aa) is outside the ML training domain [{min_aa}, {max_aa}] aa: "
                "ML will compute `ml_score_raw` for inspection, but `ml_score` will be excluded from ranking unless out-of-domain override is enabled."
            ),
        )

    if length_in_domain is False and allow_out_of_domain:
        return MLApplicabilityReport(
            model_exists=True,
            model_message=disk.message,
            supported_hosts=supported_hosts,
            host=host,
            host_supported=True,
            protein_length_aa=length_aa,
            domain_min_aa=min_aa,
            domain_max_aa=max_aa,
            length_in_domain=False,
            will_execute=True,
            will_affect_ranking=True,
            action="execute",
            reason=(
                f"Protein length ({length_aa} aa) is outside the ML training domain [{min_aa}, {max_aa}] aa, "
                "and out-of-domain override is enabled: ML will score candidates and include `ml_score` in ranking with warnings."
            ),
        )

    return MLApplicabilityReport(
        model_exists=True,
        model_message=disk.message,
        supported_hosts=supported_hosts,
        host=host,
        host_supported=True,
        protein_length_aa=length_aa,
        domain_min_aa=min_aa,
        domain_max_aa=max_aa,
        length_in_domain=length_in_domain,
        will_execute=True,
        will_affect_ranking=True,
        action="execute",
        reason=f"ML will execute and contribute `ml_score` to ranking (host supported; {length_aa} aa inside [{min_aa}, {max_aa}] aa domain).",
    )


class MLScorer:
    """A loaded model bound to a feature extractor whose schema it has been checked against."""

    def __init__(self, loaded: mv.LoadedModel, extractor: FeatureExtractor):
        mv.require_compatible(loaded.metadata, extractor, loaded.model)  # FeatureMismatchError if they disagree
        self.model: Any = loaded.model
        self.metadata = loaded.metadata
        self.extractor = extractor
        self.load_warnings = tuple(loaded.warnings)

    @classmethod
    def load(
        cls,
        extractor: FeatureExtractor,
        model_path: Union[str, Path, None] = None,
        metadata_path: Union[str, Path, None] = None,
    ) -> "MLScorer":
        """Load and validate; raises ModelNotFoundError, ModelValidationError or FeatureMismatchError."""
        return cls(mv.load_model(model_path, metadata_path), extractor)

    @property
    def status(self) -> ModelStatus:
        m = self.metadata
        warnings = list(self.load_warnings)
        if not m.biological_validation_complete:
            warnings.append("biological validation is incomplete")
        return ModelStatus(
            True, f"model {m.model_version} ({m.model_type}) loaded", m.model_version, m.model_type,
            m.target_semantics, tuple(sorted(m.trained_hosts)), m.biological_validation_complete, tuple(warnings),
        )

    def _prediction(
        self, cid: str, host: str, score: Optional[float], supported: bool, in_domain: bool,
        usable: bool, warnings: list[str], std: Optional[float] = None, confidence: Optional[float] = None,
    ) -> MLPrediction:
        m = self.metadata
        return MLPrediction(
            cid, score, host, supported, in_domain, usable, m.target_semantics, m.model_version,
            m.higher_is_better, tuple(warnings), std, confidence,
        )

    def _ensemble_stds(self, frame: pd.DataFrame) -> Optional[list[float]]:
        """Per-row standard deviation across trees when the underlying model exposes `estimators_`."""
        import numpy as np

        named = getattr(self.model, "named_steps", None)
        if named and "model" in named:
            est = named["model"]
            X = named["impute"].transform(frame) if "impute" in named else frame.to_numpy()
        else:
            est = self.model
            X = frame.to_numpy()
        trees = getattr(est, "estimators_", None)
        if not trees or not isinstance(trees, (list, tuple)):
            return None
        # RandomForestRegressor has 1D estimators_; GradientBoostingRegressor has 2D ndarray of estimators.
        if not hasattr(trees[0], "predict"):
            return None
        preds = np.column_stack([t.predict(X) for t in trees])
        return [float(s) for s in np.std(preds, axis=1)]

    def score_candidates(
        self, candidates: Iterable[Candidate], host: str, allow_out_of_domain: bool = False
    ) -> list[MLPrediction]:
        """Predict the target for complete candidates. One MLPrediction per candidate, in input order."""
        cands = list(candidates)
        for c in cands:
            if not isinstance(c, Candidate):
                raise TypeError(
                    f"ML scores complete Candidate objects only, got {type(c).__name__}; partial DP records "
                    "must be reconstructed and validated first"
                )
        results: dict[int, MLPrediction] = {}
        rows, row_index, features_by_index = [], [], {}
        for i, c in enumerate(cands):
            if c.flags.get("valid") is False:
                results[i] = self._prediction(c.id, host, None, False, False, False,
                                              ["not scored: the candidate failed a hard constraint"])
                continue
            try:
                feats = self.extractor.extract(c.dna, host, c.protein)
            except FeatureError as exc:
                results[i] = self._prediction(c.id, host, None, False, False, False, [f"not scored: {exc}"])
                continue
            rows.append(feats)
            row_index.append(i)
            features_by_index[i] = feats
        if rows:
            frame = align_frame(pd.DataFrame(rows, columns=list(self.extractor.feature_names)), self.extractor.schema)
            predictions = self.model.predict(frame)
            stds = self._ensemble_stds(frame)
            for pos, (i, value) in enumerate(zip(row_index, predictions)):
                c = cands[i]
                domain = mv.check_domain(self.metadata, host, features_by_index[i])
                warnings = list(domain.warnings)
                score = float(value)
                std = stds[pos] if stds is not None and math.isfinite(stds[pos]) else None
                conf = (1.0 / (1.0 + std)) if std is not None else None
                if not math.isfinite(score):
                    results[i] = self._prediction(c.id, host, None, domain.host_supported, False, False,
                                                  warnings + ["not scored: the model returned a non-finite value"])
                    continue
                usable = domain.host_supported and (domain.in_domain or allow_out_of_domain)
                if domain.host_supported and not domain.in_domain and not allow_out_of_domain:
                    warnings.append("prediction not used for ranking: outside the training domain")
                results[i] = self._prediction(
                    c.id, host, score, domain.host_supported, domain.in_domain, usable, warnings, std, conf
                )
        return [results[i] for i in range(len(cands))]

    def annotate_candidates(
        self, candidates: Iterable[Candidate], host: str, allow_out_of_domain: bool = False
    ) -> list[MLPrediction]:
        """Score candidates and record the results on them (see the module docstring for what is written)."""
        cands = list(candidates)
        predictions = self.score_candidates(cands, host, allow_out_of_domain)
        for c, p in zip(cands, predictions):
            if p.score is not None:
                c.scores["ml_score_raw"] = p.score
            if p.std is not None and p.confidence is not None:
                c.scores["ml_std"] = p.std
                c.scores["ml_confidence"] = p.confidence
            if p.usable and p.ranking_score is not None:
                c.scores["ml_score"] = p.ranking_score
            c.flags.update(ml_usable=p.usable, ml_supported_host=p.supported_host, ml_in_domain=p.in_domain,
                           ml_warnings=list(p.warnings), ml_model_version=p.model_version,
                           ml_target_semantics=p.target_semantics)
        return predictions


def load_scorer(
    extractor: FeatureExtractor,
    model_path: Union[str, Path, None] = None,
    metadata_path: Union[str, Path, None] = None,
) -> tuple[Optional[MLScorer], ModelStatus]:
    """Load the scorer if possible. Never raises for model problems: returns (None, status) instead."""
    try:
        scorer = MLScorer.load(extractor, model_path, metadata_path)
    except mv.ModelNotFoundError as exc:
        return None, ModelStatus(False, f"{exc}; ML scoring is unavailable (the optimizer works without it)")
    except mv.FeatureMismatchError as exc:
        return None, ModelStatus(False, f"the model is incompatible with the current feature extractor: {exc}")
    except mv.ModelError as exc:
        return None, ModelStatus(False, f"the model cannot be used: {exc}")
    return scorer, scorer.status


def annotate_with_ml(
    scorer: Optional[MLScorer],
    candidates: Iterable[Candidate],
    host: str,
    allow_out_of_domain: bool = False,
) -> tuple[list[MLPrediction], Optional[str]]:
    """Annotate when a scorer exists; otherwise leave the candidates untouched and say so."""
    if scorer is None:
        return [], "ML scoring skipped: no usable model"
    return scorer.annotate_candidates(candidates, host, allow_out_of_domain), None
