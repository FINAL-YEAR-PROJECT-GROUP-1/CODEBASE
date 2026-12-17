"""Final multi-objective ranking of fully evaluated candidates.

Pipeline order (see `finalize_ranking`)
    DP -> backtracking -> hard-constraint evaluation -> RNA structure -> ML prediction -> Pareto analysis.
Ranking runs last, so every objective it uses has already been computed for complete sequences.

Hard constraints versus objectives
    Hard constraints (translation, valid codons, stop-codon policy, GC range and windows, prohibited motifs,
    allowed codons) decide whether a candidate may appear at all. A candidate that failed one is removed before
    any objective is looked at, whatever its scores. The objectives below only order candidates that already
    satisfy every constraint, and a hard-constraint name is rejected as an objective.

Objectives (all maximised; a candidate set must have a finite value for an objective for it to be used)
    usage_suitability  codon usage suitability for the host (0-1)
    gc_suitability     closeness of GC% to the middle of the target interval (0-1)
    rna_suitability    closeness of MFE per nucleotide to the configured interval (only when one is set)
    ml_score           the ML-predicted target, oriented so larger is better (only usable predictions)
    cai                optional: Codon Adaptation Index (strongly related to usage_suitability, so not a default)
    Objectives that are unavailable for any candidate are skipped and reported, never guessed.

What the result does and does not say
    Non-dominated (Pareto) candidates cannot be beaten on every objective by another candidate in the pool.
    The result never names a universally best sequence: which non-dominated candidate is preferable depends
    on the objectives and the weights the user chooses. Optional weights give a preference order over
    min-max normalised scores; the normalisation is relative to the pool being ranked.

The search is approximate
    The DP keeps a bounded archive per state and the candidate pool is limited in size, so only a subset of
    all sequences that encode the protein was generated and ranked. The front is the front of that pool, not
    of the whole search space, and truncation (when it happened) is reported in the result notes.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

from core.candidate_manager import Candidate, codon_distance
from core.pareto_optimizer import dominates, non_dominated_sort
from core.sequence_evaluator import HARD_CONSTRAINTS, EvaluationSettings, evaluate_candidates

KNOWN_OBJECTIVES = (
    "usage_suitability",
    "gc_suitability",
    "rna_suitability",
    "five_prime_mfe",
    "log_score_host2",
    "usage_suitability_host2",
    "cai_host2",
    "ml_score",
    "cai",
)  # all maximised
DEFAULT_OBJECTIVES = ("usage_suitability", "gc_suitability", "rna_suitability", "ml_score")
SORT_MODES = ("pareto", "weighted")

APPROXIMATION_NOTE = (
    "The search is bounded by per-state archive limits and a candidate-pool limit, so only a subset of the "
    "possible sequences was generated and ranked. The Pareto front below is the front of that pool only: the "
    "result is approximate and other sequences may exist that were never examined."
)
EXACT_SEARCH_NOTE = (
    "Exact search ran with uncapped DP archives and candidate pool: no archive or pool limit truncated "
    "non-dominated DP solutions for the configured constraints and objectives."
)


@dataclass(frozen=True)
class RankingSettings:
    objectives: tuple[str, ...] = DEFAULT_OBJECTIVES
    # Unlisted active objectives get weight 1.0. Weights apply to min-max normalised scores.
    weights: Optional[dict[str, float]] = None
    sort_by: str = "pareto"  # "pareto": front first, then weighted score; "weighted": weighted score first
    min_codon_distance: int = 0  # diversity filter: min differing codons between kept candidates
    top_k: Optional[int] = None
    # True (default): only candidates that were evaluated and passed every hard constraint are ranked.
    # False still excludes candidates that failed a constraint, but also ranks ones never evaluated.
    require_evaluation: bool = True

    def __post_init__(self) -> None:
        for name in self.objectives:
            if name in HARD_CONSTRAINTS:
                raise ValueError(f"'{name}' is a hard constraint, not an objective: constraints decide validity only")
        unknown = set(self.objectives) - set(KNOWN_OBJECTIVES)
        if unknown:
            raise ValueError(f"unknown objective(s): {sorted(unknown)}")
        if len(set(self.objectives)) != len(self.objectives):
            raise ValueError("objectives must not repeat")
        if self.weights:
            bad = set(self.weights) - set(KNOWN_OBJECTIVES)
            if bad:
                raise ValueError(f"unknown weight key(s): {sorted(bad)}")
            if any(not math.isfinite(w) or w < 0 for w in self.weights.values()):
                raise ValueError("weights must be finite and non-negative")
        if self.sort_by not in SORT_MODES:
            raise ValueError(f"sort_by must be one of {SORT_MODES}")
        if self.min_codon_distance < 0 or (self.top_k is not None and self.top_k < 1):
            raise ValueError("min_codon_distance must be >= 0 and top_k >= 1")


@dataclass(frozen=True)
class SearchLimits:
    """The bounds that made the search approximate, for reporting alongside the ranking."""

    archive_limit: Optional[int] = None
    archive_truncated: bool = False  # the DP dropped non-dominated records to respect the archive limit
    pool_limit: Optional[int] = None
    pool_truncated: bool = False  # the candidate pool dropped candidates to respect its limit
    near_duplicates_skipped: int = 0
    exact_search: bool = False

    @classmethod
    def from_runs(cls, dp_result=None, manager=None) -> "SearchLimits":
        """Read the limits from a DPResult and/or a CandidateManager (either may be omitted)."""
        report = getattr(manager, "report", None)
        near_dups = getattr(report, "near_duplicates_skipped", 0) if report else 0
        archive_trunc = bool(dp_result.approximate) if dp_result is not None else False
        pool_trunc = bool(getattr(manager, "truncated", False))
        exact = (
            dp_result is not None
            and manager is not None
            and dp_result.settings.archive_limit is None
            and not archive_trunc
            and not pool_trunc
            and near_dups == 0
        )
        return cls(
            archive_limit=dp_result.settings.archive_limit if dp_result is not None else None,
            archive_truncated=archive_trunc,
            pool_limit=getattr(manager, "pool_limit", None),
            pool_truncated=pool_trunc,
            near_duplicates_skipped=near_dups,
            exact_search=exact,
        )


@dataclass
class RankingResult:
    ranked: list[Candidate] = field(default_factory=list)  # in preference order, not "best first"
    front: list[Candidate] = field(default_factory=list)  # non-dominated candidates among `ranked`
    n_candidates: int = 0  # candidates that entered the Pareto analysis
    n_non_dominated: int = 0  # non-dominated in the whole analysed pool (before diversity / top_k trimming)
    active_objectives: tuple[str, ...] = ()
    skipped_objectives: dict[str, str] = field(default_factory=dict)
    removed_by_diversity: int = 0
    rejected: list[Candidate] = field(default_factory=list)  # failed a hard constraint or never evaluated
    messages: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)  # approximation and interpretation notes
    statement: str = ""  # what the front does and does not show
    search_limits: Optional[SearchLimits] = None


def _available(c: Candidate, name: str) -> bool:
    v = c.scores.get(name)
    return v is not None and math.isfinite(v)


def _statement(n: int, n_front: int, objectives: tuple[str, ...]) -> str:
    if n == 0:
        return "No candidates were ranked."
    listed = ", ".join(objectives)
    if n_front == 1:
        return (
            f"One of {n} candidates is non-dominated on {listed}. That holds only for these objectives, the chosen "
            "weights and the bounded search; it does not make it the universally best sequence."
        )
    return (
        f"{n_front} of {n} candidates are non-dominated on {listed}: none of them is better than another on every "
        "objective, so no single candidate is universally best. The order shown reflects the chosen weights or "
        "Pareto rank only."
    )


def _limit_notes(limits: Optional[SearchLimits]) -> list[str]:
    if limits is not None and limits.exact_search:
        return [EXACT_SEARCH_NOTE]
    notes = [APPROXIMATION_NOTE]
    if limits is None:
        return notes
    if limits.archive_truncated:
        notes.append(f"The DP archive limit ({limits.archive_limit}) discarded non-dominated records.")
    if limits.pool_truncated:
        notes.append(f"The candidate-pool limit ({limits.pool_limit}) dropped candidates before ranking.")
    if limits.near_duplicates_skipped:
        notes.append(f"{limits.near_duplicates_skipped} near-identical candidate(s) were skipped for diversity.")
    return notes


def rank_candidates(
    candidates: list[Candidate],
    settings: Optional[RankingSettings] = None,
    search_limits: Optional[SearchLimits] = None,
) -> RankingResult:
    """Pareto-analyse and order evaluated candidates.

    Candidates that failed a hard constraint are removed first; no objective score can compensate for that.
    Objectives missing or non-finite for any remaining candidate are skipped and reported.
    """
    settings = settings or RankingSettings()
    result = RankingResult(search_limits=search_limits, notes=_limit_notes(search_limits))
    usable = []
    for c in candidates:
        flag = c.flags.get("valid")
        if flag is False or (settings.require_evaluation and flag is not True):
            result.rejected.append(c)
        else:
            usable.append(c)
    if result.rejected:
        result.messages.append(f"{len(result.rejected)} candidate(s) excluded: failed a hard constraint or not evaluated")
    candidates = usable
    result.n_candidates = len(candidates)
    if not candidates:
        result.statement = _statement(0, 0, ())
        return result

    active = []
    for name in settings.objectives:
        if all(_available(c, name) for c in candidates):
            active.append(name)
        else:
            result.skipped_objectives[name] = "not available for every candidate"
            result.messages.append(f"objective '{name}' skipped: not available for every candidate")
    if not active:
        raise ValueError(f"none of the requested objectives are available: {settings.objectives}")
    result.active_objectives = tuple(active)

    def vector(c: Candidate) -> tuple[float, ...]:
        return tuple(c.scores[n] for n in active)

    for rank, front in enumerate(non_dominated_sort(candidates, vector)):
        for c in front:
            c.flags["pareto_rank"] = rank
            c.flags["pareto_front"] = rank == 0
    vectors = {id(c): vector(c) for c in candidates}
    for c in candidates:
        c.flags["dominated_by_count"] = sum(dominates(vectors[id(o)], vectors[id(c)]) for o in candidates if o is not c)
    result.n_non_dominated = sum(1 for c in candidates if c.flags["pareto_front"])

    weights = {n: (settings.weights or {}).get(n, 1.0) for n in active}
    total = sum(weights.values())
    if total <= 0:
        raise ValueError("weights of the active objectives sum to zero")
    spans = {n: (min(c.scores[n] for c in candidates), max(c.scores[n] for c in candidates)) for n in active}
    for c in candidates:
        norm = {n: (c.scores[n] - lo) / (hi - lo) if hi > lo else 1.0 for n, (lo, hi) in spans.items()}
        c.scores["weighted_score"] = sum(weights[n] * norm[n] for n in active) / total

    if settings.sort_by == "pareto":
        order = sorted(candidates, key=lambda c: (c.flags["pareto_rank"], -c.scores["weighted_score"], c.dna))
    else:
        order = sorted(candidates, key=lambda c: (-c.scores["weighted_score"], c.flags["pareto_rank"], c.dna))

    kept: list[Candidate] = []
    for c in order:
        if settings.min_codon_distance and any(
            codon_distance(c.dna, k.dna) < settings.min_codon_distance for k in kept
        ):
            result.removed_by_diversity += 1
            continue
        kept.append(c)
    if settings.top_k is not None:
        kept = kept[: settings.top_k]

    for i, c in enumerate(kept, 1):
        c.flags["rank"] = i
    result.ranked = kept
    result.front = [c for c in kept if c.flags["pareto_front"]]
    result.statement = _statement(len(candidates), result.n_non_dominated, result.active_objectives)
    return result


@dataclass
class FinalRanking:
    result: RankingResult
    valid: list[Candidate] = field(default_factory=list)
    rejected: list[tuple[Candidate, list[str]]] = field(default_factory=list)  # (candidate, reasons)
    messages: list[str] = field(default_factory=list)


def finalize_ranking(
    candidates: list[Candidate],
    usage,
    detector,
    evaluation_settings: EvaluationSettings,
    ranking_settings: Optional[RankingSettings] = None,
    rna_settings: object = None,
    ml_scorer: object = None,
    host: Optional[str] = None,
    search_limits: Optional[SearchLimits] = None,
    allow_out_of_domain: bool = False,
) -> FinalRanking:
    """Run the last stages in order: hard constraints, RNA, ML, then the final Pareto analysis.

    `ml_scorer` is an `ml.ml_scorer.MLScorer` (or anything with `annotate_candidates(candidates, host, ...)`).
    It only ever sees candidates that passed every hard constraint, after their RNA data was added.
    """
    out = FinalRanking(result=RankingResult())
    valid, rejected = evaluate_candidates(candidates, usage, detector, evaluation_settings, rna_settings)
    out.valid, out.rejected = valid, rejected
    if rejected:
        out.messages.append(f"{len(rejected)} candidate(s) rejected by hard constraints")
    if ml_scorer is not None and host and valid:
        ml_scorer.annotate_candidates(valid, host, allow_out_of_domain)
    elif ml_scorer is None:
        out.messages.append("ML scoring skipped: no usable model")
    out.result = rank_candidates(valid, ranking_settings, search_limits)
    out.messages.extend(out.result.messages)
    return out
