"""Multi-objective dynamic programming for codon optimisation.

Algorithm (`optimize`)
    1. Initialise one root state, StateKey.initial(automaton start), holding the root record.
    2. Treat each amino acid as a stage. For stage i, `build_stages` retrieves the synonymous codons
       allowed by the genetic code, the host table and the settings.
    3. For every live state and every codon of the stage (a transition):
         - advance the Aho-Corasick state and reject the transition if a prohibited motif ends in the codon;
         - add the codon's GC nucleotides and prune it if the final GC interval can no longer be met
           (exact suffix bounds);
         - if a sliding-window constraint is set, reject windows outside the limits and update the context.
    4. A surviving transition maps to a StateKey (i+1, g, q, m). States are reused: transitions that
       reach an existing key share its archive instead of creating a new state.
    5. For each predecessor record in the source archive a new record is built (cumulative log codon-usage
       score, rare-codon count, predecessor pointer, selected codon) and inserted into the target archive,
       which keeps only mutually non-dominated records (optionally capped; truncation is flagged).
    6. After the last stage the surviving records are returned; sequences are rebuilt by backtracking.

The DP uses only codon-usage statistics, GC and motif constraints. Machine learning is deliberately not part
of any transition: ML scores are applied after reconstruction, to complete sequences.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import count
import math
from time import perf_counter
from typing import Callable, NamedTuple, Optional

from .backtracking import ParetoRecord, reconstruct_dna, root_record
from .codon_mapper import synonymous_codons
from .codon_usage import CodonUsageTable
from .gc_analyzer import GCConstraint, gc_count, suffix_gc_bounds, window_context, windows_ok_after_codon
from .motif_detector import MotifDetector
from .pareto_optimizer import ArchiveMap
from .validator import STOP, normalize_sequence

DEFAULT_OBJECTIVES = ("log_score", "rare_codons")
OBJECTIVES = ("log_score", "rare_codons", "five_prime_mfe", "log_score_host2")


class StateKey(NamedTuple):
    """Identity of a DP state, the PRD key (i, g, q, m[, five_prime_prefix]). Immutable, hashable.

    Two partial sequences may share a state, and so compete on objectives only, when every future
    transition behaves identically for both. That requires all of:

    * position (i): the amino acid still to place, hence the allowed codons and remaining length;
    * gc (g): the final GC count is g plus the future codons' GC, so g decides whether the GC interval
      can still be met. Different g means different feasibility, so the paths cannot stand in for each other;
    * motif_state (m): the Aho-Corasick state encodes which prefix of each prohibited motif is pending.
      The same next codon can complete a motif from one state and not from another;
    * context (q): the trailing nucleotides a sliding-window GC check will still look at. It is empty when
      no window constraint is configured, so it never splits states needlessly, and at most window-1 nt long,
      so keys stay small;
    * five_prime_prefix: only non-empty when the 'five_prime_mfe' objective is active and position < k*
      (the opening ~30 nt window is still incomplete). Keeping distinct prefixes separate before k*
      guarantees partial sequences are never merged or discarded based on an incomplete 5' region. At k*,
      the opening window is folded once via ViennaRNA and five_prime_prefix resets to '' for all remaining stages.
    """

    position: int
    gc: int
    context: str
    motif_state: int
    five_prime_prefix: str = ""

    @classmethod
    def initial(cls, motif_state: int = 0) -> "StateKey":
        return cls(0, 0, "", motif_state, "")

    def advance(
        self, codon_gc: int, context: str, motif_state: int, five_prime_prefix: str = ""
    ) -> "StateKey":
        """Key after placing one codon with `codon_gc` GC nucleotides."""
        return StateKey(self.position + 1, self.gc + codon_gc, context, motif_state, five_prime_prefix)


class CodonChoice(NamedTuple):
    """One transition option at a stage, with everything the DP needs precomputed."""

    codon: str
    gc: int
    log_freq: float
    is_rare: int
    log_freq_host2: float = 0.0


@dataclass(frozen=True)
class DPSettings:
    gc_min: float = 40.0
    gc_max: float = 60.0
    window_size: Optional[int] = None  # nt; None disables sliding-window GC
    window_gc_min: Optional[float] = None  # default: gc_min
    window_gc_max: Optional[float] = None  # default: gc_max
    archive_limit: Optional[int] = 50  # per state key; None keeps the exact front
    min_relative_adaptiveness: float = 0.0  # drop codons below this fraction of the best synonym
    rare_threshold: float = 0.2  # relative adaptiveness below this counts as "rare"
    objectives: tuple[str, ...] = DEFAULT_OBJECTIVES
    second_host: Optional[str] = None
    five_prime_nt: int = 30  # opening mRNA nucleotides folded when 'five_prime_mfe' is active
    five_prime_leader: str = ""  # optional upstream 5' leader sequence (A/C/G/T only, <=60 nt)
    # Cap on distinct 5' prefixes retained per stage < k* when archive_limit is set (None = unlimited).
    five_prime_prefix_limit: Optional[int] = 2000
    # False keeps every constraint-satisfying sequence instead of only non-dominated ones. Exponential:
    # for verification on short proteins, not for real runs.
    prune_dominated: bool = True
    # True keeps distinct sequences whose objective vectors are identical instead of one representative.
    keep_equal_objectives: bool = False

    def __post_init__(self) -> None:
        if "log_score" not in self.objectives or not set(self.objectives) <= set(OBJECTIVES):
            raise ValueError(f"objectives must include 'log_score' and be a subset of {OBJECTIVES}")
        if self.second_host is not None and not str(self.second_host).strip():
            raise ValueError("second_host must be non-empty or None")
        if self.window_size is not None and self.window_size < 3:
            raise ValueError("window_size must be >= 3 nt")
        if not 0 <= self.min_relative_adaptiveness <= 1:
            raise ValueError("min_relative_adaptiveness must be in [0, 1]")
        if self.five_prime_nt < 3:
            raise ValueError("five_prime_nt must be >= 3 nt")
        if self.five_prime_leader:
            from services.rna_structure import validate_five_prime_leader

            object.__setattr__(self, "five_prime_leader", validate_five_prime_leader(self.five_prime_leader))
        elif self.five_prime_leader is None:
            object.__setattr__(self, "five_prime_leader", "")
        if self.five_prime_prefix_limit is not None and self.five_prime_prefix_limit < 1:
            raise ValueError("five_prime_prefix_limit must be >= 1 or None")

    @property
    def window_bounds(self) -> tuple[float, float]:
        lo = self.gc_min if self.window_gc_min is None else self.window_gc_min
        hi = self.gc_max if self.window_gc_max is None else self.window_gc_max
        return lo, hi


@dataclass
class DPStats:
    states_explored: int = 0  # states expanded (the root included)
    states_created: int = 0  # distinct states first reached by a surviving transition
    states_reused: int = 0  # surviving transitions that landed in an existing state
    dead_end_states: int = 0  # expanded states none of whose transitions survived
    transitions_evaluated: int = 0
    pruned_motif: int = 0  # transitions rejected by the motif automaton
    pruned_gc: int = 0  # transitions that made the GC interval unreachable
    pruned_window: int = 0  # transitions rejected by the sliding-window check
    records_created: int = 0
    dominated_discarded: int = 0
    archive_truncations: int = 0
    max_layer_states: int = 0
    runtime_s: float = 0.0

    @property
    def pruned_total(self) -> int:
        return self.pruned_motif + self.pruned_gc + self.pruned_window

    @property
    def transitions_survived(self) -> int:
        """Always equals states_created + states_reused."""
        return self.transitions_evaluated - self.pruned_total


@dataclass
class DPResult:
    protein: str
    settings: DPSettings
    labels: list[ParetoRecord] = field(default_factory=list)  # final-stage records, not yet reconstructed
    stats: DPStats = field(default_factory=DPStats)
    approximate: bool = False  # True if an archive limit discarded non-dominated labels
    search_space: int = 0  # number of DNA sequences encoding the protein, before any constraint
    layer_sizes: list[int] = field(default_factory=list)  # states reached after each stage
    messages: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return bool(self.labels)


def build_stages(
    protein: str,
    usage: CodonUsageTable,
    settings: DPSettings,
    second_usage: Optional[CodonUsageTable] = None,
) -> tuple[list[list[CodonChoice]], int]:
    """Per-position codon options for a normalised protein, and the unconstrained search-space size."""
    if second_usage is not None and second_usage.table_id != usage.table_id:
        raise ValueError(
            f"second_usage uses genetic code {second_usage.table_id}, primary host uses {usage.table_id}"
        )
    stages: list[list[CodonChoice]] = []
    search_space = 1
    for aa in protein:
        synonyms = synonymous_codons(aa, usage.table_id)  # raises for amino acids this code cannot encode
        search_space *= len(synonyms)
        allowed = usage.allowed_codons(aa, settings.min_relative_adaptiveness)
        stages.append([
            CodonChoice(
                c,
                gc_count(c),
                usage.log_frequency(c),
                int(usage.relative_adaptiveness(c) < settings.rare_threshold),
                second_usage.log_frequency(c) if second_usage is not None else 0.0,
            )
            for c in allowed
        ])
    return stages, search_space


def _resolve_five_prime_scorer(
    custom_fn: Optional[Callable[[str, int], Optional[float]]],
) -> Callable[[str, int], Optional[float]]:
    if custom_fn is not None:
        return custom_fn
    from services import rna_structure

    status = rna_structure.get_status()
    if not status.available:
        raise RuntimeError(f"ViennaRNA is required for the 'five_prime_mfe' DP objective: {status.message}")
    return rna_structure.five_prime_mfe


def _cap_five_prime_layer(
    layer: ArchiveMap[StateKey, ParetoRecord],
    limit: int,
    archive_limit: Optional[int],
    prune_dominated: bool,
    keep_equal: bool,
) -> tuple[ArchiveMap[StateKey, ParetoRecord], bool]:
    """Keep a diverse, high-scoring subset of 5' prefix states when prefix expansion exceeds `limit`."""
    if len(layer) <= limit:
        return layer, False
    # Spread budget across GC counts so no feasible GC trajectory is starved, prioritising best log_score.
    items = []
    for key, arch in layer.items():
        best_rec = max((rec for _, rec in arch.entries), key=lambda r: (r.log_score, -r.rare_codons))
        items.append((key, arch, best_rec))
    items.sort(
        key=lambda it: (
            -it[2].log_score,
            it[2].rare_codons,
            it[0].gc,
            it[0].motif_state,
            it[0].context,
            it[0].five_prime_prefix,
        )
    )

    by_gc: dict[int, list[tuple[StateKey, ParetoRecord, tuple[float, ...]]]] = {}
    for key, arch, best_rec in items:
        by_gc.setdefault(key.gc, []).append((key, best_rec, best_rec.objectives))

    chosen_keys: list[StateKey] = []
    # Round-robin across GC buckets to preserve GC diversity while picking best scores first.
    buckets = list(by_gc.values())
    idx = 0
    while len(chosen_keys) < limit:
        progressed = False
        for bucket in buckets:
            if idx < len(bucket):
                chosen_keys.append(bucket[idx][0])
                progressed = True
                if len(chosen_keys) >= limit:
                    break
        if not progressed:
            break
        idx += 1

    capped: ArchiveMap[StateKey, ParetoRecord] = ArchiveMap(archive_limit, prune_dominated, keep_equal=keep_equal)
    for key in chosen_keys:
        arch, _ = capped.get_or_create(key)
        for obj, rec in layer[key].entries:
            arch.add(obj, rec)
    return capped, True


def optimize(
    protein: str,
    usage: CodonUsageTable,
    detector: Optional[MotifDetector] = None,
    settings: Optional[DPSettings] = None,
    five_prime_mfe_fn: Optional[Callable[[str, int], Optional[float]]] = None,
    second_usage: Optional[CodonUsageTable] = None,
) -> DPResult:
    """Run the DP. A trailing '*' in `protein` adds an explicit stop-codon stage."""
    t0 = perf_counter()
    settings = settings or DPSettings()
    detector = detector or MotifDetector()

    use_host2 = ("log_score_host2" in settings.objectives) or (settings.second_host is not None)
    if use_host2:
        if second_usage is None:
            raise ValueError("second_usage CodonUsageTable is required when 'log_score_host2' or second_host is set")
        if (
            settings.second_host is not None
            and second_usage.host.strip().lower() != settings.second_host.strip().lower()
        ):
            raise ValueError(
                f"second_usage host {second_usage.host!r} does not match DPSettings.second_host {settings.second_host!r}"
            )

    prot = normalize_sequence(protein)
    if not prot:
        raise ValueError("protein is empty")
    if STOP in prot[:-1]:
        raise ValueError("internal stop '*' is not allowed")

    stages, search_space = build_stages(prot, usage, settings, second_usage=second_usage if use_host2 else None)
    n = len(stages)
    result = DPResult(protein=prot, settings=settings, search_space=search_space)
    stats = result.stats

    constraint = GCConstraint(settings.gc_min, settings.gc_max, 3 * n)
    lo, hi = suffix_gc_bounds([[ch.codon for ch in st] for st in stages])
    if not constraint.satisfiable or lo[0] > constraint.max_count or hi[0] < constraint.min_count:
        result.messages.append(
            f"GC interval [{settings.gc_min}, {settings.gc_max}]% is unreachable for this protein "
            f"(achievable {100 * lo[0] / (3 * n):.1f}-{100 * hi[0] / (3 * n):.1f}%)"
        )
        stats.runtime_s = perf_counter() - t0
        return result

    window = settings.window_size
    win_constraint = None
    if window is not None:
        w_lo, w_hi = settings.window_bounds
        win_constraint = GCConstraint(w_lo, w_hi, window)

    use_rare = "rare_codons" in settings.objectives
    use_five_prime = "five_prime_mfe" in settings.objectives
    k_star = min(n, math.ceil(settings.five_prime_nt / 3)) if use_five_prime else 0
    mfe_scorer = _resolve_five_prime_scorer(five_prime_mfe_fn) if use_five_prime else None
    effective_5p_limit = None if settings.archive_limit is None else settings.five_prime_prefix_limit
    five_prime_truncated = False

    def vector(
        log_score: float,
        rare: int,
        fp_mfe: Optional[float] = None,
        log_score_host2: Optional[float] = None,
    ) -> tuple[float, ...]:
        vals = [log_score]
        if use_rare:
            vals.append(-float(rare))
        if use_five_prime:
            # Before k_star, distinct 5' prefixes never share a StateKey so 0.0 never causes pruning.
            vals.append(0.0 if fp_mfe is None else float(fp_mfe))
        if use_host2:
            vals.append(0.0 if log_score_host2 is None else float(log_score_host2))
        return tuple(vals)

    def new_layer() -> ArchiveMap[StateKey, ParetoRecord]:
        return ArchiveMap(settings.archive_limit, settings.prune_dominated, keep_equal=settings.keep_equal_objectives)

    motif_cache: dict[tuple[int, str], Optional[int]] = {}

    def advance(m: int, codon: str) -> Optional[int]:
        key = (m, codon)
        if key not in motif_cache:
            motif_cache[key] = detector.advance_codon(m, codon)
        return motif_cache[key]

    # 1. Initialise: the root state holds the root record.
    ids = count(1)  # candidate_id for every record created in this run (the root is 0)
    root = root_record()
    root.log_score_host2 = 0.0 if use_host2 else None
    root.objectives = vector(0.0, 0, None, root.log_score_host2)
    layer = new_layer()
    layer.add(StateKey.initial(detector.start_state), root.objectives, root)

    # 2. Process amino acid positions sequentially.
    for i, stage in enumerate(stages):
        nxt = new_layer()
        remaining = n - i - 1
        pos_after = i + 1
        stats.states_explored += len(layer)
        for key, archive in layer.items():
            g, q, m, p = key.gc, key.context, key.motif_state, key.five_prime_prefix
            survived = False
            # 3. Generate codon transitions.
            for choice in stage:
                stats.transitions_evaluated += 1
                m2 = advance(m, choice.codon)  # update the automaton state
                if m2 is None:  # a prohibited motif ends inside this codon
                    stats.pruned_motif += 1
                    continue
                g2 = g + choice.gc  # update the GC count
                if not constraint.is_feasible(g2, remaining, lo[i + 1], hi[i + 1]):
                    stats.pruned_gc += 1
                    continue
                if window is not None:
                    if not windows_ok_after_codon(q, choice.codon, window, win_constraint):
                        stats.pruned_window += 1
                        continue
                    q2 = window_context(q, choice.codon, window)
                else:
                    q2 = ""
                survived = True
                if use_five_prime and pos_after < k_star:
                    p2 = p + choice.codon
                else:
                    p2 = ""
                # 4. Reuse an existing state when the key matches.
                key2 = key.advance(choice.gc, q2, m2, p2)
                arch2, created = nxt.get_or_create(key2)
                if created:
                    stats.states_created += 1
                else:
                    stats.states_reused += 1
                # 5. Extend every record of the source state and insert it into the target archive.
                for _, parent in archive.entries:
                    log_score = parent.log_score + choice.log_freq  # cumulative codon-usage score
                    rare_total = parent.rare_codons + choice.is_rare
                    if use_five_prime:
                        if pos_after < k_star:
                            fp_mfe = None
                        elif pos_after == k_star:
                            prefix_dna = (reconstruct_dna(parent, check=False) + choice.codon)[: settings.five_prime_nt]
                            if not settings.five_prime_leader:
                                val = mfe_scorer(prefix_dna, settings.five_prime_nt)
                            else:
                                from services import rna_structure

                                if mfe_scorer is rna_structure.five_prime_mfe:
                                    val = rna_structure.five_prime_mfe(
                                        prefix_dna, settings.five_prime_nt, settings.five_prime_leader
                                    )
                                else:
                                    val = mfe_scorer(
                                        settings.five_prime_leader + prefix_dna,
                                        len(settings.five_prime_leader) + settings.five_prime_nt,
                                    )
                            if val is None:
                                raise RuntimeError("5' MFE scorer returned None while 'five_prime_mfe' is active")
                            fp_mfe = float(val)
                        else:
                            fp_mfe = parent.five_prime_mfe
                    else:
                        fp_mfe = None
                    log_score_host2 = (
                        ((parent.log_score_host2 or 0.0) + choice.log_freq_host2) if use_host2 else None
                    )
                    record = ParetoRecord(
                        choice.codon, parent, pos_after, g2, log_score, rare_total,
                        candidate_id=next(ids),
                        objectives=vector(log_score, rare_total, fp_mfe, log_score_host2),
                        five_prime_mfe=fp_mfe,
                        log_score_host2=log_score_host2,
                    )
                    stats.records_created += 1
                    arch2.add(record.objectives, record)
            if not survived:
                stats.dead_end_states += 1

        if not nxt:
            result.messages.append(
                f"no feasible sequence: every transition was pruned at position {i + 1} "
                f"(motif={stats.pruned_motif}, GC={stats.pruned_gc}, window={stats.pruned_window})"
            )
            stats.runtime_s = perf_counter() - t0
            return result
        if use_five_prime and pos_after < k_star and effective_5p_limit is not None:
            nxt, capped_here = _cap_five_prime_layer(
                nxt, effective_5p_limit, settings.archive_limit, settings.prune_dominated,
                settings.keep_equal_objectives,
            )
            if capped_here:
                five_prime_truncated = True
        stats.dominated_discarded += nxt.dominated_discarded
        stats.archive_truncations += nxt.truncated_states
        stats.max_layer_states = max(stats.max_layer_states, len(nxt))
        result.layer_sizes.append(len(nxt))
        layer = nxt

    # 6. Collect the final records; sequences are rebuilt later by backtracking.
    result.labels = [rec for rec in layer.records() if constraint.satisfied(rec.gc)]
    result.approximate = stats.archive_truncations > 0 or five_prime_truncated
    if stats.archive_truncations > 0:
        result.messages.append(
            f"archive limit {settings.archive_limit} discarded non-dominated labels in "
            f"{stats.archive_truncations} state(s); results are approximate"
        )
    if five_prime_truncated:
        result.messages.append(
            f"5' prefix state cap ({effective_5p_limit}) limited exploration before position {k_star}; "
            "results are approximate"
        )
    stats.runtime_s = perf_counter() - t0
    return result
