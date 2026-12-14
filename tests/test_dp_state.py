import sys

import pytest

from core.backtracking import ParetoRecord, reconstruct_codons, reconstruct_dna, root_record
from core.codon_mapper import codon_options
from core.dp_optimizer import DPSettings, StateKey, optimize
from core.gc_analyzer import GCConstraint, windows_ok_after_codon
from core.motif_detector import Motif, MotifDetector, parse_custom_motifs


# ---------------------------------------------------------------- StateKey: equality and hashing

def test_state_key_fields_and_construction():
    k = StateKey(3, 5, "AC", 7)
    assert (k.position, k.gc, k.context, k.motif_state) == (3, 5, "AC", 7)
    assert StateKey.initial() == StateKey(0, 0, "", 0)
    assert StateKey.initial(4).motif_state == 4


def test_equal_keys_are_equal_and_hash_equal():
    a, b = StateKey(2, 3, "GG", 5), StateKey(2, 3, "GG", 5)
    assert a == b and hash(a) == hash(b) and a is not b
    assert len({a, b}) == 1
    assert {a: "x"}[b] == "x"


@pytest.mark.parametrize("other", [
    StateKey(9, 3, "GG", 5),  # position
    StateKey(2, 9, "GG", 5),  # accumulated GC
    StateKey(2, 3, "AA", 5),  # sequence context
    StateKey(2, 3, "GG", 9),  # motif state
])
def test_keys_differing_in_any_field_are_distinct(other):
    base = StateKey(2, 3, "GG", 5)
    assert base != other and len({base, other}) == 2


def test_keys_are_immutable():
    k = StateKey(1, 2, "", 0)
    with pytest.raises(AttributeError):
        k.gc = 5


def test_advance_returns_a_new_key():
    k = StateKey.initial()
    k2 = k.advance(codon_gc=2, context="GC", motif_state=3)
    assert k == StateKey(0, 0, "", 0)  # original untouched
    assert k2 == StateKey(1, 2, "GC", 3)
    assert k2.advance(1, "CA", 4) == StateKey(2, 3, "CA", 4)


def test_key_context_is_bounded_by_the_window():
    from core.gc_analyzer import window_context
    window, ctx = 12, ""
    for codon in ("ATG", "AAA", "ACC", "GCG", "TAT", "ATT"):
        ctx = window_context(ctx, codon, window)
        assert len(ctx) <= window - 1
    assert len(ctx) == window - 1


def test_dp_without_a_window_uses_an_empty_context_so_states_are_not_split():
    # Same protein and limits; the only difference is whether context is tracked.
    det = MotifDetector()
    plain = optimize("MKTAYIAKQR", _usage(), det, DPSettings(gc_min=0, gc_max=100, archive_limit=None))
    windowed = optimize("MKTAYIAKQR", _usage(), det,
                        DPSettings(gc_min=0, gc_max=100, window_size=12, archive_limit=None))
    assert plain.stats.max_layer_states < windowed.stats.max_layer_states


def _usage():
    from core.codon_usage import load_codon_usage
    from tests.conftest import DATA, HOST
    return load_codon_usage(DATA / "codon_usage.csv", HOST)


# ---------------------------------------------------------------- why states with different future context cannot merge

def test_same_position_and_gc_but_different_motif_state_have_different_futures():
    d = MotifDetector([Motif("m", "GGTC")])
    a = d.advance_codon(d.start_state, "TGG")  # ends with "GG": the motif is two letters in
    b = d.advance_codon(d.start_state, "GAG")  # ends with "G": only one letter in
    ka = StateKey(1, 2, "", a)
    kb = StateKey(1, 2, "", b)
    assert (ka.position, ka.gc) == (kb.position, kb.gc) and ka != kb  # identical except the motif state
    assert d.advance_codon(a, "TCA") is None  # completes GGTC from the first prefix ...
    assert d.advance_codon(b, "TCA") is not None  # ... but not from the second


def test_same_position_gc_and_motif_state_but_different_context_have_different_futures():
    c = GCConstraint(30, 70, 6)  # every 6-nt window must hold 2..4 GC
    ctx_a, ctx_b = "GGAAA", "AAGGG"  # prefixes GGGAAA and AAAGGG: same length, same GC (3)
    ka, kb = StateKey(2, 3, ctx_a, 0), StateKey(2, 3, ctx_b, 0)
    assert ka != kb
    assert not windows_ok_after_codon(ctx_a, "AAA", 6, c)  # window GAAAAA has 1 GC
    assert windows_ok_after_codon(ctx_b, "AAA", 6, c)


def test_same_position_and_context_but_different_gc_differ_in_feasibility():
    c = GCConstraint(45, 55, 12)  # exactly 6 GC in 12 nt
    ka, kb = StateKey(2, 3, "", 0), StateKey(2, 7, "", 0)  # two codons still to place
    assert ka != kb
    assert c.is_feasible(ka.gc, 2)  # 3 + up to 6 can still reach 6
    assert not c.is_feasible(kb.gc, 2)  # 7 already exceeds the maximum


def test_dp_survives_when_the_best_prefix_is_a_dead_end():
    # CGC (best Arg codon) and CGG both place 3 GC, so position and GC are equal; only the motif state differs.
    # With AGT/AGC forbidden, Ser must be TCN, and CGC+TCN spells the forbidden CGCT. CGC is a dead end.
    det = MotifDetector(parse_custom_motifs("CGCT,AGT,AGC"))
    cgc, cgg = det.advance_codon(det.start_state, "CGC"), det.advance_codon(det.start_state, "CGG")
    ka, kb = StateKey(1, 3, "", cgc), StateKey(1, 3, "", cgg)
    assert (ka.position, ka.gc) == (kb.position, kb.gc) and ka != kb
    ser = ("TCT", "TCC", "TCA", "TCG", "AGT", "AGC")
    assert all(det.advance_codon(cgc, s) is None for s in ser)
    assert any(det.advance_codon(cgg, s) is not None for s in ser)
    # Merging the two by (position, GC) would keep CGC for its better score and find no sequence at all.
    res = optimize("RS", _usage(), det, DPSettings(gc_min=0, gc_max=100, archive_limit=None))
    dnas = {reconstruct_dna(r) for r in res.labels}
    assert res.ok and all(det.is_clean(d) for d in dnas)
    assert not any(d.startswith("CGC") for d in dnas)


# ---------------------------------------------------------------- Pareto records and predecessor pointers

def chain(codons, **kw):
    node = root_record()
    for i, c in enumerate(codons, 1):
        node = ParetoRecord(c, node, i, 0, -float(i), 0, candidate_id=i, **kw)
    return node


def test_record_stores_objectives_codon_predecessor_and_id():
    root = root_record()
    r = ParetoRecord("AAA", root, 1, 0, -2.5, 3, candidate_id=42)
    assert r.codon == "AAA" and r.predecessor is root and r.parent is root and r.candidate_id == 42
    assert r.objectives == (-2.5, -3.0)  # maximisation form: log score, negated rare-codon count
    assert ParetoRecord("AAA", root, 1, 0, -2.5, 3, objectives=(1.0,)).objectives == (1.0,)
    assert ParetoRecord("AAA", root, 1, 0, -2.5, 3).candidate_id == -1  # unassigned by default


def test_root_record():
    r = root_record()
    assert r.parent is None and r.codon == "" and r.position == 0 and r.candidate_id == 0
    assert reconstruct_codons(r) == [] and reconstruct_dna(r) == ""


def test_predecessor_chain_reconstructs_the_sequence():
    leaf = chain(["ATG", "AAA", "ACC"])
    assert reconstruct_codons(leaf) == ["ATG", "AAA", "ACC"]
    assert leaf.predecessor.predecessor.predecessor.predecessor is None  # leaf -> ... -> root -> None
    assert [leaf.position, leaf.predecessor.position] == [3, 2]
    assert [leaf.candidate_id, leaf.predecessor.candidate_id] == [3, 2]


def test_siblings_share_their_predecessor_object():
    base = chain(["ATG"])
    a = ParetoRecord("AAA", base, 2, 0, 0.0, 0, candidate_id=10)
    b = ParetoRecord("AAG", base, 2, 1, 0.0, 0, candidate_id=11)
    assert a.predecessor is b.predecessor is base
    assert reconstruct_dna(a) == "ATGAAA" and reconstruct_dna(b) == "ATGAAG"


def test_records_do_not_store_complete_dna_strings():
    leaf = chain(["ATG"] * 500)
    node = leaf
    while node is not None:
        for slot in ParetoRecord.__slots__:
            value = getattr(node, slot)
            if isinstance(value, str):
                assert len(value) <= 3, slot  # at most one codon per record
        node = node.parent
    assert not hasattr(leaf, "__dict__")  # __slots__: no hidden per-record dictionary
    assert len(reconstruct_dna(leaf)) == 1500


def test_record_size_does_not_grow_with_sequence_length():
    short, long_ = chain(["ATG"] * 3), chain(["ATG"] * 600)
    assert sys.getsizeof(short) == sys.getsizeof(long_)  # a record is O(1); only the pointer chain grows


def test_dp_assigns_unique_candidate_ids_and_traceable_records():
    res = optimize("MKTAYIAK", _usage(), MotifDetector(), DPSettings(gc_min=45, gc_max=60, archive_limit=None))
    ids = [r.candidate_id for r in res.labels]
    assert len(ids) == len(set(ids)) and all(i > 0 for i in ids)
    for r in res.labels:
        node, seen = r, 0
        while node.parent is not None:
            assert node.position == node.parent.position + 1 and node.candidate_id > node.parent.candidate_id
            node, seen = node.parent, seen + 1
        assert node.candidate_id == 0 and seen == 8
        assert len(r.objectives) == 2 and r.objectives[0] == r.log_score and r.objectives[1] == -r.rare_codons


def test_single_objective_records_carry_a_one_element_vector():
    res = optimize("MKT", _usage(), MotifDetector(),
                   DPSettings(gc_min=0, gc_max=100, objectives=("log_score",), archive_limit=None))
    assert all(r.objectives == (r.log_score,) for r in res.labels)


def test_candidates_keep_the_dp_record_id():
    from core.candidate_manager import CandidateManager
    res = optimize("MKT", _usage(), MotifDetector(), DPSettings(gc_min=0, gc_max=100))
    mgr = CandidateManager("MKT")
    mgr.add_labels(res.labels)
    assert all(isinstance(c.flags["dp_record_id"], int) and c.flags["dp_record_id"] > 0 for c in mgr.select())
