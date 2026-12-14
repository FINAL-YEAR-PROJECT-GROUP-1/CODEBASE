import itertools

import pytest

from core.backtracking import (
    Label,
    ParetoRecord,
    path_ids,
    reconstruct_codons,
    reconstruct_dna,
    reconstruct_many,
    reconstruct_path,
    root_label,
    root_record,
)
from core.codon_mapper import codon_options, translate
from core.dp_optimizer import DPSettings, optimize
from core.gc_analyzer import gc_count
from core.motif_detector import MotifDetector
from core.pareto_optimizer import ParetoArchive


def chain(codons, start_id=1):
    node = root_record()
    for i, c in enumerate(codons, 1):
        node = ParetoRecord(c, node, i, 0, -float(i), 0, candidate_id=start_id + i - 1)
    return node


# ---------------------------------------------------------------- reconstruction from predecessor pointers

def test_root_reconstructs_to_nothing():
    r = root_record()
    assert reconstruct_codons(r) == [] and reconstruct_dna(r) == "" and reconstruct_path(r) == []
    assert path_ids(r) == () and r.parent is None and r.candidate_id == 0
    assert root_label is root_record and Label is ParetoRecord  # earlier names still work


def test_codons_come_back_in_sequence_order():
    leaf = chain(["ATG", "AAA", "ACC"])
    assert reconstruct_codons(leaf) == ["ATG", "AAA", "ACC"]
    assert reconstruct_dna(leaf) == "ATGAAAACC"
    assert translate(reconstruct_dna(leaf)) == "MKT"


def test_repeated_codons_and_single_codon():
    assert reconstruct_codons(chain(["AAA", "AAG", "AAA", "AAA"])) == ["AAA", "AAG", "AAA", "AAA"]
    assert reconstruct_dna(chain(["TGG"])) == "TGG"


def test_intermediate_records_reconstruct_their_own_prefix():
    leaf = chain(["ATG", "AAA", "ACC"])
    assert reconstruct_dna(leaf.parent) == "ATGAAA"
    assert reconstruct_dna(leaf.parent.parent) == "ATG"


def test_codon_list_is_recovered_last_first_then_reversed(monkeypatch):
    # The first record visited when walking the pointers is the last codon.
    leaf = chain(["ATG", "AAA", "ACC"])
    from core import backtracking
    walked = backtracking._walk(leaf, check=True)
    assert [n.codon for n in walked] == ["ACC", "AAA", "ATG"]
    assert reconstruct_codons(leaf) == list(reversed([n.codon for n in walked]))


def test_reconstruct_many_matches_individual_reconstruction():
    leaves = [chain(["ATG", "AAA"]), chain(["ATG", "AAG"]), chain(["TGG"])]
    assert reconstruct_many(leaves) == ["ATGAAA", "ATGAAG", "TGG"]
    assert reconstruct_many([]) == [] and reconstruct_many(iter(leaves)) == reconstruct_many(leaves)


def test_siblings_share_their_predecessor_without_copying():
    base = chain(["ATG"])
    a = ParetoRecord("AAA", base, 2, 0, 0.0, 0, candidate_id=10)
    b = ParetoRecord("AAG", base, 2, 1, 0.0, 0, candidate_id=11)
    assert a.predecessor is b.predecessor is base
    assert reconstruct_many([a, b]) == ["ATGAAA", "ATGAAG"]
    assert reconstruct_dna(base) == "ATG"  # reconstructing children never touches the shared prefix


def test_path_returns_the_shared_nodes_in_order():
    leaf = chain(["ATG", "AAA", "ACC"], start_id=7)
    path = reconstruct_path(leaf)
    assert [n.codon for n in path] == ["ATG", "AAA", "ACC"]
    assert path[-1] is leaf and path[0] is leaf.parent.parent  # the same objects, not copies
    assert path_ids(leaf) == (7, 8, 9)


def test_corrupt_chains_are_detected_unless_checking_is_off():
    root = root_record()
    skipped = ParetoRecord("AAA", ParetoRecord("ATG", root, 1, 0, 0.0, 0), 3, 0, 0.0, 0)  # position 2 missing
    with pytest.raises(ValueError, match="corrupt predecessor chain"):
        reconstruct_dna(skipped)
    assert reconstruct_dna(skipped, check=False) == "ATGAAA"
    detached = ParetoRecord("AAA", None, 1, 0, 0.0, 0)  # claims position 1 but has no predecessor
    with pytest.raises(ValueError, match="before the root"):
        reconstruct_codons(detached)
    assert reconstruct_codons(detached, check=False) == []


# ---------------------------------------------------------------- reconstructed sequences match the DP paths

PROTEIN = "MKLS"


@pytest.fixture(scope="module")
def full_run(usage):
    return optimize(PROTEIN, usage, MotifDetector(),
                    DPSettings(gc_min=0, gc_max=100, archive_limit=None, prune_dominated=False))


def test_every_reconstructed_sequence_follows_its_dp_path(usage, full_run):
    options = codon_options(PROTEIN)
    assert full_run.ok
    for rec in full_run.labels:
        path = reconstruct_path(rec)
        dna = reconstruct_dna(rec)
        assert [n.position for n in path] == [1, 2, 3, 4]
        assert dna == "".join(n.codon for n in path) and translate(dna) == PROTEIN
        for node, allowed in zip(path, options):
            assert node.codon in allowed  # each step used a synonymous codon of its amino acid
        for node in path:  # the running totals stored on the path equal a recomputation on the prefix
            prefix = dna[: 3 * node.position]
            prefix_codons = [prefix[i : i + 3] for i in range(0, len(prefix), 3)]
            assert node.log_score == pytest.approx(usage.score_codons(prefix_codons))
            assert node.gc == gc_count(prefix)
            assert node.rare_codons == sum(usage.relative_adaptiveness(c) < 0.2 for c in prefix_codons)


def test_reconstruction_covers_exactly_the_candidate_space(full_run):
    dnas = reconstruct_many(full_run.labels)
    expected = {"".join(c) for c in itertools.product(*codon_options(PROTEIN))}
    assert len(dnas) == len(set(dnas)) == len(expected) and set(dnas) == expected


def test_path_ids_increase_along_each_path_and_start_after_the_root(full_run):
    for rec in full_run.labels:
        ids = path_ids(rec)
        assert len(ids) == 4 and all(i > 0 for i in ids) and list(ids) == sorted(ids) and ids[-1] == rec.candidate_id


def test_dp_paths_share_nodes_instead_of_copying(full_run):
    total_steps = sum(len(reconstruct_path(r)) for r in full_run.labels)
    distinct_nodes = {id(n) for r in full_run.labels for n in reconstruct_path(r)}
    assert len(distinct_nodes) < total_steps  # prefixes are shared between many sequences


def test_records_do_not_hold_complete_sequences(full_run):
    for rec in full_run.labels[:20]:
        for slot in ParetoRecord.__slots__:
            value = getattr(rec, slot)
            assert not (isinstance(value, str) and len(value) > 3), slot
    assert not hasattr(full_run.labels[0], "__dict__")


def test_best_record_reconstructs_to_the_best_codons(usage):
    res = optimize(PROTEIN, usage, MotifDetector(), DPSettings(gc_min=0, gc_max=100, archive_limit=None))
    best = max(res.labels, key=lambda r: r.log_score)
    assert reconstruct_dna(best) == "".join(usage.best_codon(aa) for aa in PROTEIN)


def test_pareto_archive_records_reconstruct_independently():
    # Two paths ending in the same state: both survive when neither dominates, and each rebuilds its own DNA.
    base = chain(["ATG"])
    a = ParetoRecord("AAA", base, 2, 0, -1.0, 2, candidate_id=10, objectives=(-1.0, -2.0))
    b = ParetoRecord("AAG", base, 2, 0, -2.0, 0, candidate_id=11, objectives=(-2.0, 0.0))
    arch = ParetoArchive()
    assert arch.add(a.objectives, a) and arch.add(b.objectives, b)
    assert sorted(reconstruct_dna(r) for _, r in arch.entries) == ["ATGAAA", "ATGAAG"]
