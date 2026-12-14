from pathlib import Path

import pytest

from core.codon_usage import load_codon_usage
from core.motif_detector import MotifDetector, load_motifs

DATA = Path(__file__).resolve().parents[1] / "data"
HOST = "Escherichia coli K-12"


@pytest.fixture(scope="session")
def usage():
    return load_codon_usage(DATA / "codon_usage.csv", HOST)


@pytest.fixture(scope="session")
def detector():
    return MotifDetector(load_motifs(DATA / "undesirable_motifs.csv"))
