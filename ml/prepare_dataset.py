"""Fetch and prepare the published Boel et al. (2016) E. coli expression dataset.

Source:
    Boel, G., Letso, R., Neely, H., Price, W. N., Wong, K.-H., Su, M., ... & Hunt, J. F. (2016).
    Codon influence on protein expression in E. coli correlates with mRNA levels.
    Nature, 529(7586), 358-363. https://doi.org/10.1038/nature16509
    Supplementary Data: 41586_2016_BFnature16509_MOESM292_ESM.xlsx (sheet E6348.csv, 6,348 constructs).
"""
from __future__ import annotations

import argparse
from pathlib import Path
import urllib.request

import pandas as pd

from core.codon_mapper import translate
from core.csv_schemas import validate_csv
from core.validator import validate_protein

BOEL_2016_ESM_URL = (
    "https://static-content.springer.com/esm/art%3A10.1038%2Fnature16509/"
    "MediaObjects/41586_2016_BFnature16509_MOESM292_ESM.xlsx"
)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "ml_training_data.csv"


def prepare_boel2016(
    xlsx_path: Path | None = None,
    output_path: Path = DEFAULT_OUTPUT,
    download_dir: Path | None = None,
) -> Path:
    """Convert Boel et al. (2016) E6348 supplementary Excel sheet into `ml_training_data.csv`."""
    if xlsx_path is None:
        cache_dir = download_dir or (PROJECT_ROOT / "data" / ".cache")
        cache_dir.mkdir(parents=True, exist_ok=True)
        xlsx_path = cache_dir / "41586_2016_BFnature16509_MOESM292_ESM.xlsx"
        if not xlsx_path.is_file():
            urllib.request.urlretrieve(BOEL_2016_ESM_URL, xlsx_path)

    raw = pd.read_excel(xlsx_path, sheet_name="E6348.csv")
    rows: list[dict[str, object]] = []
    for rec in raw.to_dict("records"):
        dna = str(rec["seq"]).strip().upper()
        prot = translate(dna, 1, stop_policy="keep")
        vr = validate_protein(prot, 1, stop_policy="terminal")
        if not vr.ok:
            continue
        rows.append({
            "sequence_id": str(rec["name"]).strip(),
            "group_id": vr.protein,
            "host": "Escherichia coli K-12",
            "dna_sequence": dna,
            "protein_sequence": vr.protein_with_stop,
            "target_value": float(rec["E"]),
            "target_semantics": "measured_expression",
            "source": "Boel et al. (2016) Nature 529:358-363 (E6348 NESG E. coli expression dataset)",
            "reference": "doi:10.1038/nature16509",
        })

    out_df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_path, index=False)
    report = validate_csv(output_path, "ml_training_data")
    if not report.ok:
        raise ValueError(f"Prepared CSV failed schema validation: {report.errors[:5]}")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Boel et al. (2016) dataset for MOCOUDPSGD ML training.")
    parser.add_argument("--xlsx", type=Path, default=None, help="Optional local path to MOESM292_ESM.xlsx")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output CSV path")
    args = parser.parse_args()
    out = prepare_boel2016(xlsx_path=args.xlsx, output_path=args.output)
    print(f"Prepared validated ML dataset at {out}")


if __name__ == "__main__":
    main()
