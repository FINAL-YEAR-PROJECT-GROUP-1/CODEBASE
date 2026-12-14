#!/usr/bin/env bash
# Smooth launcher for MOCOUDPSGD v2.0
# Usage:
#   ./run.sh            -> Launch the Streamlit web application (default)
#   ./run.sh app        -> Launch the Streamlit web application
#   ./run.sh demo       -> Run end-to-end demo pipeline on MKTAYIAKQR and export CSV/FASTA
#   ./run.sh benchmark  -> Run Greedy vs Exhaustive vs DP benchmark and export CSV
#   ./run.sh test       -> Run the full pytest suite
#   ./run.sh setup      -> Create/verify .venv and install dependencies from requirements.txt
#   ./run.sh train      -> Prepare Boel (2016) dataset (if needed) and train ML model
#   ./run.sh help       -> Show this help message

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

VENV_DIR="$ROOT_DIR/.venv"
PYTHON="$VENV_DIR/bin/python"

ensure_venv() {
    if [[ ! -x "$PYTHON" ]]; then
        echo "[MOCOUDPSGD] Creating virtual environment at .venv ..."
        python3 -m venv "$VENV_DIR"
        "$PYTHON" -m pip install --upgrade pip
        "$PYTHON" -m pip install -r "$ROOT_DIR/requirements.txt"
    fi
}

MODE="${1:-app}"
if [[ $# -gt 0 ]]; then
    shift
fi

case "$MODE" in
    help|-h|--help)
        sed -n '2,12p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
        ;;
    setup)
        ensure_venv
        "$PYTHON" -m pip install -r "$ROOT_DIR/requirements.txt"
        "$PYTHON" -c "import RNA, Bio, streamlit, plotly, sklearn; print('[MOCOUDPSGD] Environment OK | ViennaRNA:', RNA.__version__)"
        ;;
    train)
        ensure_venv
        if [[ $(wc -l < "$ROOT_DIR/data/ml_training_data.csv") -le 1 ]]; then
            echo "[MOCOUDPSGD] Preparing Boel et al. (2016) dataset..."
            "$PYTHON" -m ml.prepare_dataset
        fi
        echo "[MOCOUDPSGD] Training Random Forest model with 48-nt 5' RNA features..."
        "$PYTHON" -m ml.train_model --use-rna --rna-window 48
        ;;
    test)
        ensure_venv
        exec "$PYTHON" -m pytest -rs -q "$@"
        ;;
    demo)
        ensure_venv
        "$PYTHON" -c "
from pathlib import Path
from services.pipeline import run_pipeline, PipelineSettings
from services.exporter import export_all
from core.codon_mapper import translate

res = run_pipeline('MKTAYIAKQR', 'Escherichia coli K-12', PipelineSettings(record_id='demo_MKTAYIAKQR'))
assert res.ok, res.errors
assert all(translate(c.dna) == 'MKTAYIAKQR' for c in res.candidates)
exp = export_all(res.candidates, Path('results'), basename='demo_MKTAYIAKQR', host=res.host, genetic_code_table=res.genetic_code_table)
print(f'[MOCOUDPSGD] Demo OK: {len(res.candidates)} candidates ({len(res.pareto_front)} Pareto front) in {res.timings_s.get(\"total\", 0.0):.3f}s')
print(f'[MOCOUDPSGD] CSV:   {exp[\"csv\"].path} ({exp[\"csv\"].n_written} rows)')
print(f'[MOCOUDPSGD] FASTA: {exp[\"fasta\"].path} ({exp[\"fasta\"].n_written} records)')
print(f'[MOCOUDPSGD] JSON:  {res.history_path}')
"
        ;;
    benchmark)
        ensure_venv
        "$PYTHON" -c "
from services.benchmark import run_benchmark, export_benchmark_csv, BenchmarkSettings
bm = run_benchmark(settings=BenchmarkSettings(measure_memory=True))
out = export_benchmark_csv(bm)
print(f'[MOCOUDPSGD] Benchmark saved to {out}')
print(bm.to_dataframe()[['protein', 'method', 'status', 'execution_time_s', 'peak_memory_kb', 'states_explored', 'states_pruned', 'pareto_front_size', 'matches_exhaustive']].to_string(index=False))
"
        ;;
    app|ui)
        ensure_venv
        echo "[MOCOUDPSGD] Starting Streamlit UI..."
        exec "$VENV_DIR/bin/streamlit" run "$ROOT_DIR/app.py" "$@"
        ;;
    *)
        echo "[MOCOUDPSGD] Unknown command: $MODE" >&2
        echo "Run './run.sh help' for available commands." >&2
        exit 2
        ;;
esac
