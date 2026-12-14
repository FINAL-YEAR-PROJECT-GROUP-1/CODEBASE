"""MOCOUDPSGD v2.0 Streamlit UI (presentation layer only).

All biological checks, dynamic programming, RNA folding, ML scoring, ranking, benchmarking,
history persistence, and export formatting are delegated to `core/`, `ml/`, and `services/`.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core.candidate_manager import Candidate
from core.csv_schemas import validate_csv
from core.motif_detector import list_categories
from core.validator import available_genetic_codes, parse_fasta, validate_protein
from ml import model_validator as mv
from ml.ml_scorer import model_status
from services import rna_structure
from services.benchmark import (
    DEFAULT_BENCHMARK_CSV,
    DEFAULT_BENCHMARK_PROTEINS,
    BenchmarkSettings,
    build_benchmark_figures,
    export_benchmark_csv,
    run_benchmark,
)
from services.exporter import export_csv, export_fasta, format_blocks
from services.history import build_run_record, compare_runs, list_runs
from services.pipeline import (
    DEFAULT_DATA_DIR,
    DEFAULT_MOTIFS_PATH,
    DEFAULT_RESULTS_DIR,
    PIPELINE_RANKING_OBJECTIVES,
    PipelineResult,
    PipelineSettings,
    available_hosts,
    run_pipeline,
)

DEMO_PROTEIN = "MKTAYIAKQR"
MAX_UPLOAD_BYTES = 1_000_000  # safe upload size guard (N10)

SECTIONS = (
    "Dashboard",
    "Optimize (Input & Settings)",
    "Optimization Results",
    "Candidate Comparison",
    "ML Status",
    "Benchmarking",
    "History",
    "Export",
)


def _load_demo_inputs() -> dict[str, str]:
    demos = {"Demo Peptide (MKTAYIAKQR, 10 aa)": DEMO_PROTEIN}
    csv_path = DEFAULT_DATA_DIR / "input_sequences.csv"
    if csv_path.is_file():
        try:
            df = pd.read_csv(csv_path, comment="#", dtype=str).fillna("")
            for row in df.itertuples(index=False):
                seq = str(getattr(row, "protein_sequence", "")).strip()
                rid = str(getattr(row, "id", "")).strip()
                desc = str(getattr(row, "description", "")).strip()
                if seq and seq != DEMO_PROTEIN:
                    label = f"{rid} ({desc})" if desc else rid
                    demos[label] = seq
        except Exception:
            pass
    return demos


def _candidates_to_dataframe(candidates: list[Candidate], rna_sequences: dict[str, str]) -> pd.DataFrame:
    rows = []
    for c in candidates:
        rows.append({
            "rank": c.flags.get("rank"),
            "candidate_id": c.id,
            "pareto_front": bool(c.flags.get("pareto_front", False)),
            "pareto_rank": c.flags.get("pareto_rank"),
            "usage_suitability": c.scores.get("usage_suitability"),
            "cai": c.scores.get("cai"),
            "log_score": c.log_score,
            "rare_codons": c.rare_codons,
            "gc_percent": c.gc_percent,
            "gc_suitability": c.scores.get("gc_suitability"),
            "rna_mfe": c.scores.get("mfe"),
            "rna_mfe_per_nt": c.scores.get("mfe_per_nt"),
            "five_prime_mfe": c.scores.get("five_prime_mfe"),
            "five_prime_paired_fraction": c.scores.get("five_prime_paired_fraction"),
            "rna_suitability": c.scores.get("rna_suitability"),
            "ml_score": c.scores.get("ml_score"),
            "ml_score_raw": c.scores.get("ml_score_raw"),
            "ml_confidence": c.scores.get("ml_confidence"),
            "weighted_score": c.scores.get("weighted_score"),
            "valid": c.flags.get("valid"),
            "dna_sequence": c.dna,
            "rna_sequence": rna_sequences.get(c.id, c.flags.get("rna_sequence", "")),
        })
    return pd.DataFrame(rows)


def _history_run_to_dataframe(run: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for c in run.get("candidates", []):
        scores = c.get("scores") or {}
        flags = c.get("flags") or {}
        rows.append({
            "rank": flags.get("rank"),
            "candidate_id": c.get("id"),
            "pareto_front": bool(flags.get("pareto_front", False)),
            "pareto_rank": flags.get("pareto_rank"),
            "usage_suitability": scores.get("usage_suitability"),
            "cai": scores.get("cai"),
            "log_score": c.get("log_score"),
            "rare_codons": c.get("rare_codons"),
            "gc_percent": c.get("gc_percent"),
            "gc_suitability": scores.get("gc_suitability"),
            "rna_mfe": scores.get("mfe"),
            "five_prime_mfe": scores.get("five_prime_mfe"),
            "five_prime_paired_fraction": scores.get("five_prime_paired_fraction"),
            "ml_score": scores.get("ml_score"),
            "ml_confidence": scores.get("ml_confidence"),
            "weighted_score": scores.get("weighted_score"),
            "valid": flags.get("valid"),
            "dna_sequence": c.get("dna"),
            "rna_sequence": c.get("rna") or flags.get("rna_sequence", ""),
        })
    return pd.DataFrame(rows)


def _init_state() -> None:
    if "last_result" not in st.session_state:
        st.session_state["last_result"] = None
    if "protein_input" not in st.session_state:
        st.session_state["protein_input"] = DEMO_PROTEIN
    if "benchmark_report" not in st.session_state:
        st.session_state["benchmark_report"] = None


def _render_dashboard() -> None:
    st.header("Dashboard")
    st.markdown(
        "**MOCOUDPSGD** — *Multi-Objective Codon Optimization Using Dynamic Programming and Machine Learning "
        "for Synthetic Gene Design*. Designs coding DNA sequences from a protein sequence while balancing "
        "host codon usage, GC content, sliding-window GC, forbidden DNA motifs (Aho-Corasick), and "
        "5' mRNA secondary-structure accessibility (ViennaRNA), with optional post-DP ML expression scoring."
    )

    runs = list_runs(DEFAULT_RESULTS_DIR)
    last_res: Optional[PipelineResult] = st.session_state.get("last_result")
    ml_stat = model_status()
    rna_stat = rna_structure.get_status()
    hosts = available_hosts()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Saved Runs", len(runs))
    if last_res is not None and last_res.ok:
        c2.metric("Active Candidates", len(last_res.candidates), f"{len(last_res.pareto_front)} Pareto front")
        c3.metric("Latest Runtime", f"{last_res.timings_s.get('total', 0.0):.3f} s", last_res.host)
    elif runs:
        latest = runs[0]
        c2.metric("Latest Run Candidates", len(latest.get("candidates", [])), f"{latest.get('pareto_ranking', {}).get('n_non_dominated', 0)} Pareto front")
        c3.metric("Latest Saved Runtime", f"{latest.get('execution_time_s', 0.0):.3f} s", str(latest.get("host", "")))
    else:
        c2.metric("Active Candidates", 0, "No runs yet")
        c3.metric("Latest Runtime", "—", "Run optimization")
    c4.metric("ML Scorer", "Available" if ml_stat.available else "Unavailable", ml_stat.model_type or "No model")

    st.subheader("System Health & Configuration")
    h1, h2 = st.columns(2)
    with h1:
        st.markdown("**Core & Bioinformatics Engines**")
        if rna_stat.available:
            st.success(f"ViennaRNA: available (v{rna_stat.version})")
        else:
            st.warning(f"ViennaRNA: {rna_stat.message}")
        st.info(f"Supported Host Organisms ({len(hosts)}): {', '.join(sorted(hosts))}")
        motifs_rep = validate_csv(DEFAULT_MOTIFS_PATH, "undesirable_motifs")
        st.info(f"Motif Library: {motifs_rep.row_count} default motifs ({'valid' if motifs_rep.ok else 'errors'})")
    with h2:
        st.markdown("**Machine Learning Status**")
        if ml_stat.available:
            st.success(f"{ml_stat.message} | Target: `{ml_stat.target_semantics}`")
            if not ml_stat.biological_validation_complete:
                st.warning("Biological validation is incomplete (held-out dataset metrics only; no wet-lab validation).")
        else:
            st.warning(f"ML pipeline implemented; biological validation incomplete ({ml_stat.message}).")
        data_rep = validate_csv(DEFAULT_DATA_DIR / "ml_training_data.csv", "ml_training_data")
        st.caption(f"Training dataset rows: {data_rep.row_count:,} (`data/ml_training_data.csv`)")

    if runs:
        st.subheader("Recent Optimization Runs")
        summary_rows = [
            {
                "run_id": r.get("run_id"),
                "timestamp": r.get("timestamp"),
                "protein": r.get("normalized_protein", "")[:30],
                "host": r.get("host"),
                "candidates": len(r.get("candidates", [])),
                "pareto_front": r.get("pareto_ranking", {}).get("n_non_dominated", 0),
                "runtime_s": round(float(r.get("execution_time_s", 0.0)), 4),
            }
            for r in runs[:5]
        ]
        st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)
    else:
        st.info("No saved runs in `results/` yet. Go to **Optimize (Input & Settings)** to run your first design.")


def _render_optimize_page() -> None:
    st.header("Protein Input & Optimization Settings")
    demos = _load_demo_inputs()
    hosts = available_hosts()
    codes = available_genetic_codes()
    rna_stat = rna_structure.get_status()
    ml_stat = model_status()

    col_in, col_cfg = st.columns([1.1, 1.2], gap="large")

    with col_in:
        st.subheader("B. Protein Input")
        demo_choice = st.selectbox("Load Demo / Sample Sequence", ["Custom input"] + list(demos.keys()))
        if demo_choice != "Custom input" and st.button("Apply Selected Sequence", use_container_width=True):
            st.session_state["protein_input"] = demos[demo_choice]

        uploaded = st.file_uploader("Or upload FASTA / text file (max 1 MB)", type=["fasta", "fa", "txt"])
        if uploaded is not None:
            raw_bytes = uploaded.getvalue()
            if len(raw_bytes) > MAX_UPLOAD_BYTES:
                st.error(f"Uploaded file exceeds {MAX_UPLOAD_BYTES // 1000} KB safety limit.")
            else:
                st.session_state["protein_input"] = raw_bytes.decode("utf-8", errors="replace")

        protein_text = st.text_area(
            "Protein Sequence (one-letter amino acids or FASTA)",
            key="protein_input",
            height=130,
            help="Supports raw amino acid letters or FASTA format. Optional terminal '*' encodes a stop codon.",
        )

        host_names = sorted(hosts)
        default_host_idx = host_names.index("Escherichia coli K-12") if "Escherichia coli K-12" in host_names else 0
        host = st.selectbox("Target Host Organism", host_names, index=default_host_idx)

        c_code, c_stop = st.columns(2)
        code_ids = list(codes.keys())
        table_id = c_code.selectbox(
            "NCBI Genetic Code",
            code_ids,
            index=code_ids.index(1),
            format_func=lambda tid: f"{tid}: {codes[tid]}",
        )
        stop_policy = c_stop.selectbox("Stop Codon Policy", ("terminal", "strip", "reject"), index=0)

        # Live input validation via core/validator.py (no biological logic in UI)
        records = parse_fasta(protein_text)
        if not records:
            st.warning("Enter a protein sequence above to validate.")
            valid_input = False
        else:
            if len(records) > 1:
                st.info(f"FASTA contains {len(records)} records; optimizing the first record (`{records[0].id}`).")
            val_res = validate_protein(records[0].sequence, table_id=table_id, stop_policy=stop_policy, record_id=records[0].id)
            valid_input = val_res.ok
            if val_res.ok:
                st.success(
                    f"Valid protein `{val_res.record_id}`: {len(val_res.protein)} aa"
                    + (" + terminal stop `*`" if val_res.terminal_stop else "")
                    + f" -> {3 * len(val_res.protein_with_stop)} nt DNA"
                )
            else:
                for err in val_res.errors:
                    st.error(err)
            for warn in val_res.warnings:
                st.warning(warn)

    with col_cfg:
        st.subheader("C. Optimization Settings")
        with st.expander("GC Content & Sliding-Window Constraints", expanded=True):
            gc_min, gc_max = st.slider("Global GC% Range", 0.0, 100.0, (40.0, 60.0), step=1.0)
            use_win = st.checkbox("Enable Sliding-Window GC Constraint", value=False)
            if use_win:
                w1, w2 = st.columns(2)
                window_size = int(w1.number_input("Window Size (nt)", min_value=3, max_value=150, value=18, step=3))
                w_gc_min, w_gc_max = w2.slider("Window GC% Range", 0.0, 100.0, (30.0, 75.0), step=1.0)
            else:
                window_size, w_gc_min, w_gc_max = None, None, None

        with st.expander("Codon Usage & Forbidden Motifs", expanded=True):
            u1, u2 = st.columns(2)
            min_rel = u1.slider("Min Relative Adaptiveness (drop codons below)", 0.0, 0.9, 0.0, step=0.05)
            rare_thresh = u2.slider("Rare Codon Threshold", 0.05, 0.5, 0.2, step=0.05)

            motifs_enabled = st.checkbox("Enforce Default Forbidden Motifs (`undesirable_motifs.csv`)", value=True)
            cats = list_categories(DEFAULT_MOTIFS_PATH) if DEFAULT_MOTIFS_PATH.is_file() else []
            selected_cats = st.multiselect("Motif Categories (empty = all)", cats, default=[]) if motifs_enabled and cats else []
            custom_motifs = st.text_input("Custom Prohibited Motifs (comma-separated ACGT)", value="")
            custom_both = st.checkbox("Check reverse complement for custom motifs", value=False)

        with st.expander("DP Search, 5' RNA Structure & Post-DP Analysis", expanded=True):
            s1, s2, s3 = st.columns(3)
            use_archive_cap = s1.checkbox("Cap DP Archive", value=True)
            archive_limit = int(s1.number_input("Archive Limit / State", 1, 500, 50)) if use_archive_cap else None
            pool_limit = int(s2.number_input("Candidate Pool Limit", 10, 1000, 200))
            min_codon_dist = int(s3.number_input("Min Codon Distance", 0, 50, 0))

            use_5p_dp = st.checkbox(
                "Optimize 5' mRNA Structure Inside DP (conflicting objective)",
                value=rna_stat.available,
                disabled=not rna_stat.available,
                help="Folds the opening ~30 nt inside DP after the first 10 codons to trade off codon usage vs 5' folding.",
            )
            r1, r2 = st.columns(2)
            five_prime_nt = int(r1.number_input("5' Region Length (nt)", min_value=9, max_value=60, value=30, step=3))
            five_prime_prefix_limit = int(r2.number_input("5' Prefix Beam Limit", min_value=50, max_value=10000, value=2000, step=100))

            rna_enabled = st.checkbox("Run Post-DP ViennaRNA Full Structure Analysis", value=rna_stat.available, disabled=not rna_stat.available)
            rna_ensemble = st.checkbox("Compute Ensemble Partition Function Metrics (slower)", value=False, disabled=not (rna_enabled and rna_stat.available))
            use_rna_target = st.checkbox("Set Target MFE/nt Interval for `rna_suitability` Objective", value=False, disabled=not rna_enabled)
            if use_rna_target:
                mfe_min, mfe_max = st.slider("Target MFE/nt (kcal/mol/nt)", -1.5, 0.0, (-0.5, -0.1), step=0.05)
            else:
                mfe_min, mfe_max = None, None

        with st.expander("ML Scoring & Final Ranking Preferences", expanded=False):
            ml_enabled = st.checkbox("Enable Post-DP ML Expression Scoring", value=ml_stat.available, disabled=not ml_stat.available)
            ml_ood = st.checkbox("Allow Out-of-Domain ML Predictions in Ranking", value=False, disabled=not ml_enabled)
            sort_by = st.radio("Final Ranking Mode", ("pareto", "weighted"), horizontal=True)
            w_cols = st.columns(len(PIPELINE_RANKING_OBJECTIVES))
            weights = {}
            for col, obj_name in zip(w_cols, PIPELINE_RANKING_OBJECTIVES):
                weights[obj_name] = float(col.number_input(f"W: {obj_name}", min_value=0.0, max_value=10.0, value=1.0, step=0.5))

    st.divider()
    run_btn = st.button("Run Multi-Objective Optimization", type="primary", use_container_width=True, disabled=not valid_input)
    if run_btn:
        try:
            settings = PipelineSettings(
                genetic_code_table=table_id,
                stop_policy=stop_policy,
                gc_min=gc_min,
                gc_max=gc_max,
                window_size=window_size,
                window_gc_min=w_gc_min,
                window_gc_max=w_gc_max,
                min_relative_adaptiveness=min_rel,
                rare_threshold=rare_thresh,
                archive_limit=archive_limit,
                pool_limit=pool_limit,
                min_codon_distance=min_codon_dist,
                use_five_prime_dp_objective=use_5p_dp,
                five_prime_nt=five_prime_nt,
                five_prime_prefix_limit=five_prime_prefix_limit,
                motifs_enabled=motifs_enabled,
                motif_categories=tuple(selected_cats) if selected_cats else None,
                custom_motifs=custom_motifs,
                custom_motifs_both_strands=custom_both,
                rna_enabled=rna_enabled,
                rna_mfe_per_nt_min=mfe_min,
                rna_mfe_per_nt_max=mfe_max,
                rna_ensemble=rna_ensemble,
                ml_enabled=ml_enabled,
                ml_allow_out_of_domain=ml_ood,
                ranking_weights=weights,
                sort_by=sort_by,
                record_id=records[0].id if records else "seq",
                save_history=True,
                results_dir=DEFAULT_RESULTS_DIR,
            )
            with st.spinner("Running DP optimization, constraint verification, ViennaRNA folding, and Pareto ranking..."):
                res = run_pipeline(records[0].sequence, host=host, settings=settings)
            st.session_state["last_result"] = res
            if res.ok:
                st.success(
                    f"Run `{res.run_id}` finished in {res.timings_s.get('total', 0.0):.3f}s — "
                    f"{len(res.candidates)} valid candidates ({len(res.pareto_front)} on Pareto front). "
                    "Open **Optimization Results** or **Candidate Comparison** to inspect."
                )
            else:
                for err in res.errors:
                    st.error(err)
        except Exception as exc:
            st.error(f"Pipeline execution error: {exc}")


def _render_results_page() -> None:
    st.header("D. Optimization Results")
    res: Optional[PipelineResult] = st.session_state.get("last_result")
    if res is None:
        st.info("No active optimization run in this session. Run one in **Optimize (Input & Settings)** or load a run from **History**.")
        return

    if not res.ok:
        st.error("The latest optimization run produced no valid candidates.")
        for err in res.errors:
            st.error(err)
        return

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Host", res.host)
    m2.metric("Protein Length", f"{len(res.protein.rstrip('*'))} aa")
    m3.metric("Valid Candidates", len(res.candidates))
    m4.metric("Pareto Front", len(res.pareto_front))
    m5.metric("Runtime", f"{res.timings_s.get('total', 0.0):.3f} s")

    st.markdown(f"**Original Validated Protein:** `{res.protein}`")
    if res.dp_result is not None:
        st.caption(
            f"Search space: {res.dp_result.search_space:,} | States explored: {res.dp_result.stats.states_explored:,} | "
            f"Transitions pruned: {res.dp_result.stats.pruned_total:,} (motif={res.dp_result.stats.pruned_motif}, "
            f"GC={res.dp_result.stats.pruned_gc}, window={res.dp_result.stats.pruned_window}) | "
            f"Mode: {'Approximate (bounded)' if res.dp_result.approximate else 'Exact'}"
        )

    for w in res.warnings:
        st.warning(w)
    for n in res.notes:
        st.info(n)

    df = _candidates_to_dataframe(res.candidates, res.rna_sequences)
    show_cols = [
        c for c in (
            "rank", "candidate_id", "pareto_front", "pareto_rank", "usage_suitability", "cai",
            "gc_percent", "rna_mfe", "five_prime_mfe", "five_prime_paired_fraction",
            "ml_score", "ml_confidence", "weighted_score", "valid",
        ) if c in df.columns
    ]
    st.dataframe(df[show_cols], use_container_width=True, hide_index=True)

    st.subheader("Candidate Sequence & Constraint Inspector")
    chosen_id = st.selectbox("Select Candidate", [c.id for c in res.candidates])
    cand = next(c for c in res.candidates if c.id == chosen_id)
    rna_seq = str(res.rna_sequences.get(cand.id) or cand.flags.get("rna_sequence") or "")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**DNA Sequence (formatted blocks)**")
        st.code(format_blocks(cand.dna), language="text")
        st.markdown("**Corresponding mRNA Sequence**")
        st.code(format_blocks(rna_seq), language="text")
    with c2:
        st.markdown("**RNA Secondary Structure & Hard Constraints**")
        if cand.flags.get("rna_structure"):
            st.code(cand.flags["rna_structure"], language="text")
        st.json({
            "valid": cand.flags.get("valid"),
            "constraints": cand.flags.get("constraints"),
            "scores": {k: (round(v, 5) if isinstance(v, float) else v) for k, v in cand.scores.items()},
            "ml_warnings": cand.flags.get("ml_warnings", []),
        })

    if res.rejected:
        with st.expander(f"Rejected Candidates ({len(res.rejected)})"):
            rej_rows = [{"candidate_id": c.id, "dna": c.dna, "reasons": "; ".join(reasons)} for c, reasons in res.rejected]
            st.dataframe(pd.DataFrame(rej_rows), use_container_width=True, hide_index=True)


def _render_comparison_page() -> None:
    st.header("E. Candidate Comparison & Pareto Visualization")
    res: Optional[PipelineResult] = st.session_state.get("last_result")
    if res is None or not res.ok:
        st.info("Run an optimization first to visualize the Pareto front and objective trade-offs.")
        return

    df = _candidates_to_dataframe(res.candidates, res.rna_sequences)
    df["front_label"] = df["pareto_front"].map(lambda x: "Pareto Front (Rank 0)" if x else "Dominated")

    st.subheader("Interactive Pareto Front & Trade-Off Explorer")
    numeric_cols = [
        c for c in (
            "usage_suitability", "five_prime_mfe", "rna_mfe", "gc_suitability",
            "gc_percent", "cai", "five_prime_paired_fraction", "ml_score", "weighted_score",
        )
        if c in df.columns and bool(df[c].notna().any())
    ]
    ax1, ax2 = st.columns(2)
    x_axis = ax1.selectbox("X Axis", numeric_cols, index=0)
    default_y = numeric_cols.index("five_prime_mfe") if "five_prime_mfe" in numeric_cols else min(1, len(numeric_cols) - 1)
    y_axis = ax2.selectbox("Y Axis", numeric_cols, index=default_y)

    fig_pareto = px.scatter(
        df,
        x=x_axis,
        y=y_axis,
        color="front_label",
        hover_data=["candidate_id", "rank", "gc_percent", "cai", "rna_mfe", "five_prime_mfe"],
        title=f"Trade-off Plot: {x_axis} vs {y_axis}",
        color_discrete_map={"Pareto Front (Rank 0)": "#00CC96", "Dominated": "#636EFA"},
    )
    fig_pareto.update_traces(marker=dict(size=11, line=dict(width=1, color="DarkSlateGrey")))
    st.plotly_chart(fig_pareto, use_container_width=True)

    p1, p2 = st.columns(2)
    with p1:
        fig_gc = px.histogram(
            df,
            x="gc_percent",
            color="front_label",
            nbins=15,
            title="GC% Distribution vs Target Bounds",
        )
        fig_gc.add_vline(x=res.settings.gc_min, line_dash="dash", line_color="red", annotation_text="GC min")
        fig_gc.add_vline(x=res.settings.gc_max, line_dash="dash", line_color="red", annotation_text="GC max")
        st.plotly_chart(fig_gc, use_container_width=True)

    with p2:
        top_df = df.head(min(12, len(df))).copy()
        score_cols = [
            c for c in ("usage_suitability", "gc_suitability", "cai", "weighted_score")
            if c in top_df.columns and bool(top_df[c].notna().any())
        ]
        melted = top_df.melt(id_vars=["candidate_id"], value_vars=score_cols, var_name="metric", value_name="score")
        fig_bar = px.bar(
            melted,
            x="candidate_id",
            y="score",
            color="metric",
            barmode="group",
            title="Top Candidates Score Comparison",
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    st.subheader("Individual Candidate Side-by-Side Comparison")
    picks = st.multiselect("Pick 2-4 candidates to compare", df["candidate_id"].tolist(), default=df["candidate_id"].tolist()[: min(3, len(df))])
    if picks:
        comp = df[df["candidate_id"].isin(picks)].set_index("candidate_id").T
        st.dataframe(comp, use_container_width=True)


def _render_ml_status_page() -> None:
    st.header("F. Machine Learning Status & Dataset Provenance")
    stat = model_status()
    data_path = DEFAULT_DATA_DIR / "ml_training_data.csv"
    data_rep = validate_csv(data_path, "ml_training_data")

    if not stat.available:
        st.warning("ML pipeline implemented; biological validation incomplete.")
        st.info(stat.message)
        st.markdown(f"- **Dataset file:** `data/ml_training_data.csv` ({data_rep.row_count} rows)")
        return

    meta = mv.load_metadata()
    st.success(f"Loaded `{meta.model_type}` v{meta.model_version} (`{meta.target_semantics}`)")
    st.warning(
        "Biological validation is incomplete: reported metrics are from a leakage-free grouped hold-out split "
        "on published experimental data only; designed sequences have not been wet-lab tested."
    )

    m1, m2, m3, m4 = st.columns(4)
    sel = meta.metrics["selected"]
    m1.metric("Held-out MAE", f"{sel['mae']:.4f}")
    m2.metric("Held-out RMSE", f"{sel['rmse']:.4f}")
    m3.metric("Held-out R²", f"{sel['r2']:.4f}")
    m4.metric("Dataset Records", f"{meta.dataset.get('n_records_used', 0):,}")

    st.subheader("Training Dataset Provenance & Split")
    st.json({
        "sources": meta.dataset.get("sources"),
        "references": meta.dataset.get("references"),
        "dataset_version": meta.dataset.get("version"),
        "trained_hosts": meta.trained_hosts,
        "split": meta.training.get("split"),
        "selection": meta.training.get("selection"),
        "feature_groups": list(meta.schema.groups),
        "n_features": len(meta.feature_names),
    })

    st.subheader("Model Comparison (5-Fold Grouped CV & Held-Out Test)")
    cand_rows = []
    for name, vals in meta.metrics.get("candidates", {}).items():
        cand_rows.append({"model": name, **vals})
    if "baseline_mean_predictor" in meta.metrics:
        cand_rows.append({"model": "DummyMeanBaseline", **meta.metrics["baseline_mean_predictor"], "cv_rmse": None})
    st.dataframe(pd.DataFrame(cand_rows), use_container_width=True, hide_index=True)


def _render_benchmark_page() -> None:
    st.header("Benchmarking: Greedy vs Exhaustive vs Multi-Objective DP")
    st.markdown(
        "Compares Greedy codon selection, Exhaustive enumeration (with safety cap), and Multi-Objective DP "
        "on short proteins (6-10 amino acids) using actual execution timing, `tracemalloc` peak memory, "
        "states explored/pruned, and exact Pareto-front agreement."
    )
    b1, b2, b3 = st.columns(3)
    prots_text = b1.text_input("Benchmark Proteins (comma-separated, 6-10 aa)", ",".join(DEFAULT_BENCHMARK_PROTEINS))
    max_space = int(b2.number_input("Max Exhaustive Space", 100, 200000, 50000, step=5000))
    use_5p = b3.checkbox("Include 5' RNA MFE Objective", value=rna_structure.get_status().available)

    if st.button("Run Benchmark Suite", type="primary"):
        prots = [p.strip() for p in prots_text.split(",") if p.strip()]
        with st.spinner("Running Greedy vs Exhaustive vs DP benchmarks..."):
            report = run_benchmark(
                proteins=prots,
                settings=BenchmarkSettings(max_exhaustive_space=max_space, use_five_prime_mfe=use_5p),
            )
            export_benchmark_csv(report, DEFAULT_BENCHMARK_CSV)
        st.session_state["benchmark_report"] = report
        st.success(f"Benchmark completed and saved to `{DEFAULT_BENCHMARK_CSV.name}`.")

    report = st.session_state.get("benchmark_report")
    if report is None and DEFAULT_BENCHMARK_CSV.is_file():
        st.caption("Showing previously generated benchmark CSV (`results/benchmark_results.csv`):")
        st.dataframe(pd.read_csv(DEFAULT_BENCHMARK_CSV), use_container_width=True, hide_index=True)
        return
    if report is None:
        st.info("Click **Run Benchmark Suite** to execute live comparisons.")
        return

    df = report.to_dataframe()
    st.dataframe(df, use_container_width=True, hide_index=True)
    figs = build_benchmark_figures(report)
    c1, c2 = st.columns(2)
    c1.plotly_chart(figs["runtime"], use_container_width=True)
    c2.plotly_chart(figs["states"], use_container_width=True)
    st.plotly_chart(figs["pareto_size"], use_container_width=True)


def _render_history_page() -> None:
    st.header("G. Optimization Run History")
    runs = list_runs(DEFAULT_RESULTS_DIR)
    if not runs:
        st.info("No saved runs found in `results/`. Complete an optimization run to persist its reproducible record.")
        return

    labels = {f"{r['run_id']} | {r.get('normalized_protein', '')[:16]} | {r.get('host', '')}": r for r in runs}
    chosen_label = st.selectbox("Inspect Saved Run", list(labels.keys()))
    chosen = labels[chosen_label]

    h1, h2, h3, h4 = st.columns(4)
    h1.metric("Host", str(chosen.get("host", "")))
    h2.metric("Runtime (s)", f"{chosen.get('execution_time_s', 0.0):.4f}")
    h3.metric("States Explored", f"{chosen.get('states_explored', 0):,}")
    h4.metric("Pareto Front", chosen.get("pareto_ranking", {}).get("n_non_dominated", 0))

    st.subheader("Candidates in Selected Run")
    hist_df = _history_run_to_dataframe(chosen)
    if not hist_df.empty:
        st.dataframe(hist_df.drop(columns=["dna_sequence", "rna_sequence"], errors="ignore"), use_container_width=True, hide_index=True)
    with st.expander("Run Configuration, Versions & Validation Status"):
        st.json({
            "algorithm_configuration": chosen.get("algorithm_configuration"),
            "optimization_settings": chosen.get("optimization_settings"),
            "versions": chosen.get("versions"),
            "validation_status": chosen.get("validation_status"),
            "warnings": chosen.get("warnings"),
            "notes": chosen.get("notes"),
        })

    if len(runs) >= 2:
        st.subheader("Compare Two Runs")
        ca, cb = st.columns(2)
        la = ca.selectbox("Run A", list(labels.keys()), index=0, key="cmp_a")
        lb = cb.selectbox("Run B", list(labels.keys()), index=min(1, len(labels) - 1), key="cmp_b")
        st.json(compare_runs(labels[la], labels[lb]))


def _render_export_page() -> None:
    st.header("H. Export Results")
    res: Optional[PipelineResult] = st.session_state.get("last_result")

    if res is None or not res.ok:
        st.info("No active optimization results to export yet. Run an optimization first.")
    else:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            csv_path = tmp / f"{res.run_id}.csv"
            fasta_path = tmp / f"{res.run_id}.fasta"
            all_cands = res.candidates + [c for c, _ in res.rejected]
            export_csv(all_cands, csv_path, host=res.host, genetic_code_table=res.genetic_code_table)
            fasta_res = export_fasta(res.candidates, fasta_path, host=res.host)
            csv_bytes = csv_path.read_bytes()
            fasta_bytes = fasta_path.read_bytes()
            json_bytes = json.dumps(build_run_record(res), indent=2, ensure_ascii=False).encode("utf-8")

        st.markdown(
            f"Ready to export **{len(res.candidates)}** validated candidates "
            f"(FASTA records: {fasta_res.n_written}; all DNA verified to translate to `{res.protein}`)."
        )
        e1, e2, e3 = st.columns(3)
        e1.download_button("Download FASTA", data=fasta_bytes, file_name=f"mocoudpsgd_{res.run_id}.fasta", mime="text/plain", use_container_width=True)
        e2.download_button("Download CSV (All Metrics)", data=csv_bytes, file_name=f"mocoudpsgd_{res.run_id}.csv", mime="text/csv", use_container_width=True)
        e3.download_button("Download JSON (Reproducible Run)", data=json_bytes, file_name=f"mocoudpsgd_{res.run_id}.json", mime="application/json", use_container_width=True)

    if DEFAULT_BENCHMARK_CSV.is_file():
        st.subheader("Benchmark Results Export")
        st.download_button(
            "Download Benchmark CSV",
            data=DEFAULT_BENCHMARK_CSV.read_bytes(),
            file_name="benchmark_results.csv",
            mime="text/csv",
        )


def main() -> None:
    st.set_page_config(page_title="MOCOUDPSGD — Multi-Objective Codon Optimizer", layout="wide")
    _init_state()

    st.sidebar.title("MOCOUDPSGD v2.0")
    st.sidebar.caption("DP + ViennaRNA + Optional ML")
    section = st.sidebar.radio("Navigation", SECTIONS)

    if section == "Dashboard":
        _render_dashboard()
    elif section == "Optimize (Input & Settings)":
        _render_optimize_page()
    elif section == "Optimization Results":
        _render_results_page()
    elif section == "Candidate Comparison":
        _render_comparison_page()
    elif section == "ML Status":
        _render_ml_status_page()
    elif section == "Benchmarking":
        _render_benchmark_page()
    elif section == "History":
        _render_history_page()
    elif section == "Export":
        _render_export_page()


if __name__ == "__main__":
    main()
