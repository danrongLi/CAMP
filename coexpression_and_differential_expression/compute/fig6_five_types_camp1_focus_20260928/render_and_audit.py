"""Restyle unchanged five-population GO curves and audit fixed-resolution pairs."""
from pathlib import Path
import hashlib
import importlib.util
import json
import os

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
os.environ.setdefault("MPLCONFIGDIR", str(HERE / "tmp/matplotlib"))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, MaxNLocator, ScalarFormatter

spec = importlib.util.spec_from_file_location("previous_renderer", BASE / "fig6_publication_fonts_20260924/render_A.py")
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
METHODS, TYPES = old.METHODS, old.TYPES
FIG_SOURCE = old.SOURCE
SCORE_SOURCE = BASE / "fig6_profile_filter_sensitivity_20260926/results/go_scores.csv"
PAIR_SOURCE = BASE / "fig6_profile_filter_sensitivity_20260926/results/exclusive_pairs.csv.gz"
SETTINGS_SOURCE = BASE / "advisor_purity_profile_filters_20260928/tables/selected_partitions_near1000.csv"
STYLE_SOURCE = BASE / "fig6_publication_fonts_20260924/results/A_two_cell_types_CAMP1_focus_wider_two_row_legend_validation.json"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    for folder in ["output/pdf", "output/png", "tables", "results", "tmp"]:
        (HERE / folder).mkdir(parents=True, exist_ok=True)
    sources = [FIG_SOURCE, SCORE_SOURCE, PAIR_SOURCE, SETTINGS_SOURCE, STYLE_SOURCE]
    before = {str(p): sha(p) for p in sources}
    original = next(f for f in json.loads(FIG_SOURCE.read_text())["figures"] if f["x_scale"] == "linear")
    style = json.loads(STYLE_SOURCE.read_text())
    scores = pd.read_csv(SCORE_SOURCE).query("variant == 'baseline'").copy()
    assert len(scores) == 375
    assert scores.loc[scores.reason.eq("ok"), "n_top"].eq(1000).all()
    assert scores.loc[scores.reason.eq("ok"), "n_full_selected"].eq(1000).all()
    indexed = scores.set_index(["cell_type", "method", "setting"], verify_integrity=True)
    series = {(r["cell_type"], r["method"]): r for r in original["point_audit"]}
    plot_rows = []
    for (typ, method), r in series.items():
        for setting, x, y in zip(r["settings"], r["x"], r["y"]):
            s = indexed.loc[(typ, method, setting)]
            np.testing.assert_allclose(s.original_graining, x, atol=1e-12, rtol=0)
            if y is None:
                assert s.reason != "ok" and pd.isna(s.go_ratio)
            else:
                assert s.reason == "ok"
                np.testing.assert_allclose(s.go_ratio, y, atol=1e-12, rtol=0)
            plot_rows.append({"cell_type": typ, "method": method, "setting": setting,
                "graining_level": x, "available": s.reason == "ok", "reason": s.reason,
                "GO_match_score_ratio": y,
                "numerator_mean_GO_match_score": s.mean_go_metacell_only if s.reason == "ok" else np.nan,
                "denominator_mean_GO_match_score": s.mean_go_full_only if s.reason == "ok" else np.nan,
                "metacell_exclusive_pairs": s.metacell_exclusive_pairs,
                "single_cell_exclusive_pairs": s.full_exclusive_pairs})
    plotdata = pd.DataFrame(plot_rows)
    assert len(plotdata) == len(scores)
    plotdata.to_csv(HERE / "tables/five_population_curve_values.csv", index=False)

    settings = pd.read_csv(SETTINGS_SOURCE)
    near = scores.merge(settings.drop(columns=["source_file", "source_column"]), on=["method", "setting"], validate="many_to_one")
    assert len(near) == 45 and near.reason.eq("ok").all()
    near["n_M"] = near.n_top.astype(int)
    near["n_F"] = near.n_full_selected.astype(int)
    near["n_shared"] = near.shared_pairs.astype(int)
    near["n_M_only"] = near.metacell_exclusive_pairs.astype(int)
    near["n_F_only"] = near.full_exclusive_pairs.astype(int)
    assert near.n_M_only.eq(1000 - near.n_shared).all()
    assert near.n_M_only.eq(near.n_F_only).all()
    near["mu_meta"] = near.mean_go_metacell_only
    near["mu_cell"] = near.mean_go_full_only
    near["R_GO"] = near.go_ratio
    for source, name in [("missing_metacell_only", "missing_M_only"), ("missing_full_only", "missing_F_only"),
                         ("zero_score_metacell_only", "zero_M_only"), ("zero_score_full_only", "zero_F_only")]:
        near[name] = near[source].astype(int)
    near["both_annotated_M_only"] = near.n_M_only - near.missing_M_only
    near["both_annotated_F_only"] = near.n_F_only - near.missing_F_only
    near["diagnostic_mu_meta_both_annotated"] = near.mu_meta * near.n_M_only / near.both_annotated_M_only
    near["diagnostic_mu_cell_both_annotated"] = near.mu_cell * near.n_F_only / near.both_annotated_F_only
    near["diagnostic_ratio_both_annotated"] = near.diagnostic_mu_meta_both_annotated / near.diagnostic_mu_cell_both_annotated
    # Independent verification of saved summary means against every exclusive-pair record.
    kept = []
    selected_settings = set(settings.setting)
    for chunk in pd.read_csv(PAIR_SOURCE, chunksize=100000):
        kept.append(chunk[chunk.variant.eq("baseline") & chunk.setting.isin(selected_settings)])
    pairs = pd.concat(kept, ignore_index=True)
    grouped = pairs.groupby(["setting", "cell_type", "exclusive_set"]).agg(
        n=("jaccard", "size"), mean=("jaccard", "mean"), missing=("missing_annotation", "sum"),
        zero=("jaccard", lambda s: int(s.eq(0).sum())))
    max_difference = 0.0
    for r in near.itertuples():
        for label, n, mean, missing, zero in [
            ("metacell_only", r.n_M_only, r.mu_meta, r.missing_M_only, r.zero_M_only),
            ("full_only", r.n_F_only, r.mu_cell, r.missing_F_only, r.zero_F_only)]:
            g = grouped.loc[(r.setting, r.cell_type, label)]
            assert (g["n"], g["missing"], g["zero"]) == (n, missing, zero)
            np.testing.assert_allclose(g["mean"], mean, atol=1e-12, rtol=0)
            max_difference = max(max_difference, abs(g["mean"] - mean))
        np.testing.assert_allclose(r.mu_meta / r.mu_cell, r.R_GO, atol=1e-12, rtol=0)
    columns = ["method", "cell_type", "setting", "requested_native_metacells", "native_metacells",
        "nonempty_covid_profiles", "covid_cohort_cells", "covid_graining", "n_profiles", "effective_profiles",
        "n_M", "n_F", "n_shared", "n_M_only", "n_F_only", "missing_M_only", "missing_F_only",
        "zero_M_only", "zero_F_only", "mu_meta", "mu_cell", "R_GO", "both_annotated_M_only", "both_annotated_F_only",
        "diagnostic_mu_meta_both_annotated", "diagnostic_mu_cell_both_annotated", "diagnostic_ratio_both_annotated"]
    near["method"] = pd.Categorical(near.method, METHODS, ordered=True)
    near["cell_type"] = pd.Categorical(near.cell_type, TYPES, ordered=True)
    near = near.sort_values(["cell_type", "method"])
    near[columns].to_csv(HERE / "tables/all_five_types_pair_diagnostics_near1000.csv", index=False)
    nkb = near[near.cell_type.isin(["NK", "B"])]
    nkb[columns].to_csv(HERE / "tables/NK_B_pair_diagnostics_near1000.csv", index=False)
    counts = nkb.pivot(index="method", columns="cell_type", values="n_M_only").reindex(METHODS)[["NK", "B"]]
    counts.columns = ["NK_metacell_exclusive_pairs", "B_metacell_exclusive_pairs"]
    counts.to_csv(HERE / "tables/NK_B_exclusive_pair_counts_near1000.csv")
    pairs[pairs.cell_type.isin(["NK", "B"])].merge(settings[["method", "setting"]], on="setting", validate="many_to_one").to_csv(
        HERE / "tables/NK_B_exclusive_gene_pairs_near1000.csv.gz", index=False)

    plt.rcParams.update({"font.family": "Helvetica", "font.size": 8, "pdf.fonttype": 42,
        "ps.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": .5, "figure.facecolor": "white", "axes.unicode_minus": True})
    figure_audits = []
    lookup = plotdata.set_index(["cell_type", "method", "setting"])
    for metric in ["ratio", "numerator"]:
        fig, axes = plt.subplots(1, 5, figsize=(6.8, 2.3))
        fig.subplots_adjust(left=.52 / 6.8, right=6.67 / 6.8, bottom=.82 / 2.3, top=2.07 / 2.3, wspace=.45)
        ylim = {}
        for ax, typ in zip(axes, TYPES):
            values = []
            for method, color, marker, linestyle in zip(METHODS, old.COLORS, old.MARKERS, old.STYLES):
                s = series[(typ, method)]
                x = np.asarray(s["x"], dtype=float)
                if metric == "ratio":
                    y = np.asarray([np.nan if v is None else v for v in s["y"]], dtype=float)
                else:
                    y = np.asarray([lookup.loc[(typ, method, setting), "numerator_mean_GO_match_score"] for setting in s["settings"]], dtype=float)
                line, = ax.plot(x, y, color=color, marker=marker, linestyle=linestyle,
                    markerfacecolor="white", **style["series_styles"][method])
                np.testing.assert_array_equal(line.get_xdata(), x)
                np.testing.assert_array_equal(line.get_ydata(), y)
                values.extend(y[np.isfinite(y)].tolist())
            if metric == "ratio":
                ax.axhline(1, color="#888888", linewidth=.4, linestyle=(0, (3, 3)), zorder=0)
                bounds = original["y_limits"][typ]
            else:
                lo, hi = min(values), max(values)
                padding = max((hi - lo) * .09, .005)
                bounds = [max(0, lo - padding), hi + padding]
            ax.set_ylim(*bounds)
            ylim[typ] = bounds
            assert all(bounds[0] <= v <= bounds[1] for v in values)
            ax.set_xlim(10, 40)
            ax.xaxis.set_major_locator(FixedLocator([10, 20, 30, 40]))
            ax.xaxis.set_major_formatter(ScalarFormatter())
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.tick_params(axis="both", labelsize=8, length=2, width=.5, pad=2)
            ax.set_title(typ, fontsize=8.5, pad=4)
        ylabel = fig.text(.12 / 6.8, 1.445 / 2.3,
            "GO match score ratio" if metric == "ratio" else "GO match score",
            ha="center", va="center", rotation=90, fontsize=8)
        xlabel = fig.text((.52 + 6.67) / 2 / 6.8, .49 / 2.3,
            "Graining level (Average COVID cells per metacell)", ha="center", va="center", fontsize=8)
        handles = [Line2D([], [], color=color, marker=marker, linestyle=linestyle,
            markerfacecolor="white", label=method, **style["series_styles"][method])
            for method, color, marker, linestyle in zip(METHODS, old.COLORS, old.MARKERS, old.STYLES)]
        handles = [handles[r * 5 + c] for c in range(5) for r in range(2) if r * 5 + c < 9]
        legend = fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=8,
            bbox_to_anchor=(.53, .035 / 2.3), frameon=False, columnspacing=1.2,
            handlelength=1.6, handletextpad=.4, borderaxespad=0, borderpad=0)
        for text in legend.get_texts():
            if text.get_text() == "CAMP1":
                text.set_fontweight("bold")
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for artist in [xlabel, ylabel, legend]:
            bb = artist.get_window_extent(renderer)
            assert bb.x0 >= 0 and bb.x1 <= fig.bbox.width and bb.y0 >= 0 and bb.y1 <= fig.bbox.height
        assert legend.get_window_extent(renderer).y1 < xlabel.get_window_extent(renderer).y0
        stem = (original["stem"] + "_five_cell_types_CAMP1_focus_two_row_legend" if metric == "ratio" else
                "fig6A_covid_goa_weighted_numerator_top1000_five_cell_types_CAMP1_focus_two_row_legend")
        paths = {}
        for extension in ["pdf", "png"]:
            out = HERE / "output" / extension / f"{stem}.{extension}"
            fig.savefig(out, dpi=300, facecolor="white")
            paths[extension] = str(out)
        figure_audits.append({"metric": metric, "paths": paths, "y_limits": ylim,
            "overall_title": None, "cell_types": TYPES, "methods": METHODS,
            "CAMP1_emphasized": True, "series_styles": style["series_styles"],
            "fonts_pt": {"labels_ticks_legend": 8, "facet_titles": 8.5},
            "canvas_inches": [6.8, 2.3], "x_scale": "linear", "y_scale": "linear",
            "original_points_and_gaps_preserved": True, "available_points": int(plotdata.available.sum())})
        plt.close(fig)
    assert {str(p): sha(p) for p in sources} == before
    audit = {"sources_sha256": before, "source_files_unchanged": True,
        "all_available_top_lists_have_1000_pairs": True, "available_curve_points": 373,
        "near1000_comparisons_checked": 45, "exclusive_pair_records_checked": len(pairs),
        "maximum_saved_pair_mean_difference": max_difference,
        "missing_GO_pairs_retained_with_zero": True, "figures": figure_audits}
    (HERE / "results/validation.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(nkb[["method", "cell_type", "n_M_only", "mu_meta", "mu_cell", "R_GO", "missing_M_only", "missing_F_only"]].to_string(index=False))
    print(json.dumps({"figures": [f["paths"] for f in figure_audits], "pair_records_checked": len(pairs), "max_error": max_difference}, indent=2))


if __name__ == "__main__":
    main()
