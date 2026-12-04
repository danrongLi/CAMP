"""Layout-only Fig. 6A, preserving the saved data and axis limits."""
from pathlib import Path
import argparse
import hashlib
import json
import os

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
os.environ.setdefault("MPLCONFIGDIR", str(HERE / "tmp/matplotlib"))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, MaxNLocator, ScalarFormatter

METHODS = ["CAMP1", "CAMP2", "CAMP3", "CAMP4", "SEACells", "SuperCell", "MetaCell", "MetaCell2", "MetaQ"]
COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#bcbd22", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "h", "*"]
STYLES = ["-", "-", "-", "-", "--", "--", ":", ":", "-."]
TYPES = ["CD8m T", "CD4m T", "CD4n T", "NK", "B"]
SOURCE = BASE / "fig6_sensitivity_20260921/weighted_logy_audit_20260922/results/goa_all_linear_y_validation.json"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cell-types', nargs='+', default=TYPES)
    parser.add_argument('--suffix', default='')
    parser.add_argument('--width', type=float, default=6.5)
    parser.add_argument('--height', type=float, default=1.9)
    parser.add_argument('--legend-columns', type=int, default=9)
    parser.add_argument('--match-original-panel-size', action='store_true',
        help='Match the physical plot dimensions of the original five-panel figure.')
    parser.add_argument('--compact-layout', action='store_true',
        help='Use the compact two-panel labels and legend, filling the requested width.')
    parser.add_argument('--compact-bottom-reduction', type=float, default=0,
        help='Remove spare bottom space in inches when the compact legend has fewer rows.')
    parser.add_argument('--emphasize', choices=METHODS, default=None,
        help='Emphasize one method while preserving every other series and its color.')
    parser.add_argument('--emphasis-line-multiplier', type=float, default=1.8)
    parser.add_argument('--plain-method-labels', action='store_true',
        help='Omit parenthetical descriptions from the legend.')
    parser.add_argument('--wspace', type=float, default=None)
    parser.add_argument('--line-width', type=float, default=.62)
    parser.add_argument('--marker-size', type=float, default=1.9)
    parser.add_argument('--marker-edge-width', type=float, default=.37)
    args = parser.parse_args()
    assert args.width > 0 and args.height > 0
    assert 1 <= args.legend_columns <= len(METHODS)
    assert min(args.line_width, args.marker_size, args.marker_edge_width) > 0
    assert args.emphasis_line_multiplier > 0
    assert not (args.compact_layout and args.match_original_panel_size)
    assert 0 <= args.compact_bottom_reduction < .5
    if args.compact_bottom_reduction:
        assert args.compact_layout
    if args.emphasize:
        assert args.suffix, 'An emphasis version must use a separate filename.'
    types = args.cell_types
    assert types and len(types) == len(set(types)) and all(t in TYPES for t in types)
    assert not args.suffix or all(c.isalnum() or c in '_-' for c in args.suffix)
    if types != TYPES:
        assert args.suffix, 'A subset must use a new filename to preserve the original figure.'
    before = sha(SOURCE)
    data = json.loads(SOURCE.read_text())
    source = next(f for f in data["figures"] if f["x_scale"] == "linear")
    stem = source["stem"] + args.suffix
    plt.rcParams.update({"font.family": "Helvetica", "font.size": 8,
        "pdf.fonttype": 42, "ps.fonttype": 42, "axes.spines.top": False,
        "axes.spines.right": False, "axes.linewidth": .5,
        "figure.facecolor": "white", "axes.unicode_minus": True})
    # Exact output width avoids font changes caused by tight-bbox rescaling.
    fig, axes = plt.subplots(1, len(types), figsize=(args.width, args.height), squeeze=False)
    axes = axes.ravel()
    panel_spacing = args.wspace if args.wspace is not None else (.30 if len(types)==2 else .42)
    assert panel_spacing >= 0
    original_panel_inches = None
    if args.match_original_panel_size or args.compact_layout:
        assert len(types) == 2, 'The compact original-size layout is for two panels.'
        original_panel_inches = [6.5 * (.980 - .079) / (5 + 4 * .42),
            1.9 * (.865 - .32)]
        panel_spacing = .42 if args.wspace is None else args.wspace
        left_inches, bottom_inches = .50, 1.08 - args.compact_bottom_reduction
        panel_span_inches = (original_panel_inches[0] * (2 + panel_spacing)
            if args.match_original_panel_size else args.width - left_inches - .12)
        right_inches = left_inches + panel_span_inches
        top_inches = bottom_inches + original_panel_inches[1]
        assert right_inches < args.width and top_inches < args.height
        fig.subplots_adjust(left=left_inches / args.width,
            right=right_inches / args.width, top=top_inches / args.height,
            bottom=bottom_inches / args.height, wspace=panel_spacing)
        ylabel_position = [.10 / args.width,
            (bottom_inches + original_panel_inches[1] / 2) / args.height]
        xlabel_position = [(left_inches + panel_span_inches / 2) / args.width,
            (.73 - args.compact_bottom_reduction) / args.height]
        xlabel_text = 'Graining level\n(Average COVID cells per metacell)'
        legend_bottom = .035 / args.height
    else:
        fig.subplots_adjust(left=.079, right=.980, top=.865, bottom=.32,
            wspace=panel_spacing)
        ylabel_position = [.018, .60]
        xlabel_position = [.53, .177]
        xlabel_text = 'Graining level (Average COVID cells per metacell)'
        legend_bottom = .005
    lookup = {(r["cell_type"], r["method"]): r for r in source["point_audit"]}
    def series_style(method):
        highlighted = method == args.emphasize
        return dict(linewidth=args.line_width * (args.emphasis_line_multiplier if highlighted else 1),
            markersize=args.marker_size * (1.25 if highlighted else 1),
            markeredgewidth=args.marker_edge_width * (1.35 if highlighted else 1),
            zorder=4 if highlighted else 2)
    plotted = []
    for ax, typ in zip(axes, types):
        for method, color, marker, style in zip(METHODS, COLORS, MARKERS, STYLES):
            row = lookup[(typ, method)]
            x = np.array(row["x"], dtype=float)
            y = np.array([np.nan if v is None else v for v in row["y"]], dtype=float)
            line, = ax.plot(x, y, color=color, marker=marker, linestyle=style,
                markerfacecolor="white", **series_style(method))
            np.testing.assert_array_equal(line.get_xdata(), x)
            np.testing.assert_array_equal(line.get_ydata(), y)
            plotted.append(row)
        ax.axhline(1, color="#888888", linewidth=.4, linestyle=(0, (3, 3)), zorder=0)
        ax.set_xlim(10, 40)
        ax.set_ylim(*source["y_limits"][typ])
        ax.xaxis.set_major_locator(FixedLocator([10, 20, 30, 40]))
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.tick_params(axis="both", labelsize=8, length=2.0, width=.5, pad=2.0)
        ax.set_title(typ, fontsize=8.5, pad=4)
        assert all(source["y_limits"][typ][0] <= v <= source["y_limits"][typ][1]
            for r in source["point_audit"] if r["cell_type"] == typ
            for v in r["y"] if v is not None)
    ylabel = fig.text(*ylabel_position, "GO match score ratio", rotation=90,
        ha="center", va="center", fontsize=8)
    xlabel = fig.text(*xlabel_position, xlabel_text,
        ha="center", va="center", fontsize=8)
    handles = [Line2D([], [], color=c, marker=m, linestyle=s,
        markerfacecolor="white", **series_style(name),
        label=name + (' (default)' if name == args.emphasize == 'CAMP1'
            and not args.plain_method_labels else ''))
        for name, c, m, s in zip(METHODS, COLORS, MARKERS, STYLES)]
    # Matplotlib fills legend columns first; retain the original left-to-right
    # method order when a narrower layout wraps the legend onto multiple rows.
    legend_rows = (len(handles) + args.legend_columns - 1) // args.legend_columns
    handles = [handles[r * args.legend_columns + c]
        for c in range(args.legend_columns) for r in range(legend_rows)
        if r * args.legend_columns + c < len(handles)]
    legend = fig.legend(handles=handles, loc="lower center", ncol=args.legend_columns, fontsize=8,
        bbox_to_anchor=(.5, legend_bottom), frameon=False, columnspacing=.55,
        handlelength=1.15, handletextpad=.27, borderaxespad=0, borderpad=0)
    if args.emphasize:
        for label in legend.get_texts():
            if label.get_text().split(' (')[0] == args.emphasize:
                label.set_fontweight('bold')
    fig.canvas.draw()
    bb = legend.get_window_extent(fig.canvas.get_renderer())
    assert bb.x0 >= 0 and bb.x1 <= fig.bbox.width, "Legend must fit at 8 pt"
    for text_artist in [xlabel, ylabel]:
        text_bb = text_artist.get_window_extent(fig.canvas.get_renderer())
        assert text_bb.x0 >= 0 and text_bb.x1 <= fig.bbox.width
        assert text_bb.y0 >= 0 and text_bb.y1 <= fig.bbox.height
    assert bb.y1 < xlabel.get_window_extent(fig.canvas.get_renderer()).y0
    if args.match_original_panel_size:
        for ax in axes:
            np.testing.assert_allclose(
                [ax.get_position().width * args.width,
                 ax.get_position().height * args.height], original_panel_inches)
    assert sha(SOURCE) == before
    for ext in ["pdf", "png"]:
        folder = HERE / "output" / ext
        folder.mkdir(parents=True, exist_ok=True)
        fig.savefig(folder / f"{stem}.{ext}", dpi=300, facecolor="white")
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / f"A{args.suffix}_validation.json").write_text(json.dumps({
        "source": str(SOURCE), "source_sha256": before,
        "original_values_limits_and_gaps_unchanged": True,
        "source_figure": source["paths"]["pdf"], "point_audit": plotted,
        "font": "Helvetica", "labels_ticks_legend_pt": 8, "facet_titles_pt": 8.5,
        "canvas_inches": [args.width, args.height], "overall_title": None,
        "legend_columns": args.legend_columns,
        "legend_reading_order": METHODS,
        "matches_original_five_panel_size": args.match_original_panel_size,
        "compact_layout": args.compact_layout,
        "compact_bottom_reduction_inches": args.compact_bottom_reduction,
        "emphasized_method": args.emphasize,
        "plain_method_labels": args.plain_method_labels,
        "emphasis_line_multiplier": args.emphasis_line_multiplier,
        "series_styles": {m: series_style(m) for m in METHODS},
        "original_five_panel_plot_inches": original_panel_inches,
        "subplot_wspace": panel_spacing,
        "line_width_pt": args.line_width, "marker_size_pt": args.marker_size,
        "marker_edge_width_pt": args.marker_edge_width,
        "axes_positions": [list(ax.get_position().bounds) for ax in axes],
        "cell_types": types, "post_hoc_population_subset": types != TYPES,
        "x_scale": "linear", "y_scale": "linear",
        "y_limits": {t: source["y_limits"][t] for t in types},
        "legend_bbox_px": list(bb.bounds)}, indent=2) + "\n")
    plt.close(fig)
    print("Rendered Fig. 6A with unchanged data and axes.")


if __name__ == "__main__":
    main()
