"""Layout-only variants: one-row legend and a 2.6-point CAMP1 line."""
from pathlib import Path
import csv
import hashlib
import importlib.util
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

spec = importlib.util.spec_from_file_location("style_source", BASE / "fig6_publication_fonts_20260924/render_A.py")
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
audit_path = HERE / "results/validation.json"
data_path = HERE / "tables/five_population_curve_values.csv"
hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in [audit_path, data_path]}
previous = json.loads(audit_path.read_text())
with data_path.open(newline="") as stream:
    data = list(csv.DictReader(stream))
assert len(data) == 375
plt.rcParams.update({"font.family": "Helvetica", "font.size": 8, "pdf.fonttype": 42,
    "ps.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": .5, "figure.facecolor": "white", "axes.unicode_minus": True})
output = []
for source in previous["figures"]:
    metric = source["metric"]
    styles = json.loads(json.dumps(source["series_styles"]))
    styles["CAMP1"]["linewidth"] = 2.6
    width, height = 6.8, 2.12
    fig, axes = plt.subplots(1, 5, figsize=(width, height))
    fig.subplots_adjust(left=.52 / width, right=6.67 / width, bottom=.64 / height, top=1.89 / height, wspace=.45)
    point_audit = []
    for ax, typ in zip(axes, old.TYPES):
        for method, color, marker, linestyle in zip(old.METHODS, old.COLORS, old.MARKERS, old.STYLES):
            rows = [r for r in data if r["cell_type"] == typ and r["method"] == method]
            x = np.asarray([float(r["graining_level"]) for r in rows])
            field = "GO_match_score_ratio" if metric == "ratio" else "numerator_mean_GO_match_score"
            y = np.asarray([float(r[field]) if r[field] else np.nan for r in rows])
            line, = ax.plot(x, y, color=color, marker=marker, linestyle=linestyle,
                markerfacecolor="white", **styles[method])
            np.testing.assert_array_equal(line.get_xdata(), x)
            np.testing.assert_array_equal(line.get_ydata(), y)
            point_audit.append({"cell_type": typ, "method": method, "settings": [r["setting"] for r in rows],
                "x": x.tolist(), "y": [None if not np.isfinite(v) else v for v in y]})
        if metric == "ratio":
            ax.axhline(1, color="#888888", linewidth=.4, linestyle=(0, (3, 3)), zorder=0)
        ax.set_ylim(*source["y_limits"][typ])
        ax.set_xlim(10, 40)
        ax.xaxis.set_major_locator(FixedLocator([10, 20, 30, 40]))
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.tick_params(axis="both", labelsize=8, length=2, width=.5, pad=2)
        ax.set_title(typ, fontsize=8.5, pad=4)
    ylabel = fig.text(.12 / width, 1.265 / height,
        "GO match score ratio" if metric == "ratio" else "GO match score",
        ha="center", va="center", rotation=90, fontsize=8)
    xlabel = fig.text((.52 + 6.67) / 2 / width, .31 / height,
        "Graining level (Average COVID cells per metacell)", ha="center", va="center", fontsize=8)
    handles = [Line2D([], [], color=color, marker=marker, linestyle=linestyle,
        markerfacecolor="white", label=method, **styles[method])
        for method, color, marker, linestyle in zip(old.METHODS, old.COLORS, old.MARKERS, old.STYLES)]
    legend = fig.legend(handles=handles, loc="lower center", ncol=9, fontsize=8,
        bbox_to_anchor=(.5, .025 / height), frameon=False, columnspacing=.55,
        handlelength=1.35, handletextpad=.30, borderaxespad=0, borderpad=0)
    for label in legend.get_texts():
        if label.get_text() == "CAMP1":
            label.set_fontweight("bold")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for artist in [xlabel, ylabel, legend]:
        bb = artist.get_window_extent(renderer)
        assert bb.x0 >= 0 and bb.x1 <= fig.bbox.width and bb.y0 >= 0 and bb.y1 <= fig.bbox.height
    assert legend.get_window_extent(renderer).y1 < xlabel.get_window_extent(renderer).y0
    legend_y = [label.get_window_extent(renderer).y0 for label in legend.get_texts()]
    assert max(legend_y) - min(legend_y) < 1
    stem = Path(source["paths"]["pdf"]).stem.replace("two_row_legend", "one_row_legend_thicker")
    paths = {}
    for ext in ["pdf", "png"]:
        path = HERE / "output" / ext / f"{stem}.{ext}"
        fig.savefig(path, dpi=300, facecolor="white")
        paths[ext] = str(path)
    output.append({**source, "paths": paths, "series_styles": styles, "canvas_inches": [width, height],
        "legend_columns": 9, "legend_rows": 1, "legend_font_pt": 8,
        "points_unchanged_from_previous": True, "point_audit": point_audit,
        "legend_bbox_px": list(legend.get_window_extent(renderer).bounds)})
    plt.close(fig)
assert hashes == {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in [audit_path, data_path]}
(HERE / "results/validation_one_row_legend_thicker.json").write_text(json.dumps({
    "source_hashes": hashes, "source_files_unchanged": True, "figures": output}, indent=2) + "\n")
print(json.dumps([r["paths"] for r in output], indent=2))
