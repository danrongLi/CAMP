#!/usr/bin/env python3
"""COVID cell type DE from frozen native profiles; all output stays here."""
from pathlib import Path
import gc
import hashlib
import json
import os
import sys
import time

HERE = Path(__file__).resolve().parent
os.environ.setdefault("NUMBA_CACHE_DIR", str(HERE / ".cache/numba"))
os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".cache/matplotlib"))
Path(os.environ["NUMBA_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE.parent / "celltype_metaq_exact_v2/vendor"))
import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy
from scipy import sparse, stats

SOURCE = HERE.parents[1] / "de_fixed_partitions_v1"
METHODS = ["CAMP1", "CAMP2", "CAMP3", "CAMP4", "SEACells", "SuperCell", "MetaCell", "MetaCell2", "MetaQ"]
ALL = ["Full cells", *METHODS]
RESULTS = HERE / "results"
TOP_N = 2000


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save_json(value, path):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def slug(method):
    return "full_cells" if method == "Full cells" else method.lower()


def top_tau(full, meta):
    a = full.sort_values("wilcoxon_rank").iloc[:TOP_N].set_index("gene").wilcoxon_rank.to_dict()
    b = meta.sort_values("wilcoxon_rank").iloc[:TOP_N].set_index("gene").wilcoxon_rank.to_dict()
    names = sorted(a.keys() | b.keys())
    x = np.array([a.get(g, TOP_N + 1) for g in names])
    y = np.array([b.get(g, TOP_N + 1) for g in names])
    value = float(stats.kendalltau(x, y, variant="b").statistic)
    # Independent direct pair counting, no SciPy correlation routine.
    nc = nd = tx = ty = 0
    for i in range(len(x) - 1):
        dx, dy = np.sign(x[i+1:] - x[i]), np.sign(y[i+1:] - y[i])
        nc += int(np.sum(dx * dy > 0)); nd += int(np.sum(dx * dy < 0))
        tx += int(np.sum((dx == 0) & (dy != 0)))
        ty += int(np.sum((dy == 0) & (dx != 0)))
    expected = (nc - nd) / np.sqrt((nc + nd + tx) * (nc + nd + ty))
    np.testing.assert_allclose(value, expected, atol=1e-12, rtol=0)
    return value, len(names)


def audit(paths):
    records, qc, obs_hashes = [], [], {}
    for method, path in paths.items():
        a = ad.read_h5ad(path, backed="r")
        assert a.n_vars == 26361 and a.var_names.is_unique and a.obs_names.is_unique
        o = a.obs.copy()
        sub = o[o.Status.astype(str) == "COVID"]
        counts = sub.fine_type.astype(str).value_counts()
        for cell_type in sorted(o.fine_type.astype(str).unique()):
            n = int(counts.get(cell_type, 0))
            records.append(dict(method=method, cell_type=cell_type, n_target=n,
                                n_rest=int(len(sub)-n), eligible=n >= 2 and len(sub)-n >= 2))
        q = dict(method=method, n_total_profiles=len(o), n_covid_profiles=len(sub))
        if method != "Full cells":
            q.update(median_assigned_status_fraction=float(sub.fine_joint_status_fraction.median()),
                     median_joint_purity=float(sub.fine_joint_purity.median()),
                     n_mixed_status_profiles=int((sub.fine_joint_status_fraction < 1).sum()),
                     n_assigned_status_below_half=int((sub.fine_joint_status_fraction < .5).sum()))
        qc.append(q)
        obs_hashes[method] = hashlib.sha256("\n".join(sub.index).encode()).hexdigest()
        a.file.close()
    coverage = pd.DataFrame(records)
    p = coverage.pivot(index="cell_type", columns="method", values="eligible").reindex(columns=ALL).fillna(False)
    common = p.index[p.all(axis=1)].tolist()
    coverage.to_csv(RESULTS / "covid_profile_counts.csv", index=False)
    pd.DataFrame(qc).to_csv(RESULTS / "covid_annotation_qc.csv", index=False)
    full_counts = coverage[coverage.method == "Full cells"].set_index("cell_type").n_target
    order = sorted(common, key=lambda t: (-int(full_counts[t]), t))
    save_json(dict(common_types=common, abundance_order=order, covid_observation_hashes=obs_hashes), RESULTS / "eligibility.json")
    return coverage, order


def compute_one(method, path, coverage):
    output = RESULTS / f"{slug(method)}_de.csv.gz"
    checkfile = RESULTS / f"{slug(method)}_checks.json"
    if output.exists() and checkfile.exists():
        chk = json.loads(checkfile.read_text())
        assert chk["input_sha256"] == digest(path) and chk["output_sha256"] == digest(output)
        print(f"Reusing validated {method}", flush=True)
        return pd.read_csv(output)
    start = time.monotonic()
    print(f"Computing {method}", flush=True)
    a = ad.read_h5ad(path)
    covid = a[a.obs.Status.astype(str) == "COVID"].copy()
    del a
    covid.obs["fine_type"] = covid.obs.fine_type.astype(str).astype("category")
    types = coverage.loc[(coverage.method == method) & coverage.eligible, "cell_type"].tolist()
    assert covid.uns.get("log1p", {}).get("base") is None
    assert np.isfinite(covid.X.data).all() and covid.X.data.min() >= 0
    sc.tl.rank_genes_groups(covid, groupby="fine_type", groups=types, reference="rest",
                           method="wilcoxon", use_raw=False, n_genes=covid.n_vars,
                           rankby_abs=False, tie_correct=False, corr_method="benjamini-hochberg")
    tables, checks = [], []
    for cell_type in types:
        frame = sc.get.rank_genes_groups_df(covid, group=cell_type)
        frame = frame.sort_values(["scores", "names"], ascending=[False, True], kind="stable").reset_index(drop=True)
        mask = covid.obs.fine_type.astype(str).to_numpy() == cell_type
        target = np.asarray(covid.X[mask].mean(axis=0)).ravel()
        rest = np.asarray(covid.X[~mask].mean(axis=0)).ravel()
        expected = np.log2((np.expm1(target)+1e-9)/(np.expm1(rest)+1e-9))
        expected = pd.Series(expected, index=covid.var_names).reindex(frame.names).to_numpy()
        np.testing.assert_allclose(frame.logfoldchanges, expected, atol=4e-6, rtol=2e-7)
        # Verify score sign and standardization on high, middle and low genes.
        for j in [0, len(frame)//2, len(frame)-1]:
            column = int(covid.var_names.get_loc(frame.names.iloc[j]))
            z = covid.X[:, column].toarray().ravel()
            direct = stats.ranksums(z[mask], z[~mask]).statistic
            np.testing.assert_allclose(frame.scores.iloc[j], direct, atol=1e-5, rtol=2e-7)
        tables.append(pd.DataFrame(dict(cell_type=cell_type, gene=frame.names,
                          wilcoxon_score=frame.scores, wilcoxon_rank=np.arange(1, len(frame)+1),
                          approx_log2_fold_change=frame.logfoldchanges)))
        checks.append(dict(cell_type=cell_type, n_target=int(mask.sum()), n_rest=int((~mask).sum()),
                           lfc_max_abs_error=float(np.max(abs(frame.logfoldchanges.to_numpy()-expected))),
                           independent_rank_sum_checks=3))
    table = pd.concat(tables, ignore_index=True)
    assert np.isfinite(table[["wilcoxon_score", "wilcoxon_rank", "approx_log2_fold_change"]].to_numpy()).all()
    table.to_csv(output, index=False)
    save_json(dict(method=method, input_sha256=digest(path), output_sha256=digest(output),
                   checks=checks, scanpy=sc.__version__, elapsed_seconds=time.monotonic()-start), checkfile)
    print(f"Finished {method}: {covid.n_obs} observations; {len(types)} types; {time.monotonic()-start:.1f}s", flush=True)
    del covid
    gc.collect()
    return table


def panel_data(tables, types, genes=None):
    if genes is None:
        genes = []
        for t in types:
            leading = tables["Full cells"].query("cell_type == @t").sort_values("wilcoxon_rank").gene.head(5)
            genes.extend(g for g in leading if g not in genes)
    panel = dict(cell_types=list(types), genes=list(genes), lfc={}, lfc_rank={})
    for m, table in tables.items():
        values = table.pivot(index="cell_type", columns="gene", values="approx_log2_fold_change").reindex(index=types, columns=genes)
        assert np.isfinite(values.to_numpy()).all()
        ranks = values.copy()
        for i in range(len(ranks)):
            ranks.iloc[i] = ranks.iloc[i].argsort().argsort()
        panel["lfc"][m] = values.to_numpy().tolist()
        panel["lfc_rank"][m] = ranks.to_numpy().tolist()
    return panel


def inspect_boxes(panel):
    ref = np.asarray(panel["lfc_rank"]["Full cells"])
    errors = {m: abs(np.asarray(panel["lfc_rank"][m])-ref) for m in METHODS}
    rows = []
    for i, t in enumerate(panel["cell_types"]):
        for j, g in enumerate(panel["genes"]):
            baseline = [float(errors[m][i,j]) for m in METHODS[4:]]
            for target in [*METHODS[:4], "All CAMP"]:
                e = max(float(errors[m][i,j]) for m in METHODS[:4]) if target == "All CAMP" else float(errors[target][i,j])
                rows.append(dict(cell_type=t, gene=g, target=target, target_error=e,
                    reference_position=float(ref[i,j]), n_baselines_large_error=sum(v>=5 for v in baseline),
                    minimum_baseline_error=min(baseline), median_baseline_error=float(np.median(baseline)),
                    qualifies=e<=1 and sum(v>=5 for v in baseline)>=3,
                    **{f"error_{m}":float(errors[m][i,j]) for m in METHODS}))
    audit = pd.DataFrame(rows)
    audit.to_csv(RESULTS / "exploratory_box_audit.csv", index=False)
    candidates = audit[audit.qualifies].copy()
    candidates["all_camp"] = candidates.target.eq("All CAMP")
    candidates = candidates.sort_values(["all_camp", "n_baselines_large_error", "minimum_baseline_error", "median_baseline_error", "cell_type", "gene", "target"], ascending=[False,False,False,False,True,True,True], kind="stable")
    selected = candidates.drop_duplicates(["cell_type", "gene"]).head(2)
    selected.to_csv(RESULTS / "selected_exploratory_boxes.csv", index=False)
    detail = []
    for _, row in selected.iterrows():
        i, j = panel["cell_types"].index(row.cell_type), panel["genes"].index(row.gene)
        for m in ALL:
            detail.append(dict(cell_type=row.cell_type, gene=row.gene, method=m,
                displayed_rank=panel["lfc_rank"][m][i][j], lfc=panel["lfc"][m][i][j],
                rank_error=abs(panel["lfc_rank"][m][i][j]-ref[i,j])))
    pd.DataFrame(detail).to_csv(RESULTS / "selected_box_values.csv", index=False)
    return selected.to_dict("records")


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    manifest_path = RESULTS / "manifest.json"
    if manifest_path.exists():
        raise FileExistsError("Completed results exist; render them or use a new folder.")
    assert sc.__version__ == "1.9.6"
    paths = {"Full cells": SOURCE / "data/shared_sct_log1p.h5ad"}
    paths.update({m:SOURCE/"data/metacells"/f"{m.lower()}.h5ad" for m in METHODS})
    prior = json.loads((HERE.parent/"celltype_metaq_exact_v2/results/manifest.json").read_text())
    hashes = {str(p):digest(p) for p in paths.values()}
    for p, h in hashes.items():
        assert prior["source_hashes"][p] == h, "Source changed since Healthy analysis"
    prior_pdfs = {str(p):digest(p) for p in HERE.parent.rglob("*.pdf") if HERE not in p.parents}
    coverage, order = audit(paths)
    print("Common eligible COVID types:", order, flush=True)
    tables = {m:compute_one(m,p,coverage) for m,p in paths.items()}
    scores = []
    full_types = set(tables["Full cells"].cell_type)
    for m in METHODS:
        for t in sorted(full_types & set(tables[m].cell_type)):
            value, n = top_tau(tables["Full cells"].query("cell_type == @t"), tables[m].query("cell_type == @t"))
            scores.append(dict(method=m, cell_type=t, metric="kendall_tau", value=value, union_genes=n, common_eligible=t in order))
    scores = pd.DataFrame(scores)
    scores.to_csv(RESULTS / "covid_kendall_scores.csv", index=False)
    summary = scores[scores.common_eligible].groupby("method").value.agg(["count","median","mean","min","max"]).reindex(METHODS)
    summary.to_csv(RESULTS / "covid_kendall_summary.csv")
    healthy_types = json.loads((SOURCE/"results/common_eligible_types.json").read_text())["kendall_tau"]
    paired_types = [t for t in order if t in healthy_types]
    healthy = pd.read_csv(SOURCE/"results/scores.csv")
    healthy = healthy[(healthy.metric=="kendall_tau") & healthy.cell_type.isin(paired_types)].assign(status="Healthy")
    covid = scores[scores.cell_type.isin(paired_types)].assign(status="COVID")
    paired = pd.concat([healthy[["method","cell_type","value","status"]],covid[["method","cell_type","value","status"]]])
    assert len(paired) == 2*len(METHODS)*len(paired_types) and paired.value.notna().all()
    paired.to_csv(RESULTS / "healthy_covid_paired_scores.csv", index=False)
    paired.groupby(["method","status"]).value.agg(["count","median","mean"]).to_csv(RESULTS/"healthy_covid_paired_summary.csv")
    old_display = json.loads((HERE.parent/"celltype_metaq_exact_v2/results/display_data.json").read_text())["6"]
    panels = {"covid6":panel_data(tables,order[:6]), "all":panel_data(tables,order),
              "healthy_display":panel_data(tables,old_display["cell_types"],old_display["genes"])}
    save_json(panels, RESULTS/"display_data.json")
    selected = inspect_boxes(panels["covid6"])
    for p,h in {**hashes,**prior_pdfs}.items():
        assert digest(p)==h, f"Source modified: {p}"
    save_json(dict(contrast="COVID cell type versus remaining COVID observations", scanpy=sc.__version__,
        scipy=scipy.__version__,numpy=np.__version__,pandas=pd.__version__,anndata=ad.__version__,
        source_hashes=hashes, prior_pdf_hashes=prior_pdfs, common_types=order, paired_types=paired_types,
        selected_boxes=selected, source_unchanged=True, panels={k:dict(cell_types=v["cell_types"],genes=v["genes"]) for k,v in panels.items()},
        protocol_sha256=digest(HERE/"PROTOCOL.md"), compute_script_sha256=digest(__file__)),manifest_path)
    print(summary.to_string(),flush=True)
    print("Selected exploratory boxes:",selected,flush=True)


if __name__ == "__main__":
    main()
