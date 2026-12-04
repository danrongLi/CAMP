#!/usr/bin/env python3
"""COVID-member-only DE; preserve memberships, expression scale and DE rules."""
from pathlib import Path
from collections import Counter
import gc
import json
import os
import shutil
import sys

HERE = Path(__file__).resolve().parent
os.environ["NUMBA_CACHE_DIR"] = str(HERE / ".cache/numba")
os.environ["MPLCONFIGDIR"] = str(HERE / ".cache/matplotlib")
sys.dont_write_bytecode = True
OLD = HERE.parent / "celltype_covid_v1"
SOURCE = HERE.parents[1] / "de_fixed_partitions_v1"
sys.path.insert(0, str(OLD))
import compute_covid as legacy
import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

RESULTS = HERE / "results"
DATA = HERE / "data"
legacy.RESULTS = RESULTS
METHODS, ALL = legacy.METHODS, legacy.ALL
digest, save_json = legacy.digest, legacy.save_json
FIXED_BOXES = [dict(cell_type="CD14 Monocyte", gene="HBA1"),
               dict(cell_type="Platelet", gene="IGHA1")]


def modal(values):
    counts = Counter(values)
    maximum = max(counts.values())
    winners = sorted(k for k, v in counts.items() if v == maximum)
    return winners[0], maximum / len(values), len(winners) > 1


def prepare_profiles():
    input_paths = [SOURCE / "data/shared_sct_log1p.h5ad",
                   SOURCE / "data/shared_memberships.csv.gz",
                   SOURCE / "data/shared_cell_metadata.csv.gz"]
    hashes = {str(p): digest(p) for p in input_paths}
    frozen = json.loads((SOURCE / "audit/input_manifest.json").read_text())
    for p in input_paths[1:]:
        assert hashes[str(p)] == frozen["outputs"][str(p.relative_to(SOURCE))]["sha256"]
    previous = json.loads((OLD / "results/full_cells_checks.json").read_text())
    assert hashes[str(input_paths[0])] == previous["input_sha256"]
    stamp = RESULTS / "preparation.json"
    if stamp.exists():
        saved = json.loads(stamp.read_text())
        assert saved["source_hashes"] == hashes
        for path, sha in saved["profile_hashes"].items():
            assert digest(path) == sha
        print("Reusing validated COVID-only profiles", flush=True)
        return saved

    full = ad.read_h5ad(input_paths[0])
    membership = pd.read_csv(input_paths[1], index_col="cell_id", dtype=str)
    assert membership.index.equals(full.obs_names)
    assert set(membership.columns) == set(METHODS) and not membership.isna().any().any()
    covid = full[full.obs.Status.astype(str) == "COVID"].copy()
    assert covid.n_obs == 22153 and covid.n_vars == 26361
    mem = membership.loc[covid.obs_names]
    mem.to_csv(DATA / "covid_memberships.csv.gz")
    covid.obs.to_csv(DATA / "covid_cell_metadata.csv.gz")
    linear = covid.X.copy().tocsr()
    linear.data = np.expm1(linear.data)
    all_types = sorted(full.obs.fine_type.astype(str).unique())
    fine = covid.obs.fine_type.astype(str).to_numpy()
    coverage, qc, profiles = [], [], {}

    def add_coverage(method, labels):
        counts = Counter(labels)
        for t in all_types:
            n = counts.get(t, 0)
            coverage.append(dict(method=method, cell_type=t, n_target=n,
                                 n_rest=len(labels)-n,
                                 eligible=n >= 2 and len(labels)-n >= 2))

    add_coverage("Full cells", fine)
    qc.append(dict(method="Full cells", shared_original_metacells=full.n_obs,
                   covid_profiles=covid.n_obs, retained_covid_cells=covid.n_obs,
                   dropped_no_covid_members=full.n_obs-covid.n_obs))
    old_qc = pd.read_csv(OLD / "results/covid_annotation_qc.csv").set_index("method")
    for method in METHODS:
        labels = pd.Categorical(mem[method], categories=sorted(mem[method].unique()))
        n = np.bincount(labels.codes, minlength=len(labels.categories))
        weights = sparse.csr_matrix((1.0/n[labels.codes],
                    (labels.codes, np.arange(covid.n_obs))), shape=(len(n), covid.n_obs))
        np.testing.assert_allclose(np.asarray(weights.sum(axis=1)).ravel(), 1, atol=1e-12)
        means = (weights @ linear).tocsr()
        rows = []
        # Independently verify selected profile means against their members.
        for k in sorted(set([0, len(n)//2, len(n)-1, int(np.argmax(n))])):
            expected = np.asarray(linear[labels.codes == k].mean(axis=0)).ravel()
            np.testing.assert_allclose(means[k].toarray().ravel(), expected, atol=1e-10, rtol=1e-10)
        means.data = np.log1p(means.data)
        for k, metacell_id in enumerate(labels.categories):
            cell_type, purity, tied = modal(fine[labels.codes == k])
            rows.append(dict(metacell_id=str(metacell_id), fine_type=cell_type,
                             Status="COVID", n_cells=int(n[k]), fine_type_purity=purity,
                             fine_type_vote_tied=tied, status_purity=1.0))
        obs = pd.DataFrame(rows).set_index("metacell_id")
        a = ad.AnnData(means, obs=obs, var=covid.var.copy())
        a.uns["log1p"] = {"base": None}
        a.uns["aggregation"] = "log1p(mean(expm1(stored_SCT_log1p))) over actual COVID members"
        a.uns["annotation"] = "modal fine_type of actual COVID members; alphabetical ties"
        path = DATA / "metacells" / f"{method.lower()}.h5ad"
        a.write_h5ad(path, compression="gzip")
        profiles[str(path)] = digest(path)
        obs.to_csv(DATA / "metacells" / f"{method.lower()}_annotation.csv")
        add_coverage(method, obs.fine_type.tolist())
        original_count = membership[method].nunique()
        assert int(n.sum()) == covid.n_obs and len(n) <= original_count
        qc.append(dict(method=method, shared_original_metacells=int(original_count),
                       covid_profiles=len(n), retained_covid_cells=int(n.sum()),
                       dropped_no_covid_members=int(original_count-len(n)),
                       old_status_annotated_covid_profiles=int(old_qc.loc[method, "n_covid_profiles"]),
                       median_covid_profile_size=float(np.median(n)), largest_covid_profile=int(n.max()),
                       largest_covid_profile_fraction=float(n.max()/n.sum()),
                       median_type_purity=float(obs.fine_type_purity.median()),
                       modal_type_ties=int(obs.fine_type_vote_tied.sum()),
                       all_profiles_status_pure=True))
        print(f"Prepared {method}: {len(n)} COVID-only profiles; largest={n.max()}", flush=True)
        del a, means
        gc.collect()

    pd.DataFrame(qc).to_csv(RESULTS / "covid_annotation_qc.csv", index=False)
    coverage = pd.DataFrame(coverage)
    coverage.to_csv(RESULTS / "covid_profile_counts.csv", index=False)
    eligibility = coverage.pivot(index="cell_type", columns="method", values="eligible").reindex(columns=ALL)
    common = eligibility.index[eligibility.all(axis=1)].tolist()
    full_counts = Counter(fine)
    order = sorted(common, key=lambda t: (-full_counts[t], t))
    save_json(dict(common_types=order, abundance_order=order), RESULTS / "eligibility.json")
    record = dict(source_hashes=hashes, profile_hashes=profiles, common_types=order,
                  covid_cells=covid.n_obs, genes=covid.n_vars,
                  source_partition_selection=str(SOURCE / "audit/selected_partitions.csv"),
                  same_individual_covid_reference_as_previous=True,
                  full_reference_checks_sha256=digest(OLD / "results/full_cells_checks.json"))
    save_json(record, stamp)
    return record


def compare_previous(scores, common):
    old = pd.read_csv(OLD / "results/covid_kendall_scores.csv")
    previous_common = json.loads((OLD / "results/manifest.json").read_text())["common_types"]
    paired_types = [t for t in common if t in previous_common]
    before = old[old.cell_type.isin(paired_types)][["method", "cell_type", "value"]]
    after = scores[scores.cell_type.isin(paired_types)][["method", "cell_type", "value"]]
    paired = before.merge(after, on=["method", "cell_type"], suffixes=("_old", "_covid_only"), validate="one_to_one")
    assert len(paired) == len(METHODS)*len(paired_types)
    paired["change"] = paired.value_covid_only - paired.value_old
    paired.to_csv(RESULTS / "old_new_paired_scores.csv", index=False)
    records = []
    for method in METHODS:
        p = paired[paired.method == method]
        records.append(dict(method=method, paired_types=len(p),
                            old_median=float(p.value_old.median()),
                            covid_only_median=float(p.value_covid_only.median()),
                            median_paired_change=float(p.change.median()),
                            n_increased=int((p.change > 0).sum()), n_decreased=int((p.change < 0).sum())))
    pd.DataFrame(records).to_csv(RESULTS / "old_new_paired_summary.csv", index=False)
    return dict(previous_common=previous_common, new_common=common, paired_types=paired_types,
                added_types=[t for t in common if t not in previous_common],
                removed_types=[t for t in previous_common if t not in common])


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    (DATA / "metacells").mkdir(parents=True, exist_ok=True)
    if (RESULTS / "manifest.json").exists():
        raise FileExistsError("Completed results exist; run render_figures.py or use a new folder.")
    assert legacy.sc.__version__ == "1.9.6"
    protected = [*OLD.rglob("*.pdf"), OLD / "compute_covid.py",
                 SOURCE / "run_de_benchmark.py"]
    old_hashes = {str(p): digest(p) for p in protected}
    prep = prepare_profiles()
    common = prep["common_types"]
    print("Common eligible types:", common, flush=True)
    coverage = pd.read_csv(RESULTS / "covid_profile_counts.csv")
    # The identical reference table is an exact cache, not a new statistical choice.
    for name in ["full_cells_de.csv.gz", "full_cells_checks.json"]:
        source = OLD / "results" / name
        destination = RESULTS / name
        if not destination.exists():
            shutil.copy2(source, destination)
        assert digest(source) == digest(destination)
    tables = {"Full cells": legacy.compute_one("Full cells", SOURCE / "data/shared_sct_log1p.h5ad", coverage)}
    for method in METHODS:
        tables[method] = legacy.compute_one(method, DATA / "metacells" / f"{method.lower()}.h5ad", coverage)
    scores = []
    for method in METHODS:
        for cell_type in sorted(set(tables["Full cells"].cell_type) & set(tables[method].cell_type)):
            tau, n = legacy.top_tau(tables["Full cells"].query("cell_type == @cell_type"),
                                    tables[method].query("cell_type == @cell_type"))
            scores.append(dict(method=method, cell_type=cell_type, metric="kendall_tau", value=tau,
                               union_genes=n, common_eligible=cell_type in common))
    scores = pd.DataFrame(scores)
    scores.to_csv(RESULTS / "covid_kendall_scores.csv", index=False)
    summary = scores[scores.common_eligible].groupby("method").value.agg(["count", "median", "mean", "min", "max"]).reindex(METHODS)
    summary.to_csv(RESULTS / "covid_kendall_summary.csv")
    comparisons = compare_previous(scores, common)
    panel = legacy.panel_data(tables, common)
    save_json({"all": panel}, RESULTS / "display_data.json")
    boxes = [b for b in FIXED_BOXES if b["cell_type"] in common and b["gene"] in panel["genes"]]
    box_values = []
    for box in boxes:
        i, j = common.index(box["cell_type"]), panel["genes"].index(box["gene"])
        ref = panel["lfc_rank"]["Full cells"][i][j]
        for method in ALL:
            rank = panel["lfc_rank"][method][i][j]
            box_values.append(dict(**box, method=method, displayed_rank_zero_based=rank,
                                   rank_error=abs(rank-ref), approx_log2_fold_change=panel["lfc"][method][i][j]))
    pd.DataFrame(box_values).to_csv(RESULTS / "fixed_box_values.csv", index=False)
    for path, sha in {**old_hashes, **prep["source_hashes"]}.items():
        assert digest(path) == sha, f"Protected input changed: {path}"
    save_json(dict(contrast="COVID cell type versus remaining COVID observations", common_types=common,
                   fixed_boxes=boxes, predetermined_box_candidates=FIXED_BOXES,
                   display_genes=len(panel["genes"]), comparisons=comparisons,
                   preparation=prep, previous_files_unchanged=True, previous_file_hashes=old_hashes,
                   scanpy=legacy.sc.__version__, scipy=legacy.scipy.__version__, numpy=np.__version__,
                   pandas=pd.__version__, anndata=ad.__version__,
                   compute_script_sha256=digest(__file__), reused_compute_sha256=digest(OLD / "compute_covid.py"),
                   top_n=legacy.TOP_N, missing_rank=legacy.TOP_N+1, kendall_variant="b",
                   expression_aggregation="log1p(mean(expm1(stored log1p SCT corrected counts)))",
                   annotation="modal cell type among retained COVID members only",
                   protocol_sha256=digest(HERE / "PROTOCOL.md")), RESULTS / "manifest.json")
    print(summary.to_string(), flush=True)
    print("Eligibility changes:", comparisons, flush=True)


if __name__ == "__main__":
    main()
