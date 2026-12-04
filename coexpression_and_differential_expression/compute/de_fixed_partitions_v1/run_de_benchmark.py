#!/usr/bin/env python3
"""DE fidelity on frozen CSV memberships, without splitting or reclustering.

See PROTOCOL.md before using the outputs. The full-cell reference and every
method use the same cells and SCT-corrected expression. This program does not
read any old DE cache and does not infer patient-level significance.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import sys

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/camp_fixed_de_mpl")
os.environ.setdefault("NUMBA_CACHE_DIR", "/private/tmp/camp_fixed_de_numba")

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scanpy as sc
import scipy
from scipy import sparse, stats

HERE = Path(__file__).resolve().parent
METHODS = ["CAMP1", "CAMP2", "CAMP3", "CAMP4", "SEACells", "SuperCell", "MetaCell", "MetaCell2", "MetaQ"]
BROAD = ["NK", "CD4 T", "CD8 T", "CD16 Monocyte", "DC", "CD14 Monocyte", "B"]
MIN_PROFILES = 2
TOP_N = 2000


def save_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def read_strings(item):
    return item.asstr()[()].astype(str)


def verify_frozen_inputs(root, source):
    from audit_fixed_partitions import sha256
    manifest = json.loads((root / "audit/input_manifest.json").read_text())
    if sha256(source) != manifest["h5ad"]["sha256"]:
        raise ValueError("Expression source changed since membership audit")
    for item in manifest["input_partitions"]:
        if sha256(Path(manifest["partition_directory"]) / item["source_file"]) != item["sha256"]:
            raise ValueError(f"Source partition changed: {item['source_file']}")
    for path in ["data/shared_cell_metadata.csv.gz", "data/shared_memberships.csv.gz", "audit/metacell_qc.csv.gz"]:
        if sha256(root / path) != manifest["outputs"][path]["sha256"]:
            raise ValueError(f"Audited input changed: {path}")


def prepare(root, source):
    """Use only raw.X; reject negatives, inconsistent IDs, or double logging."""
    verify_frozen_inputs(root, source)
    metadata = pd.read_csv(root / "data/shared_cell_metadata.csv.gz", index_col="cell_id")
    membership = pd.read_csv(root / "data/shared_memberships.csv.gz", index_col="cell_id", dtype=str)
    if not metadata.index.equals(membership.index):
        raise ValueError("Metadata and membership cell order differ")
    if set(membership.columns) != set(METHODS) or membership.isna().any().any():
        raise ValueError("Incomplete or unexpected fixed membership columns")
    with h5py.File(source, "r") as f:
        ids = pd.Index(read_strings(f["obs/_index"]))
        positions = ids.get_indexer(metadata.index)
        if (positions < 0).any():
            raise ValueError("A shared membership cell is missing from expression")
        g = f["raw/X"]
        if g.attrs["encoding-type"] != "csr_matrix":
            raise ValueError("Expected CSR raw.X")
        x = sparse.csr_matrix((g["data"][()], g["indices"][()], g["indptr"][()]), shape=g.attrs["shape"])
        genes = pd.Index(read_strings(f["raw/var/_index"]))
        if not genes.is_unique or not ids.is_unique:
            raise ValueError("Duplicate expression names")
        if np.min(x.data) < 0 or not np.isfinite(x.data).all():
            raise ValueError("raw.X is not finite nonnegative logged expression")
        # Stored SCT metadata independently checks scale and cell ordering.
        audit_idx = np.linspace(0, len(ids) - 1, 200, dtype=int)
        lin = x[audit_idx].copy()
        lin.data = np.expm1(lin.data)
        observed = np.asarray(lin.sum(axis=1)).ravel()
        expected = f["obs/nCount_SCT"][()][audit_idx]
        if not np.allclose(observed, expected, rtol=1e-10, atol=1e-8):
            raise ValueError("raw.X does not reconstruct the stored nCount_SCT")
        scale_audit = {"source": str(source), "matrix": "raw.X", "source_cells": len(ids),
                       "source_genes": len(genes), "shared_cells": len(metadata),
                       "check_cells": len(audit_idx), "maximum_SCT_total_error": float(np.max(abs(observed-expected))),
                       "interpretation": "log1p SCT-corrected counts; not original RNA counts"}
        x = x[positions].tocsr()
        x.eliminate_zeros()
        detected = np.asarray(x.getnnz(axis=0)).ravel() > 0
        x = x[:, detected].tocsr()
        genes = genes[detected]
        # Copy existing coordinates only; no embedding is recomputed.
        umap = f["obsm/X_umap"][()][positions]
    scale_audit["retained_detected_genes"] = len(genes)
    data = ad.AnnData(x, obs=metadata.copy(), var=pd.DataFrame(index=genes))
    data.obsm["X_umap"] = umap
    data.uns["log1p"] = {"base": None}
    data.uns["expression_source"] = "SCT data from supplied H5AD raw.X"
    data.write_h5ad(root / "data/shared_sct_log1p.h5ad", compression="gzip")
    save_json(scale_audit, root / "audit/expression_scale_check.json")
    return data, membership


def linear(x):
    result = x.copy()
    if sparse.issparse(result):
        result.data = np.expm1(result.data)
    else:
        np.expm1(result, out=result)
    return result


def aggregate(log_data, membership, qc, method):
    if not membership.index.equals(log_data.obs_names):
        raise ValueError("Membership rows must match expression cell IDs in order")
    labels = pd.Categorical(membership[method], categories=sorted(membership[method].unique()))
    counts = np.bincount(labels.codes, minlength=len(labels.categories))
    if np.any(counts == 0):
        raise ValueError("Empty native group")
    weights = sparse.csr_matrix((1.0/counts[labels.codes], (labels.codes, np.arange(len(labels)))), shape=(len(counts), len(labels)))
    means = weights @ linear(log_data.X)
    if sparse.issparse(means):
        means = means.tocsr()
        means.data = np.log1p(means.data)
    else:
        means = np.log1p(means)
    obs = qc[(qc["scope"] == "shared") & (qc["method"] == method)].set_index("native_metacell_id").reindex(labels.categories).copy()
    if obs["n_cells"].isna().any() or not np.array_equal(obs["n_cells"].to_numpy(), counts):
        raise ValueError("Aggregation and independent membership audit disagree")
    obs["fine_type"] = obs["fine_joint_type"]
    obs["Status"] = obs["fine_joint_status"]
    obs["broad_type"] = obs["broad_joint_type"]
    obs.index.name = "native_metacell_id"
    result = ad.AnnData(means, obs=obs, var=log_data.var.copy())
    result.uns["log1p"] = {"base": None}
    result.uns["aggregation"] = "log1p(arithmetic mean of SCT corrected counts), all shared members, unit metacell weight"
    return result


def celltype_ranks(data):
    healthy = data[data.obs["Status"].astype(str) == "Healthy"].copy()
    healthy.obs["fine_type"] = healthy.obs["fine_type"].astype(str).astype("category")
    counts = healthy.obs["fine_type"].value_counts()
    groups = sorted(counts[(counts >= MIN_PROFILES) & ((len(healthy)-counts) >= MIN_PROFILES)].index.tolist())
    if not groups:
        return {}, counts
    sc.tl.rank_genes_groups(healthy, groupby="fine_type", groups=groups, reference="rest", method="wilcoxon", use_raw=False,
                           n_genes=healthy.n_vars, rankby_abs=False, tie_correct=False, corr_method="benjamini-hochberg")
    ranks = {}
    for label in groups:
        result = sc.get.rank_genes_groups_df(healthy, group=label)
        result = result.sort_values(["scores", "names"], ascending=[False, True], kind="stable").reset_index(drop=True)
        result["rank"] = np.arange(1, len(result)+1)
        # Omit Scanpy's approximate LFC from this rank-only output to avoid
        # confusing it with the separately defined arithmetic-mean contrast.
        ranks[label] = result[["names", "scores", "rank"]].rename(columns={"names": "gene", "scores": "wilcoxon_score"})
    return ranks, counts


def rank_metric(full, meta, n=TOP_N):
    a = dict(zip(full["gene"].iloc[:n], full["rank"].iloc[:n]))
    b = dict(zip(meta["gene"].iloc[:n], meta["rank"].iloc[:n]))
    names = sorted(set(a) | set(b))
    return float(stats.kendalltau([a.get(g,n+1) for g in names], [b.get(g,n+1) for g in names], variant="b").statistic), len(names)


def condition_lfc(data, broad=False):
    type_key = "broad_type" if broad else "fine_type"
    status_key = "broad_joint_status" if broad and "broad_joint_status" in data.obs else "Status"
    typ = data.obs[type_key].astype(str).to_numpy()
    status = data.obs[status_key].astype(str).to_numpy()
    lin = linear(data.X)
    result = {}
    counts = []
    for label in sorted(set(typ)):
        h, c = (typ == label) & (status == "Healthy"), (typ == label) & (status == "COVID")
        nh, nc = int(h.sum()), int(c.sum())
        counts.append({"cell_type": label, "healthy_profiles": nh, "covid_profiles": nc,
                       "eligible": nh >= MIN_PROFILES and nc >= MIN_PROFILES})
        if nh < MIN_PROFILES or nc < MIN_PROFILES:
            continue
        hm = np.asarray(lin[h].mean(axis=0)).ravel()
        cm = np.asarray(lin[c].mean(axis=0)).ravel()
        result[label] = np.log2(1+cm) - np.log2(1+hm)
    return result, pd.DataFrame(counts)


def write_ranks(ranks, path):
    if ranks:
        pd.concat([v.assign(cell_type=k) for k,v in ranks.items()], ignore_index=True).to_csv(path, index=False)


def write_lfc(lfc, genes, path):
    pd.DataFrame(lfc, index=genes).rename_axis("gene").to_csv(path)


def run(root, source, prepare_only=False):
    for d in ["data", "audit", "results", "results/ranks", "results/lfc", "data/metacells"]:
        (root/d).mkdir(parents=True, exist_ok=True)
    # Avoid silently combining stale outputs with a changed source/protocol.
    run_guard = root / "results/benchmark_complete.json"
    if run_guard.exists():
        raise FileExistsError("Completed run already exists. Choose a new output directory for changed analyses.")
    data, membership = prepare(root, source)
    print(f"Prepared {data.n_obs} shared cells and {data.n_vars} detected genes", flush=True)
    if prepare_only:
        return
    qc = pd.read_csv(root/"audit/metacell_qc.csv.gz", dtype={"native_metacell_id":str})
    print("Full-cell Healthy rank analysis", flush=True)
    ref_ranks, ref_healthy_counts = celltype_ranks(data)
    write_ranks(ref_ranks, root/"results/ranks/full_cells.csv.gz")
    ref_lfc, ref_counts = condition_lfc(data)
    ref_broad_lfc, ref_broad_counts = condition_lfc(data, broad=True)
    write_lfc(ref_lfc, data.var_names, root/"results/lfc/full_cells_fine.csv.gz")
    write_lfc(ref_broad_lfc, data.var_names, root/"results/lfc/full_cells_broad.csv.gz")
    counts_all = [ref_counts.assign(method="Full cells", label_level="fine"), ref_broad_counts.assign(method="Full cells", label_level="broad")]
    scores, availability = [], []
    for method in METHODS:
        print(f"Aggregating unchanged memberships: {method}", flush=True)
        meta = aggregate(data, membership, qc, method)
        slug = method.lower()
        meta.write_h5ad(root/f"data/metacells/{slug}.h5ad", compression="gzip")
        print(f"{method}: {meta.n_obs} profiles; Healthy rank analysis", flush=True)
        ranks, hcounts = celltype_ranks(meta)
        write_ranks(ranks, root/f"results/ranks/{slug}.csv.gz")
        lfc, counts = condition_lfc(meta)
        broad_lfc, broad_counts = condition_lfc(meta, broad=True)
        write_lfc(lfc, data.var_names, root/f"results/lfc/{slug}_fine.csv.gz")
        write_lfc(broad_lfc, data.var_names, root/f"results/lfc/{slug}_broad.csv.gz")
        counts_all.extend([counts.assign(method=method, label_level="fine"), broad_counts.assign(method=method,label_level="broad")])
        count_lookup = counts.set_index("cell_type")
        for label in sorted(data.obs["fine_type"].unique()):
            kr = pr = float("nan")
            union = 0
            if label in ref_ranks and label in ranks:
                kr, union = rank_metric(ref_ranks[label], ranks[label])
            if label in ref_lfc and label in lfc:
                pr = float(stats.pearsonr(ref_lfc[label], lfc[label]).statistic)
            h = int(hcounts.get(label,0))
            total_h = int(hcounts.sum())
            ref_h = int(ref_healthy_counts.get(label,0))
            rank_ok = min(h,total_h-h,ref_h,int(ref_healthy_counts.sum())-ref_h) >= MIN_PROFILES
            condition_ok = label in count_lookup.index and bool(count_lookup.loc[label,"eligible"]) and label in ref_lfc
            availability.extend([{"method":method,"cell_type":label,"metric":"kendall_tau","eligible_by_count":rank_ok},
                                 {"method":method,"cell_type":label,"metric":"pearson","eligible_by_count":condition_ok}])
            scores.extend([{"method":method,"cell_type":label,"metric":"kendall_tau","value":kr,"n_genes":union},
                           {"method":method,"cell_type":label,"metric":"pearson","value":pr,"n_genes":data.n_vars}])
        del meta, ranks, lfc, broad_lfc
        gc.collect()
    score_table = pd.DataFrame(scores)
    score_table.to_csv(root/"results/scores.csv",index=False)
    pd.concat(counts_all,ignore_index=True).to_csv(root/"results/condition_profile_counts.csv",index=False)
    availability_table = pd.DataFrame(availability)
    availability_table.to_csv(root/"results/metric_eligibility_by_counts.csv",index=False)
    eligible = {}
    for metric in ["kendall_tau", "pearson"]:
        p = availability_table[availability_table.metric == metric].pivot(index="cell_type",columns="method",values="eligible_by_count").reindex(columns=METHODS)
        eligible[metric] = p.index[p.eq(True).all(axis=1)].tolist()
        # A numerical failure must not silently redefine the comparison set.
        checked = score_table[(score_table.metric == metric) & score_table.cell_type.isin(eligible[metric])]
        if not np.isfinite(checked.value).all():
            raise ValueError(f"Undefined {metric} in a count-eligible comparison; inspect results/scores.csv")
    save_json(eligible, root/"results/common_eligible_types.json")
    summary = score_table[score_table.apply(lambda r: r.cell_type in eligible[r.metric],axis=1)].groupby(["metric","method"],sort=False)["value"].agg(["count","median","mean","min","max"])
    summary.to_csv(root/"results/common_eligible_summary.csv")
    save_json({"python":platform.python_version(),"scanpy":sc.__version__,"anndata":ad.__version__,"numpy":np.__version__,"scipy":scipy.__version__,
               "shared_cells":data.n_obs,"detected_genes":data.n_vars,"min_profiles":MIN_PROFILES,"top_rank_cutoff":TOP_N,
               "aggregation":"mean linear SCT corrected counts, then log1p","fold_change":"log2(1+COVID arithmetic mean)-log2(1+Healthy arithmetic mean)",
               "cell_ids_sha256":hashlib.sha256("\n".join(data.obs_names).encode()).hexdigest(),
               "eligibility":eligible,"status":"diagnostic; reference comparison and manuscript review required"},run_guard)
    print(summary.to_string(),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE)
    parser.add_argument("--source", type=Path, default=HERE.parent/"blish_covid.seu.h5ad")
    parser.add_argument("--prepare-only", action="store_true")
    args=parser.parse_args()
    run(args.root.resolve(),args.source.resolve(),args.prepare_only)
