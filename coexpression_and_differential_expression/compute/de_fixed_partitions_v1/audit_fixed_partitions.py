#!/usr/bin/env python3
"""Freeze and audit supplied PBMC memberships without reading expression.

This program selects the supplied resolution nearest to 1,000 realized native
metacells, then exports a shared-cell restriction. It never constructs, splits,
merges, relabels, or repairs a partition. Annotation is descriptive plurality
labeling; no purity, size, donor, or profile-count filter is applied.

Dependencies: numpy and pandas; either h5py or the read-only h5dump executable.
Run from any directory: python audit_fixed_partitions.py
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
import pandas as pd


METHOD_FILES = {
    "CAMP1": ("edit_4_seacell_covid_b_partitions.csv",),
    "CAMP2": ("edit_4_seacell_add_simi_covid_b_partitions.csv",),
    "CAMP3": ("edit_4_seacell_add_ad_gau_covid_b_partitions.csv",),
    "CAMP4": ("edit_5_partitions_full_metacell_covid_healthy.csv",),
    "SEACells": ("seacell_default_partition.csv",),
    "MetaCell": (
        "metacell1_membership_amp.csv", "merged_metacell1.csv",
        "metacell1_membership_knn.csv",
    ),
    "MetaCell2": (
        "metacell2_membership_small_gamma.csv", "metacell2_membership.csv",
    ),
    "SuperCell": ("supercell_membership.csv",),
    "MetaQ": ("combined_metacell_labels.csv",),
}
WILK7 = ("NK", "CD4 T", "CD8 T", "CD16 Monocyte", "DC", "CD14 Monocyte", "B")
FINE_TO_BROAD = {
    "NK": "NK", "CD4 T": "CD4 T", "CD4m T": "CD4 T", "CD4n T": "CD4 T",
    "CD8m T": "CD8 T", "CD8eff T": "CD8 T", "CD16 Monocyte": "CD16 Monocyte",
    "DC": "DC", "pDC": "DC", "CD14 Monocyte": "CD14 Monocyte", "B": "B",
    "Class-switched B": "B", "IgG PB": "B", "IgA PB": "B",
}
STATUSES = ("Healthy", "COVID")
THRESHOLDS = (1, 2, 3, 5)
# Missing serialized values are not groups. Numeric labels, including 0 and
# seed0, are never rejected by this rule. Unexpected -1 IDs fail explicitly.
MISSING_TOKENS = {"", "na", "nan", "null", "none", "<na>"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_obs(h5ad: Path) -> tuple[pd.DataFrame, str]:
    """Read only obs arrays; never instantiate AnnData or access X/layers."""
    keys = {"fine_type": "cell.type", "Status": "Status", "Donor": "Donor"}
    try:
        import h5py
    except ImportError:
        executable = shutil.which("h5dump")
        if executable is None:
            raise RuntimeError("Metadata reading requires h5py or h5dump") from None

        def read_dataset(key: str):
            result = subprocess.run(
                [executable, "-y", "-w", "0", "-d", f"/obs/{key}", str(h5ad)],
                capture_output=True, text=True, check=True,
            )
            # This supplied Seurat H5AD stores the requested fields as UTF-8
            # string datasets. Reject other encodings rather than guess.
            if "H5T_STRING" not in result.stdout:
                raise ValueError(f"/obs/{key} is not a string dataset; use h5py")
            raw = result.stdout.split("DATA {", 1)[1].split("}", 1)[0]
            return json.loads("[" + raw.strip() + "]")

        index = read_dataset("_index")
        frame = pd.DataFrame({dest: read_dataset(src) for dest, src in keys.items()}, index=index)
        fine_alias = read_dataset("cell.type.fine")
        backend = "h5dump: /obs string datasets only"
    else:
        with h5py.File(h5ad, "r") as handle:
            group = handle["obs"]

            def read_dataset(key: str):
                item = group[key]
                if isinstance(item, h5py.Group):
                    categories = item["categories"].asstr()[()]
                    codes = item["codes"][()]
                    if np.any(codes < 0):
                        raise ValueError(f"Missing category codes in /obs/{key}")
                    return categories[codes]
                if h5py.check_string_dtype(item.dtype) is not None:
                    return item.asstr()[()]
                if "__categories" in group and key in group["__categories"]:
                    categories = group["__categories"][key].asstr()[()]
                    codes = item[()]
                    if np.any(codes < 0):
                        raise ValueError(f"Missing category codes in /obs/{key}")
                    return categories[codes]
                raise ValueError(f"Unsupported metadata encoding: /obs/{key}")

            index_key = group.attrs.get("_index", "_index")
            if isinstance(index_key, bytes):
                index_key = index_key.decode()
            frame = pd.DataFrame(
                {dest: read_dataset(src) for dest, src in keys.items()},
                index=read_dataset(index_key),
            )
            fine_alias = read_dataset("cell.type.fine")
        backend = "h5py: /obs only"
    frame.index = pd.Index(frame.index.astype(str), name="cell_id")
    if not frame.index.is_unique or (frame.index.str.strip() == "").any():
        raise ValueError("Metadata has duplicate or empty cell IDs")
    if not np.array_equal(frame["fine_type"].to_numpy(), np.asarray(fine_alias)):
        raise ValueError("cell.type and cell.type.fine differ; explicit annotation choice required")
    for col in frame:
        if frame[col].isna().any() or frame[col].astype(str).str.strip().eq("").any():
            raise ValueError(f"Missing metadata values: {col}")
        frame[col] = frame[col].astype(str)
    if set(frame["Status"]) != set(STATUSES):
        raise ValueError(f"Unexpected Status categories: {sorted(frame['Status'].unique())}")
    # Unmapped fine categories remain separate, not a pooled pseudo-celltype.
    frame["broad_type"] = frame["fine_type"].map(FINE_TO_BROAD).fillna(frame["fine_type"])
    frame["is_wilk7"] = frame["fine_type"].isin(FINE_TO_BROAD)
    return frame, backend


def read_metadata(h5ad: Path) -> pd.DataFrame:
    """Public metadata-only reader; returns a cell_id-indexed DataFrame."""
    return read_obs(Path(h5ad))[0]


def load_partitions(partition_dir: Path, obs: pd.DataFrame, target: int):
    candidates, inventory, selected, selection = [], [], {}, []
    for method, filenames in METHOD_FILES.items():
        choices = []
        for file_priority, filename in enumerate(filenames):
            path = partition_dir / filename
            table = pd.read_csv(path, index_col=0, dtype=str, keep_default_na=False)
            table.index = pd.Index(table.index.astype(str), name="cell_id")
            if not table.index.is_unique or (table.index.str.strip() == "").any():
                raise ValueError(f"Duplicate or empty cell IDs: {path}")
            unmatched = table.index.difference(obs.index)
            if len(unmatched):
                raise ValueError(f"{path}: {len(unmatched)} cell IDs missing from H5AD")
            columns = [c for c in table if re.fullmatch(r"k?\d+(?:\.\d+)?", c)]
            ignored = [c for c in table if c not in columns]
            if not columns or any(not c.endswith("_is_seed") for c in ignored):
                raise ValueError(f"Unrecognized membership columns in {path}: {ignored}")
            inventory.append({
                "method": method, "source_file": filename, "source_path": str(path.resolve()),
                "sha256": sha256(path), "n_rows": len(table),
                "n_membership_columns": len(columns), "n_ignored_seed_columns": len(ignored),
                "unmatched_cell_ids": len(unmatched), "duplicate_cell_ids": 0,
            })
            for column_priority, col in enumerate(columns):
                values = table[col]
                normalized = values.str.strip().str.lower()
                if normalized.isin({"-1", "-1.0"}).any() or normalized.str.contains(r"(?:^|-)outlier$|--1$", regex=True).any():
                    raise ValueError(f"Unexpected possible outlier sentinel in {filename}:{col}; review explicitly")
                valid = ~normalized.isin(MISSING_TOKENS)
                membership = values[valid].copy()
                n_metacells = int(membership.nunique())
                if not n_metacells:
                    raise ValueError(f"No valid memberships: {filename}:{col}")
                row = {
                    "method": method, "source_file": filename, "source_column": col,
                    "n_source_rows": len(table), "n_valid_cells": len(membership),
                    "n_missing_membership_cells": int((~valid).sum()),
                    "n_realized_metacells": n_metacells,
                    "distance_to_target": abs(n_metacells - target),
                    "n_cells_with_literal_zero_label": int(normalized[valid].isin({"0", "0.0"}).sum()),
                }
                candidates.append(row)
                choices.append(((row["distance_to_target"], file_priority, column_priority), row, membership))
        _, winner, membership = min(choices, key=lambda item: item[0])
        selected[method] = membership.rename(method)
        selection.append(winner.copy())
    return selected, pd.DataFrame(selection), pd.DataFrame(candidates), pd.DataFrame(inventory)


def modal(values):
    counts = Counter(values)
    count = max(counts.values())
    winners = sorted(label for label, value in counts.items() if value == count)
    return winners[0], count, winners, counts


def metacell_qc(membership: pd.Series, obs: pd.DataFrame, method: str, scope: str):
    frame = obs.loc[membership.index].copy()
    frame["native_metacell_id"] = membership.to_numpy()
    rows = []
    for metacell_id, group in frame.groupby("native_metacell_id", sort=True):
        size = len(group)
        row = {"scope": scope, "method": method, "native_metacell_id": metacell_id,
               "n_cells": size, "n_cells_wilk7": int(group["is_wilk7"].sum())}
        distributions = {}
        for key, col in (("fine_type", "fine_type"), ("broad_type", "broad_type"),
                         ("status", "Status"), ("donor", "Donor")):
            label, count, ties, counts = modal(group[col].tolist())
            distributions[key] = counts
            row.update({f"{key}_mode": label, f"{key}_mode_count": count,
                        f"{key}_purity": count / size, f"n_{key}_categories": len(counts),
                        f"{key}_tie": len(ties) > 1,
                        f"{key}_tied_labels_json": json.dumps(ties, ensure_ascii=False)})
        for resolution, col in (("fine", "fine_type"), ("broad", "broad_type")):
            label, count, ties, counts = modal(list(zip(group[col], group["Status"])))
            marginal_pair = (row[f"{col}_mode"], row["status_mode"])
            row.update({
                f"{resolution}_joint_type": label[0], f"{resolution}_joint_status": label[1],
                f"{resolution}_joint_mode_count": count, f"{resolution}_joint_purity": count / size,
                f"{resolution}_joint_type_fraction": distributions[col][label[0]] / size,
                f"{resolution}_joint_status_fraction": distributions["status"][label[1]] / size,
                f"{resolution}_joint_tie": len(ties) > 1,
                f"{resolution}_joint_tied_labels_json": json.dumps(ties, ensure_ascii=False),
                f"{resolution}_joint_vs_separate_disagreement": label != marginal_pair,
                f"{resolution}_separate_pair_exists": marginal_pair in counts,
                f"n_{resolution}_joint_categories": len(counts),
            })
        row["broad_joint_is_wilk7"] = row["broad_joint_type"] in WILK7
        row["broad_separate_is_wilk7"] = row["broad_type_mode"] in WILK7
        row["wilk7_cell_fraction"] = row["n_cells_wilk7"] / size
        rows.append(row)
    result = pd.DataFrame(rows)
    if len(result) != membership.nunique() or result["n_cells"].sum() != len(membership):
        raise AssertionError(f"Membership conservation failed: {method}/{scope}")
    return result


def profile_tables(qc: pd.DataFrame, obs: pd.DataFrame):
    counts_rows, eligibility_rows = [], []
    for (scope, method), group in qc.groupby(["scope", "method"], sort=False):
        for resolution, col in (("fine", "fine_type"), ("broad", "broad_type")):
            universe = sorted(obs[col].unique())
            for rule in ("joint_mode", "separate_modes"):
                type_key = f"{resolution}_joint_type" if rule == "joint_mode" else f"{col}_mode"
                status_key = f"{resolution}_joint_status" if rule == "joint_mode" else "status_mode"
                counts = Counter(zip(group[type_key], group[status_key]))
                for celltype in universe:
                    in_display = resolution == "fine" or celltype in WILK7
                    n_by_status = {status: counts[(celltype, status)] for status in STATUSES}
                    shared_fields = {"scope": scope, "method": method, "resolution": resolution,
                                     "annotation_rule": rule, "cell_type": celltype,
                                     "in_display_universe": in_display}
                    for status, count in n_by_status.items():
                        counts_rows.append({**shared_fields, "Status": status, "n_profiles": count})
                    for threshold in THRESHOLDS:
                        eligibility_rows.append({**shared_fields, "min_profiles_per_condition": threshold,
                                                 "n_Healthy": n_by_status["Healthy"],
                                                 "n_COVID": n_by_status["COVID"],
                                                 "meets_count_threshold": min(n_by_status.values()) >= threshold})
    return pd.DataFrame(counts_rows), pd.DataFrame(eligibility_rows)


def main():
    project = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partitions-dir", type=Path, default=project / "partitions")
    parser.add_argument("--h5ad", type=Path, default=project / "blish_covid.seu.h5ad")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--target-metacells", type=int, default=1000)
    parser.add_argument("--overwrite", action="store_true", help="Replace this script's generated data/audit files")
    args = parser.parse_args()
    if args.target_metacells < 1:
        parser.error("--target-metacells must be positive")
    output = args.output_dir.resolve()
    if (output / "audit/input_manifest.json").exists() and not args.overwrite:
        parser.error("Audit outputs already exist; use --overwrite only for an intentional rerun")
    obs, backend = read_obs(args.h5ad)
    selected, selection, candidates, inventory = load_partitions(args.partitions_dir, obs, args.target_metacells)
    shared_ids = obs.index.copy()
    for membership in selected.values():
        shared_ids = shared_ids[shared_ids.isin(membership.index)]
    if len(shared_ids) < 2:
        raise ValueError("No usable shared-cell intersection")
    base_ids = selected["CAMP1"].index
    coverage_rows, qc_frames = [], []
    for method, membership in selected.items():
        shared = membership.reindex(shared_ids)
        if shared.isna().any():
            raise AssertionError(f"Missing shared memberships: {method}")
        in_base = membership[membership.index.isin(base_ids)]
        coverage_rows.append({
            "method": method, "native_n_cells": len(membership), "native_n_metacells": membership.nunique(),
            "camp_cohort_n_cells": len(in_base), "camp_cohort_n_metacells": in_base.nunique(),
            "shared_n_cells": len(shared), "shared_n_metacells": shared.nunique(),
            "n_cells_removed_by_shared_restriction": len(membership) - len(shared),
            "n_metacells_emptied_by_shared_restriction": membership.nunique() - shared.nunique(),
        })
        for scope, values in (("native_full", membership), ("shared", shared)):
            qc_frames.append(metacell_qc(values, obs, method, scope))
    qc = pd.concat(qc_frames, ignore_index=True)
    profile_counts, eligibility = profile_tables(qc, obs)
    summary_rows = []
    for (scope, method), group in qc.groupby(["scope", "method"], sort=False):
        row = {"scope": scope, "method": method, "n_metacells": len(group),
               "n_cells": int(group.n_cells.sum()), "median_size": float(group.n_cells.median()),
               "max_size": int(group.n_cells.max()), "n_singletons": int(group.n_cells.eq(1).sum())}
        for name in ("fine_type", "broad_type", "status", "donor", "fine_joint", "broad_joint"):
            row[f"{name}_mean_purity"] = float(group[f"{name}_purity"].mean())
            row[f"{name}_cellweighted_minority_fraction"] = float(1 - group[f"{name}_mode_count"].sum() / group.n_cells.sum())
            row[f"{name}_n_ties"] = int(group[f"{name}_tie"].sum())
            row[f"{name}_n_mixed_metacells"] = int(group[f"{name}_purity"].lt(1).sum())
        summary_rows.append(row)

    for directory in (output / "data/memberships", output / "audit"):
        directory.mkdir(parents=True, exist_ok=True)
    outputs = {}

    def save(frame, relative: str, *, index=False):
        path = output / relative
        compression = {"method": "gzip", "mtime": 0} if relative.endswith(".gz") else None
        frame.to_csv(path, index=index, compression=compression)
        outputs[relative] = {"n_rows": len(frame), "columns": ([frame.index.name] if index else []) + list(frame.columns),
                             "sha256": sha256(path)}

    save(obs.loc[shared_ids], "data/shared_cell_metadata.csv.gz", index=True)
    save(pd.DataFrame({method: s.reindex(shared_ids) for method, s in selected.items()}, index=shared_ids),
         "data/shared_memberships.csv.gz", index=True)
    for method, membership in selected.items():
        slug = "metacell1" if method == "MetaCell" else method.lower()
        save(membership.reindex(shared_ids).rename("native_metacell_id").to_frame(),
             f"data/memberships/{slug}_shared.csv.gz", index=True)
    save(inventory, "audit/input_files.csv")
    save(candidates, "audit/resolution_candidates.csv")
    save(selection, "audit/selected_partitions.csv")
    save(pd.DataFrame(coverage_rows), "audit/membership_coverage.csv")
    save(qc, "audit/metacell_qc.csv.gz")
    save(pd.DataFrame(summary_rows), "audit/metacell_qc_summary.csv")
    save(profile_counts, "audit/profile_counts.csv")
    save(eligibility, "audit/eligibility_counts.csv")
    metadata_counts = []
    for scope, ids in (("input_h5ad", obs.index), ("camp_cohort", base_ids), ("shared", shared_ids)):
        for (celltype, status), count in obs.loc[ids].groupby(["fine_type", "Status"]).size().items():
            metadata_counts.append({"scope": scope, "fine_type": celltype, "Status": status, "n_cells": int(count)})
    save(pd.DataFrame(metadata_counts), "audit/source_cell_counts.csv")
    manifest = {
        "schema_version": "fixed_partitions_metadata_audit_v1", "created_utc": datetime.now(timezone.utc).isoformat(),
        "script_sha256": sha256(Path(__file__)), "metadata_reader": backend,
        "h5ad": {"path": str(args.h5ad.resolve()), "sha256": sha256(args.h5ad), "n_obs": len(obs)},
        "partition_directory": str(args.partitions_dir.resolve()), "input_partitions": inventory.to_dict("records"),
        "selected_partitions": selection.to_dict("records"), "target_metacells": args.target_metacells,
        "selection_rule": "Minimize abs(realized native nonmissing metacells - target); ties prefer METHOD_FILES order, then source column order. Selection precedes shared-cell restriction.",
        "missing_membership_tokens_case_insensitive": sorted(MISSING_TOKENS),
        "native_label_policy": "Preserve original strings, including 0 and seed0. Unknown possible -1/outlier sentinels raise an error, never silently drop them.",
        "shared_cell_order": "Original H5AD obs order, intersecting valid selected memberships of all nine methods",
        "n_shared_cells": len(shared_ids), "shared_status_counts": obs.loc[shared_ids, "Status"].value_counts().to_dict(),
        "annotation_keys": {"fine_type": "cell.type (verified equal to cell.type.fine)", "Status": "Status", "Donor": "Donor"},
        "fine_to_broad": FINE_TO_BROAD, "wilk7_display_types": list(WILK7),
        "unmapped_broad_policy": "Retain each unmapped fine category separately; keep all member cells. in_display_universe marks the seven broad display types.",
        "modal_rule": "Largest cell count; tied labels sorted lexicographically. Joint mode is computed from actual (type, Status) pairs. Separate modes are independent marginal modes.",
        "purity_definition": "Modal cell count / all cells of that native metacell in the named scope; mean purity is unweighted across metacells; cellweighted minority is 1-sum(modal counts)/sum(n_cells).",
        "count_thresholds": list(THRESHOLDS), "count_threshold_policy": "This audit emits descriptive count flags only and selects no cutoff or profile. Downstream eligibility is defined separately in PROTOCOL.md.",
        "scope_limitations": ["No expression arrays read; no DE performed.", "No partition regeneration, merge, split, purity filter, size filter, or relabeling.", "Shared scope removes cells and may empty native clusters; it is not an intact-full-membership claim.", "Modal annotation may be a plurality below 50% and does not remove mixed-condition or mixed-donor expression."],
        "outputs": outputs,
    }
    (output / "audit/input_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"output_dir": str(output), "n_shared_cells": len(shared_ids),
                      "selected": selection[["method", "source_file", "source_column", "n_realized_metacells"]].to_dict("records")}, indent=2))


if __name__ == "__main__":
    main()
