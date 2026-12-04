"""Descriptive literature-specified gene-pair audit on the frozen COVID cohort.

No partition is changed and no pair is selected using the resulting correlations.
The source object's coarse B and PB labels are kept distinct.
"""
from pathlib import Path
from itertools import combinations
import csv
import hashlib
import json
import sys

import h5py
import numpy as np
from scipy import sparse

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
GO = BASE / "pbmc_covid_go_graining_curves_v1"
OLD = BASE / "advisor_audit_20260919/markers"
SOURCE = BASE / "blish_covid.seu.h5ad"
GENES = ["ADAR", "EIF2AK2", "MX2", "IFIT3", "ATP13A3", "XBP1", "IGHJ6", "IGHG1", "IGHG4"]
PAIRS = [dict(pair_id=i+1, study="mcRigor", population="B", cell_type="B", gene1=a, gene2=b)
         for i, (a, b) in enumerate(combinations(GENES[:4], 2))]
PAIRS += [dict(pair_id=i+7, study="Qi", population="PB", cell_type="PB", gene1="ATP13A3", gene2=g)
          for i, g in enumerate(GENES[5:])]


def rows(path):
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for data in iter(lambda: fh.read(1 << 20), b""):
            h.update(data)
    return h.hexdigest()


def strings(ds):
    x = ds[()]
    return np.array([z.decode() if isinstance(z, bytes) else str(z) for z in x])


def obs(fh, key):
    node = fh["obs"][key]
    if isinstance(node, h5py.Group):
        cat = strings(node["categories"])
        codes = node["codes"][()]
        return np.array([cat[c] if c >= 0 else "" for c in codes])
    if "__categories" in fh["obs"] and key in fh["obs/__categories"]:
        cat = strings(fh["obs/__categories"][key])
        codes = node[()]
        return np.array([cat[c] if c >= 0 else "" for c in codes])
    return strings(node)


def corr(x, y, w):
    if len(x) < 2 or np.sum(w) <= 0:
        return None
    dx = x - np.average(x, weights=w)
    dy = y - np.average(y, weights=w)
    den = np.sqrt(np.dot(w, dx*dx) * np.dot(w, dy*dy))
    return float(np.clip(np.dot(w, dx*dy)/den, -1, 1)) if den > 0 else None


def write_json(path, obj, compact=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=None if compact else 2, allow_nan=False) + "\n")


def main():
    old = json.loads((OLD / "advisor_pairs_near1000.json").read_text())
    methods, settings = old["methods"], old["settings"]
    cells = rows(GO / "input/cell_metadata.csv")
    mem = rows(GO / "input/membership_codes.csv")
    ids = [r["cell_id"] for r in cells]
    assert ids == [r["cell_id"] for r in mem]
    assert len(ids) == len(set(ids)) == 19440
    assert all(r["Status"] == "COVID" for r in cells)
    previous = np.load(OLD / "near1000_scatter_data.npz", allow_pickle=False)
    assert previous["full_cell_id"].tolist() == ids
    with h5py.File(SOURCE, "r") as fh:
        source_ids = strings(fh["obs/_index"])
        index = {v: i for i, v in enumerate(source_ids)}
        ix = np.array([index[v] for v in ids])
        coarse = obs(fh, "cell.type.coarse")[ix]
        fine = obs(fh, "cell.type.fine")[ix]
        donor = obs(fh, "Donor")[ix]
        status = obs(fh, "Status")[ix]
        assert np.all(status == "COVID")
        assert fine.tolist() == [r["fine_type"] for r in cells]
        names = strings(fh["raw/var/_index"])
        gi = [names.tolist().index(g) for g in GENES]
        raw = fh["raw/X"]
        assert raw.attrs["encoding-type"] == "csr_matrix"
        shape = tuple(raw.attrs["shape"])
        ptr = raw["indptr"][()]
        # Read small consecutive row blocks, extracting only the nine requested genes.
        source_expr = np.zeros((shape[0], len(GENES)), dtype=np.float64)
        for lo in range(0, shape[0], 512):
            hi = min(lo+512, shape[0])
            p, q = int(ptr[lo]), int(ptr[hi])
            block = sparse.csr_matrix((raw["data"][p:q], raw["indices"][p:q], ptr[lo:hi+1]-p),
                                      shape=(hi-lo, shape[1]))
            source_expr[lo:hi] = block[:, gi].toarray()
        x = source_expr[ix]
    assert np.all(np.isfinite(x)) and x.min() >= 0
    counts = {p: int(np.sum(coarse == p)) for p in ("B", "PB")}
    assert counts == {"B": 1916, "PB": 1175}
    assert set(fine[coarse == "B"]) == {"B", "Class-switched B"}
    assert set(fine[coarse == "PB"]) == {"IgA PB", "IgG PB"}
    datasets = {"Full_cells": dict(expression=x.tolist(), cell_type=coarse.tolist(),
                    fine_type=fine.tolist(), donor=donor.tolist(),
                    size=np.ones(len(x), dtype=int).tolist(), purity=np.ones(len(x)).tolist())}
    max_aggregation_error = 0.0
    for method in methods:
        setting = settings[method]["setting"]
        codes = np.array([int(r[setting]) for r in mem])
        n = int(codes.max())
        assert codes.min() == 1
        size = np.bincount(codes, minlength=n+1)[1:]
        assert np.all(size > 0)
        assert n == settings[method]["covid_metacells"]
        sums = np.zeros((n, len(GENES)))
        np.add.at(sums, codes-1, x)
        avg = sums/size[:, None]
        labels, purity, target_counts = [], [], []
        for code in range(1, n+1):
            vals, freq = np.unique(coarse[codes == code], return_counts=True)
            pick = int(np.argmax(freq))  # np.unique sorts, so ties are alphabetical.
            labels.append(str(vals[pick]))
            purity.append(float(freq[pick]/freq.sum()))
            target_counts.append(int(freq[pick]))
        for code in {1, n, int(np.argmax(size))+1}:
            error = float(np.max(np.abs(avg[code-1]-x[codes == code].mean(axis=0))))
            assert error < 1e-12
            max_aggregation_error = max(error, max_aggregation_error)
        # These weights must be identical to the existing fine-type scatter pipeline.
        assert size.tolist() == previous[method + "_size"].tolist()
        datasets[method] = dict(expression=avg.tolist(), cell_type=labels, size=size.tolist(),
                                purity=purity, target_population_members=target_counts)
        print(method, "profiles", n, "B", labels.count("B"), "PB", labels.count("PB"), flush=True)
    records = []
    diagnostics = []
    max_corr_error = 0.0
    for method, ds in datasets.items():
        expr, labels, ww = np.array(ds["expression"]), np.array(ds["cell_type"]), np.array(ds["size"])
        pp = np.array(ds["purity"])
        for population in ("B", "PB"):
            mask = labels == population
            w = ww[mask]
            true_members = int(np.rint(np.dot(pp[mask], w)))
            diag = dict(method=method, cell_type=population, population=population,
                        observations=int(mask.sum()), n_profiles=int(mask.sum()),
                        member_cells=int(w.sum()), true_population_cells=counts[population],
                        true_population_cells_in_profiles=true_members,
                        non_target_cells_in_profiles=int(w.sum())-true_members,
                        true_population_coverage=float(true_members/counts[population]),
                        weighted_purity=float(np.average(pp[mask], weights=w)),
                        min_profile_purity=float(pp[mask].min()),
                        effective_profiles=float(w.sum()**2/np.dot(w.astype(float), w)),
                        largest_profile_size=int(w.max()), largest_weight_fraction=float(w.max()/w.sum()))
            diagnostics.append(diag)
        for pair in PAIRS:
            pop = pair["population"]
            mask = labels == pop
            a, b = GENES.index(pair["gene1"]), GENES.index(pair["gene2"])
            aa, bb, w = expr[mask, a], expr[mask, b], ww[mask]
            rw, ru = corr(aa, bb, w), corr(aa, bb, np.ones(len(w)))
            rm = np.ones(len(w), dtype=bool)
            rm[np.argmax(w)] = False
            drop = corr(aa[rm], bb[rm], w[rm]) if method != "Full_cells" else None
            if rw is not None:
                repeated = np.repeat(np.column_stack((aa, bb)), w, axis=0)
                er = abs(rw-float(np.corrcoef(repeated.T)[0, 1]))
                eu = abs(ru-float(np.corrcoef(aa, bb)[0, 1]))
                assert max(er, eu) < 1e-11
                max_corr_error = max(max_corr_error, er, eu)
            diag = next(d for d in diagnostics if d["method"] == method and d["population"] == pop)
            true = coarse == pop
            records.append(dict(**pair, **{k:v for k,v in diag.items() if k not in pair},
                                weighted_pearson=rw, unweighted_pearson=ru,
                                remove_largest_weighted_pearson=drop,
                                gene1_true_cell_detection=float(np.mean(x[true, a] > 0)),
                                gene2_true_cell_detection=float(np.mean(x[true, b] > 0))))
    assert len(records) == 100
    payload = dict(genes=GENES, methods=methods, pairs=PAIRS, datasets=datasets, settings=settings,
                   population_order=["B", "PB"], full_cell_ids=ids,
                   population_descriptions={"B": "Source coarse B: B and Class-switched B", "PB": "Source coarse PB: IgA PB and IgG PB"})
    write_json(HERE / "input/literature.json", payload, compact=True)
    write_json(HERE / "results/correlations.json", records)
    write_json(HERE / "results/population_diagnostics.json", diagnostics)
    paths = [GO / "input/cell_metadata.csv", GO / "input/membership_codes.csv",
             OLD / "advisor_pairs_near1000.json", OLD / "near1000_scatter_data.npz", Path(__file__)]
    write_json(HERE / "manifest.json", dict(cohort_cells=len(ids), genes=GENES, source_genes=int(shape[1]),
        populations=counts, settings=settings,
        expression="Unchanged log1p SCT-corrected values stored in blish_covid.seu.h5ad raw/X; arithmetic mean across all retained COVID members of each original metacell. No re-log or new partition.",
        annotation="Modal SOURCE cell.type.coarse among all retained COVID members; alphabetical ties. B excludes PB. Minority coarse types still contribute to each profile.",
        weighting="Primary member-count-weighted Pearson; unweighted Pearson and leave-largest-metacell-out are separately labeled diagnostics. No correlation p-values.",
        literature_scope="mcRigor B-cell four-gene module, all six pairs; Qi ATP13A3 partner list, all four pairs in COVID PB. Qi analysis is exploratory: source PB is plasmablasts and no severe-only mapping is asserted.",
        pair_selection="Fixed before observing results; no GO annotation or GO detection filter applied.",
        source_h5ad=dict(path=str(SOURCE), size_bytes=SOURCE.stat().st_size, mtime_ns=SOURCE.stat().st_mtime_ns),
        input_sha256={str(p):digest(p) for p in paths},
        validation=dict(max_mean_recheck_error=max_aggregation_error, max_independent_correlation_error=max_corr_error,
                        coefficient_records=len(records), original_weights_identical=True, partitions_modified=False),
        software=dict(python=sys.version, numpy=np.__version__, h5py=h5py.__version__)))
    for study in ("mcRigor", "Qi"):
        print(study)
        for method in datasets:
            values = [r["weighted_pearson"] for r in records if r["method"] == method and r["study"] == study]
            print(method, ", ".join(f"{r:.3f}" if r is not None else "NA" for r in values))
    print("Independent max discrepancy", max_corr_error, flush=True)


if __name__ == "__main__":
    main()
