#!/usr/bin/env python3
"""Audit all supplied resolutions and prepare a fixed-cohort SuperCell sweep."""
from pathlib import Path
import argparse
import hashlib
import json
import re
import numpy as np
import pandas as pd
from scipy import sparse

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
PREVIOUS = PROJECT / 'pbmc_covid_supercell_workflow_v1'
FILES = {
    'CAMP1':'edit_4_seacell_covid_b_partitions.csv',
    'CAMP2':'edit_4_seacell_add_simi_covid_b_partitions.csv',
    'CAMP3':'edit_4_seacell_add_ad_gau_covid_b_partitions.csv',
    'CAMP4':'edit_5_partitions_full_metacell_covid_healthy.csv',
    'SEACells':'seacell_default_partition.csv',
    'SuperCell':'supercell_membership.csv',
    'MetaCell':'metacell1_membership_amp.csv',
    'MetaCell2':'metacell2_membership_small_gamma.csv',
    'MetaQ':'combined_metacell_labels.csv',
}
TYPES = ['CD8m T','CD4m T','CD4n T','NK','B']
MISSING = {'','na','nan','null','none','<na>'}

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024**2),b''): h.update(block)
    return h.hexdigest()

def main():
    for sub in ['input','results','output/pdf','output/png','tmp/pdfs']:
        (HERE/sub).mkdir(parents=True,exist_ok=True)
    if (HERE/'input/manifest.json').exists():
        raise FileExistsError('Prepared inputs already exist; preserve them.')
    old = pd.read_csv(PREVIOUS/'input/cell_metadata.csv',index_col=0)
    assert len(old)==22153 and old.Status.eq('COVID').all()
    memberships, rows, hashes = {}, [], {}
    valid_all = np.ones(len(old),dtype=bool)
    for method, filename in FILES.items():
        path = PROJECT/'partitions'/filename
        hashes[str(path)] = sha(path)
        tab = pd.read_csv(path,index_col=0,dtype=str,keep_default_na=False)
        assert tab.index.is_unique and old.index.isin(tab.index).all()
        for col in tab:
            if col.endswith('_is_seed'): continue
            assert re.fullmatch(r'\d+',col), (filename,col)
            values = tab[col].str.strip()
            assert not values.str.lower().isin({'-1','-1.0'}).any()
            valid = ~values.str.lower().isin(MISSING)
            key = method+'__'+col
            memberships[key] = values.loc[old.index]
            ok = valid.loc[old.index].to_numpy()
            valid_all &= ok
            rows.append(dict(setting=key,method=method,source_file=filename,source_column=col,
                             source_metacells=values[valid].nunique(),source_cells=len(tab),
                             source_valid_cells=int(valid.sum()),baseline_missing_cells=int((~ok).sum())))
    cells = old.loc[valid_all].copy()
    assert cells.index.is_unique and len(cells)>0
    cells.to_csv(HERE/'input/cell_metadata.csv')
    old.loc[~valid_all].to_csv(HERE/'input/excluded_from_sweep.csv')
    all_codes, coverage, settings = {}, [], []
    for row in rows:
        key, method = row['setting'], row['method']
        labels = memberships[key].loc[cells.index]
        cats = pd.Categorical(labels,categories=sorted(labels.unique()))
        codes = cats.codes+1
        sizes = np.bincount(codes)[1:]
        tab = pd.crosstab(pd.Series(codes,index=cells.index),cells.fine_type)
        tab = tab.reindex(index=np.arange(1,len(sizes)+1),columns=sorted(tab.columns),fill_value=0)
        meta = pd.DataFrame(dict(code=np.arange(1,len(sizes)+1),original_metacell=cats.categories,
                                 n_cells=sizes,cell_type=tab.idxmax(axis=1).to_numpy(),
                                 type_purity=tab.max(axis=1).to_numpy()/sizes))
        meta.to_csv(HERE/'input'/f'metadata_{key}.csv',index=False)
        all_codes[key]=codes
        row.update(covid_cells=len(cells),covid_metacells=len(sizes),graining=len(cells)/len(sizes),
                   largest_size=int(sizes.max()),largest_fraction=float(sizes.max()/len(cells)))
        settings.append(row)
        for typ,n in cells.fine_type.value_counts().items():
            w = meta.loc[meta.cell_type.eq(typ),'n_cells'].to_numpy(dtype=float)
            neff = w.sum()**2/(w@w) if len(w) else 0.
            coverage.append(dict(setting=key,method=method,cell_type=typ,full_cells=int(n),
                                 n_profiles=len(w),effective_profiles=neff,member_cells=int(w.sum()),
                                 type_graining=float(w.mean()) if len(w) else np.nan,
                                 eligible=bool(n>=200 and len(w)>=20 and neff>=10)))
    pd.DataFrame(all_codes,index=cells.index).to_csv(HERE/'input/membership_codes.csv')
    settings=pd.DataFrame(settings)
    settings.to_csv(HERE/'input/settings.csv',index=False)
    coverage=pd.DataFrame(coverage)
    coverage.to_csv(HERE/'results/coverage.csv',index=False)
    print('Cohort:',len(old),'->',len(cells),'COVID cells; settings:',len(settings),flush=True)
    print(settings.groupby('method',sort=False).agg(settings=('setting','size'),source_min=('source_metacells','min'),
          source_max=('source_metacells','max'),gamma_min=('graining','min'),gamma_max=('graining','max')).to_string(),flush=True)
    print(coverage[coverage.cell_type.isin(TYPES)].groupby(['cell_type','method']).eligible.sum().unstack().to_string(),flush=True)
    # Reuse the previously independently verified expression serialization, not GO results.
    spec=json.loads((PREVIOUS/'input/matrix.json').read_text())
    x=sparse.csr_matrix((np.fromfile(PREVIOUS/'input/expression_data.f32',dtype='<f4'),
                        np.fromfile(PREVIOUS/'input/expression_indices.i32',dtype='<i4'),
                        np.fromfile(PREVIOUS/'input/expression_indptr.i32',dtype='<i4')),
                       shape=(spec['n_cells'],spec['n_genes']))
    x=x[valid_all]
    genes=pd.read_csv(PREVIOUS/'input/genes.csv').gene
    detections={t:np.asarray((x[cells.fine_type.eq(t)]>0).mean(axis=0)).ravel() for t in TYPES}
    selected=np.flatnonzero(np.logical_or.reduce([d>.5 for d in detections.values()]))
    xx=x[:,selected].tocsr(); xx.sort_indices()
    xx.data.astype('<f4').tofile(HERE/'input/expression_data.f32')
    xx.indices.astype('<i4').tofile(HERE/'input/expression_indices.i32')
    xx.indptr.astype('<i4').tofile(HERE/'input/expression_indptr.i32')
    pd.DataFrame({'gene':genes.iloc[selected].to_numpy()}).to_csv(HERE/'input/genes.csv',index=False)
    pd.DataFrame([dict(cell_type=t,gene=genes.iloc[j],detection=detections[t][j])
                  for t in TYPES for j in selected]).to_csv(HERE/'input/gene_detection.csv',index=False)
    (HERE/'input/matrix.json').write_text(json.dumps(dict(n_cells=xx.shape[0],n_genes=xx.shape[1],nnz=xx.nnz),indent=2))
    pd.DataFrame({'cell_type':TYPES,'group_id':[f'group{i+1}' for i in range(len(TYPES))]}).to_csv(HERE/'input/groups.csv',index=False)
    gmt=PROJECT/'pbmc_clustering_coexpression_v1/GO_Biological_Process_2025.gmt'
    hashes[str(gmt)]=sha(gmt)
    for name in ['cell_metadata.csv','matrix.json','genes.csv','expression_data.f32','expression_indices.i32','expression_indptr.i32']:
        hashes[str(PREVIOUS/'input'/name)]=sha(PREVIOUS/'input'/name)
    manifest=dict(baseline_cells=len(old),sweep_cells=len(cells),excluded_cells=int((~valid_all).sum()),
                  methods=list(FILES),settings=len(settings),plotted_cell_types=TYPES,
                  protocol_sha256=sha(HERE/'PROTOCOL.md'),input_sha256=hashes,
                  cohort_rule='intersection of valid membership across every supplied setting within the prior shared COVID cohort',
                  aggregation='SuperCell mean of stored log1p expression; all retained COVID members',
                  python_software=dict(numpy=np.__version__,pandas=pd.__version__))
    (HERE/'input/manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Expression bridge:',xx.shape,xx.nnz,'nonzeros; detection genes:',{t:int((d>.5).sum()) for t,d in detections.items()},flush=True)

if __name__=='__main__': main()
