"""GOA scores, independent correlation-screen checks and paired sensitivity CSVs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import stats
from prepare import HERE, BASE, SOURCE, TYPES, VARIANTS, sha

def select(r,n):
    p=2*stats.t.sf(np.abs(r)*np.sqrt((n-2)/np.maximum(1e-30,1-r*r)),n-2)
    order=np.argsort(p,kind='stable');q=np.empty_like(p)
    q[order]=np.minimum(1,np.minimum.accumulate((p[order]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1])
    good=np.flatnonzero((r>0)&(q<.05))
    ix=good[np.lexsort((good,-r[good]))][:1000]
    return ix,p,q

def main():
    assert (HERE/'results/correlations_complete.txt').exists()
    ann={k:set(v) for k,v in json.loads((BASE/'fig6_sensitivity_20260921/annotations/goa_human_all_gene_to_go.json').read_text()).items()}
    groups=pd.read_csv(SOURCE/'input/groups.csv');diag=pd.read_csv(HERE/'results/correlation_diagnostics.csv')
    gene_info={};validation=[]
    for group in groups.itertuples(index=False):
        folder=SOURCE/'results'/group.group_id
        gt=pd.read_csv(folder/'gene_universe.csv');genes=gt.loc[gt.common_valid,'gene'].to_numpy()
        a,b=np.triu_indices(len(genes),1)
        scores=[];missing=[]
        for i,j in zip(a,b):
            x,y=ann.get(genes[i],set()),ann.get(genes[j],set())
            scores.append(len(x&y)/len(x|y) if x|y else 0.)
            missing.append(not x or not y)
        full=pd.read_csv(folder/'Full_cells_top1000_frequency.csv')
        r=np.fromfile(folder/'Full_cells_correlations.f64',dtype='<f8')
        n=int(diag.loc[diag.cell_type.eq(group.cell_type),'reference_cells'].iloc[0])
        ix,p,q=select(r,n)
        assert np.array_equal(ix,full.edge_index.to_numpy()-1)
        assert len(ix)==1000
        gene_info[group.cell_type]=(genes,a,b,np.asarray(scores),np.asarray(missing),set(ix))
    records=[];exclusive_records=[]
    for row in diag.to_dict('records'):
        genes,a,b,scores,missing,full=gene_info[row['cell_type']]
        row.update(go_ratio=np.nan,mean_go_metacell_only=np.nan,mean_go_full_only=np.nan,
            n_full_selected=len(full),shared_pairs=np.nan,metacell_exclusive_pairs=np.nan,
            full_exclusive_pairs=np.nan,missing_metacell_only=np.nan,missing_full_only=np.nan)
        file=HERE/'results/top_pairs'/row['variant']/f"{row['group_id']}_{row['setting']}.csv"
        if file.exists():
            tab=pd.read_csv(file)
            r=np.fromfile(file.with_name(file.stem+'_correlations.f64'),dtype='<f8')
            ix,p,q=select(r,row['member_cells'])
            assert np.array_equal(ix,tab.edge_index.to_numpy()-1),(row['variant'],row['setting'],row['cell_type'])
            np.testing.assert_array_equal(tab.gene1,genes[a[ix]])
            np.testing.assert_array_equal(tab.gene2,genes[b[ix]])
            np.testing.assert_allclose(tab.q,q[ix],atol=1e-12,rtol=1e-7)
            np.testing.assert_allclose(tab.pearson,r[ix],atol=1e-12)
            validation.append(dict(variant=row['variant'],setting=row['setting'],cell_type=row['cell_type'],
                selected_pair_indices_identical=True,max_adjusted_p_error=float(np.max(np.abs(tab.q-q[ix]))) if len(ix) else 0))
            meta=set(ix);m=sorted(meta-full);f=sorted(full-meta)
            num=float(scores[m].mean()) if m else np.nan
            den=float(scores[f].mean()) if f else np.nan
            row.update(mean_go_metacell_only=num,mean_go_full_only=den,
                shared_pairs=len(meta&full),metacell_exclusive_pairs=len(m),full_exclusive_pairs=len(f),
                missing_metacell_only=int(missing[m].sum()),missing_full_only=int(missing[f].sum()),
                zero_score_metacell_only=int((scores[m]==0).sum()),zero_score_full_only=int((scores[f]==0).sum()))
            if row['reason']=='ok':
                assert len(meta)==1000 and len(m)==len(f)
                if not m or not f or not den>0:row['reason']='undefined_ratio'
                else:row['go_ratio']=num/den
            for label,ixs in [('metacell_only',m),('full_only',f)]:
                for idx in ixs:
                    exclusive_records.append(dict(variant=row['variant'],setting=row['setting'],cell_type=row['cell_type'],
                        exclusive_set=label,gene1=genes[a[idx]],gene2=genes[b[idx]],jaccard=scores[idx],missing_annotation=missing[idx]))
        records.append(row)
    result=pd.DataFrame(records)
    assert len(result)==1500
    result.to_csv(HERE/'results/go_scores.csv',index=False)
    pd.DataFrame(exclusive_records).to_csv(HERE/'results/exclusive_pairs.csv.gz',index=False)
    pd.DataFrame(validation).to_csv(HERE/'results/independent_toplist_validation.csv',index=False)
    # Baseline must reproduce the current main figure, including unavailable entries.
    old=json.loads((BASE/'fig6_sensitivity_20260921/weighted_logy_audit_20260922/results/goa_all_linear_y_validation.json').read_text())
    old=next(z for z in old['figures'] if z['x_scale']=='linear')
    base=result[result.variant.eq('baseline')].set_index(['cell_type','setting'])
    errors=[]
    for line in old['point_audit']:
        for setting,x,y in zip(line['settings'],line['x'],line['y']):
            got=base.loc[(line['cell_type'],setting)]
            assert np.isclose(x,got.original_graining)
            if y is None:assert pd.isna(got.go_ratio)
            else:
                errors.append(abs(y-got.go_ratio));assert np.isclose(y,got.go_ratio,rtol=1e-12,atol=1e-12)
    summary=result.groupby(['variant','method','cell_type'],sort=False).agg(
        settings=('setting','size'),available=('go_ratio','count'),ratio_min=('go_ratio','min'),
        ratio_median=('go_ratio','median'),ratio_max=('go_ratio','max'),
        n_above_one=('go_ratio',lambda x:int((x>1).sum())))
    summary.to_csv(HERE/'results/method_population_summary.csv')
    reference=base.reset_index()[['cell_type','setting','go_ratio','mean_go_metacell_only','mean_go_full_only','n_profiles','member_cells']]
    paired=result[result.variant.ne('baseline')].merge(reference,on=['cell_type','setting'],suffixes=('','_baseline'),validate='many_to_one')
    for name in ['go_ratio','mean_go_metacell_only','mean_go_full_only']:
        paired[name+'_change']=paired[name]-paired[name+'_baseline']
    paired.to_csv(HERE/'results/paired_changes.csv',index=False)
    change=paired.groupby(['variant','method','cell_type'],sort=False).agg(
        paired_available=('go_ratio_change','count'),mean_change=('go_ratio_change','mean'),
        median_change=('go_ratio_change','median'),min_change=('go_ratio_change','min'),max_change=('go_ratio_change','max'),
        higher=('go_ratio_change',lambda x:int((x>1e-12).sum())),lower=('go_ratio_change',lambda x:int((x < -1e-12).sum())))
    change.to_csv(HERE/'results/paired_change_summary.csv')
    manifest=json.loads((HERE/'input/manifest.json').read_text())
    for path,digest in manifest['source_hashes'].items():assert sha(path)==digest,('Source changed',path)
    rchecks=pd.read_csv(HERE/'results/correlation_validation.csv')
    validation_report=dict(total_rows=len(result),expected_rows=1500,independent_toplists=len(validation),
        baseline_figure_points_verified=len(base),baseline_max_go_ratio_error=max(errors),
        max_weighted_vs_expanded_correlation_error=rchecks.expanded_correlation_error.max(),
        baseline_max_correlation_error=rchecks.baseline_correlation_error.max(),
        source_hashes_unchanged=len(manifest['source_hashes']),
        frozen_genes={k:len(v[0]) for k,v in gene_info.items()},
        availability=result.groupby('variant').go_ratio.count().to_dict(),
        missing_reasons=result[result.reason.ne('ok')].groupby(['variant','reason']).size().to_string())
    (HERE/'results/validation.json').write_text(json.dumps(validation_report,indent=2)+'\n')
    print(json.dumps(validation_report,indent=2),flush=True)
    print(summary.loc[(slice(None),['CAMP1','CAMP4'],slice(None)),:].to_string())

if __name__=='__main__': main()
