"""Prepare fully audited profile inclusion masks; never edit source partitions."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
SOURCE = BASE / 'pbmc_covid_go_graining_curves_v1'
AUDIT = BASE / 'fig6A_go_components_20260924/audit'
VARIANTS = ['baseline', 'min_covid_2', 'covid_majority', 'combined']
TYPES = ['CD8m T', 'CD4m T', 'CD4n T', 'NK', 'B']

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20), b''):
            h.update(b)
    return h.hexdigest()

def main():
    for sub in ['input', 'results', 'results/top_pairs']:
        (HERE/sub).mkdir(parents=True, exist_ok=True)
    settings = pd.read_csv(SOURCE/'input/settings.csv')
    settings = settings.loc[settings.graining.between(10,40)].copy()
    assert len(settings)==75 and settings.covid_cells.eq(19440).all()
    settings.to_csv(HERE/'input/settings.csv', index=False)
    profiles = pd.read_csv(AUDIT/'go_all_profile_sizes.csv.gz', dtype={'original_metacell':str})
    cells = pd.read_csv(SOURCE/'input/cell_metadata.csv', index_col=0)
    assert len(cells)==19440 and cells.Status.eq('COVID').all()
    hashes = {str(p):sha(p) for p in [AUDIT/'go_all_profile_sizes.csv.gz',
        SOURCE/'input/cell_metadata.csv', SOURCE/'input/settings.csv',
        BASE/'fig6_sensitivity_20260921/annotations/goa_human_all_gene_to_go.json']}
    for group in pd.read_csv(SOURCE/'input/groups.csv').itertuples(index=False):
        for name in ['gene_universe.csv','Full_cells_correlations.f64','Full_cells_top1000_frequency.csv']:
            p=SOURCE/'results'/group.group_id/name
            hashes[str(p)]=sha(p)
    records, totals = [], []
    for s in settings.itertuples(index=False):
        path = SOURCE/'input'/f'metadata_{s.setting}.csv'
        meta = pd.read_csv(path, dtype={'original_metacell':str})
        other = profiles.loc[profiles.setting.eq(s.setting)].drop(columns=['method','cell_type','type_purity'])
        meta = meta.merge(other, on='original_metacell', how='left', validate='one_to_one').sort_values('code')
        assert meta.source_size.notna().all() and np.array_equal(meta.n_cells,meta.retained_covid_size)
        assert len(meta)==s.covid_metacells and meta.n_cells.sum()==19440
        assert (meta.source_size>=meta.source_covid_size).all()
        assert (meta.source_covid_size>=meta.n_cells).all()
        meta['native_covid_fraction'] = meta.source_covid_size/meta.source_size
        meta['baseline'] = True
        meta['min_covid_2'] = meta.n_cells.ge(2)
        meta['covid_majority'] = (2*meta.source_covid_size)>meta.source_size
        meta['combined'] = meta.min_covid_2 & meta.covid_majority
        meta['method'] = s.method
        meta['original_graining'] = s.graining
        meta.to_csv(HERE/'input'/f'mask_{s.setting}.csv', index=False)
        records.append(meta)
        hashes[str(path)] = sha(path)
        rds = SOURCE/'results/profiles'/f'{s.setting}.rds'
        hashes[str(rds)] = sha(rds)
        for variant in VARIANTS:
            for scope in ['all_profiles','five_types_pooled']+TYPES:
                orig = meta if scope=='all_profiles' else (meta[meta.cell_type.isin(TYPES)] if scope=='five_types_pooled' else meta[meta.cell_type.eq(scope)])
                kept = orig[orig[variant]]
                totals.append(dict(variant=variant, setting=s.setting, method=s.method, scope=scope,
                    original_graining=s.graining, original_profiles=len(orig), kept_profiles=len(kept),
                    removed_profiles=len(orig)-len(kept), original_member_cells=int(orig.n_cells.sum()),
                    kept_member_cells=int(kept.n_cells.sum()), removed_member_cells=int(orig.n_cells.sum()-kept.n_cells.sum()),
                    fraction_profiles_removed=1-len(kept)/len(orig) if len(orig) else np.nan,
                    fraction_member_cells_removed=1-kept.n_cells.sum()/orig.n_cells.sum() if len(orig) else np.nan,
                    post_filter_mean_size=kept.n_cells.mean(),
                    kept_singletons=int(kept.n_cells.eq(1).sum()),
                    effective_profiles=float(kept.n_cells.sum()**2/(kept.n_cells.astype(float)**2).sum()) if len(kept) else 0))
    pd.concat(records, ignore_index=True).to_csv(HERE/'results/profile_inclusion.csv.gz', index=False)
    pd.DataFrame(totals).to_csv(HERE/'results/profile_coverage.csv', index=False)
    oldaudit = json.loads((AUDIT/'cohort_audit.json').read_text())
    # Source partition hashes were recorded in the original direct-membership audit.
    def find_hashes(obj):
        found={}
        if isinstance(obj,dict):
            for k,v in obj.items():
                if isinstance(v,str) and len(v)==64 and Path(k).is_file(): found[k]=v
                elif isinstance(v,(dict,list)): found.update(find_hashes(v))
        elif isinstance(obj,list):
            for v in obj: found.update(find_hashes(v))
        return found
    prior_hashes=find_hashes(oldaudit)
    assert len(prior_hashes)>=9
    for path,h in prior_hashes.items():
        assert sha(path)==h, ('Original input changed',path)
        hashes[path]=h
    (HERE/'input/manifest.json').write_text(json.dumps(dict(
        variants=VARIANTS,types=TYPES,settings=len(settings),cohort_cells=len(cells),
        source=str(SOURCE),source_hashes=hashes,source_partition_hashes_verified=len(prior_hashes),
        original_graining_kept_for_paired_comparison=True),indent=2)+'\n')
    print('Prepared',len(settings),'settings;',len(hashes),'source hashes;',len(totals),'coverage rows',flush=True)

if __name__=='__main__': main()
