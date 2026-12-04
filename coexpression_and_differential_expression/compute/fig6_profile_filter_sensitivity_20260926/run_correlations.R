#!/usr/bin/env Rscript
# Same correlation/test implementation as the original; only observations filtered.
args<-commandArgs(trailingOnly=TRUE)
here<-normalizePath(args[1]); source<-file.path(dirname(here),'pbmc_covid_go_graining_curves_v1')
suppressPackageStartupMessages(library(Matrix))
settings<-read.csv(file.path(here,'input/settings.csv'),check.names=FALSE)
groups<-read.csv(file.path(source,'input/groups.csv'))
cells<-read.csv(file.path(source,'input/cell_metadata.csv'),row.names=1)
coverage<-read.csv(file.path(source,'results/coverage.csv'))
variants<-c('baseline','min_covid_2','covid_majority','combined')
genes<-lapply(groups$group_id,function(id){g<-read.csv(file.path(source,'results',id,'gene_universe.csv'));g$gene[tolower(g$common_valid)=='true']})
records<-list(); checks<-list(); nrec<-0
for (key in settings$setting) {
    stored<-readRDS(file.path(source,'results/profiles',paste0(key,'.rds')))
    meta<-stored$metadata
    mask<-read.csv(file.path(here,'input',paste0('mask_',key,'.csv')),colClasses=c(original_metacell='character'))
    stopifnot(identical(as.character(meta$original_metacell),mask$original_metacell),identical(meta$n_cells,mask$n_cells),identical(meta$cell_type,mask$cell_type))
    for (variant in variants) {
        keep<-tolower(as.character(mask[[variant]]))=='true'
        folder<-file.path(here,'results/top_pairs',variant);dir.create(folder,showWarnings=FALSE)
        for (j in seq_len(nrow(groups))) {
            typ<-groups$cell_type[j];gid<-groups$group_id[j];gs<-genes[[j]]
            ii<-which(keep & meta$cell_type==typ); w<-meta$n_cells[ii]
            n<-sum(w); eff<-if(length(w))n^2/sum(w^2) else 0
            refn<-sum(cells$fine_type==typ)
            reason<-if(refn<200)'reference_cells_below_200' else if(length(ii)<20)'profiles_below_20' else if(eff<10)'effective_profiles_below_10' else 'ok'
            row<-data.frame(variant=variant,setting=key,method=settings$method[match(key,settings$setting)],
                cell_type=typ,group_id=gid,original_graining=settings$graining[match(key,settings$setting)],
                n_profiles=length(ii),member_cells=n,effective_profiles=eff,reference_cells=refn,n_genes=length(gs),
                n_candidate_pairs=length(gs)*(length(gs)-1)/2,n_significant_positive=NA_integer_,n_top=0L,
                min_variance=NA_real_,coverage_eligible=reason=='ok',reason=reason)
            if(reason=='ok') {
                x<-t(as.matrix(stored$expression[gs,ii,drop=FALSE]))
                row$min_variance<-min(apply(x,2,var))
                if(row$min_variance<=1e-12) {row$reason<-'constant_gene_after_filter'} else {
                    corr<-stats::cov.wt(x,wt=w,cor=TRUE,method='ML')$cor
                    stopifnot(all(is.finite(corr)))
                    r<-pmax(-1,pmin(1,corr[lower.tri(corr)]))
                    p<-2*pt(-abs(r)*sqrt((n-2)/pmax(1e-30,1-r^2)),df=n-2)
                    q<-p.adjust(p,method='BH')
                    eligible<-which(r>0 & q<.05)
                    ix<-head(eligible[order(-r[eligible],eligible)],1000)
                    row$n_significant_positive<-length(eligible);row$n_top<-length(ix)
                    if(length(ix)<1000)row$reason<-'incomplete_top1000'
                    coords<-which(lower.tri(corr),arr.ind=TRUE)
                    tab<-data.frame(edge_index=ix,gene1=gs[coords[ix,2]],gene2=gs[coords[ix,1]],pearson=r[ix],p=p[ix],q=q[ix])
                    write.csv(tab,file.path(folder,paste0(gid,'_',key,'.csv')),row.names=FALSE)
                    f<-file(file.path(folder,paste0(gid,'_',key,'_correlations.f64')),'wb')
                    writeBin(as.numeric(r),f,size=8,endian='little');close(f)
                    expanded<-cor(x[rep(seq_len(nrow(x)),w),1],x[rep(seq_len(nrow(x)),w),2])
                    err<-abs(expanded-corr[1,2]);stopifnot(err<1e-10)
                    baseline_err<-NA_real_;baseline_top_difference<-NA_integer_
                    if(variant=='baseline') {
                        f<-file(file.path(source,'results',gid,paste0(key,'_correlations.f64')),'rb')
                        old<-readBin(f,numeric(),length(r),size=8,endian='little');close(f)
                        baseline_err<-max(abs(old-r));stopifnot(baseline_err<1e-12)
                        oldtop<-read.csv(file.path(source,'results',gid,paste0(key,'_top1000_frequency.csv')))
                        baseline_top_difference<-length(setdiff(ix,oldtop$edge_index))+length(setdiff(oldtop$edge_index,ix))
                        stopifnot(baseline_top_difference==0)
                    }
                    checks[[length(checks)+1]]<-data.frame(variant=variant,setting=key,cell_type=typ,expanded_correlation_error=err,
                        baseline_correlation_error=baseline_err,baseline_top_difference=baseline_top_difference)
                }
            }
            nrec<-nrec+1;records[[nrec]]<-row
        }
    }
    write.csv(do.call(rbind,records),file.path(here,'results/correlation_diagnostics.csv'),row.names=FALSE)
    write.csv(do.call(rbind,checks),file.path(here,'results/correlation_validation.csv'),row.names=FALSE)
    message('COMPLETED ',key,' ',match(key,settings$setting),'/',nrow(settings))
}
writeLines(capture.output(sessionInfo()),file.path(here,'results/R_session_info.txt'))
writeLines('Complete',file.path(here,'results/correlations_complete.txt'))
