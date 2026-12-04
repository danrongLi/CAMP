#!/usr/bin/env Rscript
args <- commandArgs(trailingOnly=TRUE)
here <- normalizePath(args[1]); inp <- file.path(here,'input'); out <- file.path(here,'results')
suppressPackageStartupMessages(library(SuperCell))
suppressPackageStartupMessages(library(Matrix))
read_raw <- function(path,what,n,size) { f<-file(path,'rb'); on.exit(close(f)); readBin(f,what,n,size=size,endian='little') }
spec<-jsonlite::fromJSON(file.path(inp,'matrix.json'))
genes<-read.csv(file.path(inp,'genes.csv'))$gene
cells<-read.csv(file.path(inp,'cell_metadata.csv'),row.names=1)
mem<-read.csv(file.path(inp,'membership_codes.csv'),row.names=1,check.names=FALSE)
settings<-read.csv(file.path(inp,'settings.csv'),check.names=FALSE)
groups<-read.csv(file.path(inp,'groups.csv'))
coverage<-read.csv(file.path(out,'coverage.csv'))
coverage$eligible<-tolower(as.character(coverage$eligible))=='true'
detect<-read.csv(file.path(inp,'gene_detection.csv'))
stopifnot(identical(rownames(cells),rownames(mem)),nrow(cells)==spec$n_cells)
GE<-new('dgCMatrix',i=read_raw(file.path(inp,'expression_indices.i32'),integer(),spec$nnz,4),
        p=read_raw(file.path(inp,'expression_indptr.i32'),integer(),spec$n_cells+1,4),
        x=read_raw(file.path(inp,'expression_data.f32'),numeric(),spec$nnz,4),
        Dim=as.integer(c(spec$n_genes,spec$n_cells)),Dimnames=list(genes,rownames(cells)))
validObject(GE)
writeLines(capture.output(sessionInfo()),file.path(out,'R_session_info.txt'))
writeLines(unlist(lapply(c('supercell_GE','supercell_GeneGenePlot','supercell_GeneGenePlot_single'),
    function(n)c(paste('#',n),capture.output(print(get(n,asNamespace('SuperCell'))))))),file.path(out,'SuperCell_functions.txt'))
profiles<-list(); metadata<-list(); aggregation_checks<-list()
dir.create(file.path(out,'profiles'),showWarnings=FALSE)
for (key in settings$setting) {
    meta<-read.csv(file.path(inp,paste0('metadata_',key,'.csv')))
    agg<-SuperCell::supercell_GE(GE,groups=mem[[key]],mode='average')
    stopifnot(ncol(agg)==nrow(meta),identical(as.integer(table(mem[[key]])),as.integer(meta$n_cells)))
    colnames(agg)<-as.character(meta$code)
    inds<-unique(c(1,ncol(agg),which.max(meta$n_cells)))
    gi<-unique(round(seq(1,nrow(agg),length.out=min(19,nrow(agg)))))
    err<-max(sapply(inds,function(j)max(abs(agg[gi,j]-Matrix::rowMeans(GE[gi,mem[[key]]==j,drop=FALSE])))))
    stopifnot(err<1e-7)
    aggregation_checks[[key]]<-data.frame(setting=key,max_absolute_error=err)
    profiles[[key]]<-agg; metadata[[key]]<-meta
    saveRDS(list(expression=agg,metadata=meta),file.path(out,'profiles',paste0(key,'.rds')),compress=FALSE)
    message('AGGREGATED ',key,' profiles=',ncol(agg))
}
write.csv(do.call(rbind,aggregation_checks),file.path(out,'aggregation_checks.csv'),row.names=FALSE)
diagnostics<-list(); cor_checks<-list(); checked_methods<-character()
write_pairs<-function(x,w,folder,key,typ) {
    corr<-stats::cov.wt(x,wt=w,cor=TRUE,method='ML')$cor
    stopifnot(all(is.finite(corr)))
    coords<-which(lower.tri(corr),arr.ind=TRUE)
    r<-pmax(-1,pmin(1,corr[lower.tri(corr)]))
    # Independently verify a weighted correlation by expanding integer weights.
    expanded<-cor(x[rep(seq_len(nrow(x)),w),1],x[rep(seq_len(nrow(x)),w),2])
    stopifnot(abs(expanded-corr[1,2])<1e-10)
    cor_checks[[paste(typ,key)]]<<-data.frame(cell_type=typ,setting=key,expanded_error=abs(expanded-corr[1,2]))
    f<-file(file.path(folder,paste0(key,'_correlations.f64')),'wb')
    writeBin(as.numeric(r),f,size=8,endian='little'); close(f)
    for (rule in c('frequency','effective')) {
        n<-if(rule=='frequency')sum(w) else sum(w)^2/sum(w^2)
        p<-2*pt(-abs(r)*sqrt((n-2)/pmax(1e-30,1-r^2)),df=n-2)
        q<-p.adjust(p,method='BH')
        ix<-which(r>0 & q<.05)
        ix<-head(ix[order(-r[ix],ix)],1000)
        tab<-data.frame(gene1=colnames(x)[coords[ix,2]],gene2=colnames(x)[coords[ix,1]],
                        pearson=r[ix],p=p[ix],q=q[ix],edge_index=ix)
        write.csv(tab,file.path(folder,paste0(key,'_top1000_',rule,'.csv')),row.names=FALSE)
        diagnostics[[paste(typ,key,rule)]]<<-data.frame(cell_type=typ,setting=key,significance_count=rule,
             n_genes=ncol(x),n_pairs=length(r),n_profiles=nrow(x),member_cells=sum(w),
             effective_profiles=sum(w)^2/sum(w^2),n_significant_positive=sum(r>0 & q<.05),n_top=length(ix))
    }
    invisible(corr[1,2])
}
for (a in seq_len(nrow(groups))) {
    typ<-groups$cell_type[a]; gid<-groups$group_id[a]; folder<-file.path(out,gid)
    dir.create(folder,showWarnings=FALSE)
    candidates<-detect$gene[detect$cell_type==typ & detect$detection>.5]
    ref<-t(as.matrix(GE[candidates,cells$fine_type==typ,drop=FALSE]))
    good<-apply(ref,2,var)>1e-12
    keys<-coverage$setting[coverage$cell_type==typ & coverage$eligible]
    for (key in keys) {
        x<-t(as.matrix(profiles[[key]][candidates,metadata[[key]]$cell_type==typ,drop=FALSE]))
        good<-good & apply(x,2,var)>1e-12
    }
    selected<-candidates[good]
    write.csv(data.frame(gene=candidates,common_valid=good),file.path(folder,'gene_universe.csv'),row.names=FALSE)
    message('CORRELATIONS ',typ,' fixed genes=',length(selected),' settings=',length(keys))
    stopifnot(length(selected)>2)
    ref<-ref[,good,drop=FALSE]
    write_pairs(ref,rep(1,nrow(ref)),folder,'Full_cells',typ)
    saveRDS(ref,file.path(folder,'full_expression.rds'),compress=FALSE)
    for (key in keys) {
        meta<-metadata[[key]]; jj<-which(meta$cell_type==typ)
        x<-t(as.matrix(profiles[[key]][selected,jj,drop=FALSE])); w<-meta$n_cells[jj]
        cr<-write_pairs(x,w,folder,key,typ)
        method<-settings$method[match(key,settings$setting)]
        if (!(method %in% checked_methods)) {
            actual<-SuperCell::supercell_GeneGenePlot(t(x),colnames(x)[1],colnames(x)[2],supercell_size=w,clusters=1,combine=FALSE)
            stopifnot(abs(unlist(actual$w.cor)[1]-cr)<1e-10)
            checked_methods<-c(checked_methods,method)
        }
        message('  ',key,' complete')
    }
    write.csv(do.call(rbind,diagnostics),file.path(out,'pair_diagnostics.csv'),row.names=FALSE)
    write.csv(do.call(rbind,cor_checks),file.path(out,'weighted_correlation_checks.csv'),row.names=FALSE)
}
writeLines(checked_methods,file.path(out,'verified_SuperCell_correlation_methods.txt'))
writeLines('All aggregations and eligible weighted correlations computed and independently checked.',file.path(out,'correlations_complete.txt'))
