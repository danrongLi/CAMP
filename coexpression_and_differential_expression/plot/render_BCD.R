suppressPackageStartupMessages({library(jsonlite); library(ggplot2)})
args <- commandArgs(trailingOnly=TRUE)
root <- normalizePath(args[1])
base <- dirname(root)
for (d in c('output/pdf','output/png','results','tmp/pdfs'))
  dir.create(file.path(root,d),recursive=TRUE,showWarnings=FALSE)
de <- file.path(base,'de_two_tasks_fixed_partitions_v2/celltype_covid_members_only_v1/results')
sources <- c(file.path(base,'fig6_literature_pairs_20260922/results/correlations.json'),
  file.path(de,'covid_kendall_scores.csv'),file.path(de,'manifest.json'),
  file.path(de,'display_data.json'),
  file.path(base,'fig6_overall_rank_error_20260922/results/celltype_boxplot_statistics.json'))
before <- tools::md5sum(sources)
methods <- c('CAMP1','CAMP2','CAMP3','CAMP4','SEACells','SuperCell','MetaCell','MetaCell2','MetaQ')
colors <- c(CAMP1='#1f77b4',CAMP2='#ff7f0e',CAMP3='#2ca02c',CAMP4='#bcbd22',SEACells='#d62728',SuperCell='#9467bd',MetaCell='#8c564b',MetaCell2='#e377c2',MetaQ='#7f7f7f')

save_plot <- function(p,stem,width,height) {
  raw <- file.path(root,'tmp/pdfs',paste0(stem,'_unembedded.pdf'))
  grDevices::pdf(raw,width=width,height=height,family='Helvetica',useDingbats=FALSE)
  print(p); invisible(dev.off())
  grDevices::embedFonts(raw,outfile=file.path(root,'output/pdf',paste0(stem,'.pdf')))
  ggsave(file.path(root,'output/png',paste0(stem,'.png')),p,
    width=width,height=height,dpi=300,bg='white',limitsize=FALSE)
}

# B: unchanged four literature pairs and 40 size-weighted coefficients.
all_results <- fromJSON(sources[1])
b <- all_results[all_results$study=='Qi',]
partners <- c('XBP1','IGHJ6','IGHG1','IGHG4')
all_methods <- c('Full_cells',methods)
stopifnot(nrow(b)==40,all(b$cell_type=='PB'),all(b$gene1=='ATP13A3'))
b <- b[order(match(b$gene2,partners),match(b$method,all_methods)),]
b$method_label <- factor(ifelse(b$method=='Full_cells','Full COVID cells',b$method),
  levels=c('Full COVID cells',methods))
b$pair_label <- factor(paste(b$gene1,b$gene2,sep=' - '),
  levels=rev(paste('ATP13A3',partners,sep=' - ')))
b$number <- sprintf('%.3f',b$weighted_pearson)
p_b <- ggplot(b,aes(method_label,pair_label,fill=weighted_pearson)) +
  geom_tile(color='white',linewidth=.25) +
  geom_text(aes(label=number,color=abs(weighted_pearson)>.65),size=8/(72.27/25.4)) +
  scale_color_manual(values=c('FALSE'='black','TRUE'='white'),guide='none') +
  scale_fill_gradient2(low='#2166ac',mid='white',high='#b2182b',midpoint=0,
    limits=c(-1,1),breaks=c(-1,-.5,0,.5,1),name=NULL) +
  scale_x_discrete(expand=expansion(add=0)) +
  scale_y_discrete(expand=expansion(add=0)) +
  labs(x=NULL,y=NULL,title=NULL) +
  theme_minimal(base_size=8,base_family='Helvetica') +
  theme(panel.grid=element_blank(),
    axis.text.x=element_text(angle=45,hjust=1,vjust=1,size=8,color='black'),
    axis.text.y=element_text(size=8,face='italic',color='black',margin=margin(r=4)),
    legend.position='bottom',legend.text=element_text(size=8,color='black'),
    legend.box.spacing=unit(0,'pt'),legend.margin=margin(0,0,0,0),
    legend.box.margin=margin(-4,0,0,0),plot.margin=margin(3,4,3,4)) +
  guides(fill=guide_colorbar(barwidth=unit(1.6,'in'),barheight=unit(.065,'in')))
save_plot(p_b,'covid_qi_four_pairs_iga_igg_pb_all_methods_weighted_summary',6.5,1.8)
built_b <- ggplot_build(p_b)
stopifnot(nrow(built_b$data[[1]])==40,
  identical(as.character(built_b$data[[2]]$label),b$number))

# C: same 18 cell types, values, quartiles and deterministic horizontal offsets.
types_c <- fromJSON(sources[3])$common_types
c <- read.csv(sources[2],stringsAsFactors=FALSE)
c <- c[c$metric=='kendall_tau' & c$cell_type %in% types_c & c$method %in% methods,]
stopifnot(length(types_c)==18,nrow(c)==162,all(is.finite(c$value)))
c$method <- factor(c$method,levels=methods)
c$x_plot <- as.integer(c$method)+seq(-.15,.15,length.out=18)[match(c$cell_type,types_c)]

# D: recompute only the saved-rank summary, never rerun the DE experiment.
panel <- fromJSON(sources[4])$all
ref <- as.matrix(panel$lfc_rank[['Full cells']])
types_d <- panel$cell_types
stopifnot(nrow(ref)==18,ncol(ref)==77)
d <- do.call(rbind,lapply(methods,function(m) data.frame(method=m,cell_type=types_d,
  value=rowMeans(abs(as.matrix(panel$lfc_rank[[m]])-ref)),stringsAsFactors=FALSE)))
d$method <- factor(d$method,levels=methods)
prior <- fromJSON(sources[5])$per_celltype
stopifnot(max(abs(d$value-prior$mae[match(paste(d$method,d$cell_type),
  paste(prior$method,prior$cell_type))]))<1e-12)
set.seed(20260922)
d$x_plot <- as.integer(d$method)+runif(18,-.16,.16)[match(d$cell_type,types_d)]

make_box <- function(z,title,is_error=FALSE) {
  p <- ggplot(z,aes(method,value,fill=method)) +
    stat_boxplot(geom='errorbar',width=.32,coef=1.5,linewidth=.21,color='#252525') +
    geom_boxplot(width=.66,coef=1.5,outlier.shape=NA,linewidth=.21,color='#333333',alpha=.77) +
    geom_point(aes(x=x_plot),shape=21,fill='#424242',color='#202020',alpha=.55,size=.86,stroke=.14) +
    scale_fill_manual(values=colors,guide='none') +
    scale_x_discrete(expand=expansion(add=.58)) +
    labs(x=NULL,y=NULL,title=title) +
    theme_classic(base_size=8,base_family='Helvetica') +
    theme(panel.grid=element_blank(),
      axis.text.x=element_text(size=8,angle=35,hjust=1,vjust=1,color='black'),
      axis.text.y=element_text(size=8,color='black'),
      plot.title=element_text(size=8.5,hjust=.5,margin=margin(b=4)),
      axis.line=element_line(linewidth=.16,color='black'),
      axis.ticks=element_line(linewidth=.16,color='black'),axis.ticks.length=unit(1.5,'pt'),
      plot.margin=margin(3,4,3,3),legend.position='none')
  if(is_error) p <- p + scale_y_continuous(limits=c(0,21.5),breaks=seq(0,20,5),expand=expansion(mult=c(0,0)))
  else p <- p + scale_y_continuous(breaks=seq(-.2,.8,.2),expand=expansion(mult=c(.05,.05)))
  built <- ggplot_build(p)
  stopifnot(nrow(built$data[[3]])==162,max(abs(built$data[[3]]$y-z$value))<1e-12)
  stats <- do.call(rbind,lapply(methods,function(m) {
    v <- z$value[z$method==m]; q <- quantile(v,c(.25,.5,.75),type=7,names=FALSE)
    i <- q[3]-q[1]
    data.frame(method=m,q1=q[1],median=q[2],q3=q[3],
      whisker_low=min(v[v>=q[1]-1.5*i]),whisker_high=max(v[v<=q[3]+1.5*i]))
  }))
  for(field in c('lower','middle','upper','ymin','ymax')) {
    v <- switch(field,lower=stats$q1,middle=stats$median,upper=stats$q3,
      ymin=stats$whisker_low,ymax=stats$whisker_high)
    stopifnot(max(abs(built$data[[2]][[field]]-v))<1e-12)
  }
  list(plot=p,stats=stats,points=z[,c('method','cell_type','value','x_plot')])
}
cp <- make_box(c,"Kendall's tau")
dp <- make_box(d,'Mean absolute rank error',TRUE)
save_plot(cp$plot,'covid_celltype_kendall_boxplot',3.12,1.9)
save_plot(dp$plot,'fig6D_celltype_mean_absolute_rank_error_boxplot',3.12,1.9)
stopifnot(identical(before,tools::md5sum(sources)))
write_json(list(source_md5=as.list(before),sources_unchanged=TRUE,
  font='Helvetica',labels_ticks_values_pt=8,titles_pt=8.5,
  B=list(entries=40,coefficients=b[,c('method','gene1','gene2','weighted_pearson')],
    color_limits=c(-1,1),title=NULL,width_inches=6.5,height_inches=1.8),
  C=list(points=cp$points,statistics=cp$stats,width_inches=3.12,height_inches=1.9),
  D=list(points=dp$points,statistics=dp$stats,width_inches=3.12,height_inches=1.9),
  note='Style-only rendering; no expression, membership, score, method-order, palette, or filter changes.'),
  file.path(root,'results/BCD_validation.json'),pretty=TRUE,auto_unbox=TRUE,digits=16)
message('Rendered B, C, D; all coefficients and 324 boxplot values verified unchanged.')
