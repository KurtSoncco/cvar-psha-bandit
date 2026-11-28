suppressMessages({library(lme4); library(dplyr)})
d <- read.csv("sigma_long.csv", check.names = FALSE)
d$magtype <- factor(d$magtype, levels = c("mw","ml","mwr"))
vc <- function(m){v<-as.data.frame(VarCorr(m));
  c(tau=v$sdcor[v$grp=="eid"],phi_s2s=v$sdcor[v$grp=="sta_id"],phi_ss=v$sdcor[v$grp=="Residual"],
    sigma=sqrt(v$sdcor[v$grp=="eid"]^2+v$sdcor[v$grp=="sta_id"]^2+v$sdcor[v$grp=="Residual"]^2))}
forms <- list(
  M4_sourcescaling = res ~ magtype + lnvs30 + vs30def + repi + mag + (1|eid) + (1|sta_id),
  M5_magdist       = res ~ magtype + lnvs30 + vs30def + repi + mag + mag:repi + (1|eid) + (1|sta_id))
out <- list(); fx <- list()
for (im in unique(d$im)) { dd <- d[d$im==im,]
  for (nm in names(forms)) { m <- lmer(forms[[nm]], data=dd, REML=TRUE, control=lmerControl(calc.derivs=FALSE))
    out[[length(out)+1]] <- data.frame(im=im, model=nm, t(vc(m)), n=nrow(dd))
    if (nm=="M5_magdist"){cf<-summary(m)$coefficients
      fx[[length(fx)+1]]<-data.frame(im=im,term=rownames(cf),est=cf[,1],se=cf[,2],t=cf[,3])}}}
res<-bind_rows(out); write.csv(res,"sigma_attribution_models2.csv",row.names=FALSE)
write.csv(bind_rows(fx),"sigma_attribution_fixed2.csv",row.names=FALSE)
print(res %>% mutate(across(where(is.numeric),~round(.,4))))
