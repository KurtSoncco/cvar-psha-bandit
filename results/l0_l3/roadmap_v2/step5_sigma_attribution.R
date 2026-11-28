# Sequential attribution of the measured sigma excess over ergodic BSSA14.
# Crossed random effects (event + station), lme4/REML, one nested sequence per IM.
suppressMessages({library(lme4); library(dplyr)})
d <- read.csv("sigma_long.csv", check.names = FALSE)
d$magtype <- factor(d$magtype, levels = c("mw", "ml", "mwr"))

vc <- function(m) {
  v <- as.data.frame(VarCorr(m))
  tau <- v$sdcor[v$grp == "eid"]; s2s <- v$sdcor[v$grp == "sta_id"]
  ss  <- v$sdcor[v$grp == "Residual"]
  c(tau = tau, phi_s2s = s2s, phi_ss = ss, sigma = sqrt(tau^2 + s2s^2 + ss^2))
}

forms <- list(
  M0_ergodic          = res ~ 1 + (1 | eid) + (1 | sta_id),
  M1_magtype          = res ~ magtype + (1 | eid) + (1 | sta_id),
  M2_vs30proxy        = res ~ magtype + lnvs30 + vs30def + (1 | eid) + (1 | sta_id),
  M3_path             = res ~ magtype + lnvs30 + vs30def + repi + (1 | eid) + (1 | sta_id)
)

out <- list(); fx <- list()
for (im in unique(d$im)) {
  dd <- d[d$im == im, ]
  for (nm in names(forms)) {
    m <- lmer(forms[[nm]], data = dd, REML = TRUE,
              control = lmerControl(calc.derivs = FALSE))
    v <- vc(m)
    out[[length(out) + 1]] <- data.frame(im = im, model = nm, t(v), n = nrow(dd))
    if (nm == "M3_path") {
      cf <- summary(m)$coefficients
      fx[[length(fx) + 1]] <- data.frame(im = im, term = rownames(cf),
                                         est = cf[, 1], se = cf[, 2], t = cf[, 3])
    }
  }
  cat(im, "done\n")
}
res <- bind_rows(out); write.csv(res, "sigma_attribution_models.csv", row.names = FALSE)
write.csv(bind_rows(fx), "sigma_attribution_fixed.csv", row.names = FALSE)
print(res %>% select(im, model, tau, phi_s2s, phi_ss, sigma) %>% mutate(across(where(is.numeric), ~round(.,4))))
