# Reference values of the published package nlcReco (GPL-3, commit db61013c2c6edbd9ea0e77572853513918d66fd4).
# Rscript nlcreco.R OUTPUT_DIRECTORY    needs nlcReco, FoReco and nloptr
# csnlc() of that commit stops with FoReco 1.3.1, which no longer has new_foreco_info(); its solver, nlc(), is called here.
suppressMessages(library(nlcReco))
out <- commandArgs(TRUE)[1]
set.seed(1701)
n <- 60
p <- runif(n, 55, 72); e <- p * (1 - runif(n, 6, 22) / 100)
base <- cbind(u = 100 * (1 - e / p) + rnorm(n, 0, 1.5), e = e + rnorm(n), p = p + rnorm(n))
res <- matrix(rnorm(240), 80) %*% chol(matrix(c(1.2, -.7, .1, -.7, .9, .5, .1, .5, .8), 3))
g <- function(x) x[1] - 100 * (1 - x[2] / x[3])
dg <- function(x) c(1, 100 / x[3], -100 * x[2] / x[3]^2)
opts <- list(algorithm = "NLOPT_LD_SLSQP", xtol_rel = 1e-12, xtol_abs = 1e-12, maxeval = 1000)
rows <- do.call(rbind, lapply(c("ols", "wls", "shr"), function(k)
  data.frame(w = k, base, unclass(nlcReco:::nlc(base = base, g_fun = g, g_grad = dg, nn = FALSE, opts = opts,
                                                cov_mat = as.matrix(FoReco::cscov(comb = k, n = 3, res = res))))[, 1:3])))
names(rows) <- c("w", "base_u", "base_e", "base_p", "u", "e", "p")
write.csv(format(rows, digits = 12), file.path(out, "nlcreco.csv"), row.names = FALSE, quote = FALSE)
write.csv(format(as.data.frame(res), digits = 12), file.path(out, "nlcreco_errors.csv"), row.names = FALSE, quote = FALSE)
