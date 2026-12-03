args <- commandArgs(trailingOnly = TRUE)
root <- args[1]
method <- args[2]
m <- as.integer(args[3])
k <- as.integer(args[4])
design_strength <- as.numeric(args[5])
ort <- as.integer(args[6])
keeps <- as.integer(strsplit(args[7], ',', fixed = TRUE)[[1]])
scope <- args[8]
set.seed(as.integer(args[9]))
blocks <- lapply(seq_len(m), function(i) {
  X <- as.matrix(read.table(file.path(root, paste0('block', i, '.tsv')), sep = '\t', header = FALSE))
  colnames(X) <- paste0('f', seq_len(ncol(X)))
  rownames(X) <- paste0('s', seq_len(nrow(X)))
  X
})
names(blocks) <- paste0('block', seq_len(m))
write_projection <- function(i, W, b) {
  write.table(W, file.path(root, paste0('projection', i, '.tsv')), sep = '\t', row.names = FALSE, col.names = FALSE, quote = FALSE)
  write.table(matrix(b, nrow = 1), file.path(root, paste0('offset', i, '.tsv')), sep = '\t', row.names = FALSE, col.names = FALSE, quote = FALSE)
}
if (method == 'diablo') {
  if (!requireNamespace('mixOmics', quietly = TRUE)) stop('Install mixOmics from Bioconductor.')
  y <- factor(scan(file.path(root, 'target.tsv'), quiet = TRUE))
  design <- matrix(design_strength, m, m, dimnames = list(names(blocks), names(blocks)))
  diag(design) <- 0
  keepX <- setNames(lapply(keeps, function(v) rep(v, k)), names(blocks))
  fit <- mixOmics::block.splsda(blocks, y, ncomp = rep(k, m), keepX = keepX, design = design, scale = FALSE)
  scores <- function(X) predict(fit, newdata = X, dist = 'max.dist')$variates
  train_scores <- scores(blocks)
  for (i in seq_len(m)) {
    p <- ncol(blocks[[i]])
    probes <- lapply(blocks, function(X) matrix(0, p + 1L, ncol(X), dimnames = list(paste0('probe', seq_len(p + 1L)), colnames(X))))
    probes[[i]][-1, ] <- diag(p)
    Z <- as.matrix(scores(probes)[[names(blocks)[i]]])
    b <- Z[1, ]
    W <- sweep(Z[-1, , drop = FALSE], 2, b, '-')
    expected <- as.matrix(train_scores[[names(blocks)[i]]])
    actual <- sweep(blocks[[i]] %*% W, 2, b, '+')
    if (!isTRUE(all.equal(unname(expected), unname(actual), tolerance = 1e-6))) stop('DIABLO inductive projection verification failed.')
    write_projection(i, W, b)
  }
} else if (method == 'o2pls') {
  if (!requireNamespace('OmicsPLS', quietly = TRUE)) stop('Install OmicsPLS from CRAN.')
  fit <- OmicsPLS::o2m(blocks[[1]], blocks[[2]], n = k, nx = ort, ny = ort)
  joint <- list(fit$W., fit$C.)
  orth_weights <- list(fit$W_Yosc, fit$C_Xosc)
  orth_loadings <- list(fit$P_Yosc., fit$P_Xosc.)
  joint_scores <- list(fit$Tt, fit$U)
  orth_scores <- list(fit$T_Yosc, fit$U_Xosc)
  for (i in 1:2) {
    W <- joint[[i]]
    expected <- joint_scores[[i]]
    if (ort > 0) {
      O <- orth_weights[[i]]
      W <- W - O %*% crossprod(orth_loadings[[i]], W)
      if (scope == 'individual') {
        W <- O
        expected <- orth_scores[[i]]
      }
      if (scope == 'joint_and_individual') {
        W <- cbind(W, O)
        expected <- cbind(expected, orth_scores[[i]])
      }
    } else if (scope == 'individual') stop('Individual components require orthogonal_components > 0.')
    if (!isTRUE(all.equal(unname(as.matrix(expected)), unname(blocks[[i]] %*% W), tolerance = 1e-6))) stop('O2PLS inductive projection verification failed.')
    write_projection(i, W, rep(0, ncol(W)))
  }
} else stop('Unknown R fusion backend.')
