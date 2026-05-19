f1 <- function(W) f1_cpp(as.matrix(W), f1_X, f1_y, 5L)

f2 <- function(W) f2_cpp(as.matrix(W[, out2$features, drop = FALSE]), f2_trees)

f3 <- function(W) f3_full_cpp(W$x1, W$x2, W$x3,
                               out3$knots$x1, out3$knots$x2,
                               out3_col_idx, out3$beta, out3$alphas, out3$yunique)

f4 <- function(W) f4_full_cpp(W$x1, W$x2, W$x3,
                               out4$knots$x1, out4$knots$x2,
                               out4_col_idx, out4$beta, as.double(out4$intercept))

f5 <- function(W) f5_full_cpp(as.matrix(W[, names(out5$center), drop = FALSE]),
                               out5$center, out5$scale, out5$wts,
                               out5$n_input, out5$n_hidden)
