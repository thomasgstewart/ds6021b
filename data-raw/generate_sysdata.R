library(FNN)
library(ranger)
library(rms)
library(nnet)
library(caret)

set.seed(42)
n  <- 500
x1 <- rnorm(n, 0, 1)
x2 <- rnorm(n, 0, 1)
x3 <- rbinom(n, 1, prob = 0.4)
sigmoid <- function(z) 1 / (1 + exp(-z))
mu <- sqrt(5) * sigmoid(x1 + x3) + sqrt(5) * sigmoid(x2) * x3
y  <- rnorm(n, mu, 1)

dat <- data.frame(x1, x2, x3, y)

rf_grid <- expand.grid(mtry = 1:3, min.node.size = c(1, 5, 10))
rf_oob  <- apply(rf_grid, 1, function(p) {
  fit <- ranger(y ~ x1 + x2 + x3, data = dat,
                mtry          = p["mtry"],
                min.node.size = p["min.node.size"],
                num.trees     = 500,
                seed          = 42)
  sqrt(fit$prediction.error)
})

best_rf <- rf_grid[which.min(rf_oob), ]
m2_fit  <- ranger(y ~ x1 + x2 + x3, data = dat,
                  mtry          = best_rf$mtry,
                  min.node.size = best_rf$min.node.size,
                  num.trees     = 500,
                  seed          = 42)
out2 <- list(
  trees    = lapply(seq_len(m2_fit$num.trees), function(i) lapply(ranger::treeInfo(m2_fit, i), identity)),
  features = m2_fit$forest$independent.variable.names
)


dd <- datadist(dat)
options(datadist = "dd")
orm_aic <- setNames(
  sapply(3:7, function(k) {
    fit <- orm(y ~ rcs(x1, k) + rcs(x2, k) + x3 + rcs(x1,k)*rcs(x2,k) +
                 rcs(x1, k):x3 + rcs(x2, k):x3,
               data = dat, x = TRUE, y = TRUE)
    AIC(fit)
  }),
  3:7
)
best_orm_k <- as.integer(names(which.min(orm_aic)))
m3_fit     <- orm(y ~ rcs(x1, best_orm_k) + rcs(x2, best_orm_k) + x3 + rcs(x1,best_orm_k)*rcs(x2,best_orm_k) +
                 rcs(x1, best_orm_k):x3 + rcs(x2, best_orm_k):x3,
                  data = dat, x = TRUE, y = TRUE)
n_alpha  <- length(m3_fit$yunique) - 1L
rcs_nms  <- function(v, k) c(v, if (k > 2L) paste0(v, strrep("'", seq_len(k - 2L))))
k1       <- length(m3_fit$Design$parms$x1)
k2       <- length(m3_fit$Design$parms$x2)
out3  <- list(
  alphas   = m3_fit$coefficients[seq_len(n_alpha)],
  beta     = m3_fit$coefficients[-seq_len(n_alpha)],
  yunique  = m3_fit$yunique,
  knots    = list(x1 = m3_fit$Design$parms$x1,
                  x2 = m3_fit$Design$parms$x2),
  names_x1 = rcs_nms("x1", k1),
  names_x2 = rcs_nms("x2", k2),
  xnames   = colnames(m3_fit$x)
)


ols_aic <- setNames(
  sapply(3:7, function(k) {
    fit <- ols(y ~ rcs(x1, k) + rcs(x2, k) + x3 + rcs(x1,k)*rcs(x2,k) +
                 rcs(x1, k):x3 + rcs(x2, k):x3,
               data = dat)
    AIC(fit)
  }),
  3:7
)
best_ols_k <- as.integer(names(which.min(ols_aic)))
m4_fit  <- ols(y ~ rcs(x1, best_ols_k) + rcs(x2, best_ols_k) + x3 + rcs(x1,best_ols_k)*rcs(x2,best_ols_k) +
                 rcs(x1, best_ols_k):x3 + rcs(x2, best_ols_k):x3,
               data = dat)
out4 <- list(
  intercept = m4_fit$coefficients[1],
  beta      = m4_fit$coefficients[-1],
  knots     = list(x1 = m4_fit$Design$parms$x1,
                   x2 = m4_fit$Design$parms$x2),
  names_x1  = rcs_nms("x1", length(m4_fit$Design$parms$x1)),
  names_x2  = rcs_nms("x2", length(m4_fit$Design$parms$x2)),
  xnames    = names(m4_fit$coefficients)[-1]
)

X_sc       <- scale(dat[, c("x1", "x2", "x3")])
dat_scaled <- data.frame(X_sc, y = y)

set.seed(42)
m5_fit <- train(
  y ~ .,
  data      = dat_scaled,
  method    = "nnet",
  tuneGrid  = expand.grid(size = c(4, 8, 16), decay = c(0.001, 0.01, 0.1)),
  trControl = trainControl(method = "cv", number = 5),
  linout    = TRUE,
  trace     = FALSE,
  maxit     = 500
)

out5 <- list(
  wts      = m5_fit$finalModel$wts,
  n_input  = m5_fit$finalModel$n[1],
  n_hidden = m5_fit$finalModel$n[2],
  center   = attr(X_sc, "scaled:center"),
  scale    = attr(X_sc, "scaled:scale")
)

save(out2, out3, out4, out5,
     file = file.path("..", "R", "sysdata.rda"),
     compress = "xz")

message("sysdata.rda written successfully.")
