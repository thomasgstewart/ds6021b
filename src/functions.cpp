#include <Rcpp.h>
#include <algorithm>
#include <cmath>
using namespace Rcpp;

// ─── internal helpers ────────────────────────────────────────────────────────

// Fill RCS basis columns into an already-allocated n x (k-1) matrix.
static void build_rcs(NumericMatrix B, NumericVector x, NumericVector knots) {
  int n    = x.size();
  int k    = knots.size();
  double last  = knots[k - 1];
  double sl    = knots[k - 2];
  double denom = last - sl;
  double kd    = (last - knots[0]) * (last - knots[0]);

  for (int i = 0; i < n; i++) B(i, 0) = x[i];

  for (int j = 0; j < k - 2; j++) {
    double kn = knots[j];
    double c1 = (last - kn) / denom;
    double c2 = (sl   - kn) / denom;
    for (int i = 0; i < n; i++) {
      double t1 = x[i] - kn, t2 = x[i] - sl, t3 = x[i] - last;
      double v1 = (t1 > 0.0) ? t1 * t1 * t1 : 0.0;
      double v2 = (t2 > 0.0) ? t2 * t2 * t2 : 0.0;
      double v3 = (t3 > 0.0) ? t3 * t3 * t3 : 0.0;
      B(i, j + 1) = (v1 - c1 * v2 + c2 * v3) / kd;
    }
  }
}

// Retrieve one value from the virtual design matrix for f3/f4.
// Virtual column layout (0-indexed):
//   [0 .. p1-1]               B1 columns
//   [p1 .. p1+p2-1]           B2 columns
//   [p1+p2]                   x3
//   [p1+p2+1 .. +p1*p2]       B1[:,j1]*B2[:,j2]  (j1 slow, j2 fast)
//   [.. +p1]                  B1[:,j1]*x3
//   [.. +p2]                  B2[:,j2]*x3
static inline double design_val(const NumericMatrix& B1, const NumericMatrix& B2,
                                 const NumericVector& x3, int i, int ci,
                                 int p1, int p2,
                                 int off_B2, int off_x3, int off_B1B2,
                                 int off_B1x3, int off_B2x3) {
  if      (ci < off_B2)   return B1(i, ci);
  else if (ci < off_x3)   return B2(i, ci - off_B2);
  else if (ci == off_x3)  return x3[i];
  else if (ci < off_B1x3) { int k = ci - off_B1B2; return B1(i, k/p2) * B2(i, k%p2); }
  else if (ci < off_B2x3) return B1(i, ci - off_B1x3) * x3[i];
  else                    return B2(i, ci - off_B2x3) * x3[i];
}

// ─── exported functions ──────────────────────────────────────────────────────

// KNN (k=5): W is m×3 query matrix; X_train / y_train are precomputed.
// [[Rcpp::export]]
NumericVector f1_cpp(NumericMatrix W, NumericMatrix X, NumericVector y, int k) {
  int m = W.nrow(), n = X.nrow(), p = X.ncol();
  NumericVector result(m);
  std::vector<std::pair<double, int>> dists(n);

  for (int i = 0; i < m; i++) {
    for (int j = 0; j < n; j++) {
      double d = 0.0;
      for (int l = 0; l < p; l++) { double df = X(j,l) - W(i,l); d += df*df; }
      dists[j] = {d, j};
    }
    std::partial_sort(dists.begin(), dists.begin() + k, dists.end());
    double s = 0.0;
    for (int l = 0; l < k; l++) s += y[dists[l].second];
    result[i] = s / k;
  }
  return result;
}

// Random forest traversal over preprocessed trees.
// Each tree list: terminal, prediction, split_val, split_feat (0-idx), left_child, right_child.
// [[Rcpp::export]]
NumericVector f2_cpp(NumericMatrix W, List trees) {
  int m = W.nrow(), n_trees = trees.size();
  NumericVector result(m, 0.0);

  for (int t = 0; t < n_trees; t++) {
    List          tree = as<List>(trees[t]);
    LogicalVector term = as<LogicalVector>(tree["terminal"]);
    NumericVector pred = as<NumericVector>(tree["prediction"]);
    NumericVector sv   = as<NumericVector>(tree["split_val"]);
    IntegerVector sf   = as<IntegerVector>(tree["split_feat"]);
    IntegerVector lc   = as<IntegerVector>(tree["left_child"]);
    IntegerVector rc   = as<IntegerVector>(tree["right_child"]);

    for (int i = 0; i < m; i++) {
      int node = 0;
      while (!term[node])
        node = (W(i, sf[node]) <= sv[node]) ? lc[node] : rc[node];
      result[i] += pred[node];
    }
  }
  double inv = 1.0 / n_trees;
  for (int i = 0; i < m; i++) result[i] *= inv;
  return result;
}

// ORM full prediction: builds RCS bases, computes all interactions via col_idx,
// computes linear predictor, then E[Y] via the cumulative-logit formula.
// col_idx: 0-indexed selectors into the virtual [B1|B2|x3|B1*B2|B1*x3|B2*x3] matrix.
// [[Rcpp::export]]
NumericVector f3_full_cpp(NumericVector x1, NumericVector x2, NumericVector x3,
                          NumericVector knots1, NumericVector knots2,
                          IntegerVector col_idx, NumericVector beta,
                          NumericVector alphas, NumericVector yunique) {
  int n  = x1.size();
  int p1 = (int)knots1.size() - 1;
  int p2 = (int)knots2.size() - 1;
  NumericMatrix B1(n, p1), B2(n, p2);
  build_rcs(B1, x1, knots1);
  build_rcs(B2, x2, knots2);

  int off_B2   = p1;
  int off_x3   = p1 + p2;
  int off_B1B2 = p1 + p2 + 1;
  int off_B1x3 = off_B1B2 + p1 * p2;
  int off_B2x3 = off_B1x3 + p1;

  int nbeta = col_idx.size();
  int na    = alphas.size();
  NumericVector result(n);

  for (int i = 0; i < n; i++) {
    double lp = 0.0;
    for (int c = 0; c < nbeta; c++)
      lp += design_val(B1, B2, x3, i, col_idx[c],
                       p1, p2, off_B2, off_x3, off_B1B2, off_B1x3, off_B2x3) * beta[c];
    double ey = yunique[0];
    for (int j = 0; j < na; j++)
      ey += (yunique[j+1] - yunique[j]) / (1.0 + std::exp(-(alphas[j] + lp)));
    result[i] = ey;
  }
  return result;
}

// OLS full prediction: same design-matrix logic as f3 but with intercept + dot product.
// [[Rcpp::export]]
NumericVector f4_full_cpp(NumericVector x1, NumericVector x2, NumericVector x3,
                          NumericVector knots1, NumericVector knots2,
                          IntegerVector col_idx, NumericVector beta, double intercept) {
  int n  = x1.size();
  int p1 = (int)knots1.size() - 1;
  int p2 = (int)knots2.size() - 1;
  NumericMatrix B1(n, p1), B2(n, p2);
  build_rcs(B1, x1, knots1);
  build_rcs(B2, x2, knots2);

  int off_B2   = p1;
  int off_x3   = p1 + p2;
  int off_B1B2 = p1 + p2 + 1;
  int off_B1x3 = off_B1B2 + p1 * p2;
  int off_B2x3 = off_B1x3 + p1;

  int nbeta = col_idx.size();
  NumericVector result(n);

  for (int i = 0; i < n; i++) {
    double val = intercept;
    for (int c = 0; c < nbeta; c++)
      val += design_val(B1, B2, x3, i, col_idx[c],
                        p1, p2, off_B2, off_x3, off_B1B2, off_B1x3, off_B2x3) * beta[c];
    result[i] = val;
  }
  return result;
}

// Neural network: centers/scales W internally, then runs the forward pass.
// Weights stored as nnet's flat wts vector (W1 row-major h×(p+1), then W2 length h+1).
// [[Rcpp::export]]
NumericVector f5_full_cpp(NumericMatrix W, NumericVector center, NumericVector scale_v,
                          NumericVector wts, int n_input, int n_hidden) {
  int m       = W.nrow();
  int p       = n_input;
  int h       = n_hidden;
  int w2_base = h * (p + 1);
  NumericVector result(m);

  for (int i = 0; i < m; i++) {
    double out = wts[w2_base];          // output bias
    for (int j = 0; j < h; j++) {
      double z = wts[j * (p + 1)];     // hidden-unit bias
      for (int l = 0; l < p; l++)
        z += wts[j * (p + 1) + l + 1] * (W(i, l) - center[l]) / scale_v[l];
      out += wts[w2_base + j + 1] / (1.0 + std::exp(-z));
    }
    result[i] = out;
  }
  return result;
}
