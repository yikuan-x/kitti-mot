#include "mot/hungarian.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace mot {
namespace {

// Solves n x m (n <= m): every row gets a distinct column. 1-based potentials implementation.
std::vector<int> solveWide(const std::vector<double>& a, int n, int m) {
  const double INF = std::numeric_limits<double>::infinity();
  std::vector<double> u(n + 1, 0.0), v(m + 1, 0.0);
  std::vector<int> p(m + 1, 0), way(m + 1, 0);
  for (int i = 1; i <= n; ++i) {
    p[0] = i;
    int j0 = 0;
    std::vector<double> minv(m + 1, INF);
    std::vector<char> used(m + 1, 0);
    do {
      used[j0] = 1;
      const int i0 = p[j0];
      double delta = INF;
      int j1 = 0;
      for (int j = 1; j <= m; ++j) {
        if (used[j]) continue;
        const double cur = a[static_cast<size_t>(i0 - 1) * m + (j - 1)] - u[i0] - v[j];
        if (cur < minv[j]) { minv[j] = cur; way[j] = j0; }
        if (minv[j] < delta) { delta = minv[j]; j1 = j; }
      }
      for (int j = 0; j <= m; ++j) {
        if (used[j]) { u[p[j]] += delta; v[j] -= delta; }
        else minv[j] -= delta;
      }
      j0 = j1;
    } while (p[j0] != 0);
    do {
      const int j1 = way[j0];
      p[j0] = p[j1];
      j0 = j1;
    } while (j0);
  }
  std::vector<int> rowToCol(n, -1);
  for (int j = 1; j <= m; ++j)
    if (p[j] != 0) rowToCol[p[j] - 1] = j - 1;
  return rowToCol;
}

}  // namespace

Assignment hungarian(const std::vector<double>& cost, int rows, int cols) {
  if (rows < 0 || cols < 0) throw std::invalid_argument("negative matrix size");
  if (cost.size() != static_cast<size_t>(rows) * static_cast<size_t>(cols))
    throw std::invalid_argument("cost matrix size does not match rows*cols");
  for (double c : cost)
    if (!std::isfinite(c)) throw std::invalid_argument("cost matrix contains NaN or inf");
  Assignment out;
  if (rows == 0 || cols == 0) {
    for (int r = 0; r < rows; ++r) out.unmatchedRows.push_back(r);
    for (int c = 0; c < cols; ++c) out.unmatchedCols.push_back(c);
    return out;
  }
  std::vector<int> rowToCol(rows, -1);
  if (rows <= cols) {
    rowToCol = solveWide(cost, rows, cols);
  } else {  // transpose so that the "rows" dimension is the smaller one
    std::vector<double> t(cost.size());
    for (int r = 0; r < rows; ++r)
      for (int c = 0; c < cols; ++c) t[static_cast<size_t>(c) * rows + r] = cost[static_cast<size_t>(r) * cols + c];
    const std::vector<int> colToRow = solveWide(t, cols, rows);
    for (int c = 0; c < cols; ++c)
      if (colToRow[c] >= 0) rowToCol[colToRow[c]] = c;
  }
  std::vector<char> colUsed(cols, 0);
  for (int r = 0; r < rows; ++r) {
    if (rowToCol[r] < 0) { out.unmatchedRows.push_back(r); continue; }
    out.pairs.emplace_back(r, rowToCol[r]);
    colUsed[rowToCol[r]] = 1;
    out.totalCost += cost[static_cast<size_t>(r) * cols + rowToCol[r]];
  }
  for (int c = 0; c < cols; ++c)
    if (!colUsed[c]) out.unmatchedCols.push_back(c);
  return out;
}

Assignment hungarian(const std::vector<std::vector<double>>& cost) {
  const int rows = static_cast<int>(cost.size());
  const int cols = rows ? static_cast<int>(cost[0].size()) : 0;
  std::vector<double> flat;
  flat.reserve(static_cast<size_t>(rows) * cols);
  for (const auto& r : cost) {
    if (static_cast<int>(r.size()) != cols) throw std::invalid_argument("ragged cost matrix");
    flat.insert(flat.end(), r.begin(), r.end());
  }
  return hungarian(flat, rows, cols);
}

}  // namespace mot
