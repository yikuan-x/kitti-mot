// Minimum-cost one-to-one assignment (Hungarian / Kuhn-Munkres with potentials, O(n^2 m) <= O(n^3)).
//
// Rectangular semantics: for an R x C matrix exactly min(R, C) pairs are produced -- this is the same as
// padding to a square matrix with zero-cost dummy rows/columns and then discarding every pair that
// touches a dummy. The remaining rows/columns are reported as unmatched. Callers that need a quality gate
// (e.g. SORT's IoU threshold) filter the returned pairs afterwards.
// Costs must be finite (NaN/inf -> std::invalid_argument). Negative costs are allowed.
// Ties are broken deterministically (lowest index first), but equal-cost optima are not unique.
#pragma once
#include <utility>
#include <vector>

namespace mot {

struct Assignment {
  std::vector<std::pair<int, int>> pairs;  // (row, col), sorted by row
  std::vector<int> unmatchedRows;
  std::vector<int> unmatchedCols;
  double totalCost = 0.0;
};

// `cost` is row-major rows x cols (may be 0 in either dimension).
Assignment hungarian(const std::vector<double>& cost, int rows, int cols);
Assignment hungarian(const std::vector<std::vector<double>>& cost);

}  // namespace mot
